from __future__ import annotations

from typing import Any

import numpy as np
from scipy import integrate, ndimage, signal

from src.dsp_engine.noise_estimation import EPS, estimate_noise_tracks


def db10(x: float | np.ndarray) -> float | np.ndarray:
    return 10.0 * np.log10(np.maximum(x, EPS))


def db20(x: float | np.ndarray) -> float | np.ndarray:
    return 20.0 * np.log10(np.maximum(x, 1e-12))


def _block_ranges(
    length: int, sample_rate: int, block_seconds: float, max_blocks: int
) -> list[tuple[int, int]]:
    block = max(256, int(round(block_seconds * sample_rate)))
    if length <= block:
        return [(0, length)]
    count = min(max_blocks, max(2, int(np.ceil(length / block))))
    starts = np.linspace(0, max(0, length - block), count).astype(np.int64)
    return [(int(s), min(length, int(s) + block)) for s in starts]


def welch_psd(
    audio: np.ndarray,
    sample_rate: int,
    nperseg: int = 8192,
    block_seconds: float = 20.0,
    max_blocks: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust long-term Welch PSD from representative blocks."""
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if arr.size < 8:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    psds: list[np.ndarray] = []
    freqs: np.ndarray | None = None
    for start, end in _block_ranges(arr.size, sample_rate, block_seconds, max_blocks):
        chunk = arr[start:end]
        seg = min(max(256, int(nperseg)), chunk.size)
        if seg < 8:
            continue
        f, p = signal.welch(
            chunk,
            fs=float(sample_rate),
            window="hann",
            nperseg=seg,
            noverlap=seg // 2,
            detrend="constant",
            scaling="density",
            average="median" if chunk.size >= 2 * seg else "mean",
        )
        freqs = f.astype(np.float64)
        psds.append(p.astype(np.float64))
    if not psds or freqs is None:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    # Different representative blocks use same nperseg except possibly tail-short clips.
    min_len = min(p.size for p in psds)
    return freqs[:min_len], np.median(np.vstack([p[:min_len] for p in psds]), axis=0)


def _local_peak(
    freqs: np.ndarray,
    psd_db: np.ndarray,
    target: float,
    search_hz: float,
    baseline_hz: float = 12.0,
) -> dict[str, float]:
    search = (freqs >= target - search_hz) & (freqs <= target + search_hz)
    if not np.any(search):
        return {
            "frequency_hz": float(target),
            "prominence_db": 0.0,
            "peak_width_hz": 0.0,
            "power_db": -200.0,
        }
    idxs = np.where(search)[0]
    idx = int(idxs[np.argmax(psd_db[search])])
    # Parabolic interpolation in dB for sub-bin peak frequency.
    delta = 0.0
    if 0 < idx < psd_db.size - 1:
        y1, y2, y3 = psd_db[idx - 1], psd_db[idx], psd_db[idx + 1]
        denom = y1 - 2.0 * y2 + y3
        if abs(denom) > 1e-10:
            delta = float(np.clip(0.5 * (y1 - y3) / denom, -0.5, 0.5))
    step = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    peak_f = float(freqs[idx] + delta * step)
    local = (freqs >= peak_f - baseline_hz) & (freqs <= peak_f + baseline_hz)
    exclusion = np.abs(freqs - peak_f) <= max(2.0, search_hz)
    bg = psd_db[local & ~exclusion]
    baseline = float(np.median(bg)) if bg.size else float(np.median(psd_db))
    prom = float(psd_db[idx] - baseline)
    level = float(psd_db[idx] - 3.0)
    left, right = idx, idx
    while left > 0 and psd_db[left] > level and peak_f - freqs[left] < 12.0:
        left -= 1
    while (
        right < psd_db.size - 1
        and psd_db[right] > level
        and freqs[right] - peak_f < 12.0
    ):
        right += 1
    width = max(float(freqs[right] - freqs[left]), step)
    return {
        "frequency_hz": peak_f,
        "prominence_db": prom,
        "peak_width_hz": width,
        "power_db": float(psd_db[idx]),
        "peak_psd_db_hz": float(psd_db[idx]),
        "local_floor_db_hz": baseline,
    }


def _integrated_tone_power(
    freqs: np.ndarray,
    psd: np.ndarray,
    peak: dict[str, float],
) -> dict[str, float]:
    """Integrate one narrow tonal component after subtracting its local PSD floor."""

    if freqs.size < 2 or psd.size != freqs.size:
        return {"tone_power": 0.0, "tone_power_dbfs": -200.0, "integration_bandwidth_hz": 0.0}
    step = float(np.median(np.diff(freqs)))
    center = float(peak.get("frequency_hz", 0.0))
    width = float(peak.get("peak_width_hz", step))
    half_width = max(1.5, 2.0 * step, min(4.0, 1.5 * width))
    tone_mask = np.abs(freqs - center) <= half_width
    local_mask = (np.abs(freqs - center) <= 12.0) & ~tone_mask
    local_floor = float(np.median(psd[local_mask])) if np.any(local_mask) else 0.0
    gross = float(np.sum(psd[tone_mask]) * step)
    background = float(local_floor * np.count_nonzero(tone_mask) * step)
    power = max(gross - background, EPS)
    return {
        "tone_power": power,
        "tone_power_dbfs": float(db10(power)),
        "integration_bandwidth_hz": float(2.0 * half_width),
    }


def _track_hum_stationarity(
    audio: np.ndarray,
    sample_rate: int,
    family_hz: float,
    prominence_threshold_db: float,
    harmonic_index: int = 1,
    active_speech_level_dbfs: float | None = None,
) -> dict[str, Any]:
    """Track a supported harmonic and express it as the equivalent family frequency."""

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    times: list[float] = []
    frequencies: list[float] = []
    prominences: list[float] = []
    levels: list[float] = []
    relative_levels: list[float] = []
    present: list[bool] = []
    for start, end in _block_ranges(x.size, sample_rate, 4.0, 120):
        chunk = x[start:end]
        if chunk.size < max(256, sample_rate):
            continue
        nperseg = min(chunk.size, max(2048, 4 * sample_rate))
        freqs, psd = signal.welch(
            chunk,
            fs=float(sample_rate),
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        tracked_index = max(1, int(harmonic_index))
        target_hz = float(family_hz) * tracked_index
        peak = _local_peak(
            np.asarray(freqs, dtype=np.float64),
            np.asarray(db10(psd), dtype=np.float64),
            target_hz,
            search_hz=3.0 if target_hz < 100.0 else 5.0,
        )
        tone = _integrated_tone_power(
            np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64), peak
        )
        times.append(float((start + end) / (2.0 * sample_rate)))
        frequencies.append(float(peak["frequency_hz"]) / tracked_index)
        prominences.append(float(peak["prominence_db"]))
        levels.append(float(tone["tone_power_dbfs"]))
        relative_levels.append(
            float(tone["tone_power_dbfs"] - active_speech_level_dbfs)
            if active_speech_level_dbfs is not None
            else float("nan")
        )
        present.append(bool(peak["prominence_db"] >= prominence_threshold_db))

    mask = np.asarray(present, dtype=bool)
    tracked_frequencies = np.asarray(frequencies, dtype=np.float64)[mask]
    tracked_levels = np.asarray(levels, dtype=np.float64)[mask]
    return {
        "block_seconds": 4.0,
        "tracked_harmonic_index": max(1, int(harmonic_index)),
        "tracked_harmonic_nominal_hz": float(family_hz) * max(1, int(harmonic_index)),
        "time_s": times,
        "frequency_hz": frequencies,
        "prominence_db": prominences,
        "tone_level_dbfs": levels,
        "hum_to_active_speech_ratio_db": relative_levels,
        "present": present,
        "temporal_occupancy_percent": float(100.0 * np.mean(mask)) if mask.size else 0.0,
        "frequency_std_millihz": float(1000.0 * np.std(tracked_frequencies))
        if tracked_frequencies.size
        else None,
        "frequency_range_millihz": float(1000.0 * np.ptp(tracked_frequencies))
        if tracked_frequencies.size
        else None,
        "level_std_db": float(np.std(tracked_levels)) if tracked_levels.size else None,
        "tracked_block_count": int(np.count_nonzero(mask)),
        "total_block_count": int(mask.size),
    }


def _block_hum_family_summary(
    audio: np.ndarray,
    sample_rate: int,
    family_hz: float,
    prominence_threshold_db: float,
    max_hum_hz: float,
    active_speech_level_dbfs: float | None,
) -> dict[str, Any]:
    """Detect intermittent coherent hum without weakening the global gate.

    Long recordings can contain hum in only a subset of analysis windows. A
    median long-term PSD intentionally suppresses such intermittent content, so
    this companion detector requires exact-frequency, same-window harmonic
    coherence instead of lowering the global prominence threshold.
    """

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    nyquist = sample_rate / 2.0
    targets: list[tuple[int, float]] = []
    harmonic = 1
    while family_hz * harmonic <= min(max_hum_hz, nyquist - 5.0):
        targets.append((harmonic, float(family_hz * harmonic)))
        harmonic += 1

    times: list[float] = []
    fundamental_frequencies: list[float] = []
    fundamental_prominences: list[float] = []
    fundamental_levels: list[float] = []
    relative_levels: list[float] = []
    present: list[bool] = []
    supported_blocks: list[list[dict[str, Any]]] = []
    ranges = _block_ranges(x.size, sample_rate, 4.0, 120)
    for start, end in ranges:
        chunk = x[start:end]
        if chunk.size < max(256, sample_rate):
            continue
        nperseg = min(chunk.size, max(2048, 4 * sample_rate))
        freqs, psd = signal.welch(
            chunk,
            fs=float(sample_rate),
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        freqs = np.asarray(freqs, dtype=np.float64)
        psd = np.asarray(psd, dtype=np.float64)
        spectrum_db = np.asarray(db10(psd), dtype=np.float64)
        block_harmonics: list[dict[str, Any]] = []
        for index, target in targets:
            peak = _local_peak(
                freqs,
                spectrum_db,
                target,
                search_hz=3.0 if target < 100.0 else 5.0,
            )
            peak.update(_integrated_tone_power(freqs, psd, peak))
            frequency_tolerance = 0.55 if target <= 120.0 else 0.9
            peak.update(
                {
                    "harmonic_index": index,
                    "nominal_hz": target,
                    "frequency_matched": bool(
                        abs(float(peak["frequency_hz"]) - target) <= frequency_tolerance
                    ),
                }
            )
            block_harmonics.append(peak)

        if not block_harmonics:
            continue
        fundamental = block_harmonics[0]
        threshold = prominence_threshold_db + (4.0 if family_hz == 400.0 else 0.0)
        supported = [
            item
            for item in block_harmonics
            if item["frequency_matched"] and float(item["prominence_db"]) >= threshold
        ]
        fundamental_supported = bool(
            fundamental["frequency_matched"]
            and float(fundamental["prominence_db"]) >= threshold
        )
        if family_hz in (50.0, 60.0):
            block_present = fundamental_supported and (
                len(supported) >= 2
                or float(fundamental["prominence_db"]) >= threshold + 7.0
            )
        else:
            block_present = bool(
                fundamental_supported
                and float(fundamental["prominence_db"]) >= threshold + 2.0
            )

        times.append(float((start + end) / (2.0 * sample_rate)))
        fundamental_frequencies.append(float(fundamental["frequency_hz"]))
        fundamental_prominences.append(float(fundamental["prominence_db"]))
        fundamental_levels.append(float(fundamental["tone_power_dbfs"]))
        relative_levels.append(
            float(fundamental["tone_power_dbfs"] - active_speech_level_dbfs)
            if active_speech_level_dbfs is not None
            else float("nan")
        )
        present.append(block_present)
        if block_present:
            supported_blocks.append(supported)

    mask = np.asarray(present, dtype=bool)
    occupancy = float(100.0 * np.mean(mask)) if mask.size else 0.0
    minimum_blocks = max(2, int(np.ceil(0.05 * max(1, mask.size))))
    detected = bool(np.count_nonzero(mask) >= minimum_blocks and occupancy >= 5.0)

    aggregate_harmonics: list[dict[str, Any]] = []
    if detected:
        for index, target in targets:
            observations = [
                item
                for block in supported_blocks
                for item in block
                if int(item["harmonic_index"]) == index
            ]
            minimum_observations = max(1, int(np.ceil(0.35 * len(supported_blocks))))
            if len(observations) < minimum_observations:
                continue
            aggregate_harmonics.append(
                {
                    "frequency_hz": float(
                        np.median([float(item["frequency_hz"]) for item in observations])
                    ),
                    "prominence_db": float(
                        np.median([float(item["prominence_db"]) for item in observations])
                    ),
                    "peak_width_hz": float(
                        np.median([float(item["peak_width_hz"]) for item in observations])
                    ),
                    "power_db": float(
                        np.median([float(item["power_db"]) for item in observations])
                    ),
                    "peak_psd_db_hz": float(
                        np.median([float(item["peak_psd_db_hz"]) for item in observations])
                    ),
                    "local_floor_db_hz": float(
                        np.median([float(item["local_floor_db_hz"]) for item in observations])
                    ),
                    "tone_power": float(
                        np.median([float(item["tone_power"]) for item in observations])
                    ),
                    "tone_power_dbfs": float(
                        np.median([float(item["tone_power_dbfs"]) for item in observations])
                    ),
                    "integration_bandwidth_hz": float(
                        np.median(
                            [float(item["integration_bandwidth_hz"]) for item in observations]
                        )
                    ),
                    "harmonic_index": index,
                    "nominal_hz": target,
                    "supported_block_fraction": float(
                        len(observations) / max(1, len(supported_blocks))
                    ),
                }
            )

    tracked_frequencies = np.asarray(fundamental_frequencies, dtype=np.float64)[mask]
    tracked_levels = np.asarray(fundamental_levels, dtype=np.float64)[mask]
    supported_prominences = np.asarray(fundamental_prominences, dtype=np.float64)[mask]
    return {
        "detected": detected,
        "score": float(
            occupancy
            * max(1.0, float(np.median(supported_prominences)) / prominence_threshold_db)
        )
        if supported_prominences.size
        else 0.0,
        "harmonics": aggregate_harmonics,
        "stationarity": {
            "block_seconds": 4.0,
            "tracked_harmonic_index": 1,
            "tracked_harmonic_nominal_hz": float(family_hz),
            "time_s": times,
            "frequency_hz": fundamental_frequencies,
            "prominence_db": fundamental_prominences,
            "tone_level_dbfs": fundamental_levels,
            "hum_to_active_speech_ratio_db": relative_levels,
            "present": present,
            "temporal_occupancy_percent": occupancy if detected else 0.0,
            "candidate_temporal_occupancy_percent": occupancy,
            "frequency_std_millihz": float(1000.0 * np.std(tracked_frequencies))
            if tracked_frequencies.size
            else None,
            "frequency_range_millihz": float(1000.0 * np.ptp(tracked_frequencies))
            if tracked_frequencies.size
            else None,
            "level_std_db": float(np.std(tracked_levels)) if tracked_levels.size else None,
            "tracked_block_count": int(np.count_nonzero(mask)),
            "total_block_count": int(mask.size),
            "coherence_gate": "exact family frequency plus same-window harmonic support",
        },
    }


def detect_hum(
    audio: np.ndarray,
    sample_rate: int,
    prominence_threshold_db: float = 8.0,
    max_hum_hz: float = 500.0,
    active_speech_level_dbfs: float | None = None,
) -> dict[str, Any]:
    """Detect coherent stationary-tone families, prioritizing 50/60-Hz mains hum."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    nperseg = min(max(8192, int(sample_rate * 4)), max(8192, x.size))
    f, p = welch_psd(x, sample_rate, nperseg=nperseg, block_seconds=20.0, max_blocks=10)
    db = np.asarray(db10(p), dtype=np.float64)
    nyq = sample_rate / 2.0
    families: list[dict[str, Any]] = []
    for nominal in (50.0, 60.0, 400.0):
        harmonics: list[dict[str, Any]] = []
        k = 1
        while nominal * k <= min(max_hum_hz, nyq - 5.0):
            target = nominal * k
            item = _local_peak(f, db, target, search_hz=3.0 if nominal < 100 else 5.0)
            item.update(_integrated_tone_power(f, p, item))
            item.update({"harmonic_index": k, "nominal_hz": float(target)})
            harmonics.append(item)
            k += 1
        strong_thresh = prominence_threshold_db + (4.0 if nominal == 400.0 else 0.0)
        strong = [h for h in harmonics if h["prominence_db"] >= strong_thresh]
        score = float(
            sum(
                max(0.0, h["prominence_db"] - strong_thresh / 2.0)
                / (1.0 + 0.2 * (h["harmonic_index"] - 1))
                for h in harmonics
            )
        )
        families.append(
            {
                "nominal_hz": nominal,
                "harmonics": harmonics,
                "strong_count": len(strong),
                "score": score,
                "threshold_db": strong_thresh,
            }
        )

    for family in families:
        family["block_summary"] = _block_hum_family_summary(
            x,
            sample_rate,
            float(family["nominal_hz"]),
            float(family["threshold_db"]),
            max_hum_hz,
            active_speech_level_dbfs,
        )
        family["combined_score"] = float(
            family["score"] + family["block_summary"]["score"]
        )

    # Mains families are preferred unless 400-Hz evidence is substantially stronger.
    best = max(families, key=lambda q: q["combined_score"])
    if best["nominal_hz"] == 400.0:
        mains_best = max(
            [q for q in families if q["nominal_hz"] in (50.0, 60.0)],
            key=lambda q: q["combined_score"],
        )
        if mains_best["combined_score"] >= 0.75 * best["combined_score"]:
            best = mains_best
    threshold = float(best["threshold_db"])
    detected_harmonics = [
        h for h in best["harmonics"] if h["prominence_db"] >= threshold
    ]
    fundamental = (
        best["harmonics"][0]
        if best["harmonics"]
        else {
            "frequency_hz": best["nominal_hz"],
            "prominence_db": 0.0,
            "power_db": -200.0,
        }
    )
    if best["nominal_hz"] in (50.0, 60.0):
        globally_detected = bool(
            fundamental["prominence_db"] >= threshold
            and (
                len(detected_harmonics) >= 2
                or fundamental["prominence_db"] >= threshold + 7.0
            )
        )
    else:
        globally_detected = bool(fundamental["prominence_db"] >= threshold + 2.0)
    block_summary = best["block_summary"]
    detected = bool(globally_detected or block_summary["detected"])
    detection_scope = (
        "global_and_blockwise"
        if globally_detected and block_summary["detected"]
        else ("global" if globally_detected else "intermittent_blockwise")
    ) if detected else "none"
    if not globally_detected and block_summary["detected"]:
        detected_harmonics = list(block_summary["harmonics"])
        if detected_harmonics:
            fundamental = detected_harmonics[0]
    representative = (
        max(detected_harmonics, key=lambda item: float(item.get("tone_power", 0.0)))
        if detected_harmonics
        else fundamental
    )
    representative_index = max(1, int(representative.get("harmonic_index", 1)))
    estimated_family_frequency = float(representative["frequency_hz"]) / representative_index
    total_hum_power_linear = (
        float(sum(float(h.get("tone_power", 0.0)) for h in detected_harmonics))
        if detected
        else 0.0
    )
    if detection_scope == "intermittent_blockwise":
        total_hum_power_linear *= float(
            np.clip(
                block_summary["stationarity"].get("temporal_occupancy_percent", 0.0)
                / 100.0,
                0.0,
                1.0,
            )
        )
    # Representative-block PSDs deliberately resist outliers, but that can
    # underestimate the denominator for a recording containing loud events.
    # Use the larger of robust spectral power and full-recording mean-square
    # power so an intermittent tone cannot be reported as nearly 100% of the
    # recording's energy.
    spectral_signal_power = float(integrate.trapezoid(p, f)) if f.size > 1 else 0.0
    time_signal_power = float(np.mean(np.square(x, dtype=np.float64))) if x.size else 0.0
    signal_power = max(spectral_signal_power, time_signal_power)
    total_hum_power_linear = min(total_hum_power_linear, 0.98 * max(signal_power, EPS))
    hum_to_signal_db = float(db10(total_hum_power_linear / max(signal_power, EPS)))
    if detection_scope == "intermittent_blockwise" and hum_to_signal_db < -35.0:
        # A handful of near-threshold harmonic coincidences can appear after
        # neural/DSP cleanup even though their combined energy is physically
        # negligible.  Keep them in the family audit, but do not report a hum
        # fault unless intermittent evidence also clears this absolute
        # significance floor.
        detected = False
        detection_scope = "none"
        detected_harmonics = []
        total_hum_power_linear = 0.0
        hum_to_signal_db = float("-inf")
    fundamental_power = float(fundamental.get("tone_power", 0.0)) if detected else 0.0
    upper_harmonic_power = max(0.0, total_hum_power_linear - fundamental_power)
    stationarity = (
        block_summary["stationarity"]
        if block_summary["detected"]
        else _track_hum_stationarity(
            x,
            sample_rate,
            float(best["nominal_hz"]),
            threshold,
            representative_index,
            active_speech_level_dbfs,
        )
    )
    candidate_occupancy = stationarity.get("temporal_occupancy_percent")
    if not detected:
        stationarity["candidate_temporal_occupancy_percent"] = candidate_occupancy
        stationarity["temporal_occupancy_percent"] = 0.0
        stationarity["present"] = [False] * len(stationarity.get("present", []))
    hum_to_active_speech = (
        float(10.0 * np.log10(max(total_hum_power_linear, EPS)))
        - float(active_speech_level_dbfs)
        if detected and active_speech_level_dbfs is not None
        else None
    )
    return {
        "detected": detected,
        "detection_scope": detection_scope,
        "family_hz": float(best["nominal_hz"]) if detected else None,
        "fundamental_hz": estimated_family_frequency if detected else None,
        "observed_fundamental_hz": float(fundamental["frequency_hz"]) if detected else None,
        "frequency_reference_harmonic": representative_index if detected else None,
        "fundamental_prominence_db": float(fundamental["prominence_db"]),
        "fundamental_power_db": float(fundamental.get("tone_power_dbfs", -200.0)),
        "fundamental_peak_psd_db_hz": float(fundamental.get("peak_psd_db_hz", -200.0)),
        "frequency_offset_millihz": float(
            1000.0 * (estimated_family_frequency - float(best["nominal_hz"]))
        )
        if detected
        else None,
        "detected_harmonics": detected_harmonics if detected else [],
        "supported_harmonic_count": len(detected_harmonics) if detected else 0,
        "total_hum_power_db": float(10.0 * np.log10(max(total_hum_power_linear, EPS)))
        if detected
        else None,
        "hum_to_signal_ratio_db": hum_to_signal_db
        if detected
        else None,
        "hum_to_active_speech_ratio_db": hum_to_active_speech,
        "active_speech_level_dbfs": active_speech_level_dbfs,
        "active_speech_normalization_method": "adaptive_energy_vad",
        "hum_power_percent": float(
            np.clip(100.0 * total_hum_power_linear / max(signal_power, EPS), 0.0, 100.0)
        )
        if detected
        else 0.0,
        "upper_harmonic_to_fundamental_db": float(
            db10(upper_harmonic_power / max(fundamental_power, EPS))
        )
        if detected and upper_harmonic_power > 0.0
        else None,
        "stationarity": stationarity,
        "families": families,
        "prominence_threshold_db": float(prominence_threshold_db),
        "research_basis": ["welch1967", "karantaidis2021", "itu_o41", "itu_bs468"],
    }


def _reject_hum_for_noise_measurement(
    audio: np.ndarray,
    sample_rate: int,
    hum: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove supported narrow hum tones from the noise-measurement copy only.

    A stationary 50/60-Hz family can dominate a minimum-statistics noise
    estimator even though it is tonal interference rather than broadband
    noise. Narrow analysis-only notches keep those two quantities separate.
    The returned signal is never exported or used for model input.
    """

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    harmonics = hum.get("detected_harmonics", []) if hum.get("detected") else []
    frequencies = [
        float(item.get("frequency_hz", 0.0))
        for item in harmonics
        if isinstance(item, dict)
        and isinstance(item.get("frequency_hz"), (int, float))
        and 1.0 < float(item.get("frequency_hz", 0.0)) < sample_rate / 2.0 - 1.0
    ]
    if not frequencies or x.size < 32:
        return x, {
            "applied": False,
            "frequencies_hz": [],
            "method": "none",
            "scope": "noise_measurement_only",
        }
    y = x.copy()
    applied: list[float] = []
    for frequency in frequencies:
        try:
            b, a = signal.iirnotch(frequency, 35.0, fs=sample_rate)
            y = signal.filtfilt(b, a, y)
            applied.append(frequency)
        except (ValueError, FloatingPointError):
            continue
    return y, {
        "applied": bool(applied),
        "frequencies_hz": applied,
        "quality_factor": 35.0,
        "method": "analysis-only narrow IIR rejection of detected hum harmonics",
        "scope": "noise_measurement_only",
        "audio_modified": False,
    }


def frame_features(
    audio: np.ndarray,
    sample_rate: int,
    frame_ms: float = 32.0,
    hop_ms: float = 16.0,
    max_points: int = 12000,
) -> dict[str, np.ndarray]:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    frame = max(64, int(round(sample_rate * frame_ms / 1000.0)))
    hop = max(32, int(round(sample_rate * hop_ms / 1000.0)))
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))
    starts = np.arange(0, max(1, x.size - frame + 1), hop, dtype=np.int64)
    stride = max(1, int(np.ceil(starts.size / max_points)))
    starts = starts[::stride]
    window = signal.windows.hann(frame, sym=False)
    nfft = int(2 ** np.ceil(np.log2(frame)))
    rms, peak, zcr, flatness, entropy = [], [], [], [], []
    for s in starts:
        seg = x[int(s) : int(s) + frame]
        if seg.size < frame:
            seg = np.pad(seg, (0, frame - seg.size))
        rms.append(float(np.sqrt(np.mean(seg * seg) + EPS)))
        peak.append(float(np.max(np.abs(seg))))
        zcr.append(
            float(np.mean(np.signbit(seg[1:]) != np.signbit(seg[:-1])))
            if seg.size > 1
            else 0.0
        )
        spec = np.abs(np.fft.rfft(seg * window, n=nfft)) ** 2 + EPS
        flatness.append(float(np.exp(np.mean(np.log(spec))) / np.mean(spec)))
        prob = spec / max(float(np.sum(spec)), EPS)
        entropy.append(
            float(
                -np.sum(prob * np.log2(np.maximum(prob, EPS)))
                / np.log2(max(2, prob.size))
            )
        )
    rms = np.asarray(rms, dtype=np.float64)
    rms_db = np.asarray(db20(rms), dtype=np.float64)
    noise_floor = float(np.percentile(rms_db, 20.0))
    activity_threshold = noise_floor + 8.0
    activity = (rms_db >= activity_threshold).astype(np.float64)
    activity = ndimage.uniform_filter1d(
        activity, size=min(7, max(1, activity.size)), mode="nearest"
    )
    return {
        "time_s": (starts + frame / 2.0).astype(np.float64) / sample_rate,
        "rms_dbfs": rms_db,
        "peak_dbfs": np.asarray(db20(np.asarray(peak)), dtype=np.float64),
        "zcr": np.asarray(zcr, dtype=np.float64),
        "spectral_flatness": np.asarray(flatness, dtype=np.float64),
        "spectral_entropy": np.asarray(entropy, dtype=np.float64),
        "speech_activity": activity,
        "active_threshold_dbfs": np.full(
            starts.size, activity_threshold, dtype=np.float64
        ),
    }


def estimate_vad_snr_from_tracks(tracks: dict[str, np.ndarray]) -> dict[str, Any]:
    rms_db = np.asarray(tracks.get("rms_dbfs", []), dtype=np.float64)
    activity = np.asarray(tracks.get("speech_activity", []), dtype=np.float64)
    if rms_db.size < 6:
        return {"available": False, "value": None, "reason": "Insufficient frames."}
    speech = rms_db[activity >= 0.60]
    noise = rms_db[activity <= 0.25]
    if speech.size < 3 or noise.size < 3:
        low = float(np.percentile(rms_db, 20.0))
        high = float(np.percentile(rms_db, 75.0))
        return {
            "available": True,
            "value": max(0.0, high - low),
            "method": "energy_quantile_fallback",
            "speech_level_dbfs": high,
            "noise_level_dbfs": low,
        }
    sp = float(10.0 * np.log10(np.mean(10.0 ** (speech / 10.0))))
    npow = float(10.0 * np.log10(np.mean(10.0 ** (noise / 10.0))))
    return {
        "available": True,
        "value": sp - npow,
        "method": "adaptive_energy_vad",
        "speech_level_dbfs": sp,
        "noise_level_dbfs": npow,
    }


def _band_integral(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    m = (f >= lo) & (f < min(hi, f[-1] if f.size else hi))
    return float(integrate.trapezoid(p[m], f[m])) if np.count_nonzero(m) >= 2 else 0.0


def analyze_signal(
    audio: np.ndarray,
    sample_rate: int,
    wada: dict[str, Any] | None = None,
    hum_analysis: dict[str, Any] | None = None,
    frame_ms: float = 32.0,
    hop_ms: float = 16.0,
    max_track_points: int = 12000,
    noise_n_fft: int = 512,
    noise_hop_length: int = 128,
    noise_smoothing: float = 0.82,
    minimum_statistics_seconds: float = 1.5,
    welch_nperseg: int = 8192,
    psd_block_seconds: float = 20.0,
    psd_max_blocks: int = 12,
    noise_window: str = "hann",
    source_sample_rate: int | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x * x) + EPS)) if x.size else 0.0
    tracks = frame_features(x, sample_rate, frame_ms, hop_ms, max_track_points)
    vad_snr = estimate_vad_snr_from_tracks(tracks)
    f, p = welch_psd(
        x,
        sample_rate,
        nperseg=welch_nperseg,
        block_seconds=psd_block_seconds,
        max_blocks=psd_max_blocks,
    )
    total = (
        float(integrate.trapezoid(p, f)) + EPS
        if f.size > 1
        else float(np.sum(p)) + EPS
    )
    centroid = float(np.sum(f * p) / max(np.sum(p), EPS)) if p.size else 0.0
    band = {
        "0_300": _band_integral(f, p, 0.0, 300.0),
        "300_1000": _band_integral(f, p, 300.0, 1000.0),
        "1000_2000": _band_integral(f, p, 1000.0, 2000.0),
        "2000_3400": _band_integral(f, p, 2000.0, 3400.0),
        "3400_7000": _band_integral(f, p, 3400.0, 7000.0),
    }
    band_ratios = {k: float(v / total) for k, v in band.items()}
    active_speech_level = (
        vad_snr.get("speech_level_dbfs")
        if isinstance(vad_snr, dict) and vad_snr.get("available")
        else None
    )
    hum = hum_analysis or detect_hum(
        x,
        sample_rate,
        active_speech_level_dbfs=(
            float(active_speech_level)
            if isinstance(active_speech_level, (int, float))
            else None
        ),
    )
    if hum_analysis and hum.get("detected"):
        hum = dict(hum)
        hum.setdefault("active_speech_level_dbfs", active_speech_level)
        if (
            hum.get("hum_to_active_speech_ratio_db") is None
            and isinstance(hum.get("total_hum_power_db"), (int, float))
            and isinstance(active_speech_level, (int, float))
        ):
            hum["hum_to_active_speech_ratio_db"] = float(
                hum["total_hum_power_db"] - active_speech_level
            )
        hum.setdefault("active_speech_normalization_method", "adaptive_energy_vad")

    noise_measurement_audio, hum_rejection = _reject_hum_for_noise_measurement(
        x,
        sample_rate,
        hum,
    )
    noise = estimate_noise_tracks(
        noise_measurement_audio,
        sample_rate,
        n_fft=noise_n_fft,
        hop_length=noise_hop_length,
        smoothing=noise_smoothing,
        minimum_statistics_seconds=minimum_statistics_seconds,
        window=noise_window,
    )
    estimated_snr = float(noise["estimated_snr_db"])
    frame_snr = np.asarray(noise["estimated_snr_frame_db"], dtype=np.float64)
    noise_frequency = np.asarray(noise["frequency_hz"], dtype=np.float64)
    observed_power = np.asarray(noise["observed_power"], dtype=np.float64)
    speech_band = (noise_frequency >= 300.0) & (
        noise_frequency <= min(3400.0, sample_rate / 2.0 - 1.0)
    )
    if observed_power.ndim == 2 and np.count_nonzero(speech_band) >= 3:
        band_power = np.maximum(observed_power[speech_band, :], EPS)
        frame_flatness = np.exp(np.mean(np.log(band_power), axis=0)) / np.maximum(
            np.mean(band_power, axis=0), EPS
        )
    else:
        frame_flatness = np.asarray([], dtype=np.float64)
    aligned_count = min(frame_snr.size, frame_flatness.size)
    if aligned_count:
        broadband_mask = (
            (frame_snr[:aligned_count] < 16.0)
            & (frame_flatness[:aligned_count] >= 0.55)
        )
        broadband_noise_occupancy = float(np.mean(broadband_mask))
    else:
        broadband_noise_occupancy = None
    noise_floor_arr = np.asarray(noise["noise_floor_db"], dtype=np.float64)
    estimated_noise_floor = (
        float(np.median(noise_floor_arr)) if noise_floor_arr.size else None
    )
    operational_snr = estimated_snr
    noise_assessment = (
        "high"
        if estimated_snr < 8
        else "moderate"
        if estimated_snr < 16
        else "low"
        if estimated_snr < 24
        else "minimal"
    )
    mean_flatness = (
        float(np.mean(tracks["spectral_flatness"]))
        if tracks["spectral_flatness"].size
        else 0.0
    )
    if hum.get("detected") and mean_flatness < 0.02:
        noise_assessment = "tonal_dominant"

    nfreq = np.asarray(noise["frequency_hz"], dtype=np.float64)
    nprofile = np.asarray(noise["noise_profile_psd"], dtype=np.float64)
    supported_upper = min(sample_rate, source_sample_rate or sample_rate) / 2.0
    supported = nfreq <= supported_upper
    noise_psd_integrated = (
        float(integrate.trapezoid(nprofile[supported], nfreq[supported]))
        if nfreq.size > 1
        else float(np.sum(nprofile))
    )
    noise_psd_median_db_hz = (
        float(10.0 * np.log10(max(float(np.median(nprofile[supported])), EPS)))
        if nprofile.size
        else None
    )
    nbands = {
        (k if bounds[1] <= supported_upper else f"{int(bounds[0])}_{int(supported_upper)}"):
        _band_integral(nfreq, nprofile, bounds[0], min(bounds[1], supported_upper))
        for k, bounds in {
            "0_300": (0.0, 300.0),
            "300_1000": (300.0, 1000.0),
            "1000_2000": (1000.0, 2000.0),
            "2000_3400": (2000.0, 3400.0),
            "3400_7000": (3400.0, 7000.0),
            "300_3400": (300.0, 3400.0),
        }.items()
        if bounds[0] < supported_upper
    }

    result = {
        "sample_rate": int(sample_rate),
        "noise_measurement_version": 2,
        "noise_measurement_upper_hz": supported_upper,
        "source_sample_rate": int(source_sample_rate or sample_rate),
        "duration_seconds": float(x.size / max(1, sample_rate)),
        "peak_dbfs": float(db20(peak)),
        "rms_dbfs": float(db20(rms)),
        "crest_factor_db": float(db20(peak / max(rms, 1e-12))),
        "zero_crossing_rate_mean": float(np.mean(tracks["zcr"]))
        if tracks["zcr"].size
        else 0.0,
        "spectral_centroid_hz": centroid,
        "spectral_flatness": mean_flatness,
        "spectral_entropy": float(np.mean(tracks["spectral_entropy"]))
        if tracks["spectral_entropy"].size
        else 0.0,
        "band_power_ratios": band_ratios,
        "wada_snr_db": wada,
        "vad_snr_db": vad_snr,
        "estimated_snr_db": estimated_snr,
        "operational_snr_db": operational_snr,
        "operational_snr_method": "minimum-statistics/MCRA-inspired noise PSD estimate",
        "estimated_noise_floor_db": estimated_noise_floor,
        "estimated_noise_psd_integrated_power": noise_psd_integrated,
        "estimated_noise_psd_median_db_hz": noise_psd_median_db_hz,
        "bandwise_noise_power": nbands,
        "noise_assessment": noise_assessment,
        "noise_tracker": noise["metadata"],
        "broadband_noise_temporal_occupancy_percent": (
            100.0 * broadband_noise_occupancy
            if broadband_noise_occupancy is not None
            else None
        ),
        "broadband_noise_occupancy_definition": {
            "snr_threshold_db": 16.0,
            "speech_band_hz": [300.0, min(3400.0, sample_rate / 2.0 - 1.0)],
            "spectral_flatness_threshold": 0.55,
            "frame_count": int(aligned_count),
            "analysis_domain": "full_recording",
            "method": (
                "fraction of aligned full-recording frames with estimated SNR below 16 dB "
                "and 300-3400 Hz spectral flatness at or above 0.55 after analysis-only "
                "harmonic rejection"
            ),
            "calibrated_severity_scale": False,
        },
        "noise_measurement_hum_rejection": hum_rejection,
        "hum": hum,
    }
    out_tracks = {k: np.asarray(v) for k, v in tracks.items()}
    out_tracks.update(
        {
            "noise_time_s": np.asarray(noise["time_s"]),
            "noise_frequency_hz": np.asarray(noise["frequency_hz"]),
            "noise_profile_psd": np.asarray(noise["noise_profile_psd"]),
            "noise_measurement_version": np.asarray([2]),
            "noise_measurement_upper_hz": np.asarray([supported_upper]),
            "noise_floor_db": np.asarray(noise["noise_floor_db"]),
            "estimated_snr_frame_db": np.asarray(noise["estimated_snr_frame_db"]),
        }
    )
    return result, out_tracks


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path
    from src.dsp_engine.audio_processing import load_audio

    parser = argparse.ArgumentParser(
        description="Analyze one audio file with AeroCom signal metrics."
    )
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    x, sr = load_audio(args.audio)
    result, _ = analyze_signal(x, sr)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

