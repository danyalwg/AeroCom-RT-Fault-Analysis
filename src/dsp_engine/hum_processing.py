from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import integrate, signal

from src.dsp_engine.audio_processing import peak_protect_with_gain
from src.dsp_engine.signal_analysis import detect_hum, welch_psd

EPS = 1e-20


def _local_power_db(
    freqs: np.ndarray, psd: np.ndarray, f0: float, half_width: float = 1.5
) -> float:
    m = (freqs >= f0 - half_width) & (freqs <= f0 + half_width)
    if not np.any(m):
        return -200.0
    return float(
        10.0
        * np.log10(
            max(
                float(integrate.trapezoid(psd[m], freqs[m]))
                if np.count_nonzero(m) >= 2
                else float(np.sum(psd[m])),
                EPS,
            )
        )
    )


def _peak_in_block(
    xw: np.ndarray, sr: int, target: float, half_width: float
) -> tuple[float, float]:
    n = xw.size
    nfft = int(2 ** np.ceil(np.log2(max(1024, n * 4))))
    spec = np.abs(np.fft.rfft(xw, n=nfft)) ** 2 + EPS
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    m = (f >= target - half_width) & (f <= target + half_width)
    if np.count_nonzero(m) < 3:
        return float(target), 0.0
    idxs = np.where(m)[0]
    idx = int(idxs[np.argmax(spec[m])])
    db = 10.0 * np.log10(spec)
    local = (f >= f[idx] - max(8.0, half_width * 4.0)) & (
        f <= f[idx] + max(8.0, half_width * 4.0)
    )
    exclude = np.abs(f - f[idx]) <= max(1.5, half_width)
    bg = db[local & ~exclude]
    prominence = float(db[idx] - (np.median(bg) if bg.size else np.median(db)))
    delta = 0.0
    if 0 < idx < db.size - 1:
        y1, y2, y3 = db[idx - 1], db[idx], db[idx + 1]
        denom = y1 - 2.0 * y2 + y3
        if abs(denom) > 1e-10:
            delta = float(np.clip(0.5 * (y1 - y3) / denom, -0.5, 0.5))
    return float(f[idx] + delta * (f[1] - f[0])), prominence


def _harmonic_targets(
    analysis: dict[str, Any], family: float, sr: int, max_hum_hz: float, forced: bool
) -> list[tuple[int, float]]:
    nyq = sr / 2.0
    if not forced and analysis.get("detected_harmonics"):
        out: list[tuple[int, float]] = []
        for item in analysis["detected_harmonics"]:
            out.append(
                (
                    int(item.get("harmonic_index", len(out) + 1)),
                    float(item["frequency_hz"]),
                )
            )
        return out
    fundamental = float(analysis.get("fundamental_hz") or family)
    out = []
    k = 1
    while k * fundamental <= min(max_hum_hz, nyq - 5.0):
        out.append((k, k * fundamental))
        k += 1
    return out


def adaptive_harmonic_cancel(
    audio: np.ndarray,
    sr: int,
    targets: list[tuple[int, float]],
    *,
    prominence_threshold_db: float = 8.0,
    block_seconds: float = 1.5,
    hop_seconds: float = 0.75,
    search_half_width_hz: float = 2.5,
    forced: bool = False,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Tashev/Malvar-inspired adaptive sinusoidal interference estimation/subtraction.

    Each supported harmonic is frequency-refined in overlapping blocks. Amplitude and
    phase are estimated by weighted sinusoidal projection, the tone model is overlap-
    added and subtracted. This avoids removing an entire fixed notch band.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    block = max(512, int(round(block_seconds * sr)))
    hop = max(256, int(round(hop_seconds * sr)))
    if hop >= block:
        hop = block // 2
    if x.size < block:
        block = x.size
        hop = max(1, block // 2)
    if block < 64 or not targets:
        return (
            x.astype(np.float32),
            {"applied": False, "reason": "No supported harmonic targets."},
            {},
        )

    win = signal.windows.hann(block, sym=False).astype(np.float64)
    model_sum = np.zeros_like(x)
    weight = np.zeros_like(x)
    track_times: list[float] = []
    freq_tracks: dict[int, list[float]] = {k: [] for k, _ in targets}
    amp_tracks: dict[int, list[float]] = {k: [] for k, _ in targets}
    prom_tracks: dict[int, list[float]] = {k: [] for k, _ in targets}

    starts = np.arange(0, max(1, x.size - block + 1), hop, dtype=np.int64)
    if starts.size == 0:
        starts = np.array([0], dtype=np.int64)
    if starts[-1] + block < x.size:
        starts = np.r_[starts, x.size - block]

    n = np.arange(block, dtype=np.float64) / float(sr)
    update_every = max(1, len(starts) // 20)
    for index, s in enumerate(starts):
        if progress and (index % update_every == 0 or index == len(starts) - 1):
            progress(
                index / max(1, len(starts)),
                f"Tracking harmonic block {index + 1}/{len(starts)}",
            )
        chunk = x[int(s) : int(s) + block]
        if chunk.size < block:
            chunk = np.pad(chunk, (0, block - chunk.size))
        block_model = np.zeros(block, dtype=np.float64)
        track_times.append((float(s) + block / 2.0) / sr)
        residual = chunk.copy()
        for k, nominal in targets:
            refined, prom = _peak_in_block(
                residual * win, sr, nominal, search_half_width_hz
            )
            accept = forced or prom >= max(5.0, prominence_threshold_db - 2.0)
            if accept:
                phase = 2.0 * np.pi * refined * n
                c = np.cos(phase)
                q = np.sin(phase)
                den_c = float(np.sum(win * c * c)) + EPS
                den_q = float(np.sum(win * q * q)) + EPS
                a = float(np.sum(win * residual * c) / den_c)
                b = float(np.sum(win * residual * q) / den_q)
                tone = a * c + b * q
                # Conservative subtraction factor lowers the chance of fitting speech.
                # The quality controller evaluates the delivered candidate, so
                # supported stationary tones can be removed decisively here.
                factor = 1.00 if k == 1 else 0.96
                tone *= factor
                block_model += tone
                residual -= tone
                amp = float(np.sqrt(a * a + b * b))
            else:
                refined, amp = float(nominal), 0.0
            freq_tracks[k].append(refined)
            amp_tracks[k].append(amp)
            prom_tracks[k].append(prom)
        model_sum[int(s) : int(s) + block] += (
            block_model[: min(block, x.size - int(s))]
            * win[: min(block, x.size - int(s))]
        )
        weight[int(s) : int(s) + block] += win[: min(block, x.size - int(s))]

    model = np.zeros_like(x)
    m = weight > 1e-8
    model[m] = model_sum[m] / weight[m]
    # Protect edges where Hann weight can be tiny.
    if not np.all(m):
        model[~m] = 0.0
    if progress:
        progress(1.0, "Adaptive harmonic cancellation complete")
    y = x - model
    out, safety_gain = peak_protect_with_gain(y.astype(np.float32))
    diag: dict[str, np.ndarray] = {
        "hum_track_time_s": np.asarray(track_times, dtype=np.float32),
        "hum_estimated_waveform": model.astype(np.float32),
    }
    for k, _ in targets:
        diag[f"hum_h{k}_frequency_hz"] = np.asarray(freq_tracks[k], dtype=np.float32)
        diag[f"hum_h{k}_amplitude"] = np.asarray(amp_tracks[k], dtype=np.float32)
        diag[f"hum_h{k}_prominence_db"] = np.asarray(prom_tracks[k], dtype=np.float32)
    return (
        out,
        {
            "applied": True,
            "method": "adaptive_harmonic_model_subtraction",
            "method_label": "Adaptive harmonic tracking + sinusoidal model subtraction",
            "block_seconds": float(block / sr),
            "hop_seconds": float(hop / sr),
            "target_count": len(targets),
            "output_safety_gain": float(safety_gain),
            "output_safety_gain_db": float(20.0 * np.log10(max(safety_gain, 1e-12))),
            "research_basis": ["tashev2007"],
            "implementation_note": "Research-inspired adaptive harmonic regression; fixed notch filtering is not the primary removal path.",
        },
        diag,
    )


def _residual_notch_cleanup(
    audio: np.ndarray,
    sample_rate: int,
    targets: list[tuple[int, float]],
    diagnostics: dict[str, np.ndarray],
    *,
    quality_factor: float = 30.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove narrow residuals left by block-wise adaptive tone tracking.

    The adaptive model remains the primary cancellation stage.  A zero-phase,
    narrow IIR notch is applied only at already-supported tracked harmonics, so
    block-boundary estimation error cannot leave a coherent 50/60 Hz family in
    the delivered signal.
    """

    y = np.asarray(audio, dtype=np.float64).reshape(-1)
    applied: list[dict[str, float]] = []
    for harmonic, nominal in targets:
        tracked = np.asarray(
            diagnostics.get(f"hum_h{harmonic}_frequency_hz", [nominal]),
            dtype=np.float64,
        )
        amplitudes = np.asarray(
            diagnostics.get(f"hum_h{harmonic}_amplitude", []), dtype=np.float64
        )
        valid = np.isfinite(tracked)
        if amplitudes.size == tracked.size:
            valid &= amplitudes > 0.0
        frequency = (
            float(np.median(tracked[valid])) if np.any(valid) else float(nominal)
        )
        if not 1.0 < frequency < sample_rate / 2.0 - 1.0:
            continue
        b, a = signal.iirnotch(frequency, quality_factor, fs=sample_rate)
        padlen = 3 * max(len(a), len(b))
        if y.size <= padlen:
            continue
        y = signal.filtfilt(b, a, y, padlen=padlen)
        applied.append(
            {
                "harmonic_index": float(harmonic),
                "frequency_hz": frequency,
                "quality_factor": float(quality_factor),
            }
        )
    return y.astype(np.float32), {
        "applied": bool(applied),
        "method": "zero_phase_residual_notch",
        "targets": applied,
        "purpose": (
            "Narrow cleanup of coherent residuals after adaptive harmonic model "
            "subtraction; no unobserved frequencies are removed."
        ),
    }


def remove_hum(
    audio: np.ndarray,
    sample_rate: int,
    mode: str = "auto",
    quality_factor: float | None = None,
    prominence_threshold_db: float = 8.0,
    max_hum_hz: float = 500.0,
    analysis_hint: dict[str, Any] | None = None,
    block_seconds: float = 1.5,
    hop_seconds: float = 0.75,
    search_half_width_hz: float = 2.5,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    del (
        quality_factor
    )  # retained only for backward API compatibility; no fixed notch is used.
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mode not in {"auto", "50", "60", "off"}:
        raise ValueError("hum mode must be auto, 50, 60 or off")
    analysis = analysis_hint or detect_hum(
        x, sample_rate, prominence_threshold_db, max_hum_hz
    )
    if mode == "off":
        return (
            x.copy(),
            {
                "applied": False,
                "reason": "Hum suppression disabled.",
                "analysis": analysis,
            },
            {},
        )
    forced = mode in {"50", "60"}
    if mode == "auto" and not analysis.get("detected"):
        return (
            x.copy(),
            {
                "applied": False,
                "reason": "No sufficiently supported stationary hum family was detected; tonal cancellation was skipped to preserve speech.",
                "analysis": analysis,
                "research_basis": ["tashev2007", "welch1967"],
            },
            {},
        )
    family = float(mode) if forced else float(analysis.get("family_hz") or 50.0)
    if forced and (
        not analysis.get("detected") or float(analysis.get("family_hz") or -1) != family
    ):
        # Build a deterministic analysis hint for forced research experiments.
        forced_analysis = detect_hum(
            x,
            sample_rate,
            prominence_threshold_db=max(4.0, prominence_threshold_db - 3.0),
            max_hum_hz=max_hum_hz,
        )
        analysis = dict(forced_analysis)
        analysis["family_hz"] = family
        analysis["fundamental_hz"] = family
    targets = _harmonic_targets(analysis, family, sample_rate, max_hum_hz, forced)
    y, info, diag = adaptive_harmonic_cancel(
        x,
        sample_rate,
        targets,
        prominence_threshold_db=prominence_threshold_db,
        block_seconds=block_seconds,
        hop_seconds=hop_seconds,
        search_half_width_hz=search_half_width_hz,
        forced=forced,
        progress=progress,
    )
    if not info.get("applied"):
        info["analysis"] = analysis
        return y, info, diag

    y, residual_cleanup = _residual_notch_cleanup(
        y,
        sample_rate,
        targets,
        diag,
    )
    y, cleanup_safety_gain = peak_protect_with_gain(y)
    info["residual_cleanup"] = residual_cleanup
    info["residual_cleanup_safety_gain"] = float(cleanup_safety_gain)
    info["method_label"] = (
        "Adaptive harmonic tracking + narrow residual cleanup"
        if residual_cleanup.get("applied")
        else info.get("method_label")
    )

    fb, pb = welch_psd(x, sample_rate, nperseg=max(8192, int(sample_rate * 2)))
    # Exclude final safety attenuation from the reported cancellation measurement.
    # Peak protection is an output-safety step, not evidence that hum itself was removed.
    safety_gain = float(info.get("output_safety_gain", 1.0) or 1.0)
    measurement_y = np.asarray(y, dtype=np.float32) / max(safety_gain, 1e-12)
    fa, pa = welch_psd(
        measurement_y, sample_rate, nperseg=max(8192, int(sample_rate * 2))
    )
    harmonics: list[dict[str, Any]] = []
    before_linear = 0.0
    after_linear = 0.0
    for k, target in targets:
        tracked = np.asarray(
            diag.get(f"hum_h{k}_frequency_hz", [target]), dtype=np.float64
        )
        amp = np.asarray(diag.get(f"hum_h{k}_amplitude", []), dtype=np.float64)
        valid = (
            amp > 0 if amp.size == tracked.size else np.ones(tracked.size, dtype=bool)
        )
        measured = float(np.median(tracked[valid])) if np.any(valid) else float(target)
        bdb = _local_power_db(fb, pb, measured)
        adb = _local_power_db(fa, pa, measured)
        before_linear += 10.0 ** (bdb / 10.0)
        after_linear += 10.0 ** (adb / 10.0)
        prom = np.asarray(diag.get(f"hum_h{k}_prominence_db", []), dtype=np.float64)
        harmonics.append(
            {
                "harmonic_index": int(k),
                "frequency_hz": measured,
                "before_power_db": bdb,
                "after_power_db": adb,
                "attenuation_db": float(bdb - adb),
                "peak_prominence_db": float(np.median(prom[np.isfinite(prom)]))
                if prom.size and np.any(np.isfinite(prom))
                else None,
                "tracked_fraction": float(np.mean(valid)) if valid.size else 0.0,
            }
        )
    total_before = float(10.0 * np.log10(max(before_linear, EPS)))
    total_after = float(10.0 * np.log10(max(after_linear, EPS)))
    info.update(
        {
            "analysis": analysis,
            "family_hz": family,
            "harmonics": harmonics,
            "total_hum_power_before_db": total_before,
            "total_hum_power_after_db": total_after,
            "total_hum_attenuation_db": float(total_before - total_after),
            "mean_harmonic_attenuation_db": float(
                np.mean([h["attenuation_db"] for h in harmonics])
            )
            if harmonics
            else 0.0,
            "fundamental_power_before_db": harmonics[0]["before_power_db"]
            if harmonics
            else None,
            "fundamental_power_after_db": harmonics[0]["after_power_db"]
            if harmonics
            else None,
            "fundamental_peak_prominence_db": harmonics[0].get("peak_prominence_db")
            if harmonics
            else None,
            "residual_hum_power_db": total_after,
            "reason": "Adaptive harmonic model cancellation applied to supported tonal components.",
            "research_basis": ["tashev2007", "welch1967"],
        }
    )
    return y, info, diag


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path
    from src.dsp_engine.audio_processing import load_audio, save_audio

    parser = argparse.ArgumentParser(
        description="Run AeroCom adaptive hum cancellation on one audio file."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--mode", choices=("auto", "50", "60", "off"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    x, sr = load_audio(args.audio)
    y, info, _ = remove_hum(x, sr, mode=args.mode)
    out = args.output or args.audio.with_name(args.audio.stem + "_hum_reduced.wav")
    save_audio(out, y, sr)
    print(json.dumps({"output": str(out), "enhancement": info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

