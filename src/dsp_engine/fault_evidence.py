from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import integrate, ndimage, signal

from src.dsp_engine.signal_analysis import welch_psd

EPS = 1e-20


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.asarray(x), 1e-12))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if not m.size:
        return []
    padded = np.r_[False, m, False].astype(np.int8)
    edges = np.diff(padded)
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=False)]


def _frame_rms(
    audio: np.ndarray, sr: int, frame_ms: float, hop_ms: float
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    frame = max(32, int(round(sr * frame_ms / 1000.0)))
    hop = max(16, int(round(sr * hop_ms / 1000.0)))
    starts = np.arange(0, max(1, x.size - frame + 1), hop, dtype=np.int64)
    if not starts.size:
        starts = np.array([0], dtype=np.int64)
    vals = np.empty(starts.size, dtype=np.float64)
    for i, s in enumerate(starts):
        seg = x[int(s) : int(s) + frame]
        if seg.size < frame:
            seg = np.pad(seg, (0, frame - seg.size))
        vals[i] = np.sqrt(np.mean(seg * seg) + EPS)
    t = (starts + frame / 2.0) / float(sr)
    return t.astype(np.float64), vals


def analyze_clipping(
    audio: np.ndarray,
    sr: int,
    *,
    near_peak_fraction: float = 0.995,
    flat_delta: float = 2e-4,
    frame_ms: float = 20.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Estimate hard-clipping plateaus without assuming clipping occurs at +/-1.0.

    The implementation follows the evidence logic used in waveform-domain clipping
    research: look for recurrent high-amplitude saturation plateaus, estimate their
    positive/negative levels and then quantify affected samples, frames and runs.
    The returned score is an interpretable evidence score, not a learned probability.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < 16:
        return {"available": False, "reason": "Audio too short."}, {}

    peak = float(np.max(np.abs(x))) + 1e-12
    # ``flat_tol`` scales slightly with the recording while retaining an absolute
    # floor so 16-bit/24-bit decoded material is handled consistently.
    flat_tol = max(float(flat_delta), peak * 2.5e-4)
    amp_gate = max(float(np.quantile(np.abs(x), 0.82)), peak * 0.55)

    dx = np.abs(np.diff(x))
    pair_flat = dx <= flat_tol
    plateau_sample = np.zeros(x.size, dtype=bool)
    plateau_sample[:-1] |= pair_flat
    plateau_sample[1:] |= pair_flat
    plateau_sample &= np.abs(x) >= amp_gate

    raw_runs = [(a, b) for a, b in _runs(plateau_sample) if b - a >= 2]

    def _dominant_level(sign: int) -> tuple[float | None, list[tuple[int, int]]]:
        runs: list[tuple[int, int]] = []
        means: list[float] = []
        weights: list[float] = []
        for a, b in raw_runs:
            m = float(np.mean(x[a:b]))
            if (sign > 0 and m <= 0) or (sign < 0 and m >= 0):
                continue
            # Reject low plateaus that are much more likely to be natural speech
            # extrema than an ADC/codec saturation boundary.
            if abs(m) < peak * 0.55:
                continue
            runs.append((a, b))
            means.append(m)
            weights.append(float(b - a))
        if not means:
            return None, []

        vals = np.asarray(means, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if abs(hi - lo) < flat_tol * 4:
            level = float(np.average(vals, weights=w))
        else:
            # A recurrent clipping threshold forms a concentrated plateau-value
            # cluster, while natural peaks are distributed across amplitudes.
            bins = int(np.clip(np.sqrt(vals.size) * 6, 12, 96))
            hist, edges = np.histogram(vals, bins=bins, range=(lo, hi), weights=w)
            j = int(np.argmax(hist))
            selected = (vals >= edges[j]) & (
                vals <= edges[j + 1] if j + 1 < edges.size else vals.max()
            )
            if not np.any(selected):
                return None, []
            level = float(np.average(vals[selected], weights=w[selected]))

        level_tol = max(flat_tol * 8.0, peak * 0.0025)
        selected_runs = []
        for a, b in runs:
            if abs(float(np.mean(x[a:b])) - level) <= level_tol:
                selected_runs.append((a, b))
        # A single two-sample flat extremum is weak evidence. Keep it for metrics
        # only when it sits essentially at the global full-scale boundary.
        total_samples = sum(b - a for a, b in selected_runs)
        if (
            len(selected_runs) < 2
            and total_samples < 4
            and abs(level) < peak * near_peak_fraction
        ):
            return None, []
        return level, selected_runs

    pos_level, pos_runs = _dominant_level(+1)
    neg_level, neg_runs = _dominant_level(-1)
    accepted = sorted(pos_runs + neg_runs)
    clipped_mask = np.zeros(x.size, dtype=bool)
    for a, b in accepted:
        clipped_mask[a:b] = True

    frame = max(8, int(round(sr * frame_ms / 1000.0)))
    frame_starts = np.arange(0, x.size, frame, dtype=np.int64)
    frame_ratios = np.array(
        [
            float(np.mean(clipped_mask[s : min(x.size, s + frame)]))
            for s in frame_starts
        ],
        dtype=np.float64,
    )
    affected = frame_ratios > 0

    durations_ms = np.array(
        [(b - a) * 1000.0 / sr for a, b in accepted], dtype=np.float64
    )
    clipped_ratio = float(np.mean(clipped_mask))
    event_count = len(accepted)
    near_boundary = np.zeros(x.size, dtype=bool)
    tol = max(flat_tol * 8.0, peak * 0.0025)
    if pos_level is not None:
        near_boundary |= np.abs(x - pos_level) <= tol
    if neg_level is not None:
        near_boundary |= np.abs(x - neg_level) <= tol
    peak_occupancy = float(np.mean(near_boundary))
    max_run = float(np.max(durations_ms)) if durations_ms.size else 0.0
    score = float(
        np.clip(
            0.35 * min(1.0, clipped_ratio / 0.004)
            + 0.45 * min(1.0, event_count / 32.0)
            + 0.20 * min(1.0, max_run / 2.0),
            0.0,
            1.0,
        )
    )

    return {
        "available": True,
        "positive_threshold": pos_level,
        "negative_threshold": neg_level,
        "clipped_sample_ratio": clipped_ratio,
        "clipped_sample_percent": 100.0 * clipped_ratio,
        "clipped_frame_ratio": float(np.mean(affected)) if affected.size else 0.0,
        "clipped_frame_percent": 100.0 * float(np.mean(affected))
        if affected.size
        else 0.0,
        "event_count": event_count,
        "mean_run_ms": float(np.mean(durations_ms)) if durations_ms.size else 0.0,
        "max_run_ms": max_run,
        "peak_occupancy": peak_occupancy,
        "evidence_score": score,
        "evidence_level": "strong"
        if score >= 0.50
        else "moderate"
        if score >= 0.35
        else "weak",
        "supported": score >= 0.50,
        "research_basis": ["harvilla2015", "xia2018"],
        "interpretation": "Waveform-domain saturation evidence; the detector estimates recurrent clipping plateaus instead of assuming full-scale clipping.",
    }, {
        "clipping_time_s": np.arange(x.size, dtype=np.float64) / float(sr),
        "clipping_waveform": x.astype(np.float32),
        "clipping_mask": clipped_mask.astype(np.float32),
        "clipping_frame_time_s": frame_starts.astype(np.float64) / float(sr),
        "clipping_frame_ratio": frame_ratios.astype(np.float32),
        "clipping_run_ms": durations_ms.astype(np.float32),
    }


def _crossing_frequency(
    freqs: np.ndarray,
    db: np.ndarray,
    mask: np.ndarray,
    threshold_db: float,
    from_left: bool,
) -> float | None:
    idx = np.where(mask & (db >= threshold_db))[0]
    if not idx.size:
        return None
    return float(freqs[idx[0] if from_left else idx[-1]])


def _active_speech_welch(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Estimate PSD from energetic one-second blocks instead of silence floors."""

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    block = max(1024, int(sr))
    hop = max(512, block // 2)
    starts = np.arange(0, max(1, x.size - block + 1), hop, dtype=np.int64)
    if not starts.size:
        starts = np.array([0], dtype=np.int64)
    chunks = [x[int(start) : int(start) + block] for start in starts]
    levels = np.asarray(
        [np.sqrt(np.mean(chunk * chunk) + EPS) for chunk in chunks],
        dtype=np.float64,
    )
    level_db = np.asarray(_db(levels), dtype=np.float64)
    gate = max(float(np.percentile(level_db, 60.0)), float(np.max(level_db) - 35.0))
    selected = [
        chunk for chunk, level in zip(chunks, level_db, strict=False) if level >= gate
    ]
    if not selected:
        selected = [chunks[int(np.argmax(levels))]]
    psds: list[np.ndarray] = []
    freqs: np.ndarray | None = None
    for chunk in selected[:40]:
        nperseg = min(4096, chunk.size)
        f, p = signal.welch(
            chunk,
            fs=float(sr),
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
            average="median",
        )
        freqs = f
        psds.append(p)
    if freqs is None or not psds:
        return welch_psd(x, sr, nperseg=min(8192, max(1024, x.size)))
    return freqs.astype(np.float64), np.mean(np.vstack(psds), axis=0)


def analyze_bandwidth(
    audio: np.ndarray,
    sr: int,
    *,
    expected_upper_hz: float = 3400.0,
    energy_fraction: float = 0.98,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    f, p = _active_speech_welch(x, sr)
    if f.size < 8:
        return {"available": False, "reason": "PSD unavailable."}, {}
    p = np.maximum(p, EPS)
    db = 10.0 * np.log10(p)
    smooth = ndimage.median_filter(db, size=7, mode="nearest")
    useful = (f >= 80.0) & (f <= min(7000.0, sr / 2.0))
    if not np.any(useful):
        return {"available": False, "reason": "Insufficient frequency range."}, {}
    baseline = float(np.percentile(smooth[useful], 85.0))
    threshold = baseline - 22.0
    lower = _crossing_frequency(f, smooth, useful, threshold, True)
    upper = _crossing_frequency(f, smooth, useful, threshold, False)

    total = float(integrate.trapezoid(p[useful], f[useful])) + EPS

    def band_power(lo: float, hi: float) -> float:
        m = (f >= lo) & (f < min(hi, sr / 2.0))
        return (
            float(integrate.trapezoid(p[m], f[m]))
            if np.count_nonzero(m) >= 2
            else 0.0
        )

    low_ratio = band_power(80, 300) / total
    speech_ratio = band_power(300, 3400) / total
    high_ratio = band_power(3400, 7000) / total

    # Occupied-energy bandwidth (1%-99%) is robust to small isolated spectral peaks.
    pu = p[useful]
    fu = f[useful]
    cumulative = np.cumsum(pu)
    cumulative /= max(float(cumulative[-1]), EPS)
    fraction = float(np.clip(energy_fraction, 0.50, 0.999))
    tail = (1.0 - fraction) / 2.0
    lo_occ = float(fu[min(int(np.searchsorted(cumulative, tail)), fu.size - 1)])
    hi_occ = float(fu[min(int(np.searchsorted(cumulative, 1.0 - tail)), fu.size - 1)])

    rolloff_slope = None
    band_edge_attenuation = None
    if upper is not None:
        m = (f >= max(80.0, upper - 300.0)) & (f <= min(sr / 2.0, upper + 300.0))
        if np.count_nonzero(m) >= 8:
            coef = np.polyfit(f[m], smooth[m], 1)
            rolloff_slope = float(coef[0] * 1000.0)  # dB/kHz
        pre = (f >= max(100.0, upper - 450.0)) & (f <= max(100.0, upper - 100.0))
        post = (f >= min(sr / 2.0, upper + 100.0)) & (f <= min(sr / 2.0, upper + 600.0))
        if np.count_nonzero(pre) >= 3 and np.count_nonzero(post) >= 3:
            band_edge_attenuation = float(
                np.median(smooth[pre]) - np.median(smooth[post])
            )

    effective = float(max(0.0, (upper or hi_occ) - (lower or lo_occ)))
    # Restriction score: low upper edge and very low HF ratio provide complementary evidence.
    expected_high = min(float(expected_upper_hz), sr / 2.0 * 0.85)
    edge_score = np.clip(
        (expected_high - float(upper or hi_occ)) / max(expected_high, 1.0), 0.0, 1.0
    )
    hf_score = np.clip((0.05 - high_ratio) / 0.05, 0.0, 1.0) if sr >= 8000 else 0.0
    score = float(np.clip(0.7 * edge_score + 0.3 * hf_score, 0.0, 1.0))

    return {
        "available": True,
        "estimated_lower_cutoff_hz": lower,
        "estimated_upper_cutoff_hz": upper,
        "occupied_lower_hz": lo_occ,
        "occupied_upper_hz": hi_occ,
        "effective_bandwidth_hz": effective,
        "low_frequency_energy_ratio": float(low_ratio),
        "speech_band_energy_ratio": float(speech_ratio),
        "high_frequency_energy_ratio": float(high_ratio),
        "out_of_band_energy_ratio": float(max(0.0, 1.0 - speech_ratio)),
        "band_edge_threshold_db": threshold,
        "band_edge_attenuation_db": band_edge_attenuation,
        "upper_rolloff_db_per_khz": rolloff_slope,
        "evidence_score": score,
        "evidence_level": "strong"
        if score >= 0.55
        else "moderate"
        if score >= 0.35
        else "weak",
        "supported": score >= 0.55,
        "research_basis": ["itu_p8632"],
        "interpretation": "Bandwidth restriction is an audio/channel symptom and does not by itself prove a hardware root cause.",
    }, {
        "bandwidth_frequency_hz": f.astype(np.float32),
        "bandwidth_psd_db": db.astype(np.float32),
        "bandwidth_psd_smooth_db": smooth.astype(np.float32),
    }


def analyze_fading(
    audio: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 50.0,
    hop_ms: float = 25.0,
    dropout_db: float = 10.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure amplitude fading/dropouts while avoiding ordinary speech pauses.

    A robust energy VAD identifies likely speech-active frames. Short low-level gaps
    inside speech activity are bridged to form *expected-active* regions. A dropout
    is accepted only when the local level falls materially below a slow baseline
    inside those expected-active regions. Long ordinary pauses are therefore not
    automatically counted as fading events.
    """
    t, rms = _frame_rms(audio, sr, frame_ms, hop_ms)
    rms_db = np.asarray(_db(rms), dtype=np.float64)
    if rms_db.size < 8:
        return {"available": False, "reason": "Insufficient frames."}, {}

    hop_s = hop_ms / 1000.0
    baseline_size = max(3, int(round(1.25 / hop_s)))
    if baseline_size % 2 == 0:
        baseline_size += 1
    baseline = ndimage.median_filter(rms_db, size=baseline_size, mode="nearest")
    gain_dev = rms_db - baseline

    noise_level = float(np.percentile(rms_db, 18.0))
    high_level = float(np.percentile(rms_db, 88.0))
    vad_threshold = min(high_level - 10.0, noise_level + 9.0)
    raw_active = rms_db >= vad_threshold

    # Bridge only short interruptions. A wider closing window incorrectly turns
    # ordinary inter-word pauses in long ATC recordings into hundreds of dropouts.
    bridge_seconds = 0.25
    bridge_frames = max(1, int(round(bridge_seconds / hop_s)))
    structure = np.ones(bridge_frames, dtype=bool)
    expected_active = ndimage.binary_closing(raw_active, structure=structure)
    # Remove isolated single active frames/clicks.
    expected_active = ndimage.binary_opening(
        expected_active,
        structure=np.ones(max(1, int(round(0.075 / hop_s))), dtype=bool),
    )

    dropout_threshold = -abs(float(dropout_db))
    candidate = expected_active & (gain_dev <= dropout_threshold)
    accepted_runs: list[tuple[int, int]] = []
    minimum_dropout_seconds = max(0.10, 2.5 * hop_s)
    maximum_dropout_seconds = 1.20
    for a, b in _runs(candidate):
        # Dropouts must be bounded by active speech context unless touching a boundary.
        context = max(1, int(round(0.20 / hop_s)))
        left = raw_active[max(0, a - context) : a]
        right = raw_active[b : min(raw_active.size, b + context)]
        left_ok = a == 0 or bool(np.any(left))
        right_ok = b == raw_active.size or bool(np.any(right))
        duration = (b - a) * hop_s
        if left_ok and right_ok and minimum_dropout_seconds <= duration <= maximum_dropout_seconds:
            accepted_runs.append((a, b))

    dropout_mask = np.zeros_like(candidate)
    for a, b in accepted_runs:
        dropout_mask[a:b] = True
    active = raw_active & ~dropout_mask

    durations = np.array([(b - a) * hop_s for a, b in accepted_runs], dtype=np.float64)
    depths = np.array(
        [float(-np.min(gain_dev[a:b])) for a, b in accepted_runs if b > a],
        dtype=np.float64,
    )
    starts_s = np.array(
        [t[a] - frame_ms / 2000.0 for a, _ in accepted_runs], dtype=np.float64
    )
    ends_s = np.array(
        [t[min(b - 1, t.size - 1)] + frame_ms / 2000.0 for _, b in accepted_runs],
        dtype=np.float64,
    )

    active_dev = gain_dev[active]
    active_rms = rms[active]
    cv = (
        float(np.std(active_rms) / max(np.mean(active_rms), 1e-12))
        if active_rms.size
        else 0.0
    )
    active_levels = rms_db[active] if np.any(active) else rms_db[raw_active]
    if not active_levels.size:
        active_levels = rms_db
    p95 = float(np.percentile(active_levels, 95))
    p10 = float(np.percentile(active_levels, 10))
    modulation_depth = p95 - p10
    gain_std = float(np.std(active_dev)) if active_dev.size else 0.0
    low_occ = (
        float(np.mean(dropout_mask[expected_active]))
        if np.any(expected_active)
        else 0.0
    )
    duration_minutes = max((t[-1] if t.size else 0.0) / 60.0, 1e-6)
    dropout_rate = float(len(accepted_runs) / duration_minutes)
    mean_depth = float(np.mean(depths)) if depths.size else 0.0
    def rising(value: float, normal: float, severe: float) -> float:
        return float(np.clip((value - normal) / max(severe - normal, 1e-9), 0.0, 1.0))

    # Count alone is intentionally not a score component: on a long recording it
    # grows with duration. Rate and occupancy remain comparable across file sizes.
    score = float(
        np.clip(
            0.35 * rising(dropout_rate, 12.0, 60.0)
            + 0.30 * rising(low_occ, 0.03, 0.15)
            + 0.20 * rising(gain_std, 7.0, 14.0)
            + 0.15 * rising(mean_depth, 14.0, 28.0),
            0.0,
            1.0,
        )
    )

    return {
        "available": True,
        "active_speech_envelope_cv": cv,
        "gain_variation_std_db": gain_std,
        "modulation_depth_db": float(modulation_depth),
        "dropout_count": len(accepted_runs),
        "dropout_rate_per_minute": dropout_rate,
        "total_dropout_duration_s": float(np.sum(durations)) if durations.size else 0.0,
        "mean_dropout_duration_ms": float(1000.0 * np.mean(durations))
        if durations.size
        else 0.0,
        "max_dropout_duration_ms": float(1000.0 * np.max(durations))
        if durations.size
        else 0.0,
        "mean_dropout_depth_db": float(np.mean(depths)) if depths.size else 0.0,
        "max_dropout_depth_db": float(np.max(depths)) if depths.size else 0.0,
        "low_level_occupancy": low_occ,
        "vad_threshold_dbfs": vad_threshold,
        "dropout_threshold_db": dropout_threshold,
        "minimum_dropout_duration_ms": 1000.0 * minimum_dropout_seconds,
        "maximum_dropout_duration_ms": 1000.0 * maximum_dropout_seconds,
        "speech_gap_bridge_ms": 1000.0 * bridge_seconds,
        "evidence_score": score,
        "evidence_level": "strong"
        if score >= 0.65
        else "moderate"
        if score >= 0.35
        else "weak",
        "supported": score >= 0.65,
        "research_basis": ["itu_p8632", "itu_p563"],
        "interpretation": "Amplitude-fading/dropout evidence inside expected speech activity; ordinary long pauses are excluded where possible. This does not prove an RF propagation root cause.",
    }, {
        "fading_time_s": t.astype(np.float32),
        "fading_rms_dbfs": rms_db.astype(np.float32),
        "fading_baseline_dbfs": baseline.astype(np.float32),
        "fading_gain_deviation_db": gain_dev.astype(np.float32),
        "fading_raw_active_mask": raw_active.astype(np.float32),
        "fading_expected_active_mask": expected_active.astype(np.float32),
        "fading_dropout_mask": dropout_mask.astype(np.float32),
        "fading_dropout_durations_s": durations.astype(np.float32),
        "fading_dropout_depths_db": depths.astype(np.float32),
        "fading_dropout_start_s": starts_s.astype(np.float32),
        "fading_dropout_end_s": ends_s.astype(np.float32),
    }


def _peak_prominence(
    freqs: np.ndarray, db: np.ndarray, idx: int, half_hz: float = 35.0
) -> float:
    f0 = float(freqs[idx])
    local = (freqs >= f0 - half_hz) & (freqs <= f0 + half_hz)
    exclude = np.abs(freqs - f0) <= 4.0
    bg = db[local & ~exclude]
    return float(db[idx] - (np.median(bg) if bg.size else np.median(db)))


def _analyze_anchor_frequency_drift(
    audio: np.ndarray,
    sr: int,
    *,
    block_seconds: float = 1.0,
    hop_seconds: float = 0.5,
    min_prominence_db: float = 10.0,
    min_coverage: float = 0.70,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Conditional single-ended drift evidence.

    A physical drift estimate is only reported when a persistent narrow spectral anchor
    exists. Speech-only pitch/formant motion is deliberately not converted into a
    confident channel-drift number.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    f, p = welch_psd(x, sr, nperseg=min(16384, max(2048, x.size)))
    db = 10.0 * np.log10(np.maximum(p, EPS))
    valid = (f >= 120.0) & (f <= min(3500.0, sr / 2.0 - 20.0))
    # Exclude common hum families from the generic frequency-drift evidence.
    for base in (50.0, 60.0):
        for k in range(1, 9):
            valid &= np.abs(f - base * k) > 5.0
    peaks, _ = signal.find_peaks(
        db, distance=max(1, int(round(8.0 / max(f[1] - f[0], 1e-6))))
    )
    candidates = [int(i) for i in peaks if valid[int(i)]]
    if not candidates:
        return {
            "available": False,
            "reason": "No persistent non-hum spectral anchor was found. Speech-only frequency drift remains conditional.",
            "research_basis": ["stark2008", "itu_p863"],
        }, {}
    candidates.sort(key=lambda i: _peak_prominence(f, db, i), reverse=True)
    anchor_idx = candidates[0]
    prominence = _peak_prominence(f, db, anchor_idx)
    anchor = float(f[anchor_idx])
    local_anchor_used = False

    block = max(256, int(round(block_seconds * sr)))
    # A genuinely drifting narrow tone can be smeared in the whole-recording PSD.
    # If global prominence is weak, search several local blocks for a sharper anchor,
    # then require that it remains trackable across the recording below.
    if prominence < min_prominence_db and x.size >= block:
        local_candidates: list[tuple[float, float]] = []
        probe_starts = np.linspace(
            0, max(0, x.size - block), min(7, max(1, x.size // block)), dtype=int
        )
        for ps in probe_starts:
            chunk = x[int(ps) : int(ps) + block]
            nfft_probe = int(2 ** np.ceil(np.log2(block * 4)))
            win_probe = signal.windows.hann(block, sym=False)
            sp = np.abs(np.fft.rfft(chunk * win_probe, n=nfft_probe)) ** 2 + EPS
            ff = np.fft.rfftfreq(nfft_probe, 1.0 / sr)
            dd = 10.0 * np.log10(sp)
            vv = (ff >= 120.0) & (ff <= min(3500.0, sr / 2.0 - 20.0))
            for base in (50.0, 60.0):
                for k in range(1, 9):
                    vv &= np.abs(ff - base * k) > 5.0
            pk, _ = signal.find_peaks(
                dd, distance=max(1, int(round(8.0 / max(ff[1] - ff[0], 1e-6))))
            )
            for ii in pk:
                if vv[int(ii)]:
                    pr = _peak_prominence(ff, dd, int(ii))
                    if pr >= max(6.0, min_prominence_db - 4.0):
                        local_candidates.append((float(pr), float(ff[int(ii)])))
        if local_candidates:
            local_candidates.sort(reverse=True)
            prominence, anchor = local_candidates[0]
            local_anchor_used = True
        else:
            return {
                "available": False,
                "reason": f"Best candidate prominence ({prominence:.1f} dB) is below the stable-anchor threshold.",
                "research_basis": ["stark2008", "itu_p863"],
            }, {}

    hop = max(128, int(round(hop_seconds * sr)))
    starts = np.arange(0, max(1, x.size - block + 1), hop, dtype=np.int64)
    times: list[float] = []
    tracks: list[float] = []
    proms: list[float] = []
    search_half = max(25.0, (0.20 if local_anchor_used else 0.04) * anchor)
    for s in starts:
        chunk = x[int(s) : int(s) + block]
        if chunk.size < block:
            continue
        nfft = int(2 ** np.ceil(np.log2(block * 4)))
        win = signal.windows.hann(block, sym=False)
        spec = np.abs(np.fft.rfft(chunk * win, n=nfft)) ** 2 + EPS
        ff = np.fft.rfftfreq(nfft, 1.0 / sr)
        m = (ff >= anchor - search_half) & (ff <= anchor + search_half)
        if np.count_nonzero(m) < 5:
            continue
        idxs = np.where(m)[0]
        ii = int(idxs[np.argmax(spec[m])])
        local_db = 10.0 * np.log10(spec)
        pr = _peak_prominence(ff, local_db, ii, half_hz=search_half)
        if pr < max(5.0, min_prominence_db - 4.0):
            continue
        # Parabolic interpolation around log-power peak for sub-bin tracking.
        delta = 0.0
        if 0 < ii < spec.size - 1:
            y1, y2, y3 = local_db[ii - 1], local_db[ii], local_db[ii + 1]
            denom = y1 - 2.0 * y2 + y3
            if abs(denom) > 1e-9:
                delta = float(0.5 * (y1 - y3) / denom)
                delta = float(np.clip(delta, -0.5, 0.5))
        freq_est = float(ff[ii] + delta * (ff[1] - ff[0]))
        times.append((float(s) + block / 2.0) / sr)
        tracks.append(freq_est)
        proms.append(pr)

    required_points = max(5, int(float(min_coverage) * max(1, len(starts))))
    if len(tracks) < required_points:
        return {
            "available": False,
            "reason": (
                "Candidate was not persistent enough across time to support a physical "
                f"frequency-drift estimate ({len(tracks)}/{len(starts)} tracked; "
                f"{100.0 * float(min_coverage):.0f}% required)."
            ),
            "anchor_frequency_hz": anchor,
            "anchor_prominence_db": prominence,
            "research_basis": ["stark2008", "itu_p863"],
        }, {
            "drift_time_s": np.asarray(times, dtype=np.float32),
            "drift_frequency_hz": np.asarray(tracks, dtype=np.float32),
        }

    tt = np.asarray(times, dtype=np.float64)
    fr = np.asarray(tracks, dtype=np.float64)
    mean_f = float(np.mean(fr))
    dev = fr - mean_f
    slope = float(np.polyfit(tt, fr, 1)[0]) if tt.size >= 2 else 0.0
    pp = float(np.ptp(fr))
    std = float(np.std(fr))
    rms_dev = float(np.sqrt(np.mean(dev * dev)))
    rel_pct = float(100.0 * pp / max(mean_f, EPS))
    median_prominence = float(np.median(proms)) if proms else 0.0
    if median_prominence < max(10.0, min_prominence_db - 4.0):
        return {
            "available": False,
            "reason": (
                f"Tracked candidate median prominence ({median_prominence:.1f} dB) is "
                "too weak for physical drift evidence."
            ),
            "anchor_frequency_hz": anchor,
            "anchor_prominence_db": prominence,
            "research_basis": ["stark2008", "itu_p863"],
        }, {
            "drift_time_s": tt.astype(np.float32),
            "drift_frequency_hz": fr.astype(np.float32),
        }
    score = float(
        np.clip(
            (pp / max(2.0, 0.01 * mean_f)) * 0.5
            + (abs(slope) / max(0.5, 0.002 * mean_f)) * 0.5,
            0.0,
            1.0,
        )
    )

    return {
        "available": True,
        "anchor_frequency_hz": anchor,
        "anchor_prominence_db": prominence,
        "median_track_prominence_db": median_prominence,
        "track_coverage": float(len(tracks) / max(1, len(starts))),
        "mean_tracked_frequency_hz": mean_f,
        "frequency_std_hz": std,
        "peak_to_peak_deviation_hz": pp,
        "rms_frequency_deviation_hz": rms_dev,
        "drift_rate_hz_per_s": slope,
        "relative_peak_to_peak_percent": rel_pct,
        "valid_track_points": int(fr.size),
        "evidence_score": score,
        "evidence_level": "strong"
        if score >= 0.65
        else "moderate"
        if score >= 0.35
        else "weak",
        "supported": score >= 0.65,
        "research_basis": ["stark2008", "itu_p863"],
        "interpretation": "A numeric drift estimate is reported only because a persistent spectral anchor was found; otherwise the metric is intentionally unavailable.",
    }, {
        "drift_time_s": tt.astype(np.float32),
        "drift_frequency_hz": fr.astype(np.float32),
        "drift_deviation_hz": dev.astype(np.float32),
        "drift_prominence_db": np.asarray(proms, dtype=np.float32),
    }


def _speech_frequency_fallback(
    audio: np.ndarray,
    sr: int,
    *,
    max_seconds: float = 24.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Conditional speech-only spectral-movement evidence using YIN and LPC formants.

    These measurements are intentionally not interpreted as proof of channel-frequency
    drift because natural F0 and formant motion can dominate them.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < sr:
        return {
            "available": False,
            "mode": "unavailable",
            "reason": "No stable spectral anchor was found and the recording is too short for speech-only fallback.",
            "research_basis": ["stark2008", "mauch2014"],
        }, {}
    max_samples = max(sr, int(round(float(max_seconds) * sr)))
    sampled = False
    if x.size > max_samples:
        # Spread three bounded excerpts through the recording. This fallback is
        # descriptive only, so 3 x 8 seconds is enough for a representative audit
        # while avoiding minute-long pYIN stalls on long recordings.
        excerpt = max(sr, max_samples // 3)
        starts = np.linspace(0, x.size - excerpt, 3, dtype=np.int64)
        x = np.concatenate([x[int(start) : int(start) + excerpt] for start in starts])
        sampled = True
    frame_length = 2048 if sr >= 8000 else 1024
    hop = max(256, frame_length // 4)
    fmax = min(400.0, sr / 2.0 - 20.0)
    starts = np.arange(0, max(1, x.size - frame_length + 1), hop, dtype=np.int64)
    if starts.size > 180:
        starts = starts[np.linspace(0, starts.size - 1, 180, dtype=int)]
    frames = np.asarray([x[int(start) : int(start) + frame_length] for start in starts])
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + EPS)
    voiced_threshold = float(np.percentile(frame_rms, 35.0))
    min_lag = max(2, int(np.floor(sr / fmax)))
    max_lag = min(frame_length - 2, int(np.ceil(sr / 70.0)))
    f0_values: list[float] = []
    time_values: list[float] = []
    pitch_frame_indices: list[int] = []
    autocorrelations: dict[int, np.ndarray] = {}
    nfft = int(2 ** np.ceil(np.log2(2 * frame_length)))
    window = signal.windows.hann(frame_length, sym=False)
    for frame_index, (start, frame, level) in enumerate(zip(starts, frames, frame_rms, strict=False)):
        if level <= max(voiced_threshold, 1e-7):
            continue
        centered = (np.asarray(frame, dtype=np.float64) - float(np.mean(frame))) * window
        spectrum = np.fft.rfft(centered, n=nfft)
        acf = np.fft.irfft(np.abs(spectrum) ** 2, n=nfft)[:frame_length]
        if acf[0] <= EPS:
            continue
        region = acf[min_lag : max_lag + 1]
        lag = min_lag + int(np.argmax(region))
        periodicity = float(acf[lag] / max(acf[0], EPS))
        if periodicity < 0.28:
            continue
        f0_values.append(float(sr / lag))
        time_values.append(float(start + frame_length / 2.0) / sr)
        pitch_frame_indices.append(frame_index)
        autocorrelations[frame_index] = acf
    if len(f0_values) < 8:
        return {
            "available": False,
            "mode": "unavailable",
            "reason": "No stable spectral anchor was found and too few energy-gated periodic frames support the speech-only fallback.",
            "research_basis": ["stark2008", "mauch2014"],
        }, {}
    tt = np.asarray(time_values, dtype=np.float64)
    fr = np.asarray(f0_values, dtype=np.float64)
    # Robustly suppress octave outliers before reporting descriptive F0 statistics.
    med = float(np.median(fr))
    keep = (fr >= 0.55 * med) & (fr <= 1.8 * med)
    tt = tt[keep]
    fr = fr[keep]
    if fr.size < 8:
        return {
            "available": False,
            "mode": "unavailable",
            "reason": "Speech-only F0 fallback was dominated by octave/outlier estimates.",
            "research_basis": ["stark2008", "mauch2014"],
        }, {}
    baseline = float(np.median(fr))
    dev = fr - baseline
    # Smooth only for local derivative, not for summary spread.
    smooth = ndimage.median_filter(
        fr, size=min(7, fr.size if fr.size % 2 else max(1, fr.size - 1)), mode="nearest"
    )
    rate = (
        np.gradient(smooth, tt)
        if tt.size >= 3 and np.all(np.diff(tt) > 0)
        else np.zeros_like(smooth)
    )

    # Formant variation on a capped sample of voiced frames using LPC roots.
    formants = []
    indices = np.asarray(pitch_frame_indices, dtype=int)
    if indices.size > 80:
        indices = indices[np.linspace(0, indices.size - 1, 80, dtype=int)]
    order = int(np.clip(2 + sr / 1000, 10, 20))
    for fi in indices:
        seg = np.asarray(frames[int(fi)], dtype=np.float64)
        seg = np.append(seg[0], seg[1:] - 0.97 * seg[:-1]) * np.hamming(seg.size)
        try:
            spectrum = np.fft.rfft(seg, n=nfft)
            acf = np.fft.irfft(np.abs(spectrum) ** 2, n=nfft)[: order + 1]
            toeplitz = np.asarray(
                [[acf[abs(i - j)] for j in range(order)] for i in range(order)],
                dtype=np.float64,
            )
            predictor = np.linalg.solve(toeplitz + np.eye(order) * 1e-8, acf[1 : order + 1])
            coeff = np.r_[1.0, -predictor]
            roots = np.roots(coeff)
            roots = roots[np.imag(roots) >= 0]
            hz = np.sort(np.angle(roots) * sr / (2 * np.pi))
            hz = hz[(hz > 90) & (hz < min(4000, sr / 2 - 50))]
            if hz.size >= 3:
                formants.append(hz[:3])
        except Exception:
            continue
    formant_var = None
    if formants:
        fm = np.asarray(formants, dtype=np.float64)
        rel = []
        for j in range(min(3, fm.shape[1])):
            m = float(np.median(fm[:, j]))
            rel.append(100.0 * float(np.std(fm[:, j])) / max(m, 1e-9))
        formant_var = float(np.mean(rel)) if rel else None

    # Spectral-scale variation and a conservative adjacent-frame spectral warp proxy.
    freq, _spec_time, stft_values = signal.stft(
        x,
        fs=sr,
        window="hann",
        nperseg=1024,
        noverlap=max(0, 1024 - hop),
        nfft=1024,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(stft_values)
    band = (freq >= 120) & (freq <= min(3500, sr / 2 - 20))
    mb = np.maximum(mag[band, :], 1e-8)
    fb = freq[band]
    cent = np.sum(fb[:, None] * mb, axis=0) / np.maximum(np.sum(mb, axis=0), 1e-8)
    cvalid = cent[np.isfinite(cent) & (cent > 0)]
    spectral_var = (
        float(100.0 * np.std(cvalid) / max(float(np.median(cvalid)), 1e-9))
        if cvalid.size
        else None
    )
    logm = np.log(mb + 1e-8)
    shifts = []
    bin_hz = float(fb[1] - fb[0]) if fb.size > 1 else 1.0
    for j in range(1, min(logm.shape[1], 1000)):
        a = logm[:, j - 1] - np.mean(logm[:, j - 1])
        b = logm[:, j] - np.mean(logm[:, j])
        best = (0, -np.inf)
        for sh in range(-5, 6):
            if sh < 0:
                aa = a[-sh:]
                bb = b[:sh]
            elif sh > 0:
                aa = a[:-sh]
                bb = b[sh:]
            else:
                aa = a
                bb = b
            den = float(np.linalg.norm(aa) * np.linalg.norm(bb)) + 1e-12
            corr = float(np.dot(aa, bb) / den)
            if corr > best[1]:
                best = (sh, corr)
        shifts.append(best[0] * bin_hz)
    warp_rms = float(np.sqrt(np.mean(np.square(shifts)))) if shifts else None

    return {
        "available": True,
        "mode": "speech_only_fallback",
        "conditional": True,
        "sampled_for_runtime": sampled,
        "analyzed_seconds": float(x.size / sr),
        "physical_drift_available": False,
        "mean_tracked_frequency_hz": float(np.mean(fr)),
        "frequency_std_hz": float(np.std(fr)),
        "peak_to_peak_deviation_hz": float(np.ptp(fr)),
        "rms_frequency_deviation_hz": float(np.sqrt(np.mean(dev * dev))),
        "drift_rate_hz_per_s": float(np.polyfit(tt, fr, 1)[0]) if tt.size >= 2 else 0.0,
        "relative_peak_to_peak_percent": float(
            100.0 * np.ptp(fr) / max(float(np.mean(fr)), EPS)
        ),
        "speech_f0_std_hz": float(np.std(fr)),
        "formant_variation_percent": formant_var,
        "spectral_scale_variation_percent": spectral_var,
        "frequency_warp_rms_hz": warp_rms,
        "valid_track_points": int(fr.size),
        "evidence_score": None,
        "evidence_level": "conditional",
        "supported": False,
        "research_basis": ["stark2008", "mauch2014", "itu_p863"],
        "interpretation": "No persistent physical spectral anchor was available. These speech-only F0/formant/spectral-movement measurements are descriptive fallback evidence and must not be presented as proof of channel frequency drift.",
    }, {
        "drift_time_s": tt.astype(np.float32),
        "drift_frequency_hz": fr.astype(np.float32),
        "drift_deviation_hz": dev.astype(np.float32),
        "drift_rate_hz_per_s_track": np.asarray(rate, dtype=np.float32),
    }


def analyze_frequency_drift(
    audio: np.ndarray,
    sr: int,
    *,
    block_seconds: float = 1.0,
    hop_seconds: float = 0.5,
    min_prominence_db: float = 10.0,
    min_coverage: float = 0.70,
    speech_fallback_max_seconds: float = 24.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    primary, diag = _analyze_anchor_frequency_drift(
        audio,
        sr,
        block_seconds=block_seconds,
        hop_seconds=hop_seconds,
        min_prominence_db=min_prominence_db,
        min_coverage=min_coverage,
    )
    if primary.get("available"):
        primary = dict(primary)
        primary["mode"] = "stable_anchor"
        primary["physical_drift_available"] = True
        t = np.asarray(diag.get("drift_time_s", []), dtype=np.float64)
        f = np.asarray(diag.get("drift_frequency_hz", []), dtype=np.float64)
        if t.size >= 3 and f.size == t.size and np.all(np.diff(t) > 0):
            smooth = ndimage.median_filter(
                f,
                size=min(5, f.size if f.size % 2 else max(1, f.size - 1)),
                mode="nearest",
            )
            diag["drift_rate_hz_per_s_track"] = np.gradient(smooth, t).astype(
                np.float32
            )
        else:
            diag["drift_rate_hz_per_s_track"] = np.zeros_like(f, dtype=np.float32)
        return primary, diag
    fallback, fdiag = _speech_frequency_fallback(
        audio, sr, max_seconds=speech_fallback_max_seconds
    )
    if fallback.get("available"):
        fallback["primary_anchor_reason"] = primary.get("reason")
        return fallback, fdiag
    primary = dict(primary)
    primary["mode"] = "unavailable"
    primary["fallback_reason"] = fallback.get("reason")
    primary["supported"] = False
    return primary, diag


def analyze_fault_evidence(
    audio: np.ndarray,
    sr: int,
    settings: Any | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if settings is None:
        from src.dsp_engine.config import FaultEvidenceSettings

        settings = FaultEvidenceSettings()
    if progress:
        progress(0.0, "Measuring native waveform clipping")
    clip, d_clip = analyze_clipping(
        audio,
        sr,
        near_peak_fraction=float(settings.clipping_near_peak_fraction),
        flat_delta=float(settings.clipping_flat_delta),
        frame_ms=float(settings.clipping_frame_ms),
    )
    if progress:
        progress(0.25, "Measuring active-speech bandwidth")
    band, d_band = analyze_bandwidth(
        audio,
        sr,
        expected_upper_hz=float(
            getattr(settings, "bandwidth_expected_upper_hz", 3400.0)
        ),
        energy_fraction=float(getattr(settings, "bandwidth_energy_fraction", 0.98)),
    )
    if progress:
        progress(0.50, "Measuring speech-envelope fading and dropouts")
    fade, d_fade = analyze_fading(
        audio,
        sr,
        frame_ms=float(settings.fading_frame_ms),
        hop_ms=float(settings.fading_hop_ms),
        dropout_db=float(settings.fading_dropout_db),
    )
    if progress:
        progress(0.75, "Tracking physical frequency anchors")
    drift, d_drift = analyze_frequency_drift(
        audio,
        sr,
        block_seconds=float(settings.frequency_track_block_seconds),
        hop_seconds=float(settings.frequency_track_hop_seconds),
        min_prominence_db=float(settings.frequency_track_min_prominence_db),
        min_coverage=float(getattr(settings, "frequency_track_min_coverage", 0.70)),
        speech_fallback_max_seconds=float(
            getattr(settings, "speech_fallback_max_seconds", 24.0)
        ),
    )
    diag: dict[str, np.ndarray] = {}
    for src in (d_clip, d_band, d_fade, d_drift):
        diag.update(src)
    if progress:
        progress(1.0, "Independent fault evidence complete")
    return {
        "clipping": clip,
        "band_limited": band,
        "fading": fade,
        "frequency_drift": drift,
    }, diag


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path
    from src.dsp_engine.audio_processing import load_audio
    from src.dsp_engine.config import AppConfig

    parser = argparse.ArgumentParser(
        description="Calculate AeroCom independent fault evidence for one audio file."
    )
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    x, sr = load_audio(args.audio)
    cfg = AppConfig.default(args.audio.parent)
    result, _ = analyze_fault_evidence(x, sr, cfg.fault_evidence)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

