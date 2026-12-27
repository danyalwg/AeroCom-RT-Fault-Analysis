from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fftpack import dct

from src.audio_processing import load_audio, segment_audio
from src.config import AppConfig


BASE_HANDCRAFTED_FEATURES: tuple[str, ...] = (
    "duration_seconds",
    "rms",
    "peak",
    "crest_factor",
    "zero_crossing_rate",
    "clipping_ratio",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_rolloff_85_hz",
    "spectral_flatness",
    "low_band_energy_ratio",
    "mid_band_energy_ratio",
    "high_band_energy_ratio",
    "hum_50_energy_ratio",
    "hum_100_energy_ratio",
    "hum_400_energy_ratio",
)


ADVANCED_ONLY_FEATURES: tuple[str, ...] = (
    "abs_mean",
    "abs_std",
    "abs_q50",
    "abs_q75",
    "abs_q90",
    "abs_q95",
    "abs_q975",
    "abs_q99",
    "abs_90_ratio",
    "abs_95_ratio",
    "abs_975_ratio",
    "abs_99_ratio",
    "near_peak_ratio_98",
    "flat_peak_ratio",
    "flat_peak_max_run_ratio",
    "positive_peak_ratio",
    "negative_peak_ratio",
    "peak_balance",
    "peak_repeat_ratio_999",
    "peak_repeat_ratio_995",
    "high_level_flat_ratio",
    "high_level_flat_max_run_ratio",
    "first_difference_zero_ratio",
    "waveform_excess_kurtosis",
    "difference_excess_kurtosis",
    "frame_rms_mean",
    "frame_rms_std",
    "frame_rms_min",
    "frame_rms_max",
    "frame_rms_q10",
    "frame_rms_q25",
    "frame_rms_q50",
    "frame_rms_q75",
    "frame_rms_q90",
    "frame_rms_cv",
    "frame_rms_range",
    "low_rms_frame_ratio",
    "dropout_frame_ratio",
    "rms_delta_mean",
    "rms_delta_std",
    "rms_delta_max",
    "envelope_modulation_index",
    "long_frame_rms_cv",
    "long_frame_rms_q10_q90_ratio",
    "local_dropout_ratio",
    "local_dropout_max_run_ratio",
    "envelope_modulation_025_080_ratio",
    "envelope_modulation_080_250_ratio",
    "envelope_autocorrelation_peak",
    "frame_zcr_mean",
    "frame_zcr_std",
    "frame_zcr_q90",
    "spectral_entropy",
    "spectral_peak_ratio",
    "dominant_frequency_hz",
    "dominant_frequency_ratio",
    "spectral_flux_mean",
    "spectral_flux_std",
    "spectral_centroid_std",
    "spectral_centroid_range",
    "spectral_bandwidth_std",
    "spectral_rolloff_std",
    "spectral_flatness_std",
    "band_20_80_ratio",
    "band_80_150_ratio",
    "band_150_300_ratio",
    "band_300_600_ratio",
    "band_600_1200_ratio",
    "band_1200_2400_ratio",
    "band_2400_3200_ratio",
    "band_3200_3800_ratio",
    "band_3800_4000_ratio",
    "low_to_mid_energy_ratio",
    "high_to_mid_energy_ratio",
    "speech_to_total_energy_ratio",
    "hum_150_energy_ratio",
    "hum_200_energy_ratio",
    "hum_300_energy_ratio",
    "hum_50_local_prominence",
    "hum_100_local_prominence",
    "hum_400_local_prominence",
    "cepstral_01",
    "cepstral_02",
    "cepstral_03",
    "cepstral_04",
    "cepstral_05",
    "cepstral_06",
    "cepstral_07",
    "cepstral_08",
    "cepstral_09",
    "cepstral_10",
    "cepstral_11",
    "cepstral_12",
)


ADVANCED_HANDCRAFTED_FEATURES: tuple[str, ...] = BASE_HANDCRAFTED_FEATURES + ADVANCED_ONLY_FEATURES


def _finite(value: float) -> float:
    return float(value) if np.isfinite(value) else 0.0


def _quantile(values: np.ndarray, q: float) -> float:
    return _finite(float(np.quantile(values, q))) if values.size else 0.0


def _band_ratio(freqs: np.ndarray, psd: np.ndarray, total: float, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 0.0
    return _finite(float(np.sum(psd[mask]) / max(total, 1e-12)))


def _local_prominence(freqs: np.ndarray, psd: np.ndarray, center: float, width: float = 3.0, context: float = 35.0) -> float:
    narrow = (freqs >= center - width) & (freqs <= center + width)
    local = (freqs >= center - context) & (freqs <= center + context) & ~narrow
    if not np.any(narrow) or not np.any(local):
        return 0.0
    return _finite(float(np.mean(psd[narrow]) / max(float(np.mean(psd[local])), 1e-12)))


def _framed_signal(clip: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if clip.size < frame_length:
        clip = np.pad(clip, (0, frame_length - clip.size))
    windows = np.lib.stride_tricks.sliding_window_view(clip, frame_length)
    return windows[:: max(1, hop_length)]


def _max_true_run_ratio(mask: np.ndarray) -> float:
    if mask.size == 0 or not np.any(mask):
        return 0.0
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return _finite(float(np.max(ends - starts) / max(1, mask.size)))


def _excess_kurtosis(values: np.ndarray) -> float:
    if values.size < 4:
        return 0.0
    centered = values.astype(np.float64) - float(np.mean(values))
    variance = float(np.mean(centered**2))
    if variance <= 1e-16:
        return 0.0
    return _finite(float(np.mean(centered**4) / (variance**2) - 3.0))


def _modulation_band_ratio(values: np.ndarray, frame_rate: float, low: float, high: float) -> float:
    if values.size < 8:
        return 0.0
    centered = values.astype(np.float64) - float(np.mean(values))
    frequencies, power = signal.periodogram(centered, fs=frame_rate)
    total = float(np.sum(power[frequencies > 0]))
    mask = (frequencies >= low) & (frequencies <= high)
    return _finite(float(np.sum(power[mask]) / max(total, 1e-12)))


def _focused_fault_features_from_clip(clip: np.ndarray, sr: int) -> dict[str, float]:
    clip = np.asarray(clip, dtype=np.float32)
    abs_clip = np.abs(clip)
    peak = float(np.max(abs_clip)) if abs_clip.size else 0.0
    first_difference = np.diff(clip)
    quantization_tolerance = 1.5 / 32768.0
    high_level = abs_clip >= peak * 0.90 if peak > 0 else np.zeros_like(abs_clip, dtype=bool)
    high_level_flat = high_level[:-1] & (np.abs(first_difference) <= quantization_tolerance)

    long_frame_length = min(max(64, int(round(sr * 0.08))), len(clip))
    long_hop = max(1, int(round(sr * 0.02)))
    long_frames = _framed_signal(clip, long_frame_length, long_hop)
    long_frame_rms = np.sqrt(np.mean(long_frames**2, axis=1))
    long_q10 = _quantile(long_frame_rms, 0.10)
    long_q90 = _quantile(long_frame_rms, 0.90)
    local_width = min(21, max(3, (len(long_frame_rms) // 8) * 2 + 1))
    local_baseline = signal.medfilt(long_frame_rms, kernel_size=local_width)
    local_dropout = long_frame_rms <= np.maximum(1e-8, local_baseline * 0.42)
    log_envelope = np.log(np.maximum(long_frame_rms, 1e-8))
    normalized_envelope = log_envelope - signal.medfilt(log_envelope, kernel_size=local_width)
    autocorrelation = signal.correlate(normalized_envelope, normalized_envelope, mode="full", method="auto")
    autocorrelation = autocorrelation[len(normalized_envelope) - 1 :]
    if autocorrelation.size > 1 and autocorrelation[0] > 1e-12:
        autocorrelation = autocorrelation / autocorrelation[0]
        envelope_autocorrelation_peak = float(np.max(autocorrelation[1 : min(len(autocorrelation), 101)]))
    else:
        envelope_autocorrelation_peak = 0.0
    return {
        "peak_repeat_ratio_999": _finite(np.mean(abs_clip >= peak * 0.999)) if peak > 0 else 0.0,
        "peak_repeat_ratio_995": _finite(np.mean(abs_clip >= peak * 0.995)) if peak > 0 else 0.0,
        "high_level_flat_ratio": _finite(np.mean(high_level_flat)) if high_level_flat.size else 0.0,
        "high_level_flat_max_run_ratio": _max_true_run_ratio(high_level_flat),
        "first_difference_zero_ratio": _finite(np.mean(np.abs(first_difference) <= quantization_tolerance)) if first_difference.size else 0.0,
        "waveform_excess_kurtosis": _excess_kurtosis(clip),
        "difference_excess_kurtosis": _excess_kurtosis(first_difference),
        "long_frame_rms_cv": _finite(np.std(long_frame_rms) / max(np.mean(long_frame_rms), 1e-8)),
        "long_frame_rms_q10_q90_ratio": _finite(long_q10 / max(long_q90, 1e-8)),
        "local_dropout_ratio": _finite(np.mean(local_dropout)),
        "local_dropout_max_run_ratio": _max_true_run_ratio(local_dropout),
        "envelope_modulation_025_080_ratio": _modulation_band_ratio(normalized_envelope, sr / long_hop, 0.25, 0.80),
        "envelope_modulation_080_250_ratio": _modulation_band_ratio(normalized_envelope, sr / long_hop, 0.80, 2.50),
        "envelope_autocorrelation_peak": _finite(envelope_autocorrelation_peak),
    }


def extract_enhanced_audio_feature_vector(audio_path: Path, config: AppConfig) -> dict[str, float]:
    audio, sr = load_audio(audio_path, config)
    clips = segment_audio(audio, config)
    if not clips:
        raise ValueError(f"Audio too short for enhanced feature extraction: {audio_path}")
    clip = clips[0].astype(np.float32)
    abs_clip = np.abs(clip)
    peak = float(np.max(abs_clip)) if abs_clip.size else 0.0
    rms = float(np.sqrt(np.mean(clip**2))) if clip.size else 0.0

    freqs, psd = signal.welch(clip, fs=sr, nperseg=min(1024, len(clip)))
    psd = np.maximum(psd.astype(np.float64), 1e-12)
    total_energy = float(np.sum(psd))
    centroid = float(np.sum(freqs * psd) / max(total_energy, 1e-12))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / max(total_energy, 1e-12)))
    cumulative = np.cumsum(psd)
    rolloff_index = int(np.searchsorted(cumulative, 0.85 * cumulative[-1]))
    rolloff = float(freqs[min(rolloff_index, len(freqs) - 1)])
    spectral_flatness = float(np.exp(np.mean(np.log(psd))) / max(float(np.mean(psd)), 1e-12))
    psd_prob = psd / max(total_energy, 1e-12)
    spectral_entropy = float(-np.sum(psd_prob * np.log2(np.maximum(psd_prob, 1e-12))) / np.log2(len(psd_prob)))
    dominant_index = int(np.argmax(psd))
    dominant_frequency = float(freqs[dominant_index])
    dominant_ratio = float(psd[dominant_index] / max(total_energy, 1e-12))

    nperseg = min(config.features.n_fft, len(clip))
    noverlap = max(0, nperseg - min(config.features.hop_length, nperseg))
    stft_freqs, _times, stft = signal.stft(
        clip,
        fs=sr,
        window=config.features.window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=config.features.n_fft,
        boundary=None,
        padded=False,
    )
    power = np.maximum(np.abs(stft) ** 2, 1e-12)
    frame_energy = np.sum(power, axis=0)
    frame_prob = power / np.maximum(frame_energy, 1e-12)
    frame_centroid = np.sum(stft_freqs[:, None] * power, axis=0) / np.maximum(frame_energy, 1e-12)
    frame_bandwidth = np.sqrt(
        np.sum(((stft_freqs[:, None] - frame_centroid[None, :]) ** 2) * power, axis=0)
        / np.maximum(frame_energy, 1e-12)
    )
    frame_cumulative = np.cumsum(power, axis=0)
    rolloff_threshold = 0.85 * frame_cumulative[-1, :]
    frame_rolloff = stft_freqs[np.argmax(frame_cumulative >= rolloff_threshold[None, :], axis=0)]
    frame_flatness = np.exp(np.mean(np.log(power), axis=0)) / np.maximum(np.mean(power, axis=0), 1e-12)
    spectral_flux = np.sqrt(np.sum(np.diff(frame_prob, axis=1) ** 2, axis=0)) if frame_prob.shape[1] > 1 else np.zeros(1)

    frames = _framed_signal(clip, min(256, len(clip)), 128)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    frame_zcr = np.mean(np.abs(np.diff(np.signbit(frames).astype(np.int8), axis=1)), axis=1)
    frame_rms_q90 = _quantile(frame_rms, 0.90)
    frame_rms_q50 = _quantile(frame_rms, 0.50)
    rms_delta = np.abs(np.diff(frame_rms)) if frame_rms.size > 1 else np.zeros(1)

    peak_tolerance = max(1e-4, peak * 0.002)
    near_peak = abs_clip >= max(0.0, peak - peak_tolerance)
    flat_peak = near_peak & (np.abs(np.gradient(clip)) <= 1e-4)
    positive_peak = clip >= max(0.0, peak - peak_tolerance)
    negative_peak = clip <= -max(0.0, peak - peak_tolerance)
    focused_features = _focused_fault_features_from_clip(clip, sr)

    cepstral = dct(np.log(np.maximum(psd, 1e-12)), type=2, norm="ortho")[:12]
    values: dict[str, float] = {
        "duration_seconds": _finite(len(clip) / sr),
        "rms": _finite(rms),
        "peak": _finite(peak),
        "crest_factor": _finite(peak / max(rms, 1e-8)),
        "zero_crossing_rate": _finite(np.mean(np.abs(np.diff(np.signbit(clip).astype(np.int8))))),
        "clipping_ratio": _finite(np.mean(abs_clip >= 0.97)),
        "spectral_centroid_hz": _finite(centroid),
        "spectral_bandwidth_hz": _finite(bandwidth),
        "spectral_rolloff_85_hz": _finite(rolloff),
        "spectral_flatness": _finite(spectral_flatness),
        "low_band_energy_ratio": _band_ratio(freqs, psd, total_energy, 20.0, 300.0),
        "mid_band_energy_ratio": _band_ratio(freqs, psd, total_energy, 300.0, 2400.0),
        "high_band_energy_ratio": _band_ratio(freqs, psd, total_energy, 2400.0, sr / 2.0),
        "hum_50_energy_ratio": _band_ratio(freqs, psd, total_energy, 47.0, 53.0),
        "hum_100_energy_ratio": _band_ratio(freqs, psd, total_energy, 96.0, 104.0),
        "hum_400_energy_ratio": _band_ratio(freqs, psd, total_energy, 390.0, 410.0),
        "abs_mean": _finite(np.mean(abs_clip)),
        "abs_std": _finite(np.std(abs_clip)),
        "abs_q50": _quantile(abs_clip, 0.50),
        "abs_q75": _quantile(abs_clip, 0.75),
        "abs_q90": _quantile(abs_clip, 0.90),
        "abs_q95": _quantile(abs_clip, 0.95),
        "abs_q975": _quantile(abs_clip, 0.975),
        "abs_q99": _quantile(abs_clip, 0.99),
        "abs_90_ratio": _finite(np.mean(abs_clip >= 0.90)),
        "abs_95_ratio": _finite(np.mean(abs_clip >= 0.95)),
        "abs_975_ratio": _finite(np.mean(abs_clip >= 0.975)),
        "abs_99_ratio": _finite(np.mean(abs_clip >= 0.99)),
        "near_peak_ratio_98": _finite(np.mean(abs_clip >= peak * 0.98)) if peak > 0 else 0.0,
        "flat_peak_ratio": _finite(np.mean(flat_peak)),
        "flat_peak_max_run_ratio": _max_true_run_ratio(flat_peak),
        "positive_peak_ratio": _finite(np.mean(positive_peak)),
        "negative_peak_ratio": _finite(np.mean(negative_peak)),
        "peak_balance": _finite((np.mean(positive_peak) - np.mean(negative_peak)) / max(np.mean(near_peak), 1e-8)),
        "frame_rms_mean": _finite(np.mean(frame_rms)),
        "frame_rms_std": _finite(np.std(frame_rms)),
        "frame_rms_min": _finite(np.min(frame_rms)),
        "frame_rms_max": _finite(np.max(frame_rms)),
        "frame_rms_q10": _quantile(frame_rms, 0.10),
        "frame_rms_q25": _quantile(frame_rms, 0.25),
        "frame_rms_q50": frame_rms_q50,
        "frame_rms_q75": _quantile(frame_rms, 0.75),
        "frame_rms_q90": frame_rms_q90,
        "frame_rms_cv": _finite(np.std(frame_rms) / max(np.mean(frame_rms), 1e-8)),
        "frame_rms_range": _finite(np.max(frame_rms) - np.min(frame_rms)),
        "low_rms_frame_ratio": _finite(np.mean(frame_rms <= max(1e-8, frame_rms_q50 * 0.35))),
        "dropout_frame_ratio": _finite(np.mean(frame_rms <= max(1e-8, frame_rms_q90 * 0.18))),
        "rms_delta_mean": _finite(np.mean(rms_delta)),
        "rms_delta_std": _finite(np.std(rms_delta)),
        "rms_delta_max": _finite(np.max(rms_delta)),
        "envelope_modulation_index": _finite((frame_rms_q90 - _quantile(frame_rms, 0.10)) / max(frame_rms_q90 + _quantile(frame_rms, 0.10), 1e-8)),
        "frame_zcr_mean": _finite(np.mean(frame_zcr)),
        "frame_zcr_std": _finite(np.std(frame_zcr)),
        "frame_zcr_q90": _quantile(frame_zcr, 0.90),
        "spectral_entropy": _finite(spectral_entropy),
        "spectral_peak_ratio": _finite(float(np.max(psd) / max(float(np.mean(psd)), 1e-12))),
        "dominant_frequency_hz": _finite(dominant_frequency),
        "dominant_frequency_ratio": _finite(dominant_ratio),
        "spectral_flux_mean": _finite(np.mean(spectral_flux)),
        "spectral_flux_std": _finite(np.std(spectral_flux)),
        "spectral_centroid_std": _finite(np.std(frame_centroid)),
        "spectral_centroid_range": _finite(np.max(frame_centroid) - np.min(frame_centroid)),
        "spectral_bandwidth_std": _finite(np.std(frame_bandwidth)),
        "spectral_rolloff_std": _finite(np.std(frame_rolloff)),
        "spectral_flatness_std": _finite(np.std(frame_flatness)),
        "band_20_80_ratio": _band_ratio(freqs, psd, total_energy, 20.0, 80.0),
        "band_80_150_ratio": _band_ratio(freqs, psd, total_energy, 80.0, 150.0),
        "band_150_300_ratio": _band_ratio(freqs, psd, total_energy, 150.0, 300.0),
        "band_300_600_ratio": _band_ratio(freqs, psd, total_energy, 300.0, 600.0),
        "band_600_1200_ratio": _band_ratio(freqs, psd, total_energy, 600.0, 1200.0),
        "band_1200_2400_ratio": _band_ratio(freqs, psd, total_energy, 1200.0, 2400.0),
        "band_2400_3200_ratio": _band_ratio(freqs, psd, total_energy, 2400.0, 3200.0),
        "band_3200_3800_ratio": _band_ratio(freqs, psd, total_energy, 3200.0, 3800.0),
        "band_3800_4000_ratio": _band_ratio(freqs, psd, total_energy, 3800.0, sr / 2.0),
        "low_to_mid_energy_ratio": _finite(_band_ratio(freqs, psd, total_energy, 20.0, 300.0) / max(_band_ratio(freqs, psd, total_energy, 300.0, 2400.0), 1e-8)),
        "high_to_mid_energy_ratio": _finite(_band_ratio(freqs, psd, total_energy, 2400.0, sr / 2.0) / max(_band_ratio(freqs, psd, total_energy, 300.0, 2400.0), 1e-8)),
        "speech_to_total_energy_ratio": _band_ratio(freqs, psd, total_energy, 300.0, 3400.0),
        "hum_150_energy_ratio": _band_ratio(freqs, psd, total_energy, 145.0, 155.0),
        "hum_200_energy_ratio": _band_ratio(freqs, psd, total_energy, 195.0, 205.0),
        "hum_300_energy_ratio": _band_ratio(freqs, psd, total_energy, 295.0, 305.0),
        "hum_50_local_prominence": _local_prominence(freqs, psd, 50.0),
        "hum_100_local_prominence": _local_prominence(freqs, psd, 100.0),
        "hum_400_local_prominence": _local_prominence(freqs, psd, 400.0),
    }
    for index, coefficient in enumerate(cepstral, start=1):
        values[f"cepstral_{index:02d}"] = _finite(float(coefficient))
    values.update(focused_features)
    return {name: _finite(values.get(name, 0.0)) for name in ADVANCED_HANDCRAFTED_FEATURES}


def audio_file_to_named_feature_array(
    audio_path: Path,
    config: AppConfig,
    feature_names: list[str] | tuple[str, ...] | None,
) -> np.ndarray:
    names = tuple(feature_names or BASE_HANDCRAFTED_FEATURES)
    values = extract_enhanced_audio_feature_vector(audio_path, config)
    return np.array([[float(values.get(name, 0.0)) for name in names]], dtype=np.float32)
