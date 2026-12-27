from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import signal

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.audio_processing import normalize_audio


def add_noise(audio: np.ndarray, sr: int, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Add Gaussian noise at severity-dependent SNR levels."""
    snr_db = {"low": 25.0, "medium": 15.0, "high": 8.0}[severity]
    signal_power = float(np.mean(audio**2)) + 1e-12
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return normalize_audio(audio + noise), {"snr_db": snr_db}


def add_clipping(audio: np.ndarray, sr: int, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Hard-clip the waveform at severity-dependent thresholds."""
    absolute = np.abs(audio)
    peak = float(np.max(absolute)) if absolute.size else 0.0
    active = absolute[absolute >= max(peak * 0.04, 1e-4)]
    quantile = {"low": 0.985, "medium": 0.95, "high": 0.88}[severity]
    threshold = float(np.quantile(active, quantile)) if active.size else peak
    threshold = max(threshold, 1e-4)
    clipped = np.clip(audio, -threshold, threshold)
    clipped_ratio = float(np.mean(absolute > threshold)) if absolute.size else 0.0
    return normalize_audio(clipped), {
        "threshold": threshold,
        "active_quantile": quantile,
        "clipped_sample_ratio": clipped_ratio,
    }


def add_frequency_drift(
    audio: np.ndarray,
    sr: int,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a stable time-varying resampling effect to simulate drift."""
    max_shift_seconds = {"low": 0.0015, "medium": 0.004, "high": 0.008}[severity]
    drift_rate_hz = {"low": 0.35, "medium": 0.55, "high": 0.85}[severity]
    n = audio.size
    t = np.arange(n, dtype=np.float32) / float(sr)
    phase = rng.uniform(0, 2 * np.pi)
    shift_samples = max_shift_seconds * sr * np.sin(2 * np.pi * drift_rate_hz * t + phase)
    source_index = np.clip(np.arange(n, dtype=np.float32) + shift_samples, 0, n - 1)
    drifted = np.interp(source_index, np.arange(n), audio).astype(np.float32)
    return normalize_audio(drifted), {
        "max_shift_seconds": max_shift_seconds,
        "drift_rate_hz": drift_rate_hz,
    }


def add_fading(audio: np.ndarray, sr: int, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply slow amplitude fading and short dropouts."""
    depth = {"low": 0.56, "medium": 0.72, "high": 0.84}[severity]
    dropout_count = {"low": 4, "medium": 6, "high": 9}[severity]
    t = np.arange(audio.size, dtype=np.float32) / float(sr)
    rate = rng.uniform(0.25, 0.75)
    phase = rng.uniform(0, 2 * np.pi)
    envelope = 1.0 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + phase))
    faded = audio * envelope
    for _ in range(dropout_count):
        start = int(rng.integers(0, max(1, audio.size - int(0.12 * sr))))
        length = int(rng.uniform(0.07, 0.18) * sr)
        faded[start : start + length] *= rng.uniform(0.03, 0.18)
    return normalize_audio(faded), {"depth": depth, "dropout_count": dropout_count}


def add_band_limited(
    audio: np.ndarray,
    sr: int,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Butterworth band limiting to mimic narrowband radio audio."""
    low_cut = {"low": 120.0, "medium": 220.0, "high": 300.0}[severity]
    high_cut = {"low": 3200.0, "medium": 2200.0, "high": 1450.0}[severity]
    nyquist = sr / 2.0
    low = max(20.0, low_cut) / nyquist
    high = min(high_cut, nyquist - 100.0) / nyquist
    sos = signal.butter(4, [low, high], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, audio).astype(np.float32)
    return normalize_audio(filtered), {"low_cut_hz": low_cut, "high_cut_hz": high_cut}


def add_hum_interference(
    audio: np.ndarray,
    sr: int,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Add low-frequency and tonal hum interference."""
    amplitude = {"low": 0.025, "medium": 0.055, "high": 0.09}[severity]
    frequencies = {"low": [50.0], "medium": [50.0, 100.0], "high": [50.0, 100.0, 400.0]}[severity]
    t = np.arange(audio.size, dtype=np.float32) / float(sr)
    hum = np.zeros_like(audio, dtype=np.float32)
    for frequency in frequencies:
        phase = rng.uniform(0, 2 * np.pi)
        hum += amplitude * np.sin(2 * np.pi * frequency * t + phase)
    return normalize_audio(audio + hum), {"amplitude": amplitude, "frequencies_hz": frequencies}


FAULT_FUNCTIONS: dict[str, Callable[[np.ndarray, int, str, np.random.Generator], tuple[np.ndarray, dict[str, Any]]]] = {
    "noise": add_noise,
    "clipping": add_clipping,
    "frequency_drift": add_frequency_drift,
    "fading": add_fading,
    "band_limited": add_band_limited,
    "hum_interference": add_hum_interference,
}
