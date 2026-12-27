from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage, signal

EPS = 1e-20


def spectrum_to_density(power: np.ndarray, sr: int, n_fft: int, window: str = "hann") -> np.ndarray:
    """Convert SciPy spectrum-scaled, one-sided STFT power to FS^2/Hz."""
    w = signal.get_window(window, n_fft)
    weights = np.full(n_fft // 2 + 1, float(w.sum() ** 2 / (sr * np.sum(w * w))))
    weights[1:] *= 2.0
    if n_fft % 2 == 0:
        weights[-1] *= 0.5
    values = np.asarray(power, dtype=np.float64)
    return values * weights.reshape((-1,) + (1,) * (values.ndim - 1))


def stft_matrix(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 512,
    hop_length: int = 128,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    n_fft = int(min(max(128, n_fft), max(128, x.size if x.size else 128)))
    hop = int(min(max(32, hop_length), max(32, n_fft // 2)))
    f, t, z = signal.stft(
        x,
        fs=float(sr),
        window=window,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )
    return (
        f.astype(np.float64),
        t.astype(np.float64),
        z.astype(np.complex128),
        n_fft,
        hop,
    )


def track_noise_psd(
    power: np.ndarray,
    sr: int,
    hop: int,
    *,
    smoothing: float = 0.82,
    minimum_statistics_seconds: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Minimum-statistics/MCRA-inspired single-channel noise PSD tracker.

    It intentionally exposes its assumptions. This is not claimed to be a verbatim
    implementation of Martin 2001 or Cohen's IMCRA; it combines recursive smoothing,
    moving minima and soft speech-presence gating in that research lineage.
    """
    p = np.maximum(np.asarray(power, dtype=np.float64), EPS)
    if p.ndim != 2 or p.shape[1] == 0:
        return (
            p.copy(),
            np.zeros_like(p),
            {"minimum_window_frames": 1, "mean_speech_presence": 0.0},
        )
    a = float(np.clip(smoothing, 0.5, 0.98))
    smoothed = np.empty_like(p)
    smoothed[:, 0] = p[:, 0]
    for i in range(1, p.shape[1]):
        smoothed[:, i] = a * smoothed[:, i - 1] + (1.0 - a) * p[:, i]

    minimum_window = max(
        5, int(round(float(minimum_statistics_seconds) * sr / max(1, hop)))
    )
    if minimum_window % 2 == 0:
        minimum_window += 1
    local_min = ndimage.minimum_filter1d(
        smoothed, size=minimum_window, axis=1, mode="nearest"
    )
    # Bias compensation prevents the raw minimum from becoming unrealistically low.
    noise = np.maximum(local_min * 1.35, EPS)
    speech_presence = np.zeros_like(p)
    alpha_noise = 0.86
    for i in range(p.shape[1]):
        ratio = p[:, i] / np.maximum(noise[:, i], EPS)
        # Soft speech presence around 1.5..4x local noise power.
        spp = np.clip((10.0 * np.log10(np.maximum(ratio, EPS)) - 1.5) / 7.5, 0.0, 1.0)
        speech_presence[:, i] = spp
        if i + 1 < p.shape[1]:
            update = (1.0 - spp) * p[:, i] + spp * noise[:, i]
            noise[:, i + 1] = np.maximum(
                0.55 * noise[:, i + 1]
                + 0.45 * (alpha_noise * noise[:, i] + (1.0 - alpha_noise) * update),
                EPS,
            )

    # Gentle frequency smoothing improves robustness of broadband estimates without
    # erasing narrow hum peaks from the overall observed PSD.
    noise = ndimage.uniform_filter1d(noise, size=3, axis=0, mode="nearest")
    noise = np.minimum(noise, p * 1.15)
    freq_variability = 10.0 * np.log10(
        np.maximum(np.percentile(noise, 90, axis=1), EPS)
        / np.maximum(np.percentile(noise, 10, axis=1), EPS)
    )
    nonstationarity = (
        float(np.median(freq_variability[np.isfinite(freq_variability)]))
        if freq_variability.size
        else 0.0
    )
    return (
        noise,
        speech_presence,
        {
            "minimum_window_frames": int(minimum_window),
            "mean_speech_presence": float(np.mean(speech_presence)),
            "nonstationarity_index_db": nonstationarity,
            "method": "minimum_statistics_mcra_inspired",
            "research_basis": ["martin2001", "cohen2002", "cohen2003"],
        },
    )


def estimate_noise_tracks(
    audio: np.ndarray,
    sr: int,
    *,
    n_fft: int = 512,
    hop_length: int = 128,
    smoothing: float = 0.82,
    minimum_statistics_seconds: float = 1.5,
    window: str = "hann",
) -> dict[str, np.ndarray | float | str | dict[str, Any]]:
    f, t, z, n_fft, hop = stft_matrix(
        audio, sr, n_fft=n_fft, hop_length=hop_length, window=window
    )
    power = np.abs(z) ** 2
    noise, spp, meta = track_noise_psd(
        power,
        sr,
        hop,
        smoothing=smoothing,
        minimum_statistics_seconds=minimum_statistics_seconds,
    )
    speech = np.maximum(power - noise, EPS)
    noise_frame = np.mean(noise, axis=0)
    speech_frame = np.mean(speech, axis=0)
    snr_frame_db = 10.0 * np.log10(
        np.maximum(speech_frame, EPS) / np.maximum(noise_frame, EPS)
    )
    noise_floor_db = 10.0 * np.log10(np.maximum(noise_frame, EPS))
    density = spectrum_to_density(noise, sr, n_fft, window)
    profile = np.median(density, axis=1)
    meta.update({
        "measurement_version": 2,
        "noise_psd_units": "FS^2/Hz",
        "noise_profile_aggregation": "temporal median",
        "noise_floor_units": "dB re mean spectrum-bin power (not dBFS or dB/Hz)",
        "snr_definition": "ratio of summed spectrum-bin speech and noise estimates",
    })
    overall_speech = float(np.sum(speech))
    overall_noise = float(np.sum(noise))
    est_snr = 10.0 * np.log10(max(overall_speech, EPS) / max(overall_noise, EPS))
    return {
        "frequency_hz": f.astype(np.float32),
        "time_s": t.astype(np.float32),
        "observed_power": power.astype(np.float32),
        "noise_psd": density.astype(np.float32),
        "speech_presence": spp.astype(np.float32),
        "noise_profile_psd": profile.astype(np.float32),
        "noise_floor_db": noise_floor_db.astype(np.float32),
        "estimated_snr_frame_db": snr_frame_db.astype(np.float32),
        "estimated_snr_db": float(est_snr),
        "metadata": meta,
        "n_fft": int(n_fft),
        "hop_length": int(hop),
        "window": str(window),
    }


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path
    from src.dsp_engine.audio_processing import load_audio

    parser = argparse.ArgumentParser(
        description="Estimate AeroCom single-channel noise PSD tracks for one audio file."
    )
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    x, sr = load_audio(args.audio)
    result = estimate_noise_tracks(x, sr)
    summary = {
        "estimated_snr_db": result["estimated_snr_db"],
        "metadata": result["metadata"],
        "frequency_bins": int(len(result["frequency_hz"])),
        "frames": int(len(result["time_s"])),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

