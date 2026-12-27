from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import signal

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.audio_processing import load_audio, safe_stem, segment_audio
from src.config import AppConfig


HANDCRAFTED_FEATURES: tuple[str, ...] = (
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


def compute_log_power_spectrogram(audio: np.ndarray, config: AppConfig) -> np.ndarray:
    """Compute a log-power STFT spectrogram in decibels."""
    _, _, stft = signal.stft(
        audio,
        fs=config.audio.sample_rate,
        window=config.features.window,
        nperseg=config.features.n_fft,
        noverlap=config.features.n_fft - config.features.hop_length,
        nfft=config.features.n_fft,
        boundary=None,
        padded=False,
    )
    power = np.abs(stft) ** 2
    reference = float(np.max(power)) if float(np.max(power)) > 1e-12 else 1.0
    return 10.0 * np.log10(np.maximum(power, 1e-12) / reference)


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(config: AppConfig) -> np.ndarray:
    """Create a deterministic triangular Mel filterbank without online dependencies."""
    sr = config.audio.sample_rate
    n_fft = config.features.n_fft
    n_mels = config.features.mel_bins
    min_hz = config.features.mel_min_hz
    max_hz = min(config.features.mel_max_hz, sr / 2.0)
    mel_points = np.linspace(_hz_to_mel(min_hz), _hz_to_mel(max_hz), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for index in range(1, n_mels + 1):
        left, center, right = bins[index - 1], bins[index], bins[index + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for bin_index in range(left, min(center, filterbank.shape[1])):
            filterbank[index - 1, bin_index] = (bin_index - left) / max(1, center - left)
        for bin_index in range(center, min(right, filterbank.shape[1])):
            filterbank[index - 1, bin_index] = (right - bin_index) / max(1, right - center)
    return filterbank


def compute_mel_spectrogram(audio: np.ndarray, config: AppConfig) -> np.ndarray:
    """Compute a log Mel spectrogram without requiring librosa at runtime."""
    _, _, stft = signal.stft(
        audio,
        fs=config.audio.sample_rate,
        window=config.features.window,
        nperseg=config.features.n_fft,
        noverlap=config.features.n_fft - config.features.hop_length,
        nfft=config.features.n_fft,
        boundary=None,
        padded=False,
    )
    power = np.abs(stft) ** 2
    mel_power = _mel_filterbank(config) @ power
    reference = float(np.max(mel_power)) if float(np.max(mel_power)) > 1e-12 else 1.0
    return 10.0 * np.log10(np.maximum(mel_power, 1e-12) / reference)


def compute_mfcc(audio: np.ndarray, config: AppConfig) -> np.ndarray:
    """Compute simple MFCC-like coefficients from the project Mel spectrogram."""
    from scipy.fftpack import dct

    mel_db = compute_mel_spectrogram(audio, config)
    return dct(mel_db, type=2, axis=0, norm="ortho")[:20]


def spectrogram_to_image(spectrogram_db: np.ndarray, config: AppConfig) -> Image.Image:
    """Convert a spectrogram array to a normalized grayscale PIL image."""
    finite = np.nan_to_num(spectrogram_db, neginf=np.nanmin(spectrogram_db))
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    if maximum - minimum < 1e-8:
        normalized = np.zeros_like(finite, dtype=np.uint8)
    else:
        normalized = ((finite - minimum) / (maximum - minimum) * 255.0).astype(np.uint8)
    image = Image.fromarray(np.flipud(normalized), mode="L")
    return image.resize(config.features.image_size, Image.Resampling.BICUBIC)


def save_spectrogram_image(
    audio_path: Path,
    output_path: Path,
    config: AppConfig,
    feature_type: str = "stft",
) -> Path:
    """Convert one audio file to a 224 x 224 model spectrogram image."""
    audio, _ = load_audio(audio_path, config)
    clips = segment_audio(audio, config)
    if not clips:
        raise ValueError(f"Audio too short for feature extraction: {audio_path}")
    spectrogram = (
        compute_mel_spectrogram(clips[0], config)
        if feature_type == "mel"
        else compute_log_power_spectrogram(clips[0], config)
    )
    image = spectrogram_to_image(spectrogram, config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def save_spectrogram_preview(audio_path: Path, output_dir: Path, config: AppConfig) -> Path:
    """Save a human-readable spectrogram preview with axes."""
    audio, sr = load_audio(audio_path, config)
    clips = segment_audio(audio, config)
    if not clips:
        raise ValueError(f"Audio too short for spectrogram preview: {audio_path}")
    spectrogram = compute_log_power_spectrogram(clips[0], config)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{safe_stem(audio_path)}_spectrogram_preview.png"
    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=config.features.preview_dpi)
    image = ax.imshow(
        spectrogram,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, config.audio.clip_duration_seconds, 0, sr / 2],
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(audio_path.name)
    fig.colorbar(image, ax=ax, label="dB")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _extract_clip_feature_vector(clip: np.ndarray, sr: int, config: AppConfig) -> dict[str, float]:
    """Extract the shared acoustic measurements for one standardized clip."""
    clip = np.asarray(clip, dtype=np.float32)
    freqs, psd = signal.welch(clip, fs=sr, nperseg=min(config.features.n_fft, len(clip)))
    psd = np.maximum(psd.astype(np.float64), 1e-12)
    total_energy = float(np.sum(psd))
    centroid = float(np.sum(freqs * psd) / total_energy)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / total_energy))
    cumulative = np.cumsum(psd)
    rolloff_index = int(np.searchsorted(cumulative, 0.85 * cumulative[-1]))
    rolloff = float(freqs[min(rolloff_index, len(freqs) - 1)])
    geometric_mean = float(np.exp(np.mean(np.log(psd))))
    arithmetic_mean = float(np.mean(psd))

    def band_ratio(low: float, high: float) -> float:
        mask = (freqs >= low) & (freqs <= high)
        return float(np.sum(psd[mask]) / total_energy) if np.any(mask) else 0.0

    rms = float(np.sqrt(np.mean(clip**2)))
    peak = float(np.max(np.abs(clip)))
    zero_crossings = float(np.mean(np.abs(np.diff(np.signbit(clip).astype(np.int8)))))
    return {
        "duration_seconds": float(len(clip) / sr),
        "rms": rms,
        "peak": peak,
        "crest_factor": float(peak / max(rms, 1e-8)),
        "zero_crossing_rate": zero_crossings,
        "clipping_ratio": float(np.mean(np.abs(clip) >= 0.97)),
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_rolloff_85_hz": rolloff,
        "spectral_flatness": float(geometric_mean / max(arithmetic_mean, 1e-12)),
        "low_band_energy_ratio": band_ratio(20.0, 300.0),
        "mid_band_energy_ratio": band_ratio(300.0, 2400.0),
        "high_band_energy_ratio": band_ratio(2400.0, sr / 2.0),
        "hum_50_energy_ratio": band_ratio(47.0, 53.0),
        "hum_100_energy_ratio": band_ratio(96.0, 104.0),
        "hum_400_energy_ratio": band_ratio(390.0, 410.0),
    }


def extract_audio_feature_vector(audio_path: Path, config: AppConfig) -> dict[str, float]:
    """Extract numeric signal diagnostics for the trained tabular ensemble model."""
    audio, sr = load_audio(audio_path, config)
    clips = segment_audio(audio, config)
    if not clips:
        raise ValueError(f"Audio too short for numeric feature extraction: {audio_path}")
    return _extract_clip_feature_vector(clips[0], sr, config)


def audio_file_to_model_tensor(audio_path: Path, config: AppConfig, feature_type: str = "stft"):
    """Preprocess an audio file into a 1 x 1 x H x W PyTorch tensor."""
    import torch

    audio, _ = load_audio(audio_path, config)
    clips = segment_audio(audio, config)
    if not clips:
        raise ValueError(f"Audio is too short for inference: {audio_path}")
    spectrogram = (
        compute_mel_spectrogram(clips[0], config)
        if feature_type == "mel"
        else compute_log_power_spectrogram(clips[0], config)
    )
    image = spectrogram_to_image(spectrogram, config)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)
    return tensor


def audio_file_to_feature_array(audio_path: Path, config: AppConfig) -> np.ndarray:
    """Return handcrafted numeric features in training/inference order."""
    values = extract_audio_feature_vector(audio_path, config)
    return np.array([[float(values[name]) for name in HANDCRAFTED_FEATURES]], dtype=np.float32)
