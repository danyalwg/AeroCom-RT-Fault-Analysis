from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


CLASS_LABELS: tuple[str, ...] = (
    "healthy",
    "noise",
    "clipping",
    "frequency_drift",
    "fading",
    "band_limited",
    "hum_interference",
)

PSD_DISPLAY_MAX_HZ = 4500.0
REFERENCE_VALIDATION_MAX_HZ = 8000.0
REFERENCE_SPEECH_BAND_MAX_HZ = 3400.0
REFERENCE_OUT_OF_BAND_START_HZ = 4000.0


@dataclass(frozen=True)
class AudioSettings:
    """Audio preparation settings."""

    sample_rate: int = 8000
    mono: bool = True
    clip_duration_seconds: float = 3.0
    overlap_seconds: float = 0.0
    peak_normalization: float = 0.98
    minimum_clip_seconds: float = 0.5


@dataclass(frozen=True)
class FeatureSettings:
    """Spectrogram and feature extraction settings."""

    n_fft: int = 512
    hop_length: int = 128
    window: str = "hamming"
    image_size: tuple[int, int] = (224, 224)
    preview_dpi: int = 120
    mel_bins: int = 96
    mel_min_hz: float = 80.0
    mel_max_hz: float = 3800.0


@dataclass(frozen=True)
class TrainingSettings:
    """Model training settings."""

    train_split: float = 0.70
    validation_split: float = 0.15
    test_split: float = 0.15
    batch_size: int = 32
    epochs: int = 150
    learning_rate: float = 0.001
    early_stopping_patience: int = 50
    weight_decay: float = 0.0001
    num_workers: int = 0
    default_model_name: str = "aerocom_resnet"
    use_ensemble: bool = True
    stft_weight: float = 0.50
    mel_weight: float = 0.30
    feature_weight: float = 0.20
    low_confidence_threshold: float = 0.45
    disagreement_threshold: float = 0.35
    min_delta: float = 0.0005
    gradient_clip_norm: float = 1.0
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    target_accuracy: float = 0.90


@dataclass(frozen=True)
class DatasetSettings:
    """Dataset discovery and synthetic generation settings."""

    dataset_name: str = "ZCU_CZ_ATC"
    audio_extensions: tuple[str, ...] = (".wav", ".flac", ".mp3", ".aiff", ".aif")
    compressed_extensions: tuple[str, ...] = (".rar", ".zip", ".7z", ".tar", ".gz")
    random_seed: int = 42
    max_source_files_for_preparation: int | None = None
    max_healthy_clips: int | None = 2000
    max_clips_per_class: int = 2000
    fault_severities: tuple[str, ...] = ("low", "medium", "high")


@dataclass(frozen=True)
class GuiSettings:
    """Desktop GUI settings."""

    app_title: str = "AeroCom Fault Detector"
    subtitle: str = "AI-Based Aeronautical Voice Fault Detection"
    width: int = 1280
    height: int = 820
    theme_name: str = "dark-diagnostic"


@dataclass(frozen=True)
class AppConfig:
    """Top-level project configuration."""

    project_root: Path
    data_root: Path
    dataset_source_path: Path
    dataset_path: Path
    runs_path: Path
    class_labels: tuple[str, ...]
    audio: AudioSettings
    features: FeatureSettings
    training: TrainingSettings
    dataset: DatasetSettings
    gui: GuiSettings

    @classmethod
    def default(cls, project_root: Path | None = None) -> "AppConfig":
        """Build default configuration for the current project root."""
        root = project_root or Path(__file__).resolve().parents[1]
        data_root = root / "data"
        dataset_settings = DatasetSettings()
        return cls(
            project_root=root,
            data_root=data_root,
            dataset_source_path=root / dataset_settings.dataset_name,
            dataset_path=data_root / "datasets" / dataset_settings.dataset_name,
            runs_path=root / "runs",
            class_labels=CLASS_LABELS,
            audio=AudioSettings(),
            features=FeatureSettings(),
            training=TrainingSettings(),
            dataset=dataset_settings,
            gui=GuiSettings(),
        )

    def to_serializable_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation of the configuration."""
        values = asdict(self)
        for key in ("project_root", "data_root", "dataset_source_path", "dataset_path", "runs_path"):
            values[key] = str(values[key])
        return values


def load_config(
    project_root: Path | None = None,
    epochs: int | None = None,
    max_clips_per_class: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    early_stopping_patience: int | None = None,
    weight_decay: float | None = None,
    model_name: str | None = None,
    use_ensemble: bool | None = None,
    min_delta: float | None = None,
    gradient_clip_norm: float | None = None,
    scheduler_patience: int | None = None,
    scheduler_factor: float | None = None,
    target_accuracy: float | None = None,
    max_source_files: int | None = None,
    max_healthy_clips: int | None = None,
) -> AppConfig:
    """Load default configuration with optional CLI overrides."""
    config = AppConfig.default(project_root)
    training_overrides: dict[str, Any] = {}
    if epochs is not None:
        training_overrides["epochs"] = epochs
    if batch_size is not None:
        training_overrides["batch_size"] = batch_size
    if learning_rate is not None:
        training_overrides["learning_rate"] = learning_rate
    if early_stopping_patience is not None:
        training_overrides["early_stopping_patience"] = early_stopping_patience
    if weight_decay is not None:
        training_overrides["weight_decay"] = weight_decay
    if model_name is not None:
        training_overrides["default_model_name"] = model_name
    if use_ensemble is not None:
        training_overrides["use_ensemble"] = use_ensemble
    if min_delta is not None:
        training_overrides["min_delta"] = min_delta
    if gradient_clip_norm is not None:
        training_overrides["gradient_clip_norm"] = gradient_clip_norm
    if scheduler_patience is not None:
        training_overrides["scheduler_patience"] = scheduler_patience
    if scheduler_factor is not None:
        training_overrides["scheduler_factor"] = scheduler_factor
    if target_accuracy is not None:
        training_overrides["target_accuracy"] = target_accuracy
    if training_overrides:
        config = replace(config, training=replace(config.training, **training_overrides))
    dataset_overrides: dict[str, Any] = {}
    if max_clips_per_class is not None:
        dataset_overrides["max_clips_per_class"] = max_clips_per_class
        dataset_overrides["max_healthy_clips"] = max_clips_per_class
    if max_source_files is not None:
        dataset_overrides["max_source_files_for_preparation"] = max_source_files
    if max_healthy_clips is not None:
        dataset_overrides["max_healthy_clips"] = max_healthy_clips
    if dataset_overrides:
        config = replace(config, dataset=replace(config.dataset, **dataset_overrides))
    return config


def ensure_reproducibility(seed: int) -> None:
    """Set deterministic seeds for supported libraries."""
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


if __name__ == "__main__":
    import json

    config = load_config()
    print(json.dumps(config.to_serializable_dict(), indent=2))
