from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.dsp_engine.acceptance import AcceptanceThresholds


@dataclass(frozen=True)
class AudioSettings:
    """Operational enhancement/evidence branch uses a 16 kHz analysis master."""

    analysis_sample_rate: int = 16000
    wada_sample_rate: int = 8000
    peak_limit: float = 0.985
    supported_extensions: tuple[str, ...] = (
        ".wav",
        ".flac",
        ".mp3",
        ".aiff",
        ".aif",
        ".ogg",
        ".m4a",
        ".aac",
    )
    minimum_duration_seconds: float = 0.75
    long_audio_block_seconds: float = 30.0
    crossfade_seconds: float = 0.08


@dataclass(frozen=True)
class SpectralSettings:
    n_fft: int = 512
    hop_length: int = 128
    window: str = "hann"
    welch_nperseg: int = 8192
    psd_block_seconds: float = 20.0
    psd_max_blocks: int = 12
    frame_ms: float = 32.0
    frame_hop_ms: float = 16.0
    max_track_points: int = 12000
    max_diagnostic_waveform_points: int = 100000


@dataclass(frozen=True)
class EnhancementSettings:
    noise_reduction_enabled: bool = True
    hum_reduction_enabled: bool = True
    # auto prefers OM-LSA, with spectral subtraction retained as a client/research baseline.
    noise_method: str = "auto"  # auto | omlsa | spectral_subtraction | wiener | neural_* | off
    noise_strength: int = 70
    spectral_floor_db: float = -26.0
    noise_smoothing: float = 0.82
    minimum_statistics_seconds: float = 1.5
    decision_directed_alpha: float = 0.96
    speech_absence_gain_db: float = -22.0
    hum_mode: str = "auto"  # auto | 50 | 60 | off
    hum_prominence_db: float = 6.0
    hum_tracking_block_seconds: float = 1.0
    hum_tracking_hop_seconds: float = 0.5
    hum_search_half_width_hz: float = 3.0
    max_hum_hz: float = 800.0
    # Narrowband ATC speech is not studio audio. A 28 dB trigger caused clean,
    # low-noise radio recordings to be processed unnecessarily; moderate/high
    # evidence and spectral-flatness gates below still catch noisy exceptions.
    auto_noise_snr_threshold_db: float = 18.0


@dataclass(frozen=True)
class MetricSettings:
    enable_nisqa: bool = True
    enable_dnsmos: bool = True
    quality_segment_seconds: float = 5.0
    quality_segment_count: int = 4
    max_quality_audio_seconds: float = 20.0


@dataclass(frozen=True)
class FaultEvidenceSettings:
    clipping_near_peak_fraction: float = 0.995
    clipping_flat_delta: float = 2e-4
    clipping_frame_ms: float = 20.0
    bandwidth_energy_fraction: float = 0.98
    fading_frame_ms: float = 50.0
    fading_hop_ms: float = 25.0
    fading_dropout_db: float = 10.0
    frequency_track_block_seconds: float = 1.0
    frequency_track_hop_seconds: float = 0.5
    frequency_track_min_prominence_db: float = 18.0
    frequency_track_min_coverage: float = 0.70
    speech_fallback_max_seconds: float = 24.0
    bandwidth_expected_upper_hz: float = 3400.0


@dataclass(frozen=True)
class GuiSettings:
    app_title: str = "AeroCom Enhancement & Evidence Module"
    subtitle: str = "Standalone noise/hum enhancement, quality validation and independent DSP evidence"
    width: int = 1580
    height: int = 940
    minimum_width: int = 1180
    minimum_height: int = 760


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    runs_path: Path
    data_path: Path
    audio: AudioSettings
    spectral: SpectralSettings
    enhancement: EnhancementSettings
    metrics: MetricSettings
    fault_evidence: FaultEvidenceSettings
    acceptance: AcceptanceThresholds
    gui: GuiSettings

    @classmethod
    def default(cls, project_root: Path | None = None) -> "AppConfig":
        root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        return cls(
            project_root=root,
            runs_path=root / "runs",
            data_path=root / "data",
            audio=AudioSettings(),
            spectral=SpectralSettings(),
            enhancement=EnhancementSettings(),
            metrics=MetricSettings(),
            fault_evidence=FaultEvidenceSettings(),
            acceptance=AcceptanceThresholds(),
            gui=GuiSettings(),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("project_root", "runs_path", "data_path"):
            data[key] = str(data[key])
        return data


def load_config(project_root: Path | None = None) -> AppConfig:
    return AppConfig.default(project_root)


def _cli() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Print the resolved AeroCom configuration as JSON."
    )
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(load_config(args.project_root).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

