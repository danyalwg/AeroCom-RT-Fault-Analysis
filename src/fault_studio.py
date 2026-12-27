from __future__ import annotations

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.audio_processing import load_audio, normalize_audio, safe_stem
from src.fault_metadata import write_wav_fault_metadata
from src.config import AppConfig
from src.fault_injection import FAULT_FUNCTIONS
from src.run_manager import RunContext, ensure_run_directory, save_json


LOGGER = logging.getLogger(__name__)


FAULT_LABELS: dict[str, str] = {
    "noise": "Noise",
    "clipping": "Clipping",
    "frequency_drift": "Frequency Drift",
    "fading": "Fading",
    "band_limited": "Band Limited",
    "hum_interference": "Hum Interference",
}

# Compose channel/time effects first, add receiver-side interference second, and
# clip last so later filtering or interpolation cannot erase clipped plateaus.
FAULT_APPLICATION_ORDER = (
    "frequency_drift",
    "fading",
    "band_limited",
    "noise",
    "hum_interference",
    "clipping",
)


def available_faults() -> dict[str, str]:
    """Return fault keys and display names supported by the runtime fault studio."""
    return {key: FAULT_LABELS.get(key, key.replace("_", " ").title()) for key in FAULT_FUNCTIONS}


def _fault_interval_mask(
    sample_count: int,
    sample_rate: int,
    intervals: list[tuple[int, int]],
) -> np.ndarray:
    """Build a click-free mask for disjoint synthetic-fault intervals."""

    mask = np.zeros(sample_count, dtype=np.float32)
    edge_samples = max(1, int(round(0.025 * sample_rate)))
    for start, end in intervals:
        start = int(np.clip(start, 0, sample_count))
        end = int(np.clip(end, start, sample_count))
        if end <= start:
            continue
        mask[start:end] = 1.0
        fade = min(edge_samples, max(0, (end - start) // 4))
        if fade <= 0:
            continue
        if start > 0:
            phase = np.linspace(0.0, np.pi / 2.0, fade, endpoint=False, dtype=np.float32)
            mask[start : start + fade] = np.sin(phase) ** 2
        if end < sample_count:
            phase = np.linspace(np.pi / 2.0, 0.0, fade, endpoint=False, dtype=np.float32)
            mask[end - fade : end] = np.sin(phase) ** 2
    return mask


def _compose_multiple_faults(
    audio: np.ndarray,
    sample_rate: int,
    fault_keys: list[str],
    severity: str,
    rng: np.random.Generator,
    window_seconds: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Place trained single-fault transforms in auditable recording intervals.

    The classifiers were trained on one fault per clip. Applying every transform
    serially to the full recording lets later filters erase earlier signatures.
    A multi-fault test signal therefore assigns complete model-sized windows to
    each selected fault. The signal remains one recording and contains every
    requested physical transform, while each signature remains measurable.
    """

    sample_count = int(audio.size)
    fault_count = len(fault_keys)
    window_samples = max(1, int(round(float(window_seconds) * sample_rate)))
    assignments: dict[str, list[tuple[int, int]]] = {fault: [] for fault in fault_keys}
    if sample_count >= fault_count * window_samples:
        chunks = [
            (start, min(sample_count, start + window_samples))
            for start in range(0, sample_count, window_samples)
        ]
        # Inference ignores confidently inactive regions. Balance the available
        # speech energy across faults so no class is accidentally assigned only
        # to silence while another receives every high-energy window.
        ranked_chunks = sorted(
            chunks,
            key=lambda interval: float(
                np.sqrt(
                    np.mean(
                        np.square(
                            audio[interval[0] : interval[1]].astype(np.float64)
                        )
                    )
                    + 1e-12
                )
            ),
            reverse=True,
        )
        for index, interval in enumerate(ranked_chunks):
            assignments[fault_keys[index % fault_count]].append(interval)
    else:
        # A short recording cannot provide one disjoint model-sized window per
        # selected fault. Dividing it into tiny slices created signatures that
        # the three-second classifiers were never trained to recognize. Preserve
        # the source duration and assign every fault a complete model-sized
        # interval; intervals overlap in a deterministic stagger when necessary.
        effective_window = min(sample_count, window_samples)
        maximum_start = max(0, sample_count - effective_window)
        starts = (
            np.linspace(0, maximum_start, fault_count, dtype=np.int64)
            if maximum_start > 0
            else np.zeros(fault_count, dtype=np.int64)
        )
        for index, fault in enumerate(fault_keys):
            start = int(starts[index])
            assignments[fault].append((start, min(sample_count, start + effective_window)))

    processed = audio.astype(np.float32, copy=True)
    applied: list[dict[str, Any]] = []
    for fault_key in fault_keys:
        intervals = sorted(assignments[fault_key])
        transformed_stem = audio.astype(np.float32, copy=True)
        interval_parameters: list[dict[str, Any]] = []
        for start, end in intervals:
            transformed, parameters = FAULT_FUNCTIONS[fault_key](
                audio[start:end].astype(np.float32, copy=True),
                sample_rate,
                severity,
                rng,
            )
            transformed_stem[start:end] = transformed
            interval_parameters.append(
                {
                    "start_seconds": round(start / float(sample_rate), 6),
                    "end_seconds": round(end / float(sample_rate), 6),
                    **parameters,
                }
            )
        mask = _fault_interval_mask(sample_count, sample_rate, intervals)
        processed = processed * (1.0 - mask) + transformed_stem * mask
        ranges = [
            {
                "start_seconds": round(start / float(sample_rate), 6),
                "end_seconds": round(end / float(sample_rate), 6),
            }
            for start, end in intervals
        ]
        applied.append(
            {
                "fault": fault_key,
                "label": FAULT_LABELS.get(fault_key, fault_key),
                "severity": severity,
                "intensity": severity,
                "temporal_scope": (
                    "overlapping_model_windows"
                    if sample_count < fault_count * window_samples
                    else "assigned_detection_windows"
                ),
                "coverage_fraction": float(np.mean(mask > 0.5)) if mask.size else 0.0,
                "time_ranges": ranges,
                "parameters": {
                    "interval_count": len(interval_parameters),
                    "per_interval": interval_parameters,
                },
            }
        )
    return normalize_audio(processed), applied


def _compose_simultaneous_additive_faults(
    audio: np.ndarray,
    sample_rate: int,
    fault_keys: list[str],
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Apply compatible receiver-side interference across the same recording.

    Broadband noise and coherent hum are additive faults and can physically
    coexist without one transform erasing the other. Keeping both present over
    the full recording makes the enhancement before/after contract meaningful;
    the general multi-fault path remains window-assigned for destructive or
    time-warping transforms.
    """

    processed = audio.astype(np.float32, copy=True)
    duration = round(audio.size / float(sample_rate), 6)
    applied: list[dict[str, Any]] = []
    for fault_key in fault_keys:
        processed, parameters = FAULT_FUNCTIONS[fault_key](
            processed.astype(np.float32, copy=True),
            sample_rate,
            severity,
            rng,
        )
        applied.append(
            {
                "fault": fault_key,
                "label": FAULT_LABELS.get(fault_key, fault_key),
                "severity": severity,
                "intensity": severity,
                "temporal_scope": "full_recording_simultaneous_interference",
                "coverage_fraction": 1.0,
                "time_ranges": [{"start_seconds": 0.0, "end_seconds": duration}],
                "parameters": parameters,
            }
        )
    return normalize_audio(processed), applied


def apply_faults_to_audio(
    source_path: Path,
    run: RunContext,
    config: AppConfig,
    fault_keys: list[str],
    severity: str = "medium",
) -> dict[str, Any]:
    """Load arbitrary audio, standardize it, apply selected faults, and export a WAV file."""
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Audio file not found: {source_path}")
    if not fault_keys:
        raise ValueError("Select at least one fault before exporting.")
    invalid_faults = [fault for fault in fault_keys if fault not in FAULT_FUNCTIONS]
    if invalid_faults:
        raise ValueError(f"Unsupported fault selection: {', '.join(invalid_faults)}")
    if severity not in {"low", "medium", "high"}:
        raise ValueError("Severity must be low, medium, or high.")

    audio, sr = load_audio(source_path, config)
    if audio.size == 0:
        raise ValueError(f"Audio file contains no usable samples: {source_path}")

    rng = np.random.default_rng(config.dataset.random_seed)
    requested_faults = list(dict.fromkeys(fault_keys))
    ordered_faults = sorted(
        requested_faults,
        key=lambda fault: FAULT_APPLICATION_ORDER.index(fault),
    )
    if set(ordered_faults) == {"noise", "hum_interference"}:
        processed, applied = _compose_simultaneous_additive_faults(
            audio,
            sr,
            ordered_faults,
            severity,
            rng,
        )
        composition_mode = "simultaneous_full_recording_interference"
    elif len(ordered_faults) > 1:
        processed, applied = _compose_multiple_faults(
            audio,
            sr,
            ordered_faults,
            severity,
            rng,
            config.audio.clip_duration_seconds,
        )
        composition_mode = "time_multiplexed_detection_windows"
    else:
        fault_key = ordered_faults[0]
        processed, parameters = FAULT_FUNCTIONS[fault_key](
            audio.astype(np.float32, copy=True), sr, severity, rng
        )
        processed = normalize_audio(processed, config.audio.peak_normalization)
        applied = [
            {
                "fault": fault_key,
                "label": FAULT_LABELS.get(fault_key, fault_key),
                "severity": severity,
                "intensity": severity,
                "temporal_scope": "full_recording",
                "coverage_fraction": 1.0,
                "time_ranges": [
                    {
                        "start_seconds": 0.0,
                        "end_seconds": round(processed.size / float(sr), 6),
                    }
                ],
                "parameters": parameters,
            }
        ]
        composition_mode = "single_fault_full_recording"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "+".join(requested_faults)
    export_dir = ensure_run_directory(run, Path("exports") / "fault_studio")
    output_path = export_dir / f"{safe_stem(source_path)}__{suffix}__{severity}_{timestamp}.wav"
    sf.write(str(output_path), processed, sr)

    result = {
        "artifact_kind": "fault_studio_export",
        "label_scope": "current_signal",
        "source_audio_path": str(source_path),
        "exported_audio_path": str(output_path),
        "sample_rate": sr,
        "channels": 1,
        "duration_seconds": round(processed.size / float(sr), 6),
        "standardization": {
            "mono": True,
            "sample_rate_hz": sr,
            "peak_normalization": config.audio.peak_normalization,
        },
        "intensity": severity,
        "severity": severity,
        "requested_fault_order": requested_faults,
        "effective_fault_order": ordered_faults,
        "fault_composition_mode": composition_mode,
        "composition_note": (
            "Broadband noise and hum are compatible additive receiver-side faults, so this pair is "
            "applied simultaneously across the full recording for a measurable enhancement A/B test."
            if composition_mode == "simultaneous_full_recording_interference"
            else (
                "Single-fault exports use the exact full-recording transformation used for training."
                if composition_mode == "single_fault_full_recording"
                else (
                    "Each selected fault receives a complete model-sized region. Regions are "
                    "energy-balanced and disjoint when duration permits, or deterministically "
                    "overlapped for short recordings so no fault is reduced to an unrecognizable slice."
                )
            )
        ),
        "applied_faults": applied,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    sidecar_path = output_path.with_suffix(".faults.json")
    result["sidecar_metadata_path"] = str(sidecar_path)
    sidecar_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    write_wav_fault_metadata(output_path, result)
    save_json(run, result, f"reports/fault_studio_{safe_stem(source_path)}_{timestamp}.json")
    LOGGER.info("Fault studio exported %s", output_path)
    return result
