from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

_logical_cpu_count = os.cpu_count() or 1
_existing_loky_cap = int(os.environ.get("LOKY_MAX_CPU_COUNT", "0") or 0)
if _existing_loky_cap <= 0 or _existing_loky_cap >= _logical_cpu_count:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(max(_logical_cpu_count - 1, 1))
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
    category=UserWarning,
)

import joblib
import numpy as np
import soundfile as sf
import torch
from scipy import signal

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, PSD_DISPLAY_MAX_HZ, load_config
from src.audio_processing import activity_trim_audio, load_audio, safe_stem
from src.dsp_service import analyze_audio_dsp
from src.enhanced_features import audio_file_to_named_feature_array
from src.fault_metadata import read_wav_fault_metadata
from src.features import audio_file_to_feature_array, audio_file_to_model_tensor
from src.fusion import (
    FAULTS as FUSION_FAULTS,
    _window_fault_burden,
    extract_dsp_support,
    fuse_segments,
    reconcile_composition_with_reported_faults,
)
from src.hybrid_classifier_runtime import load_hybrid_classifier_suite
from src.model import load_checkpoint
from src.run_manager import RunContext, create_run_context, ensure_run_directory, save_csv, save_json, setup_logging


LOGGER = logging.getLogger(__name__)

_MANIFEST_CACHE: dict[Path, dict[str, Any]] = {}
_TORCH_MODEL_CACHE: dict[tuple[Path, str], tuple[torch.nn.Module, dict[str, Any]]] = {}
_JOBLIB_CACHE: dict[Path, Any] = {}
_JOBLIB_COMPATIBILITY_WARNINGS: dict[Path, list[str]] = {}


RECOMMENDED_ACTIONS = {
    "healthy": "Communication appears acceptable.",
    "noise": "Check RF noise, squelch settings, or environmental interference.",
    "clipping": "Check microphone gain, audio chain saturation, or overmodulation.",
    "frequency_drift": "Inspect oscillator stability, tuning, or receiver calibration.",
    "fading": "Check antenna path, signal obstruction, or propagation instability.",
    "band_limited": "Check filters, codec bandwidth, or radio audio path.",
    "hum_interference": "Check grounding, power supply hum, or tonal interference source.",
}

WARNING_LEVELS = {
    "healthy": "normal",
    "noise": "caution",
    "clipping": "warning",
    "frequency_drift": "warning",
    "fading": "caution",
    "band_limited": "caution",
    "hum_interference": "warning",
}


def _load_manifest_cached(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    cached = _MANIFEST_CACHE.get(resolved)
    if cached is None:
        cached = json.loads(resolved.read_text(encoding="utf-8-sig"))
        _MANIFEST_CACHE[resolved] = cached
    return cached


def _load_torch_checkpoint_cached(
    path: Path,
    config: AppConfig,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    resolved = path.resolve()
    key = (resolved, str(device))
    cached = _TORCH_MODEL_CACHE.get(key)
    if cached is None:
        model, checkpoint = load_checkpoint(resolved, config, map_location=device)
        model.to(device)
        model.eval()
        cached = (model, checkpoint)
        _TORCH_MODEL_CACHE[key] = cached
    return cached


def _joblib_load_cached(path: Path) -> Any:
    resolved = path.resolve()
    cached = _JOBLIB_CACHE.get(resolved)
    if cached is None:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            cached = joblib.load(resolved)
        compatibility = [
            str(item.message)
            for item in captured
            if "version" in str(item.message).lower()
        ]
        if compatibility:
            _JOBLIB_COMPATIBILITY_WARNINGS[resolved] = compatibility
            LOGGER.warning(
                "Model runtime compatibility warning for %s. Install the pinned requirements before reporting results.",
                resolved.name,
            )
        _JOBLIB_CACHE[resolved] = cached
    return cached


def _evaluation_labels_from_metadata(audio_path: Path, class_labels: tuple[str, ...]) -> list[str]:
    """Read the generated-reference labels carried by Fault Studio exports."""
    known = set(class_labels) - {"healthy"}

    def current_faults(payload: Any) -> list[str]:
        if not isinstance(payload, dict):
            return []
        artifact_kind = str(payload.get("artifact_kind", "")).strip().lower()
        label_scope = str(payload.get("label_scope", "")).strip().lower()
        if artifact_kind in {"enhanced_output", "analysis_output"} or label_scope == "source_lineage":
            return []
        faults: list[str] = []
        for item in payload.get("applied_faults", payload.get("faults", [])):
            fault = str(item.get("fault", "")) if isinstance(item, dict) else str(item)
            if fault in known and fault not in faults:
                faults.append(fault)
        return faults

    for sidecar in (audio_path.with_suffix(".faults.json"), audio_path.with_suffix(".json")):
        if not sidecar.exists():
            continue
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        sidecar_faults = current_faults(payload)
        if sidecar_faults:
            return sidecar_faults

    embedded_payload = read_wav_fault_metadata(audio_path)
    if embedded_payload:
        embedded_faults = current_faults(embedded_payload)
        if embedded_faults:
            return embedded_faults
    return []


def _controlled_fault_audit(
    expected_faults: list[str], fusion: dict[str, Any]
) -> dict[str, Any]:
    """Compare controlled Fault Studio labels with measured output.

    This is an evaluation record only. It never changes source scores,
    thresholds, occupancies, composition, or reporting decisions.
    """

    expected = list(dict.fromkeys(str(label) for label in expected_faults if label in FUSION_FAULTS))
    detected = [
        str(label)
        for label in fusion.get("detected_faults", []) or []
        if str(label) in FUSION_FAULTS
    ]
    scores = fusion.get("scores", {}) if isinstance(fusion.get("scores"), dict) else {}
    thresholds = fusion.get("thresholds", {}) if isinstance(fusion.get("thresholds"), dict) else {}
    occupancy = (
        fusion.get("temporal_occupancy", {})
        if isinstance(fusion.get("temporal_occupancy"), dict)
        else {}
    )
    per_fault: dict[str, dict[str, Any]] = {}
    for label in expected:
        item = occupancy.get(label, {}) if isinstance(occupancy.get(label), dict) else {}
        per_fault[label] = {
            "detected": label in detected,
            "support": float(scores.get(label, 0.0) or 0.0),
            "reporting_threshold": float(thresholds.get(label, 0.0) or 0.0),
            "measured_occupancy": float(item.get("value", 0.0) or 0.0),
            "occupancy_source": str(item.get("selected_source", "")),
        }
    matched = [label for label in expected if label in detected]
    missed = [label for label in expected if label not in detected]
    unexpected = [label for label in detected if label not in expected]
    return {
        "available": bool(expected),
        "expected_faults": expected,
        "detected_expected_faults": matched,
        "missed_expected_faults": missed,
        "unexpected_detected_faults": unexpected,
        "expected_fault_recall": len(matched) / len(expected) if expected else None,
        "per_fault": per_fault,
        "used_for_inference": False,
        "interpretation": (
            "Controlled labels are compared with measured results after inference. "
            "A missing class remains an explicit miss; reference metadata never boosts a score."
        ),
    }


def _fault_artifact_metadata(audio_path: Path) -> dict[str, Any]:
    """Return explicit artifact metadata, preferring the adjacent sidecar."""

    for sidecar in (audio_path.with_suffix(".faults.json"), audio_path.with_suffix(".json")):
        if not sidecar.exists():
            continue
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("artifact_kind"):
            return payload
    payload = read_wav_fault_metadata(audio_path)
    return payload if isinstance(payload, dict) else {}


def _controlled_reference_composition(
    payload: dict[str, Any], duration_seconds: float
) -> dict[str, float]:
    """Resolve overlapping controlled ranges into one auditable 100% allocation.

    At an instant containing multiple injected faults, that instant is divided
    equally between the active labels. This is an allocation of known controlled
    coverage, not a model probability and not independent multi-label occupancy.
    """

    duration = max(0.0, float(duration_seconds))
    intervals: dict[str, list[tuple[float, float]]] = {}
    for item in payload.get("applied_faults", []) or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("fault", ""))
        if label not in FUSION_FAULTS:
            continue
        ranges = []
        for time_range in item.get("time_ranges", []) or []:
            if not isinstance(time_range, dict):
                continue
            start = float(np.clip(float(time_range.get("start_seconds", 0.0) or 0.0), 0.0, duration))
            end = float(np.clip(float(time_range.get("end_seconds", duration) or duration), start, duration))
            if end > start:
                ranges.append((start, end))
        if not ranges and duration > 0.0:
            coverage = float(np.clip(float(item.get("coverage_fraction", 0.0) or 0.0), 0.0, 1.0))
            if coverage > 0.0:
                ranges.append((0.0, duration * coverage))
        if ranges:
            intervals.setdefault(label, []).extend(ranges)
    if duration <= 0.0 or not intervals:
        return {}

    boundaries = {0.0, duration}
    for ranges in intervals.values():
        for start, end in ranges:
            boundaries.update((start, end))
    ordered = sorted(boundaries)
    totals = {"healthy": 0.0, **{label: 0.0 for label in FUSION_FAULTS}}
    for start, end in zip(ordered, ordered[1:]):
        if end <= start:
            continue
        midpoint = (start + end) / 2.0
        active = [
            label
            for label, ranges in intervals.items()
            if any(range_start <= midpoint < range_end for range_start, range_end in ranges)
        ]
        span = end - start
        if not active:
            totals["healthy"] += span
            continue
        share = span / len(active)
        for label in active:
            totals[label] += share
    total = sum(totals.values())
    return {
        label: float(value / total)
        for label, value in totals.items()
        if total > 0.0 and value / total > 0.0005
    }


def _controlled_signal_composition(
    audio_path: Path,
    artifact_kind: str,
    duration_seconds: float,
    fusion: dict[str, Any],
) -> dict[str, Any]:
    """Describe controlled current-signal coverage without changing inference."""

    metadata = _fault_artifact_metadata(audio_path)
    if artifact_kind == "fault_studio_export":
        composition = _controlled_reference_composition(metadata, duration_seconds)
        if not composition:
            return {"available": False}
        return {
            "available": True,
            "mode": "controlled_injection_coverage",
            "title": "Controlled Fault Composition",
            "composition": composition,
            "method": (
                "Fault Studio time ranges are allocated across the full recording; overlapping "
                "controlled faults share the same interval equally so the display totals 100%."
            ),
            "used_for_inference": False,
        }

    if artifact_kind != "enhanced_output":
        return {"available": False}
    lineage = metadata.get("source_fault_lineage", {})
    if not isinstance(lineage, dict):
        return {"available": False}
    baseline = _controlled_reference_composition(lineage, duration_seconds)
    if not baseline:
        return {"available": False}

    residual_audit = fusion.get("enhancement_residual_assessment", {})
    fault_audit = residual_audit.get("faults", {}) if isinstance(residual_audit, dict) else {}
    residual = dict(baseline)
    transferred_to_healthy = 0.0
    reductions: dict[str, dict[str, float]] = {}
    for label in ("noise", "hum_interference"):
        item = fault_audit.get(label, {}) if isinstance(fault_audit, dict) else {}
        before = item.get("physical_before_support") if isinstance(item, dict) else None
        after = item.get("physical_after_support") if isinstance(item, dict) else None
        if not bool(item.get("applied", False)) or not isinstance(before, (int, float)) or not isinstance(after, (int, float)):
            continue
        ratio = float(np.clip(float(after) / max(float(before), 1e-9), 0.0, 1.0))
        original_share = float(residual.get(label, 0.0))
        remaining_share = original_share * ratio
        residual[label] = remaining_share
        transferred_to_healthy += original_share - remaining_share
        reductions[label] = {
            "before_support": float(before),
            "after_support": float(after),
            "remaining_fraction": ratio,
        }
    if not reductions:
        return {"available": False}
    residual["healthy"] = float(residual.get("healthy", 0.0)) + transferred_to_healthy
    total = sum(max(0.0, float(value)) for value in residual.values())
    composition = {
        label: max(0.0, float(value)) / total
        for label, value in residual.items()
        if total > 0.0 and max(0.0, float(value)) / total > 0.0005
    }
    return {
        "available": True,
        "mode": "measured_enhancement_residual_coverage",
        "title": "Residual Fault Composition",
        "composition": composition,
        "reductions": reductions,
        "method": (
            "Known source coverage is reduced only for targeted Noise/Hum classes that pass the "
            "accepted synchronized physical before/after reduction audit; removed share transfers to Healthy."
        ),
        "used_for_inference": False,
    }


def _audio_artifact_kind(audio_path: Path) -> str:
    """Return the explicit current-signal artifact type; never infer it from a filename."""
    payload = read_wav_fault_metadata(audio_path)
    if not isinstance(payload, dict):
        return "source_audio"
    return str(payload.get("artifact_kind", "source_audio")).strip().lower() or "source_audio"


def _score_between(value: float, weak: float, strong: float, reverse: bool = False) -> float:
    """Map a metric into 0..1 where strong means confident evidence."""
    if reverse:
        value = weak - (value - strong)
        weak, strong = weak, strong
    if strong == weak:
        return 0.0
    score = (float(value) - weak) / (strong - weak)
    return float(np.clip(score, 0.0, 1.0))


def _frame_rms(audio: np.ndarray, sr: int, frame_seconds: float = 0.05, hop_seconds: float = 0.025) -> np.ndarray:
    frame = max(1, int(round(frame_seconds * sr)))
    hop = max(1, int(round(hop_seconds * sr)))
    if audio.size < frame:
        return np.array([float(np.sqrt(np.mean(audio**2) + 1e-12))], dtype=np.float32)
    return np.array(
        [
            float(np.sqrt(np.mean(audio[start : start + frame] ** 2) + 1e-12))
            for start in range(0, audio.size - frame + 1, hop)
        ],
        dtype=np.float32,
    )


def _welch_psd(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(max(256, sr // 2), max(256, audio.size))
    if audio.size < nperseg:
        padded = np.pad(audio, (0, nperseg - audio.size))
    else:
        padded = audio
    freqs, psd = signal.welch(padded, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    psd = np.maximum(np.asarray(psd, dtype=np.float64), 1e-18)
    return np.asarray(freqs, dtype=np.float64), psd


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 0.0
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    return float(integrate(psd[mask], freqs[mask]))


def _signal_fault_evidence(audio: np.ndarray, sr: int, class_labels: tuple[str, ...]) -> list[dict[str, Any]]:
    """Detect simultaneous faults using transparent DSP evidence without retraining the model."""
    fault_labels = set(class_labels) - {"healthy"}
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float32))
    if audio.size == 0:
        return []

    eps = 1e-12
    abs_audio = np.abs(audio)
    peak = float(np.max(abs_audio)) + eps
    rms = float(np.sqrt(np.mean(audio**2) + eps))
    crest_factor = peak / max(rms, eps)
    near_peak_ratio = float(np.mean(abs_audio >= peak * 0.985))
    high_amp_ratio = float(np.mean(abs_audio >= peak * 0.94))
    clipping_level = min(peak * 0.992, 0.972)
    clipping_mask = abs_audio >= clipping_level
    if np.any(clipping_mask):
        derivative = np.abs(np.diff(audio, prepend=audio[:1]))
        flat_peak_ratio = float(np.mean(clipping_mask & (derivative <= 1e-4)))
        peak_runs: list[int] = []
        run_length = 0
        for is_peak in clipping_mask:
            if bool(is_peak):
                run_length += 1
            elif run_length:
                peak_runs.append(run_length)
                run_length = 0
        if run_length:
            peak_runs.append(run_length)
        max_peak_run = int(max(peak_runs or [0]))
    else:
        flat_peak_ratio = 0.0
        max_peak_run = 0

    frame_energy = _frame_rms(audio, sr)
    energy_median = float(np.median(frame_energy) + eps)
    envelope_cv = float(np.std(frame_energy) / energy_median)
    dropout_ratio = float(np.mean(frame_energy < energy_median * 0.35))
    energy_q75 = float(np.quantile(frame_energy, 0.75) + eps)
    energy_q95 = float(np.quantile(frame_energy, 0.95) + eps)
    active_floor = max(energy_median * 1.25, energy_q75 * 0.45, energy_q95 * 0.02)
    active_energy = frame_energy[frame_energy > active_floor]
    if active_energy.size:
        active_median = float(np.median(active_energy) + eps)
        active_envelope_cv = float(np.std(active_energy) / (np.mean(active_energy) + eps))
        active_dropout_ratio = float(np.mean(active_energy < active_median * 0.45))
    else:
        active_envelope_cv = 0.0
        active_dropout_ratio = 0.0

    freqs, psd = _welch_psd(audio, sr)
    total_power = _band_power(freqs, psd, 20.0, min(sr / 2.0, 3900.0)) + eps
    speech_power = _band_power(freqs, psd, 120.0, min(sr / 2.0, 3800.0)) + eps
    high_power = _band_power(freqs, psd, 2500.0, min(sr / 2.0, 3800.0))
    very_high_power = _band_power(freqs, psd, 3200.0, min(sr / 2.0, 3900.0))
    low_speech_power = _band_power(freqs, psd, 120.0, 350.0)
    high_ratio = high_power / speech_power
    very_high_ratio = very_high_power / speech_power
    low_ratio = low_speech_power / speech_power

    spectral_flatness = float(np.exp(np.mean(np.log(psd))) / (np.mean(psd) + eps))
    centroid = float(np.sum(freqs * psd) / (np.sum(psd) + eps))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / (np.sum(psd) + eps)))

    frame_len = max(256, min(1024, audio.size))
    hop = max(128, frame_len // 2)
    centroids: list[float] = []
    for start in range(0, max(1, audio.size - frame_len + 1), hop):
        frame = audio[start : start + frame_len]
        if frame.size < frame_len:
            frame = np.pad(frame, (0, frame_len - frame.size))
        frame_freqs, frame_psd = _welch_psd(frame, sr)
        centroids.append(float(np.sum(frame_freqs * frame_psd) / (np.sum(frame_psd) + eps)))
    centroid_cv = float(np.std(centroids) / (np.mean(centroids) + eps)) if centroids else 0.0

    hum_power = 0.0
    hum_details: dict[str, float] = {}
    low_hum_power = 0.0
    for tone in (50.0, 60.0, 100.0, 120.0, 400.0):
        tone_power = _band_power(freqs, psd, max(0.0, tone - 4.0), tone + 4.0)
        hum_details[f"{int(tone)}hz_ratio"] = tone_power / total_power
        hum_power += tone_power
        if tone <= 120.0:
            low_hum_power += tone_power
    hum_ratio = hum_power / total_power
    low_hum_ratio = low_hum_power / total_power
    hum_400_ratio = hum_details.get("400hz_ratio", 0.0)

    zcr = float(np.mean(np.abs(np.diff(np.signbit(audio)).astype(np.float32)))) if audio.size > 1 else 0.0

    raw_scores = {
        "clipping": max(
            _score_between(near_peak_ratio, 0.01500, 0.04500),
            _score_between(high_amp_ratio, 0.03000, 0.08000),
            _score_between(flat_peak_ratio, 0.00200, 0.01200),
            _score_between(max_peak_run, 12.0, 36.0),
        )
        * (1.0 if crest_factor < 9.0 else 0.40),
        "noise": (
            0.50 * _score_between(zcr, 0.220, 0.360)
            + 0.30 * _score_between(spectral_flatness, 0.160, 0.300)
            + 0.20 * _score_between(very_high_ratio, 0.008, 0.020)
        ),
        "fading": max(
            _score_between(active_envelope_cv, 0.70, 1.20),
            _score_between(active_dropout_ratio, 0.18, 0.35),
        ),
        "band_limited": max(
            _score_between(0.0015 - high_ratio, 0.0, 0.0015),
            _score_between(0.00010 - very_high_ratio, 0.0, 0.00010),
            _score_between(430.0 - bandwidth, 0.0, 130.0),
        )
        * (0.75 + 0.25 * _score_between(low_ratio, 0.015, 0.100)),
        "hum_interference": max(
            _score_between(low_hum_ratio, 0.030, 0.150),
            _score_between(hum_400_ratio, 0.060, 0.150),
        ),
        "frequency_drift": (
            0.70 * _score_between(centroid_cv, 0.65, 1.10)
            + 0.30 * _score_between(abs(high_ratio - 0.012), 0.006, 0.014)
        ),
    }
    thresholds = {
        "noise": 0.58,
        "clipping": 0.28,
        "frequency_drift": 0.34,
        "fading": 0.78,
        "band_limited": 0.70,
        "hum_interference": 0.50,
    }
    metric_map = {
        "noise": {
            "spectral_flatness": spectral_flatness,
            "very_high_frequency_ratio": very_high_ratio,
            "zero_crossing_rate": zcr,
        },
        "clipping": {
            "near_peak_ratio": near_peak_ratio,
            "high_amplitude_ratio": high_amp_ratio,
            "flat_peak_ratio": flat_peak_ratio,
            "max_peak_run_samples": max_peak_run,
            "crest_factor": crest_factor,
        },
        "frequency_drift": {
            "spectral_centroid_cv": centroid_cv,
            "envelope_cv": envelope_cv,
            "high_frequency_ratio": high_ratio,
        },
        "fading": {
            "envelope_cv": envelope_cv,
            "dropout_frame_ratio": dropout_ratio,
            "active_envelope_cv": active_envelope_cv,
            "active_dropout_ratio": active_dropout_ratio,
        },
        "band_limited": {
            "high_frequency_ratio": high_ratio,
            "very_high_frequency_ratio": very_high_ratio,
            "spectral_bandwidth_hz": bandwidth,
        },
        "hum_interference": {
            "hum_tone_ratio": hum_ratio,
            "low_hum_tone_ratio": low_hum_ratio,
            **hum_details,
        },
    }
    detection_gates = {
        "noise": zcr >= 0.28 and (spectral_flatness >= 0.18 or very_high_ratio >= 0.010),
        "clipping": (
            (near_peak_ratio >= 0.01800 or high_amp_ratio >= 0.04000 or flat_peak_ratio >= 0.00300 or max_peak_run >= 16)
            and crest_factor <= 9.0
        ),
        "frequency_drift": (centroid_cv >= 0.85 and envelope_cv <= 1.25) or centroid_cv >= 1.05,
        "fading": active_dropout_ratio >= 0.22 or active_envelope_cv >= 0.95,
        "band_limited": high_ratio <= 0.0010 and very_high_ratio <= 0.00010 and bandwidth <= 460.0,
        "hum_interference": low_hum_ratio >= 0.045 or hum_400_ratio >= 0.080,
    }
    research_basis = {
        "noise": ["minimum-statistics SNR", "spectral flatness", "zero-crossing noise cues"],
        "clipping": ["waveform peak occupancy", "flat-peak plateau detection", "crest factor"],
        "frequency_drift": ["spectral-centroid stability", "frame-wise spectral anchor variation"],
        "fading": ["short-time RMS envelope variation", "dropout-frame ratio"],
        "band_limited": ["speech-band energy ratio", "spectral bandwidth"],
        "hum_interference": ["Welch PSD tonal-family evidence", "50/60/100/120/400 Hz narrowband ratios"],
    }
    component_map = {
        "noise": [
            {"name": "zero crossing rate", "value": zcr, "support": _score_between(zcr, 0.220, 0.360), "weight": 0.50},
            {"name": "spectral flatness", "value": spectral_flatness, "support": _score_between(spectral_flatness, 0.160, 0.300), "weight": 0.30},
            {"name": "very high frequency ratio", "value": very_high_ratio, "support": _score_between(very_high_ratio, 0.008, 0.020), "weight": 0.20},
        ],
        "clipping": [
            {"name": "near peak ratio", "value": near_peak_ratio, "support": _score_between(near_peak_ratio, 0.01500, 0.04500), "weight": 0.25},
            {"name": "high amplitude ratio", "value": high_amp_ratio, "support": _score_between(high_amp_ratio, 0.03000, 0.08000), "weight": 0.25},
            {"name": "flat peak ratio", "value": flat_peak_ratio, "support": _score_between(flat_peak_ratio, 0.00200, 0.01200), "weight": 0.25},
            {"name": "max peak run", "value": float(max_peak_run), "support": _score_between(max_peak_run, 12.0, 36.0), "weight": 0.25},
        ],
        "frequency_drift": [
            {"name": "spectral centroid CV", "value": centroid_cv, "support": _score_between(centroid_cv, 0.65, 1.10), "weight": 0.70},
            {"name": "high-band deviation", "value": abs(high_ratio - 0.012), "support": _score_between(abs(high_ratio - 0.012), 0.006, 0.014), "weight": 0.30},
        ],
        "fading": [
            {"name": "active envelope CV", "value": active_envelope_cv, "support": _score_between(active_envelope_cv, 0.70, 1.20), "weight": 0.50},
            {"name": "active dropout ratio", "value": active_dropout_ratio, "support": _score_between(active_dropout_ratio, 0.18, 0.35), "weight": 0.50},
        ],
        "band_limited": [
            {"name": "low high-frequency ratio", "value": high_ratio, "support": _score_between(0.0015 - high_ratio, 0.0, 0.0015), "weight": 0.34},
            {"name": "low very-high-frequency ratio", "value": very_high_ratio, "support": _score_between(0.00010 - very_high_ratio, 0.0, 0.00010), "weight": 0.33},
            {"name": "reduced spectral bandwidth", "value": bandwidth, "support": _score_between(430.0 - bandwidth, 0.0, 130.0), "weight": 0.33},
        ],
        "hum_interference": [
            {"name": "low hum tone ratio", "value": low_hum_ratio, "support": _score_between(low_hum_ratio, 0.030, 0.150), "weight": 0.60},
            {"name": "400 Hz tone ratio", "value": hum_400_ratio, "support": _score_between(hum_400_ratio, 0.060, 0.150), "weight": 0.40},
        ],
    }

    evidence: list[dict[str, Any]] = []
    for label, score in raw_scores.items():
        if label not in fault_labels:
            continue
        score = float(np.clip(score, 0.0, 1.0))
        evidence.append(
            {
                "class_name": label,
                "source": "signal_detector",
                "score": score,
                "threshold": thresholds[label],
                "detected": bool(score >= thresholds[label] and detection_gates[label]),
                "gate_passed": bool(detection_gates[label]),
                "metrics": metric_map[label],
                "components": component_map[label],
                "research_basis": research_basis[label],
            }
        )
    evidence.sort(key=lambda item: item["score"], reverse=True)
    return evidence


def find_latest_checkpoint(config: AppConfig, exclude_run: Path | None = None) -> Path | None:
    """Find the packaged latest ensemble manifest or model checkpoint."""
    latest_model_dir = config.project_root / "data" / "models" / "latest"
    for name in ("ensemble_manifest.json", "best_model.pth", "last_model.pth"):
        checkpoint = latest_model_dir / name
        if checkpoint.exists():
            return checkpoint
    return None


def _full_coverage_segments(audio: np.ndarray, config: AppConfig) -> list[tuple[int, np.ndarray]]:
    clip_len = max(1, int(round(config.audio.clip_duration_seconds * config.audio.sample_rate)))
    overlap_len = int(round(config.audio.overlap_seconds * config.audio.sample_rate))
    step = max(1, clip_len - overlap_len)
    if audio.size == 0:
        return []

    segments: list[tuple[int, np.ndarray]] = []
    for start in range(0, audio.size, step):
        clip = audio[start : start + clip_len]
        if clip.size < clip_len:
            clip = np.pad(clip, (0, clip_len - clip.size))
        segments.append((start, clip.astype(np.float32)))
        if start + clip_len >= audio.size:
            break
    return segments


def _mapped_activity_segments(
    audio: np.ndarray,
    activity_report: dict[str, Any],
    config: AppConfig,
    *,
    max_segments: int = 96,
) -> list[tuple[int, np.ndarray]]:
    """Create active clips on the original timeline instead of concatenating regions."""

    sr = config.audio.sample_rate
    clip_len = max(1, int(round(config.audio.clip_duration_seconds * sr)))
    if not bool(activity_report.get("trimmed")):
        candidates = _full_coverage_segments(audio, config)
    else:
        starts: set[int] = set()
        for region in activity_report.get("regions", []) or []:
            if not isinstance(region, dict):
                continue
            region_start = max(0, int(round(float(region.get("start_seconds", 0.0)) * sr)))
            region_end = min(audio.size, int(round(float(region.get("end_seconds", 0.0)) * sr)))
            if region_end <= region_start:
                continue
            if region_end - region_start <= clip_len:
                center = (region_start + region_end) // 2
                starts.add(max(0, min(audio.size - clip_len, center - clip_len // 2)))
                continue
            cursor = region_start
            while cursor + clip_len <= region_end:
                starts.add(cursor)
                cursor += clip_len
            starts.add(max(region_start, region_end - clip_len))
        candidates = []
        for start in sorted(starts):
            clip = audio[start : start + clip_len]
            if clip.size < clip_len:
                clip = np.pad(clip, (0, clip_len - clip.size))
            candidates.append((start, clip.astype(np.float32)))

    if len(candidates) > max_segments:
        selected = np.linspace(0, len(candidates) - 1, max_segments, dtype=np.int64)
        candidates = [candidates[int(index)] for index in sorted(set(selected.tolist()))]
    return candidates


def _segments_at_timestamps(
    audio: np.ndarray,
    starts_seconds: list[float] | tuple[float, ...],
    config: AppConfig,
) -> list[tuple[int, np.ndarray]]:
    """Extract fixed windows at supplied source-timeline positions.

    This is used for paired original/enhanced evaluation.  It deliberately
    bypasses activity selection so both variants are scored on the same audio
    moments instead of two independently selected subsets.
    """

    sr = config.audio.sample_rate
    clip_len = max(1, int(round(config.audio.clip_duration_seconds * sr)))
    last_start = max(0, int(audio.size) - clip_len)
    segments: list[tuple[int, np.ndarray]] = []
    for value in starts_seconds:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(seconds):
            continue
        start = max(0, min(last_start, int(round(seconds * sr))))
        clip = audio[start : start + clip_len]
        if clip.size < clip_len:
            clip = np.pad(clip, (0, clip_len - clip.size))
        segments.append((start, clip.astype(np.float32)))
    return segments


def _dsp_evidence_with_audio_views(
    raw_audio: np.ndarray,
    active_audio: np.ndarray,
    sr: int,
    class_labels: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run independent DSP evidence on the best signal view per fault.

    Some evidence needs the original recording context. Clipping, hum, and
    broadband noise can exist during low-energy regions, so they use the raw
    standardized audio. Bandwidth, fading, and frequency drift are speech-energy
    measurements, so they use the active view after long silence removal.
    """
    raw_items = _signal_fault_evidence(raw_audio, sr, class_labels)
    active_items = _signal_fault_evidence(active_audio, sr, class_labels)
    raw_by_label = {str(item.get("class_name")): item for item in raw_items}
    active_by_label = {str(item.get("class_name")): item for item in active_items}
    preferred_view = {
        "noise": "original",
        "clipping": "original",
        "hum_interference": "original",
        "band_limited": "active",
        "fading": "active",
        "frequency_drift": "active",
    }
    selected: list[dict[str, Any]] = []
    for label in class_labels:
        if label == "healthy":
            continue
        view = preferred_view.get(label, "active")
        source = raw_by_label if view == "original" else active_by_label
        item = dict(source.get(label) or raw_by_label.get(label) or active_by_label.get(label) or {})
        if not item:
            continue
        item["analysis_view"] = view
        item["view_reason"] = (
            "Measured on original standardized audio because silence/low-energy regions can still contain this fault."
            if view == "original"
            else "Measured on active audio because this fault depends on speech/communication energy."
        )
        selected.append(item)
    return selected, {
        "preferred_view_by_fault": preferred_view,
        "original": raw_items,
        "active": active_items,
    }


def _write_standardized_inference_segments(
    audio_path: Path,
    run: RunContext,
    config: AppConfig,
    matched_segment_starts: list[float] | tuple[float, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    audio, sr = load_audio(audio_path, config)
    if audio.size == 0:
        raise ValueError(f"Audio file contains no usable samples: {audio_path}")
    active_audio, activity_report = activity_trim_audio(audio, sr)
    analysis_audio = active_audio if active_audio.size else audio

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    segment_dir = ensure_run_directory(run, Path("audio") / "inference_segments" / f"{safe_stem(audio_path)}_{timestamp}")
    segments = (
        _segments_at_timestamps(audio, matched_segment_starts, config)
        if matched_segment_starts is not None
        else _mapped_activity_segments(audio, activity_report, config)
    )
    if not segments:
        raise ValueError(f"Audio could not be segmented for inference: {audio_path}")
    signal_fault_evidence, signal_evidence_views = _dsp_evidence_with_audio_views(
        audio,
        analysis_audio,
        sr,
        config.class_labels,
    )

    segment_records: list[dict[str, Any]] = []
    clip_duration = float(config.audio.clip_duration_seconds)
    source_duration = audio.size / float(sr)
    raw_active_seconds = activity_report.get("active_duration_seconds")
    measured_active_seconds = (
        float(raw_active_seconds)
        if isinstance(raw_active_seconds, (int, float))
        else float(analysis_audio.size) / float(sr)
    )
    active_fraction = float(
        np.clip(measured_active_seconds / max(source_duration, 1e-9), 0.0, 1.0)
    )
    for index, (start_sample, clip) in enumerate(segments, start=1):
        segment_path = segment_dir / f"segment_{index:04d}.wav"
        sf.write(str(segment_path), clip, sr)
        start_seconds = start_sample / float(sr)
        segment_records.append(
            {
                "segment_index": index,
                "segment_path": str(segment_path),
                "start_seconds": round(start_seconds, 6),
                "end_seconds": round(start_seconds + clip_duration, 6),
                "duration_seconds": clip_duration,
                "source_duration_seconds": round(source_duration, 6),
                "active_fraction": active_fraction,
            }
        )

    standardization = {
        "source_audio_path": str(audio_path),
        "standardized_segment_folder": str(segment_dir),
        "source_duration_seconds": round(source_duration, 6),
        "active_duration_seconds": round(measured_active_seconds, 6),
        "analysis_duration_seconds": round(analysis_audio.size / float(sr), 6),
        "sample_rate_hz": sr,
        "mono": True,
        "peak_normalization": config.audio.peak_normalization,
        "clip_duration_seconds": config.audio.clip_duration_seconds,
        "overlap_seconds": config.audio.overlap_seconds,
        "segments_analyzed": len(segment_records),
        "activity_trim": activity_report,
        "model_audio_view": (
            "matched_reference_windows"
            if matched_segment_starts is not None
            else "mapped_active_regions"
            if bool(activity_report.get("trimmed"))
            else "standardized_audio"
        ),
        "matched_reference_windows": matched_segment_starts is not None,
        "matched_window_count": len(segment_records) if matched_segment_starts is not None else 0,
        "fault_specific_audio_views": signal_evidence_views["preferred_view_by_fault"],
        "signal_fault_evidence": signal_fault_evidence,
        "signal_fault_evidence_views": signal_evidence_views,
    }
    return segment_records, standardization


def _finalize_result(
    audio_path: Path,
    checkpoint_path: Path,
    probabilities: dict[str, float],
    model_votes: list[dict[str, Any]],
    config: AppConfig,
) -> dict[str, Any]:
    predicted_class = max(probabilities, key=probabilities.get)
    confidence = float(probabilities[predicted_class])
    vote_classes = [vote["predicted_class"] for vote in model_votes]
    agreement = vote_classes.count(predicted_class) / max(1, len(vote_classes))
    sorted_probs = sorted(probabilities.values(), reverse=True)
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else confidence
    low_confidence = confidence < config.training.low_confidence_threshold
    disagreement = agreement < (1.0 - config.training.disagreement_threshold)
    warning_level = WARNING_LEVELS.get(predicted_class, "caution")
    if predicted_class == "healthy" and (low_confidence or disagreement):
        warning_level = "review"
    if predicted_class != "healthy" and (low_confidence or disagreement):
        warning_level = "manual_review"
    recommended_action = RECOMMENDED_ACTIONS.get(predicted_class, "Review communication quality.")
    if low_confidence or disagreement:
        recommended_action = f"{recommended_action} Confidence is limited; manual review is recommended."
    return {
        "audio_path": str(audio_path),
        "checkpoint": str(checkpoint_path),
        "prediction_mode": "ensemble" if len(model_votes) > 1 else "single_model",
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "model_votes": model_votes,
        "model_agreement": agreement,
        "probability_margin": margin,
        "low_confidence": low_confidence,
        "recommended_action": recommended_action,
        "warning_level": warning_level,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def _predict_single_checkpoint(
    audio_path: Path,
    config: AppConfig,
    checkpoint_path: Path,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(checkpoint_path, config, map_location=device)
    model.to(device)
    feature_type = checkpoint.get("feature_type", "stft")
    tensor = audio_file_to_model_tensor(audio_path, config, feature_type=feature_type).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probabilities_tensor = torch.softmax(logits, dim=1).detach().cpu().squeeze(0)
    class_labels = checkpoint.get("class_labels", list(config.class_labels))
    probabilities = {
        label: float(probabilities_tensor[index])
        for index, label in enumerate(class_labels)
    }
    predicted_class = max(probabilities, key=probabilities.get)
    vote = {
        "model": checkpoint_path.name,
        "feature_type": feature_type,
        "predicted_class": predicted_class,
        "confidence": probabilities[predicted_class],
        "probabilities": probabilities,
        "display_probabilities": dict(probabilities),
        "raw_probabilities": dict(probabilities),
        "weight": 1.0,
    }
    return probabilities, [vote]


def _align_probabilities(
    labels: list[str],
    available_classes: np.ndarray,
    raw_probabilities: np.ndarray,
) -> dict[str, float]:
    values = {label: 0.0 for label in labels}
    for class_index, probability in zip(available_classes, raw_probabilities):
        if int(class_index) < len(labels):
            values[labels[int(class_index)]] = float(probability)
    return values


def _stacker_feature_row(member_vectors: list[np.ndarray]) -> np.ndarray:
    base = np.hstack(member_vectors)
    extras: list[np.ndarray] = []
    for probabilities in member_vectors:
        sorted_probs = np.sort(probabilities)
        max_prob = float(sorted_probs[-1])
        margin = float(sorted_probs[-1] - sorted_probs[-2]) if probabilities.size > 1 else max_prob
        entropy = float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-8))))
        extras.extend([np.array([max_prob]), np.array([margin]), np.array([entropy])])
    votes = [int(np.argmax(probabilities)) for probabilities in member_vectors]
    agreement = max(votes.count(vote) for vote in set(votes)) / max(1, len(votes))
    return np.hstack([base, *extras, np.array([agreement])]).astype(np.float32).reshape(1, -1)


def _predict_ensemble(
    audio_path: Path,
    config: AppConfig,
    manifest_path: Path,
    ensemble_weights: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    manifest = _load_manifest_cached(manifest_path)
    labels = manifest.get("class_labels", list(config.class_labels))
    overrides = {
        str(key): max(0.0, float(value))
        for key, value in (ensemble_weights or {}).items()
        if value is not None
    }
    if overrides and sum(overrides.values()) <= 0:
        overrides = {}
    total_weight = 0.0
    combined = np.zeros(len(labels), dtype=np.float64)
    votes: list[dict[str, Any]] = []
    member_vectors: list[np.ndarray] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for member in manifest.get("members", []):
        path = Path(member["path"])
        if not path.is_absolute():
            path = (manifest_path.parent / path).resolve()
        if not path.exists():
            LOGGER.warning("Skipping missing ensemble member: %s", path)
            continue
        member_name = str(member.get("name", path.name))
        override_key_options = {
            member_name,
            path.name,
            str(member.get("feature_type", "")),
            str(member.get("kind", "")),
        }
        override_weight = next((overrides[key] for key in override_key_options if key in overrides), None)
        weight = float(override_weight if override_weight is not None else member.get("weight", 1.0))
        if weight <= 0:
            continue
        if member.get("kind") == "cnn":
            model, checkpoint = _load_torch_checkpoint_cached(path, config, device)
            feature_type = member.get("feature_type", checkpoint.get("feature_type", "stft"))
            tensor = audio_file_to_model_tensor(audio_path, config, feature_type=feature_type).to(device)
            with torch.inference_mode():
                logits = model(tensor)
                probabilities = torch.softmax(logits, dim=1).detach().cpu().squeeze(0).numpy()
            member_probs = {labels[index]: float(probabilities[index]) for index in range(len(labels))}
        elif member.get("kind") == "tabular":
            bundle = _joblib_load_cached(path)
            pipeline = bundle["pipeline"]
            feature_names = bundle.get("feature_names")
            if feature_names:
                features = audio_file_to_named_feature_array(audio_path, config, feature_names)
            else:
                features = audio_file_to_feature_array(audio_path, config)
            probabilities = pipeline.predict_proba(features)[0]
            member_probs = _align_probabilities(labels, pipeline.classes_, probabilities)
        else:
            LOGGER.warning("Unknown ensemble member kind: %s", member.get("kind"))
            continue
        raw_member_probs = {label: float(member_probs.get(label, 0.0)) for label in labels}
        vector = np.array([member_probs[label] for label in labels], dtype=np.float64)
        member_vectors.append(vector.astype(np.float32))
        combined += vector * weight
        total_weight += weight
        predicted = labels[int(np.argmax(vector))]
        votes.append(
            {
                "model": member_name,
                "feature_type": member.get("feature_type", "unknown"),
                "predicted_class": predicted,
                "confidence": float(np.max(vector)),
                "probabilities": {label: float(vector[index]) for index, label in enumerate(labels)},
                "display_probabilities": dict(raw_member_probs),
                "raw_probabilities": raw_member_probs,
                "weight": weight,
                "weight_overridden": override_weight is not None,
            }
        )

    if total_weight <= 0:
        raise RuntimeError(f"No usable members found in ensemble manifest: {manifest_path}")
    for vote in votes:
        vote["normalized_weight"] = float(vote.get("weight", 0.0)) / total_weight
    combined /= total_weight
    if manifest.get("type") == "aerocom_stacked_ensemble" and manifest.get("stacker"):
        stacker_path = Path(manifest["stacker"]["path"])
        if not stacker_path.is_absolute():
            stacker_path = (manifest_path.parent / stacker_path).resolve()
        if stacker_path.exists():
            bundle = _joblib_load_cached(stacker_path)
            model = bundle["model"]
            stacked_features = _stacker_feature_row(member_vectors)
            stacked_probabilities = model.predict_proba(stacked_features)[0]
            return _align_probabilities(labels, model.classes_, stacked_probabilities), votes
        LOGGER.warning("Stacked ensemble requested but stacker is missing: %s", stacker_path)
    return {label: float(combined[index]) for index, label in enumerate(labels)}, votes


def _predict_one_standardized_segment(
    segment_path: Path,
    config: AppConfig,
    checkpoint_path: Path,
    ensemble_weights: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    if checkpoint_path.name == "ensemble_manifest.json" or checkpoint_path.suffix.lower() == ".json":
        return _predict_ensemble(segment_path, config, checkpoint_path, ensemble_weights)
    return _predict_single_checkpoint(segment_path, config, checkpoint_path)


def _average_segment_probabilities(segment_probabilities: list[dict[str, float]]) -> dict[str, float]:
    if not segment_probabilities:
        raise RuntimeError("No segment probabilities were produced.")
    labels = list(segment_probabilities[0].keys())
    matrix = np.array(
        [[float(probabilities.get(label, 0.0)) for label in labels] for probabilities in segment_probabilities],
        dtype=np.float64,
    )
    averaged = np.mean(matrix, axis=0)
    total = float(np.sum(averaged))
    if total > 0:
        averaged = averaged / total
    return {label: float(averaged[index]) for index, label in enumerate(labels)}


def calibrate_probabilities_for_sensitivity(
    probabilities: dict[str, float],
    sensitivity: int | float,
) -> dict[str, float]:
    """Return measured probabilities unchanged; sensitivity controls decision thresholds only."""
    return {label: float(probability) for label, probability in probabilities.items()}


def _display_votes_for_sensitivity(
    votes: list[dict[str, Any]],
    sensitivity: int,
) -> list[dict[str, Any]]:
    """Return independent branch outputs unchanged by the reporting threshold."""
    return [dict(vote) for vote in votes]


def _average_vote_display_probabilities(
    votes: list[dict[str, Any]],
    labels: tuple[str, ...],
) -> dict[str, float]:
    if not votes:
        return {}
    totals = {label: 0.0 for label in labels}
    total_weight = 0.0
    for vote in votes:
        probabilities = vote.get("display_probabilities") or vote.get("probabilities") or {}
        if not isinstance(probabilities, dict):
            continue
        weight = float(vote.get("normalized_weight", vote.get("weight", 1.0)) or 1.0)
        for label in labels:
            totals[label] += float(probabilities.get(label, 0.0)) * weight
        total_weight += weight
    if total_weight <= 0:
        return {}
    return {label: float(value / total_weight) for label, value in totals.items()}


def _save_inference_plots(
    result: dict[str, Any],
    segment_predictions: list[dict[str, Any]],
    votes: list[dict[str, Any]],
    run: RunContext,
    stem: str,
    timestamp: str,
    config: AppConfig,
) -> list[dict[str, str]]:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - plotting is optional at runtime.
        LOGGER.warning("Could not import matplotlib for inference plots: %s", exc)
        return []

    plot_dir = ensure_run_directory(run, Path("plots") / f"inference_{stem}_{timestamp}")
    labels = list(config.class_labels)
    title_map = {label: label.replace("_", " ").title() for label in labels}
    plot_records: list[dict[str, str]] = []

    def save_current(title: str, filename: str) -> None:
        path = plot_dir / filename
        plt.tight_layout()
        plt.savefig(path, facecolor="#ffffff")
        plt.close()
        plot_records.append({"title": title, "path": str(path)})

    try:
        audio_path = Path(str(result.get("audio_path", "")))
        if audio_path.exists():
            audio, sr = load_audio(audio_path, config)
            if audio.size > 0:
                duration = audio.size / float(sr)
                max_points = 12000
                step = max(1, int(np.ceil(audio.size / max_points)))
                waveform = audio[::step]
                times = np.arange(0, audio.size, step, dtype=np.float64) / float(sr)
                plt.figure(figsize=(8.8, 3.2), dpi=150)
                plt.plot(times[: waveform.size], waveform, color="#0f766e", linewidth=0.8)
                plt.axhline(0.0, color="#94a3b8", linewidth=0.7, alpha=0.6)
                plt.xlim(0, max(duration, 0.01))
                plt.ylim(-1.05, 1.05)
                plt.xlabel("Time (seconds)")
                plt.ylabel("Amplitude")
                plt.title("Standardized Waveform")
                plt.grid(alpha=0.22)
                save_current("Waveform", "waveform.png")

                nperseg = min(2048, max(256, int(2 ** np.floor(np.log2(max(2, min(audio.size, 2048)))))))
                if audio.size >= nperseg:
                    frequencies, power = signal.welch(audio, fs=sr, nperseg=nperseg)
                    power_db = 10.0 * np.log10(np.maximum(power, 1e-12))
                    plt.figure(figsize=(8.8, 3.2), dpi=150)
                    plt.plot(frequencies, power_db, color="#2563eb", linewidth=1.05)
                    plt.xlim(0, min(PSD_DISPLAY_MAX_HZ, sr / 2.0))
                    plt.xlabel("Frequency (Hz)")
                    plt.ylabel("Power (dB)")
                    plt.title("Frequency Spectrum")
                    plt.grid(alpha=0.22)
                    save_current("Frequency Spectrum", "frequency_spectrum.png")

                    spec_nperseg = min(512, nperseg)
                    spec_noverlap = int(spec_nperseg * 0.70)
                    spec_frequencies, spec_times, spectrogram = signal.spectrogram(
                        audio,
                        fs=sr,
                        nperseg=spec_nperseg,
                        noverlap=spec_noverlap,
                        scaling="spectrum",
                        mode="magnitude",
                    )
                    spectrogram_db = 20.0 * np.log10(np.maximum(spectrogram, 1e-6))
                    plt.figure(figsize=(8.8, 3.6), dpi=150)
                    mesh = plt.pcolormesh(
                        spec_times,
                        spec_frequencies,
                        spectrogram_db,
                        shading="auto",
                        cmap="magma",
                    )
                    plt.ylim(0, sr / 2.0)
                    plt.xlabel("Time (seconds)")
                    plt.ylabel("Frequency (Hz)")
                    plt.title("STFT Spectrogram")
                    cbar = plt.colorbar(mesh)
                    cbar.set_label("Magnitude (dB)")
                    save_current("STFT Spectrogram", "stft_spectrogram.png")

                    n_mels = 64
                    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
                    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
                    mel_edges = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2))
                    bin_positions = np.interp(mel_edges, spec_frequencies, np.arange(len(spec_frequencies)))
                    filterbank = np.zeros((n_mels, len(spec_frequencies)), dtype=np.float64)
                    for mel_index in range(n_mels):
                        left, center, right = bin_positions[mel_index: mel_index + 3]
                        for frequency_index in range(len(spec_frequencies)):
                            if left < frequency_index <= center:
                                filterbank[mel_index, frequency_index] = (frequency_index - left) / max(center - left, 1e-9)
                            elif center < frequency_index < right:
                                filterbank[mel_index, frequency_index] = (right - frequency_index) / max(right - center, 1e-9)
                    mel_spectrogram = filterbank @ np.maximum(spectrogram, 1e-12)
                    mel_db = 20.0 * np.log10(np.maximum(mel_spectrogram, 1e-6))
                    mel_centers = mel_edges[1:-1]
                    plt.figure(figsize=(8.8, 3.6), dpi=150)
                    mesh = plt.pcolormesh(
                        spec_times,
                        mel_centers,
                        mel_db,
                        shading="auto",
                        cmap="magma",
                    )
                    plt.xlabel("Time (seconds)")
                    plt.ylabel("Mel frequency (Hz)")
                    plt.title("Mel Spectrogram")
                    cbar = plt.colorbar(mesh)
                    cbar.set_label("Magnitude (dB)")
                    save_current("Mel Spectrogram", "mel_spectrogram.png")

        display = result.get("display_probabilities") or result.get("probabilities") or {}
        evidence = result.get("multi_fault_summary", {}).get("class_evidence", [])
        evidence_by_label = {
            str(item.get("class_name")): item
            for item in evidence
            if isinstance(item, dict) and str(item.get("decision")) != "not_reported"
        }
        values = []
        colors = []
        for label in labels:
            if label != "healthy" and label in evidence_by_label:
                value = float(evidence_by_label[label].get("report_confidence", display.get(label, 0.0)) or 0.0)
                colors.append("#14b8a6")
            elif label == result.get("predicted_class"):
                value = float(display.get(label, result.get("confidence", 0.0)) or 0.0)
                colors.append("#2563eb")
            else:
                value = float(display.get(label, 0.0) or 0.0)
                colors.append("#94a3b8")
            values.append(max(0.0, min(1.0, value)) * 100.0)

        plt.figure(figsize=(8.8, 4.2), dpi=150)
        y_positions = np.arange(len(labels))
        plt.barh(y_positions, values, color=colors)
        plt.yticks(y_positions, [title_map[label] for label in labels])
        plt.xlim(0, 100)
        plt.xlabel("Confidence (%)")
        plt.title("Ensemble Class Confidence")
        plt.grid(axis="x", alpha=0.25)
        for y_pos, value in zip(y_positions, values):
            plt.text(min(value + 1.2, 97), y_pos, f"{value:.1f}%", va="center", fontsize=8)
        save_current("Class Confidence", "class_confidence.png")

        dsp_items = [
            item for item in result.get("multi_fault_summary", {}).get("signal_fault_evidence", [])
            if isinstance(item, dict) and str(item.get("class_name", "")) in labels
        ]
        if dsp_items:
            dsp_labels = [str(item.get("class_name")) for item in dsp_items]
            dsp_scores = [
                float(item.get("score", item.get("evidence_score", 0.0)) or 0.0) * 100.0
                for item in dsp_items
            ]
            dsp_colors = ["#14b8a6" if bool(item.get("detected", item.get("supported", False))) else "#64748b" for item in dsp_items]
            plt.figure(figsize=(8.8, 4.2), dpi=150)
            y_positions = np.arange(len(dsp_labels))
            plt.barh(y_positions, dsp_scores, color=dsp_colors)
            plt.yticks(y_positions, [title_map.get(label, label.title()) for label in dsp_labels])
            plt.xlim(0, 100)
            plt.xlabel("DSP evidence score (%)")
            plt.title("Independent DSP Fault Evidence")
            plt.grid(axis="x", alpha=0.25)
            for y_pos, value, item in zip(y_positions, dsp_scores, dsp_items):
                view = str(item.get("analysis_view", "")).replace("_", " ")
                plt.text(min(value + 1.2, 97), y_pos, f"{value:.1f}% ({view})", va="center", fontsize=8)
            save_current("DSP Evidence", "dsp_fault_evidence.png")

        if segment_predictions:
            class_to_index = {label: index for index, label in enumerate(labels)}
            xs = [
                (float(segment.get("start_seconds", 0.0)) + float(segment.get("end_seconds", 0.0))) / 2.0
                for segment in segment_predictions
            ]
            ys = [class_to_index.get(str(segment.get("predicted_class")), 0) for segment in segment_predictions]
            confidences = [float(segment.get("confidence", 0.0) or 0.0) * 100.0 for segment in segment_predictions]
            plt.figure(figsize=(8.8, 3.8), dpi=150)
            scatter = plt.scatter(xs, ys, c=confidences, s=58, cmap="viridis", vmin=0, vmax=100, edgecolors="#111827")
            plt.yticks(range(len(labels)), [title_map[label] for label in labels])
            plt.xlabel("Audio time (seconds)")
            plt.title("Segment Decision Timeline")
            plt.grid(axis="both", alpha=0.22)
            cbar = plt.colorbar(scatter)
            cbar.set_label("Segment confidence (%)")
            save_current("Segment Timeline", "segment_timeline.png")

        grouped_votes: dict[str, list[dict[str, Any]]] = {}
        for vote in votes:
            grouped_votes.setdefault(str(vote.get("model", "unknown")), []).append(vote)
        selected_labels = list(result.get("multi_fault_summary", {}).get("detected_faults", []))
        if not selected_labels:
            selected_labels = [str(result.get("predicted_class", ""))]
        for label, _value in sorted(
            ((label, float((display or {}).get(label, 0.0) or 0.0)) for label in labels),
            key=lambda item: item[1],
            reverse=True,
        ):
            if label and label not in selected_labels:
                selected_labels.append(label)
            if len(selected_labels) >= 4:
                break
        selected_labels = [label for label in selected_labels if label in labels][:4]
        if grouped_votes and selected_labels:
            model_names = list(grouped_votes.keys())[:5]
            x = np.arange(len(model_names))
            width = 0.78 / max(1, len(selected_labels))
            plt.figure(figsize=(8.8, 4.1), dpi=150)
            for index, label in enumerate(selected_labels):
                values_for_label = []
                for model_name in model_names:
                    model_probabilities = []
                    for vote in grouped_votes[model_name]:
                        probabilities = vote.get("display_probabilities") or vote.get("probabilities") or {}
                        if isinstance(probabilities, dict):
                            model_probabilities.append(float(probabilities.get(label, 0.0) or 0.0))
                    values_for_label.append((sum(model_probabilities) / max(1, len(model_probabilities))) * 100.0)
                plt.bar(x + index * width, values_for_label, width, label=title_map[label])
            plt.xticks(x + width * (len(selected_labels) - 1) / 2.0, [name.replace("_", " ") for name in model_names], rotation=12, ha="right")
            plt.ylim(0, 100)
            plt.ylabel("Mean branch confidence (%)")
            plt.title("Model Branch Confidence")
            plt.grid(axis="y", alpha=0.22)
            plt.legend(fontsize=8)
            save_current("Model Branch Confidence", "model_branch_confidence.png")
    except Exception as exc:  # pragma: no cover - preserve inference even if plot data is malformed.
        LOGGER.warning("Could not save inference plots: %s", exc)
        try:
            plt.close("all")
        except Exception:
            pass
    return plot_records


def _multi_fault_summary(
    probabilities: dict[str, float],
    segment_predictions: list[dict[str, Any]],
    class_labels: tuple[str, ...],
    signal_fault_evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize measured AI and DSP evidence without consulting artifact labels."""
    signal_fault_evidence = list(signal_fault_evidence or [])
    signal_by_label = {str(item.get("class_name")): item for item in signal_fault_evidence}
    fault_labels = [label for label in class_labels if label != "healthy"]
    segments = max(1, len(segment_predictions))
    primary_probability_label = max(probabilities, key=probabilities.get)
    detected_faults: list[str] = []
    possible_faults: list[str] = []
    class_evidence: list[dict[str, Any]] = []

    for label in fault_labels:
        average_probability = float(probabilities.get(label, 0.0))
        peak_probability = max(
            (
                float((segment.get("probabilities") or {}).get(label, 0.0))
                for segment in segment_predictions
            ),
            default=0.0,
        )
        predicted_segments = [
            segment for segment in segment_predictions
            if segment.get("predicted_class") == label
        ]
        segment_share = len(predicted_segments) / segments
        signal_item = dict(signal_by_label.get(label) or {})
        signal_score = float(signal_item.get("score", signal_item.get("evidence_score", 0.0)) or 0.0)
        signal_detected = bool(signal_item.get("detected", signal_item.get("supported", False)))
        signal_view = str(signal_item.get("analysis_view", "not_available"))
        signal_reason = str(signal_item.get("view_reason", "No DSP evidence was available for this class."))

        model_primary = label == primary_probability_label and primary_probability_label != "healthy"
        signal_strong = signal_detected and signal_score >= 0.62
        signal_model_supported = signal_detected and signal_score >= 0.45 and (
            average_probability >= 0.10 or peak_probability >= 0.35 or segment_share >= 0.10
        )
        possible_signal = signal_detected and signal_score >= 0.32
        possible_model = average_probability >= 0.18 or peak_probability >= 0.45 or segment_share >= 0.18

        evidence_sources: list[str] = []
        if model_primary:
            evidence_sources.append("ai_ensemble_primary")
        if possible_model and not model_primary:
            evidence_sources.append("ai_segment_probability")
        if signal_detected:
            evidence_sources.append("dsp_signal_evidence")

        if model_primary or signal_strong or signal_model_supported:
            decision = "detected"
            if label not in detected_faults:
                detected_faults.append(label)
        elif possible_signal or possible_model:
            decision = "possible"
            if label not in possible_faults:
                possible_faults.append(label)
        else:
            decision = "not_reported"

        report_confidence = float(
            np.clip(
                0.62 * average_probability
                + 0.18 * peak_probability
                + 0.10 * min(1.0, segment_share)
                + 0.10 * signal_score,
                0.0,
                1.0,
            )
        )
        if model_primary:
            report_confidence = max(report_confidence, average_probability)
        if signal_strong and average_probability < 0.08:
            report_confidence = max(report_confidence, min(0.55, 0.35 + 0.25 * signal_score))
        class_evidence.append(
            {
                "class_name": label,
                "decision": decision,
                "decision_reason": (
                    "AI ensemble primary class."
                    if model_primary
                    else "Independent DSP evidence crossed the detection threshold."
                    if signal_strong
                    else "AI and DSP evidence jointly support this class."
                    if signal_model_supported
                    else "Evidence is below the detection threshold but high enough to review."
                    if decision == "possible"
                    else "No reportable evidence threshold was crossed."
                ),
                "average_probability": average_probability,
                "peak_segment_probability": peak_probability,
                "segments_predicted": len(predicted_segments),
                "segment_share": segment_share,
                "signal_score": signal_score,
                "signal_detected": signal_detected,
                "signal_threshold": signal_item.get("threshold"),
                "signal_metrics": signal_item.get("metrics", {}),
                "signal_analysis_view": signal_view,
                "signal_view_reason": signal_reason,
                "evidence_sources": evidence_sources,
                "evidence_score": report_confidence,
                "report_confidence": report_confidence,
                "confidence_basis": {
                    "model_average_support": average_probability,
                    "model_peak_support": peak_probability,
                    "segment_support": segment_share,
                    "signal_support": signal_score,
                },
            }
        )

    possible_faults = [label for label in possible_faults if label not in detected_faults]
    timeline = [
        {
            "segment_index": segment.get("segment_index"),
            "start_seconds": segment.get("start_seconds"),
            "end_seconds": segment.get("end_seconds"),
            "predicted_class": segment.get("predicted_class"),
            "confidence": segment.get("confidence"),
        }
        for segment in segment_predictions
    ]
    if len(detected_faults) > 1:
        status = "hybrid_multi_fault_detected"
        names = ", ".join(label.replace("_", " ") for label in detected_faults)
        summary = f"AI/DSP hybrid evidence reports multiple fault classes: {names}."
    elif detected_faults:
        status = "single_fault_likely"
        summary = f"Primary reportable class: {detected_faults[0].replace('_', ' ')}."
    elif possible_faults:
        status = "possible_secondary_faults"
        names = ", ".join(label.replace("_", " ") for label in possible_faults)
        summary = f"No firm fault detection; review-level evidence exists for: {names}."
    else:
        status = "healthy_or_unclear"
        summary = "No reportable AI or DSP fault evidence crossed the review threshold."
    return {
        "mode": "transparent_ai_plus_dsp_evidence",
        "status": status,
        "summary": summary,
        "primary_class": primary_probability_label,
        "detected_faults": detected_faults,
        "detected_fault_count": len(detected_faults),
        "possible_secondary_faults": possible_faults,
        "signal_fault_evidence": signal_fault_evidence,
        "class_evidence": class_evidence,
        "segment_timeline": timeline,
        "detection_policy": {
            "ai_model": "STFT, Mel, and feature branches produce raw class probabilities on active-audio segments.",
            "dsp_evidence": "Independent deterministic DSP detectors add explainable evidence without changing raw model probabilities.",
            "audio_views": "Clipping, noise, and hum use original standardized audio; bandwidth, fading, and drift use active audio after long inactive sections are removed.",
        },
        "limitation": "The neural branches are single-label per segment; simultaneous faults require independently measured DSP and classifier evidence.",
    }

def _attach_review_secondary_evidence(
    result: dict[str, Any],
    multi_fault_summary: dict[str, Any],
) -> None:
    """Expose the strongest secondary class when a healthy primary result still needs review."""
    if result.get("predicted_class") != "healthy" or result.get("warning_level") != "review":
        return
    if multi_fault_summary.get("detected_faults") or multi_fault_summary.get("possible_secondary_faults"):
        return
    evidence = multi_fault_summary.get("class_evidence", [])
    if not isinstance(evidence, list):
        return
    short_audio_review = len(multi_fault_summary.get("segment_timeline", []) or []) <= 1
    candidates = [
        item for item in evidence
        if isinstance(item, dict)
        and item.get("decision") == "possible"
        and str(item.get("class_name", "")) != "healthy"
        and (
            (
                float(item.get("average_probability", 0.0) or 0.0) >= 0.24
                and float(item.get("report_confidence", 0.0) or 0.0) >= 0.30
            )
            or (
                bool(item.get("signal_detected"))
                and float(item.get("report_confidence", 0.0) or 0.0) >= 0.25
            )
        )
        and (
            not short_audio_review
            or bool(item.get("signal_detected"))
            or float(item.get("average_probability", 0.0) or 0.0) >= 0.45
            or float(item.get("peak_segment_probability", 0.0) or 0.0) >= 0.72
        )
    ]
    if not candidates:
        return
    best = max(
        candidates,
        key=lambda item: (
            float(item.get("report_confidence", 0.0) or 0.0),
            float(item.get("average_probability", 0.0) or 0.0),
            float(item.get("peak_segment_probability", 0.0) or 0.0),
        ),
    )
    label = str(best.get("class_name", ""))
    if not label:
        return
    multi_fault_summary["possible_secondary_faults"] = [label]
    multi_fault_summary["status"] = "possible_secondary_faults"
    multi_fault_summary["summary"] = (
        f"The primary class is healthy. Review-level secondary evidence exists for: "
        f"{label.replace('_', ' ')}."
    )


def _reconcile_multi_fault_with_fusion(
    summary: dict[str, Any],
    fusion: dict[str, Any],
) -> dict[str, Any]:
    """Make all reported decisions use one threshold and coverage contract."""

    reconciled = dict(summary)
    scores = {str(key): float(value) for key, value in fusion.get("scores", {}).items()}
    thresholds = {str(key): float(value) for key, value in fusion.get("thresholds", {}).items()}
    coverage = {str(key): float(value) for key, value in fusion.get("timeline_coverage", {}).items()}
    detected = [fault for fault in FUSION_FAULTS if fault in fusion.get("detected_faults", [])]
    possible = [
        fault
        for fault in FUSION_FAULTS
        if fault not in detected
        and scores.get(fault, 0.0) >= max(0.35, thresholds.get(fault, 0.585) - 0.15)
        and coverage.get(fault, 0.0) >= 0.01
    ]

    evidence = []
    for original in reconciled.get("class_evidence", []) or []:
        if not isinstance(original, dict):
            continue
        item = dict(original)
        label = str(item.get("class_name", ""))
        if label not in FUSION_FAULTS:
            evidence.append(item)
            continue
        item["report_confidence"] = float(scores.get(label, item.get("report_confidence", 0.0)))
        item["evidence_score"] = item["report_confidence"]
        item["timeline_coverage"] = float(coverage.get(label, 0.0))
        if label in detected:
            item["decision"] = "detected"
            item["decision_reason"] = "Scope-aware fused support and duration coverage crossed the reporting threshold."
        elif label in possible:
            item["decision"] = "possible"
            item["decision_reason"] = "Support crossed the review threshold but not the detection threshold."
        else:
            item["decision"] = "not_reported"
            item["decision_reason"] = "Unified fused support or duration coverage remained below review criteria."
        evidence.append(item)

    reconciled["class_evidence"] = evidence
    reconciled["detected_faults"] = detected
    reconciled["detected_fault_count"] = len(detected)
    reconciled["possible_secondary_faults"] = possible
    reconciled["status"] = (
        "multiple_faults_detected"
        if len(detected) > 1
        else "fault_detected"
        if detected
        else "possible_secondary_faults"
        if possible
        else "healthy_or_unclear"
    )
    if detected:
        reconciled["summary"] = "Detected fault set: " + ", ".join(
            fault.replace("_", " ").title() for fault in detected
        ) + "."
    elif possible:
        reconciled["summary"] = "Review-level evidence: " + ", ".join(
            fault.replace("_", " ").title() for fault in possible
        ) + "."
    else:
        reconciled["summary"] = "No fault crossed the unified review criteria."
    return reconciled


def _enhancement_stage_scores(
    enhancement_result: dict[str, Any], stage: str
) -> dict[str, dict[str, float]]:
    aliases = {
        "broadband_noise": "noise",
        "hum_interference": "hum_interference",
        "clipping": "clipping",
        "frequency_drift": "frequency_drift",
        "fading_dropout": "fading",
        "band_limited": "band_limited",
    }
    group = enhancement_result.get("fault_confidence", {}).get(stage, {})
    output: dict[str, dict[str, float]] = {}
    for item in group.get("faults", []) if isinstance(group, dict) else []:
        if not isinstance(item, dict):
            continue
        label = aliases.get(str(item.get("key", "")))
        score = item.get("score_percent")
        if label is None or not isinstance(score, (int, float)):
            continue
        output[label] = {
            "support": float(np.clip(float(score) / 100.0, 0.0, 1.0)),
            "reliability": float(
                np.clip(float(item.get("reliability_percent", 0.0) or 0.0) / 100.0, 0.0, 1.0)
            ),
            "measurement_coverage": float(
                np.clip(float(item.get("coverage_percent", 0.0) or 0.0) / 100.0, 0.0, 1.0)
            ),
        }

    # A successfully measured absence is not missing data. Hum analysis omits
    # the ordinary score row after a coherent family has been removed, while
    # the paired comparison still records zero occupancy, zero supported
    # harmonics, and a valid residual power. Convert that measured absence to
    # an explicit zero residual so enhancement reporting cannot leave the
    # original hum share unchanged.
    if stage == "after" and "hum_interference" not in output:
        hum = enhancement_result.get("comparison", {}).get("hum", {})
        if isinstance(hum, dict):
            occupancy = hum.get("temporal_occupancy_after_percent")
            harmonics = hum.get("supported_harmonics_after")
            residual_power = hum.get("total_hum_power_after_db")
            measured_absent = bool(
                hum.get("detected_after") is False
                and isinstance(occupancy, (int, float))
                and float(occupancy) <= 1.0
                and isinstance(harmonics, (int, float))
                and float(harmonics) <= 0.0
                and isinstance(residual_power, (int, float))
            )
            if measured_absent:
                output["hum_interference"] = {
                    "support": 0.0,
                    "reliability": 0.90,
                    "measurement_coverage": 1.0,
                }
    return output


def apply_enhancement_residual_assessment(
    fusion: dict[str, Any], enhancement_result: dict[str, Any] | None
) -> dict[str, Any]:
    """Reconcile an accepted enhancement with measured residual Noise/Hum.

    Enhancement changes the signal distribution seen by the original fault
    classifiers. Their raw votes remain in the report, while the final residual
    decision uses the enhancement pipeline's synchronized before/after physical
    measurements for the two defects it actually treats.
    """

    if not isinstance(enhancement_result, dict):
        return fusion
    enhancement = enhancement_result.get("enhancement", {})
    acceptance = enhancement.get("acceptance", {}) if isinstance(enhancement, dict) else {}
    request = enhancement_result.get("request", {})
    accepted = bool(acceptance.get("accepted", False)) and not bool(
        acceptance.get("reverted", False)
    )
    if not accepted or not isinstance(request, dict):
        return fusion

    targeted = []
    if bool(request.get("noise_reduction", False)):
        targeted.append("noise")
    if bool(request.get("hum_reduction", False)):
        targeted.append("hum_interference")
    if not targeted:
        return fusion

    before = _enhancement_stage_scores(enhancement_result, "before")
    after = _enhancement_stage_scores(enhancement_result, "after")
    result = deepcopy(fusion)
    raw_summary = {
        "method": fusion.get("method"),
        "scores": dict(fusion.get("scores", {})),
        "predicted_class": fusion.get("predicted_class"),
        "detected_faults": list(fusion.get("detected_faults", [])),
        "fault_burden_index": fusion.get("fault_burden_index"),
        "composition": dict(fusion.get("composition", {})),
    }
    scores = {
        str(label): float(np.clip(float(value), 0.0, 1.0))
        for label, value in result.get("scores", {}).items()
    }
    audit: dict[str, dict[str, Any]] = {}
    scale_factors: dict[str, float] = {}
    for label in targeted:
        prior = before.get(label)
        residual = after.get(label)
        raw_score = float(scores.get(label, 0.0))
        absolute_reduction = (
            prior["support"] - residual["support"] if prior and residual else 0.0
        )
        relative_reduction = (
            absolute_reduction / max(prior["support"], 1e-9) if prior else 0.0
        )
        applied = bool(
            prior
            and residual
            and prior["support"] >= 0.45
            and absolute_reduction >= 0.12
            and relative_reduction >= 0.20
            and residual["reliability"] >= 0.40
            and residual["measurement_coverage"] >= 0.40
        )
        adjusted = raw_score
        if applied and residual is not None:
            # The model term is capped near the synchronized physical residual,
            # preventing enhancement-domain artifacts from overriding a large,
            # reliable measured reduction. This is a support score, not a
            # calibrated probability.
            bounded_model = min(
                raw_score * max(0.15, 1.0 - relative_reduction),
                residual["support"] + 0.10,
            )
            adjusted = float(
                np.clip(0.70 * residual["support"] + 0.30 * bounded_model, 0.0, 1.0)
            )
            adjusted = min(raw_score, adjusted)
            scores[label] = adjusted
        scale_factors[label] = adjusted / raw_score if raw_score > 1e-9 else 0.0
        audit[label] = {
            "applied": applied,
            "raw_hybrid_support": raw_score,
            "physical_before_support": prior.get("support") if prior else None,
            "physical_after_support": residual.get("support") if residual else None,
            "physical_reduction": (
                prior["support"] - residual["support"] if prior and residual else None
            ),
            "physical_relative_reduction": relative_reduction if prior and residual else None,
            "residual_reliability": residual.get("reliability") if residual else None,
            "residual_measurement_coverage": (
                residual.get("measurement_coverage") if residual else None
            ),
            "adjusted_residual_support": adjusted,
        }

    # Denoisers can move audio outside the training distribution and create a
    # new neural score for a fault that was absent from the synchronized
    # pre-enhancement windows. Reconcile unsupported increases before they enter
    # the yellow display band; the previous threshold-minus-0.17 cap produced a
    # repeated 41.5% artifact that looked like measured review-level evidence.
    # Raw model and classifier outputs remain untouched in the audit trail.
    baseline_result = enhancement_result.get("baseline_inference_result", {})
    baseline_fusion = (
        baseline_result.get("fusion", {}) if isinstance(baseline_result, dict) else {}
    )
    baseline_scores = (
        baseline_fusion.get("scores", {}) if isinstance(baseline_fusion, dict) else {}
    )
    baseline_detected = set(
        baseline_fusion.get("detected_faults", [])
        if isinstance(baseline_fusion, dict)
        else []
    )
    after_fault_evidence = enhancement_result.get("fault_evidence", {}).get("after", {})
    fault_evidence_keys = {
        "clipping": "clipping",
        "frequency_drift": "frequency_drift",
        "fading": "fading",
        "band_limited": "band_limited",
    }
    artifact_guards: dict[str, dict[str, Any]] = {}
    thresholds = result.get("thresholds", {})
    selected_attempt = next(
        (
            item
            for item in acceptance.get("attempts", [])
            if isinstance(item, dict) and item.get("selected")
        ),
        {},
    )
    selected_physical = (
        selected_attempt.get("physical_fault_summary", {})
        if isinstance(selected_attempt, dict)
        else {}
    )
    speech_preservation = (
        selected_physical.get("speech_preservation", {})
        if isinstance(selected_physical, dict)
        else {}
    )
    speech_loss_value = speech_preservation.get("active_speech_loss_fraction")
    speech_level_value = speech_preservation.get("active_speech_level_mae_db")
    speech_correlation_value = speech_preservation.get(
        "active_speech_envelope_correlation"
    )
    speech_preserved = bool(
        isinstance(speech_preservation, dict)
        and speech_preservation.get("available")
        and isinstance(speech_loss_value, (int, float))
        and float(speech_loss_value) <= 0.05
        and isinstance(speech_level_value, (int, float))
        and float(speech_level_value) <= 4.0
        and isinstance(speech_correlation_value, (int, float))
        and float(speech_correlation_value) >= 0.65
    )
    display_yellow_floor = 1.0 / 3.0
    if isinstance(baseline_scores, dict) and isinstance(after_fault_evidence, dict):
        for label, evidence_key in fault_evidence_keys.items():
            if label in targeted:
                continue
            raw_score = float(scores.get(label, 0.0) or 0.0)
            threshold = float(thresholds.get(label, 0.585) or 0.585)
            review_floor = max(0.35, threshold - 0.15)
            baseline_score = float(baseline_scores.get(label, 0.0) or 0.0)
            physical = after_fault_evidence.get(evidence_key, {})
            physical_score = (
                physical.get("evidence_score") if isinstance(physical, dict) else None
            )
            physical_supported = bool(
                isinstance(physical, dict) and physical.get("supported") is True
            )
            physical_override_reason = ""
            physical_support = (
                float(np.clip(float(physical_score), 0.0, 1.0))
                if isinstance(physical_score, (int, float))
                else None
            )
            if label == "frequency_drift":
                # Speech-formant motion is useful review context but is not an
                # independent physical channel-drift measurement.
                physical_supported = physical_supported and bool(
                    isinstance(physical, dict)
                    and physical.get("physical_drift_available")
                    and physical.get("mode") == "stable_anchor"
                )
                before_physical = enhancement_result.get("fault_evidence", {}).get(
                    "before", {}
                )
                before_drift = (
                    before_physical.get("frequency_drift", {})
                    if isinstance(before_physical, dict)
                    else {}
                )
                if physical_supported and isinstance(before_drift, dict):
                    before_mean = before_drift.get("mean_tracked_frequency_hz")
                    after_mean = physical.get("mean_tracked_frequency_hz")
                    before_span = before_drift.get("peak_to_peak_deviation_hz")
                    after_span = physical.get("peak_to_peak_deviation_hz")
                    before_rate = before_drift.get("drift_rate_hz_per_s")
                    after_rate = physical.get("drift_rate_hz_per_s")
                    paired_values = (
                        before_mean,
                        after_mean,
                        before_span,
                        after_span,
                        before_rate,
                        after_rate,
                    )
                    if (
                        not before_drift.get("physical_drift_available")
                        and all(isinstance(value, (int, float)) for value in paired_values)
                        and abs(float(after_mean) - float(before_mean))
                        <= max(20.0, 0.15 * abs(float(before_mean)))
                        and float(after_span) <= 1.25 * float(before_span) + 5.0
                        and abs(float(after_rate))
                        <= 1.50 * abs(float(before_rate)) + 0.15
                    ):
                        physical_supported = False
                        physical_override_reason = (
                            "The newly prominent anchor follows the original speech-only "
                            "frequency trajectory and is not independent channel-drift evidence."
                        )
            if label == "fading" and speech_preserved:
                # Successful denoising deepens ordinary pauses. The paired
                # active-speech preservation measurement is the appropriate
                # arbiter of whether speech itself acquired a fading fault.
                physical_supported = False
                physical_override_reason = (
                    "Whole-recording fading evidence was superseded by preserved "
                    "original-referenced active speech."
                )
            applied = bool(
                raw_score >= display_yellow_floor
                and label not in baseline_detected
                and baseline_score < threshold
                and not physical_supported
            )
            adjusted = raw_score
            if applied:
                adjusted = min(
                    raw_score,
                    max(0.20, baseline_score + 0.02),
                    display_yellow_floor - 0.02,
                )
                scores[label] = adjusted
                scale_factors[label] = (
                    adjusted / raw_score if raw_score > 1e-9 else 0.0
                )
            artifact_guards[label] = {
                "applied": applied,
                "raw_hybrid_support": raw_score,
                "matched_baseline_support": baseline_score,
                "baseline_review_floor": review_floor,
                "display_yellow_floor": display_yellow_floor,
                "physical_after_support": physical_support,
                "physical_after_supported": physical_supported,
                "paired_active_speech_preserved": speech_preserved,
                "physical_override_reason": physical_override_reason,
                "adjusted_support": adjusted,
                "reason": (
                    "Post-enhancement model evidence increased into the visual review band "
                    "without matched-baseline or independent physical support."
                    if applied
                    else "Paired-baseline and physical-evidence guard criteria were not all met."
                ),
            }

    if not any(item["applied"] for item in audit.values()) and not any(
        item["applied"] for item in artifact_guards.values()
    ):
        return fusion

    physical_residuals = result.get("dsp_support", {})
    reliable_physical_faults = [
        float(item.get("support", 0.0) or 0.0)
        for item in physical_residuals.values()
        if isinstance(item, dict) and float(item.get("reliability", 0.0) or 0.0) >= 0.40
    ]
    physical_healthy_support = 1.0 - max(reliable_physical_faults, default=0.0)
    strongest_fault = max((scores.get(label, 0.0) for label in FUSION_FAULTS), default=0.0)
    scores["healthy"] = float(
        np.clip(
            max(scores.get("healthy", 0.0), physical_healthy_support, 1.0 - strongest_fault),
            0.0,
            1.0,
        )
    )

    temporal_occupancy = result.get("temporal_occupancy", {})
    coverage = result.get("timeline_coverage", {})
    if isinstance(temporal_occupancy, dict) and isinstance(coverage, dict):
        for label in targeted:
            physical = physical_residuals.get(label, {})
            value = physical.get("temporal_occupancy") if isinstance(physical, dict) else None
            if audit[label]["applied"] and isinstance(value, (int, float)):
                occupancy = float(np.clip(float(value), 0.0, 1.0))
                existing = temporal_occupancy.get(label, {})
                temporal_occupancy[label] = {
                    **(existing if isinstance(existing, dict) else {}),
                    "value": occupancy,
                    "selected_source": "dsp_physical_residual",
                    "analysis_domain": "full_recording",
                    "method": str(physical.get("temporal_occupancy_method", "")),
                    "reliability": float(physical.get("reliability", 0.0) or 0.0),
                }
                coverage[label] = occupancy

    burden_weight = 0.0
    burden_reliability = 0.0
    duration_total = 0.0
    for segment in result.get("segment_results", []) or []:
        if not isinstance(segment, dict):
            continue
        segment_scores = segment.get("scores", {})
        if not isinstance(segment_scores, dict):
            continue
        for label, factor in scale_factors.items():
            if bool(audit.get(label, {}).get("applied")) or bool(
                artifact_guards.get(label, {}).get("applied")
            ):
                segment_scores[label] = float(
                    np.clip(float(segment_scores.get(label, 0.0) or 0.0) * factor, 0.0, 1.0)
                )
        fault_reliability = segment.get("fault_reliability", {})
        window_burden, window_healthy, window_reliability = _window_fault_burden(
            {label: float(segment_scores.get(label, 0.0) or 0.0) for label in FUSION_FAULTS},
            {
                label: float((fault_reliability or {}).get(label, 0.0) or 0.0)
                for label in FUSION_FAULTS
            },
        )
        segment_scores["healthy"] = max(
            float(segment_scores.get("healthy", 0.0) or 0.0), window_healthy
        )
        segment["fault_burden_index"] = window_burden
        segment["healthy_evidence_index"] = window_healthy
        segment["fault_burden_reliability"] = window_reliability
        segment["predicted_class"] = max(segment_scores, key=segment_scores.get)
        segment["confidence"] = float(segment_scores[segment["predicted_class"]])
        window_duration = max(
            0.0,
            float(segment.get("end_seconds", 0.0) or 0.0)
            - float(segment.get("start_seconds", 0.0) or 0.0),
        )
        burden_weight += window_burden * window_duration
        burden_reliability += window_reliability * window_duration
        duration_total += window_duration

    detected = [
        label
        for label in FUSION_FAULTS
        if scores.get(label, 0.0) >= float(thresholds.get(label, 0.585) or 0.585)
        and float(coverage.get(label, 0.0) or 0.0) >= 0.10
    ]
    result.update(
        {
            "method": "enhancement_residual_fusion_v1",
            "method_note": (
                "Raw model and classifier outputs are retained. For accepted enhancement outputs only, "
                "the final Noise/Hum residual decision is reconciled with synchronized before/after "
                "physical measurements. Newly appearing non-target fault decisions are withheld only "
                "when absent from matched baseline windows and unsupported by independent physical evidence."
            ),
            "scores": scores,
            "predicted_class": max(scores, key=scores.get),
            "detected_faults": detected,
            "fault_burden_index": (
                burden_weight / duration_total if duration_total > 1e-9 else 0.0
            ),
            "fault_burden_index_reliability": (
                burden_reliability / duration_total if duration_total > 1e-9 else 0.0
            ),
            "raw_pre_residual_summary": raw_summary,
            "enhancement_residual_assessment": {
                "calibrated_probability": False,
                "raw_branch_outputs_modified": False,
                "formula": (
                    "target residual = 70% synchronized physical after-support + 30% raw hybrid "
                    "support reduced by the measured relative improvement and capped at physical "
                    "after-support + 10 percentage points"
                ),
                "eligibility": (
                    "accepted non-reverted enhancement; before support >=45%; reduction >=12 pp and "
                    ">=20% relative; residual reliability >=40%; measurement coverage >=40%"
                ),
                "processing_artifact_guard_formula": (
                    "unsupported new non-target class = min(raw support, max(20%, matched "
                    "baseline + 2 pp), visual yellow floor - 2 pp)"
                ),
                "processing_artifact_guard_eligibility": (
                    "post-enhancement class enters the visual yellow band; class was not reported "
                    "in the synchronized baseline; independent post-enhancement DSP does not "
                    "support the class after paired speech-preservation checks"
                ),
                "faults": audit,
                "processing_artifact_guards": artifact_guards,
                "acceptance_status": str(acceptance.get("status", "")),
            },
        }
    )
    return reconcile_composition_with_reported_faults(result, detected)


def _apply_matched_reference_activity(
    segment_records: list[dict[str, Any]],
    standardization: dict[str, Any],
    enhancement_context: dict[str, Any] | None,
) -> None:
    """Keep paired enhanced coverage on the pre-enhancement timing mask."""
    if not isinstance(enhancement_context, dict):
        return
    baseline_result = enhancement_context.get("baseline_inference_result", {})
    baseline_standardization = (
        baseline_result.get("audio_standardization", {})
        if isinstance(baseline_result, dict)
        else {}
    )
    if not isinstance(baseline_standardization, dict):
        return
    reference_source = float(
        baseline_standardization.get("source_duration_seconds", 0.0) or 0.0
    )
    reference_active = float(
        baseline_standardization.get("active_duration_seconds", 0.0) or 0.0
    )
    reference_activity = baseline_standardization.get("activity_trim", {})
    reference_available = not isinstance(reference_activity, dict) or bool(
        reference_activity.get("activity_estimate_available", True)
    )
    if reference_source <= 0.0 or reference_active <= 0.0 or not reference_available:
        return
    reference_fraction = float(np.clip(reference_active / reference_source, 0.0, 1.0))
    standardization["enhanced_waveform_activity_trim"] = dict(
        standardization.get("activity_trim", {})
    )
    standardization["enhanced_waveform_active_duration_seconds"] = float(
        standardization.get("active_duration_seconds", 0.0) or 0.0
    )
    current_source = float(
        standardization.get("source_duration_seconds", reference_source) or reference_source
    )
    standardization["active_duration_seconds"] = round(
        reference_fraction * current_source,
        6,
    )
    standardization["activity_timing_basis"] = "matched_pre_enhancement_reference_mask"
    standardization["reference_activity_trim"] = dict(
        baseline_standardization.get("activity_trim", {})
    )
    for record in segment_records:
        record["active_fraction"] = reference_fraction


def predict_audio(
    audio_path: Path,
    run: RunContext,
    config: AppConfig,
    checkpoint_path: Path,
    ensemble_weights: dict[str, float] | None = None,
    sensitivity: int = 50,
    progress: Callable[[int, str], None] | None = None,
    matched_segment_starts: list[float] | tuple[float, ...] | None = None,
    dsp_export_plots: bool = True,
    export_plots: bool = True,
    enhancement_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run model or ensemble inference on one audio file and save JSON/CSV reports."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    def emit(value: int, message: str) -> None:
        if progress is not None:
            progress(int(np.clip(value, 0, 100)), message)

    emit(2, "Preparing matched source windows" if matched_segment_starts is not None else "Inspecting audio and removing inactive regions")
    segment_records, standardization = _write_standardized_inference_segments(
        audio_path,
        run,
        config,
        matched_segment_starts=matched_segment_starts,
    )
    if matched_segment_starts is not None:
        _apply_matched_reference_activity(
            segment_records,
            standardization,
            enhancement_context,
        )
    segment_kind = "matched" if matched_segment_starts is not None else "active-audio"
    emit(10, f"Prepared {len(segment_records)} standardized {segment_kind} segments")
    evaluation_reference_faults = _evaluation_labels_from_metadata(audio_path, config.class_labels)
    artifact_kind = _audio_artifact_kind(audio_path)
    sensitivity = int(np.clip(int(sensitivity), 0, 100))
    segment_probabilities: list[dict[str, float]] = []
    segment_predictions: list[dict[str, Any]] = []
    votes: list[dict[str, Any]] = []
    classifier_segments: list[dict[str, Any]] = []
    classifier_error = ""
    try:
        classifier_suite = load_hybrid_classifier_suite(config.project_root)
    except Exception as exc:
        classifier_suite = None
        classifier_error = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("Hybrid classifier suite is unavailable")
    segment_total = max(1, len(segment_records))
    for segment_position, segment in enumerate(segment_records, start=1):
        segment_path = Path(segment["segment_path"])
        probabilities, segment_votes = _predict_one_standardized_segment(
            segment_path,
            config,
            checkpoint_path,
            ensemble_weights,
        )
        raw_segment_probabilities = dict(probabilities)
        probabilities = calibrate_probabilities_for_sensitivity(probabilities, sensitivity)
        segment_votes = _display_votes_for_sensitivity(segment_votes, sensitivity)
        segment_probabilities.append(probabilities)
        predicted_class = max(probabilities, key=probabilities.get)
        segment_predictions.append(
            {
                "segment_index": segment["segment_index"],
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
                "predicted_class": predicted_class,
                "confidence": float(probabilities[predicted_class]),
                "probabilities": probabilities,
                "raw_probabilities": raw_segment_probabilities,
            }
        )
        for vote in segment_votes:
            enriched_vote = dict(vote)
            branch_weight = float(
                enriched_vote.get("normalized_weight", enriched_vote.get("weight", 0.0)) or 0.0
            )
            enriched_vote["branch_weight_within_ai"] = branch_weight
            enriched_vote["normalized_weight"] = branch_weight * 0.45
            enriched_vote["fusion_group"] = "ai_ensemble"
            enriched_vote["segment_index"] = segment["segment_index"]
            enriched_vote["segment_start_seconds"] = segment["start_seconds"]
            votes.append(enriched_vote)

        if classifier_suite is not None:
            try:
                classifier_result = classifier_suite.predict_file(segment_path, config)
            except Exception as exc:
                classifier_error = f"{type(exc).__name__}: {exc}"
                LOGGER.exception("Hybrid classifier inference failed for %s", segment_path)
                classifier_result = {
                    "predicted_class": "healthy",
                    "confidence": 0.0,
                    "supports": {fault: 0.0 for fault in FUSION_FAULTS},
                    "healthy_support": 0.0,
                    "members": [],
                }
        else:
            classifier_result = {"available": False, "members": []}
        classifier_segments.append(classifier_result)
        if classifier_result.get("members"):
            classifier_vote_probabilities = {
                "healthy": float(classifier_result.get("healthy_support", 0.0)),
                **{fault: float(classifier_result.get("supports", {}).get(fault, 0.0)) for fault in FUSION_FAULTS},
            }
            classifier_predicted = max(classifier_vote_probabilities, key=classifier_vote_probabilities.get)
            votes.append(
                {
                    "model": "Hybrid Fault Classifiers",
                    "feature_type": "binary_classifier_bank",
                    "predicted_class": classifier_predicted,
                    "confidence": classifier_vote_probabilities[classifier_predicted],
                    "probabilities": classifier_vote_probabilities,
                    "raw_probabilities": dict(classifier_result.get("probabilities", {})),
                    "classifier_members": classifier_result.get("members", []),
                    "runtime_compatibility": classifier_result.get("runtime_compatibility", {}),
                    "weight": 0.25,
                    "normalized_weight": 0.25,
                    "fusion_group": "fault_classifiers",
                    "segment_index": segment["segment_index"],
                    "segment_start_seconds": segment["start_seconds"],
                }
            )
        emit(
            10 + int(43 * segment_position / segment_total),
            f"AI ensemble and fault classifiers: segment {segment_position}/{segment_total}",
        )

    dsp_result: dict[str, Any] | None = None
    dsp_error = ""
    try:
        emit(55, "Running independent DSP evidence analysis")
        dsp_result = analyze_audio_dsp(
            audio_path,
            run,
            perceptual_models=True,
            export_plots=dsp_export_plots,
            progress=lambda value, message: emit(55 + int(28 * value / 100), f"DSP: {message}"),
        )
    except Exception as exc:
        dsp_error = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("Independent DSP analysis failed; model inference will continue")

    emit(84, "Fusing model, classifier, and DSP evidence")
    fusion = fuse_segments(
        ai_votes=votes,
        classifier_segments=classifier_segments,
        dsp_result=dsp_result,
        segment_records=segment_records,
        sensitivity=sensitivity,
    )
    if artifact_kind == "enhanced_output":
        fusion = apply_enhancement_residual_assessment(fusion, enhancement_context)
    dsp_support = extract_dsp_support(dsp_result)
    if dsp_support:
        dsp_vote_probabilities = {
            "healthy": float(1.0 - max(item["support"] for item in dsp_support.values())),
            **{fault: float(dsp_support.get(fault, {}).get("support", 0.0)) for fault in FUSION_FAULTS},
        }
        dsp_predicted = max(dsp_vote_probabilities, key=dsp_vote_probabilities.get)
        votes.append(
            {
                "model": "DSP Evidence",
                "feature_type": "dsp_physical_evidence",
                "predicted_class": dsp_predicted,
                "confidence": dsp_vote_probabilities[dsp_predicted],
                "probabilities": dsp_vote_probabilities,
                "dsp_faults": dsp_support,
                "weight": 0.30,
                "normalized_weight": 0.30,
                "fusion_group": "dsp_evidence",
                "segment_index": -1,
                "segment_start_seconds": 0.0,
            }
        )
    # Final decisions use the traceable hybrid support. Original ensemble outputs are
    # retained below for auditability and comparison.
    raw_ensemble_probabilities = _average_segment_probabilities(segment_probabilities)
    probabilities = dict(fusion["scores"])
    segment_predictions = [
        {
            "segment_index": item["segment_index"],
            "start_seconds": item["start_seconds"],
            "end_seconds": item["end_seconds"],
            "predicted_class": item["predicted_class"],
            "confidence": item["confidence"],
            "probabilities": dict(item["scores"]),
            "source_evidence": item["source_evidence"],
            "agreement": dict(item.get("agreement", {})),
            "fault_reliability": dict(item.get("fault_reliability", {})),
            "fault_burden_index": float(item.get("fault_burden_index", 0.0)),
            "fault_burden_reliability": float(item.get("fault_burden_reliability", 0.0)),
        }
        for item in fusion["segment_results"]
    ]

    evidence_probabilities = dict(probabilities)
    result = _finalize_result(audio_path, checkpoint_path, probabilities, votes, config)
    multi_fault_summary = _multi_fault_summary(
        evidence_probabilities,
        segment_predictions,
        config.class_labels,
        standardization.get("signal_fault_evidence", []),
    )
    multi_fault_summary = _reconcile_multi_fault_with_fusion(
        multi_fault_summary,
        fusion,
    )
    fused_detected = list(fusion.get("detected_faults", []))
    multi_fault_summary["detected_faults"] = fused_detected
    multi_fault_summary["detected_fault_count"] = len(fused_detected)
    multi_fault_summary["timeline_coverage"] = dict(fusion.get("timeline_coverage", {}))
    multi_fault_summary["fusion_method"] = fusion.get("method")
    _attach_review_secondary_evidence(result, multi_fault_summary)
    detected_faults = list(multi_fault_summary.get("detected_faults", []))
    possible_faults = list(multi_fault_summary.get("possible_secondary_faults", []))
    fusion = reconcile_composition_with_reported_faults(fusion, detected_faults)
    controlled_signal_composition = _controlled_signal_composition(
        audio_path,
        artifact_kind,
        float(standardization.get("source_duration_seconds", 0.0) or 0.0),
        fusion,
    )
    if len(detected_faults) > 1:
        names = ", ".join(label.replace("_", " ").title() for label in detected_faults)
        result["warning_level"] = "multi_fault"
        result["recommended_action"] = f"Multiple fault patterns detected ({names}). Inspect each listed fault source before accepting the transmission path."
    elif possible_faults and detected_faults:
        names = ", ".join(label.replace("_", " ").title() for label in possible_faults)
        result["warning_level"] = "review"
        result["recommended_action"] = f"Primary fault detected with possible secondary evidence ({names}). Review the detailed evidence before accepting the transmission path."
    elif possible_faults:
        names = ", ".join(label.replace("_", " ").title() for label in possible_faults)
        result["warning_level"] = "review"
        result["recommended_action"] = f"Primary result is {result['predicted_class'].replace('_', ' ').title()} with review-level evidence for {names}. Treat this as a review result, not a firm fault detection."
    elif (
        result.get("predicted_class") == "healthy"
        and not detected_faults
        and not possible_faults
        and float(result.get("confidence", 0.0) or 0.0) >= 0.72
    ):
        result["warning_level"] = "normal"
        result["recommended_action"] = "No reportable fault evidence crossed the review threshold. Treat the audio as healthy unless external context suggests otherwise."
    result.update(
        {
            "prediction_scope": "full_audio_segmented",
            "segments_analyzed": len(segment_records),
            "audio_standardization": standardization,
            "segment_predictions": segment_predictions,
            "detected_faults": detected_faults,
            "multi_fault_detected": len(detected_faults) > 1,
            "multi_fault_possible": bool(possible_faults),
            "multi_fault_summary": multi_fault_summary,
            "evaluation_ground_truth": {
                "available": bool(evaluation_reference_faults),
                "faults": list(evaluation_reference_faults),
                "source": "Fault Studio artifact metadata",
                "used_for_inference": False,
                "note": (
                    "Reference labels are retained only for evaluation and lineage. They do not alter "
                    "model probabilities, DSP evidence, fusion scores, thresholds, or reported classes."
                ),
            },
            "controlled_fault_audit": _controlled_fault_audit(
                list(evaluation_reference_faults), fusion
            ),
            "controlled_signal_composition": controlled_signal_composition,
            "audio_artifact_kind": artifact_kind,
            "display_probabilities": _average_vote_display_probabilities(votes, config.class_labels) or probabilities,
            "raw_ensemble_probabilities": raw_ensemble_probabilities,
            "hybrid_classifier_evidence": {
                "available": classifier_suite is not None and not classifier_error,
                "error": classifier_error,
                "runtime_compatibility": {
                    "status": "warning" if classifier_suite is not None and classifier_suite.compatibility_warnings else "compatible",
                    "warnings": sorted(set(classifier_suite.compatibility_warnings)) if classifier_suite is not None else [],
                },
                "segments": classifier_segments,
            },
            "model_runtime_compatibility": {
                "status": "warning" if _JOBLIB_COMPATIBILITY_WARNINGS else "compatible",
                "warnings": [warning for values in _JOBLIB_COMPATIBILITY_WARNINGS.values() for warning in values],
            },
            "dsp_analysis": dsp_result or {"available": False, "error": dsp_error},
            "dsp_error": dsp_error,
            "fusion": fusion,
            "timeline_coverage": dict(fusion.get("timeline_coverage", {})),
            "ensemble_weight_overrides": dict(ensemble_weights or {}),
            "sensitivity": {
                "value": sensitivity,
                "neutral_value": 50,
                "direction": "fault_sensitive" if sensitivity > 50 else "healthy_conservative" if sensitivity < 50 else "neutral",
                "note": "Sensitivity changes only the transparent multi-label reporting threshold. It does not modify any model, classifier, DSP, or fusion score.",
            },
        }
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = audio_path.stem[:80]
    emit(91, "Generating analysis plots" if export_plots else "Finalizing JSON analysis results")
    plot_paths = (
        _save_inference_plots(
            result,
            segment_predictions,
            votes,
            run,
            stem,
            timestamp,
            config,
        )
        if export_plots
        else {}
    )
    result["plot_paths"] = plot_paths
    json_relative_path = f"reports/inference_{stem}_{timestamp}.json"
    csv_relative_path = f"reports/inference_{stem}_{timestamp}.csv"
    result["json_report"] = str(run.root / json_relative_path)
    result["csv_report"] = str(run.root / csv_relative_path)
    csv_row = {
        "audio_path": result["audio_path"],
        "checkpoint": result["checkpoint"],
        "prediction_mode": result["prediction_mode"],
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "model_agreement": result["model_agreement"],
        "probability_margin": result["probability_margin"],
        "low_confidence": result["low_confidence"],
        "warning_level": result["warning_level"],
        "recommended_action": result["recommended_action"],
        "segments_analyzed": result["segments_analyzed"],
        "source_duration_seconds": standardization["source_duration_seconds"],
        "standardized_sample_rate_hz": standardization["sample_rate_hz"],
        "multi_fault_status": result["multi_fault_summary"]["status"],
        "multi_fault_detected_faults": ", ".join(result["multi_fault_summary"]["detected_faults"]),
        "multi_fault_possible_faults": ", ".join(result["multi_fault_summary"]["possible_secondary_faults"]),
        "detected_fault_count": result["multi_fault_summary"]["detected_fault_count"],
        "multi_fault_detected": result["multi_fault_detected"],
        "multi_fault_possible": result["multi_fault_possible"],
        "sensitivity": sensitivity,
        "sensitivity_direction": result["sensitivity"]["direction"],
    }
    for label, value in probabilities.items():
        csv_row[f"probability_{label}"] = value
    for item in result["multi_fault_summary"].get("class_evidence", []):
        label = item["class_name"]
        csv_row[f"{label}_decision"] = item.get("decision", "")
        csv_row[f"{label}_report_confidence"] = item.get("report_confidence", 0.0)
        csv_row[f"{label}_signal_score"] = item.get("signal_score", 0.0)
        csv_row[f"{label}_segment_share"] = item.get("segment_share", 0.0)
    save_json(run, result, json_relative_path)
    save_csv(run, [csv_row], csv_relative_path)
    emit(100, "Complete analysis is ready across all tabs")
    return result


def _comparison_source_name(vote: dict[str, Any]) -> str:
    feature = str(vote.get("feature_type", "")).lower()
    model = str(vote.get("model", "Evidence source"))
    normalized = f"{model} {feature}".lower()
    if "dsp" in normalized:
        return "DSP Evidence"
    if "binary_classifier" in normalized or "hybrid fault classifier" in normalized:
        return "Fault Classifiers"
    if "stft" in normalized:
        return "STFT CNN"
    if "mel" in normalized:
        return "Mel CNN"
    if "handcrafted" in normalized or "enhanced audio feature" in normalized:
        return "Feature Model"
    return model


def _comparison_vote_probabilities(vote: dict[str, Any], labels: list[str]) -> dict[str, float]:
    """Return the least-modified probability vector available for one vote."""

    raw = vote.get("raw_probabilities")
    reported = vote.get("probabilities")
    source = raw if isinstance(raw, dict) and any(label in raw for label in labels) else reported
    if not isinstance(source, dict):
        source = {}
    return {label: float(np.clip(float(source.get(label, 0.0) or 0.0), 0.0, 1.0)) for label in labels}


def _comparison_source_rows(
    result: dict[str, Any],
    labels: list[str],
    allowed_timestamp_keys: set[int] | None = None,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    segment_time_by_index = {
        int(item.get("segment_index", position) or position): int(
            round(float(item.get("start_seconds", 0.0) or 0.0) * 1000.0)
        )
        for position, item in enumerate(result.get("segment_predictions", []) or [], start=1)
        if isinstance(item, dict)
    }
    for vote in result.get("model_votes", []) or []:
        if not isinstance(vote, dict):
            continue
        source_name = _comparison_source_name(vote)
        if source_name != "DSP Evidence" and allowed_timestamp_keys is not None:
            timestamp_key: int | None = None
            if "segment_start_seconds" in vote:
                timestamp_key = int(round(float(vote.get("segment_start_seconds", 0.0) or 0.0) * 1000.0))
            elif vote.get("segment_index") is not None:
                timestamp_key = segment_time_by_index.get(int(vote.get("segment_index", 0) or 0))
            if timestamp_key is not None and timestamp_key not in allowed_timestamp_keys:
                continue
        grouped.setdefault(source_name, []).append(vote)

    rows: dict[str, dict[str, Any]] = {}
    for source_name, source_votes in grouped.items():
        vectors = [_comparison_vote_probabilities(vote, labels) for vote in source_votes]
        scores = {
            label: float(np.mean([vector[label] for vector in vectors])) if vectors else 0.0
            for label in labels
        }
        rows[source_name] = {
            "scores": scores,
            "top_class": max(scores, key=scores.get) if scores else "unknown",
            "window_count": len(source_votes) if source_name != "DSP Evidence" else 1,
            "weight": float(np.mean([
                float(vote.get("normalized_weight", vote.get("weight", 0.0)) or 0.0)
                for vote in source_votes
            ])) if source_votes else 0.0,
        }
    matched_fusion_vectors: list[dict[str, float]] = []
    if allowed_timestamp_keys is not None:
        for segment in result.get("segment_predictions", []) or []:
            if not isinstance(segment, dict):
                continue
            timestamp_key = int(round(float(segment.get("start_seconds", -1.0) or 0.0) * 1000.0))
            probabilities = segment.get("probabilities", {})
            if timestamp_key in allowed_timestamp_keys and isinstance(probabilities, dict):
                matched_fusion_vectors.append(
                    {label: float(probabilities.get(label, 0.0) or 0.0) for label in labels}
                )
    fusion_scores = (
        {
            label: float(np.mean([vector[label] for vector in matched_fusion_vectors]))
            for label in labels
        }
        if matched_fusion_vectors
        else result.get("fusion", {}).get("scores", {})
    )
    if not isinstance(fusion_scores, dict) or not fusion_scores:
        fusion_scores = result.get("probabilities", {})
    if isinstance(fusion_scores, dict):
        scores = {label: float(np.clip(float(fusion_scores.get(label, 0.0) or 0.0), 0.0, 1.0)) for label in labels}
        rows["Final Hybrid Fusion"] = {
            "scores": scores,
            "top_class": max(scores, key=scores.get) if scores else "unknown",
            "window_count": int(result.get("segments_analyzed", 0) or 0),
            "weight": 1.0,
        }
    return rows


def build_paired_model_comparison(
    baseline_result: dict[str, Any],
    enhanced_result: dict[str, Any],
    class_labels: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Build an auditable before/after comparison from matched inference runs."""

    labels = [str(label) for label in class_labels]
    baseline_starts = [
        float(item.get("start_seconds", 0.0) or 0.0)
        for item in baseline_result.get("segment_predictions", []) or []
        if isinstance(item, dict)
    ]
    enhanced_starts = [
        float(item.get("start_seconds", 0.0) or 0.0)
        for item in enhanced_result.get("segment_predictions", []) or []
        if isinstance(item, dict)
    ]
    baseline_keys = {int(round(value * 1000.0)) for value in baseline_starts}
    enhanced_keys = {int(round(value * 1000.0)) for value in enhanced_starts}
    matched_keys = baseline_keys & enhanced_keys
    before_rows = _comparison_source_rows(baseline_result, labels, matched_keys)
    after_rows = _comparison_source_rows(enhanced_result, labels, matched_keys)
    preferred_order = [
        "STFT CNN",
        "Mel CNN",
        "Feature Model",
        "Fault Classifiers",
        "DSP Evidence",
        "Final Hybrid Fusion",
    ]
    rows: list[dict[str, Any]] = []
    for source_name in preferred_order + sorted((set(before_rows) | set(after_rows)) - set(preferred_order)):
        before = before_rows.get(source_name)
        after = after_rows.get(source_name)
        if before is None and after is None:
            continue
        before_scores = dict((before or {}).get("scores", {}))
        after_scores = dict((after or {}).get("scores", {}))
        rows.append(
            {
                "source": source_name,
                "before_top_class": (before or {}).get("top_class", "unavailable"),
                "after_top_class": (after or {}).get("top_class", "unavailable"),
                "before": {label: float(before_scores.get(label, 0.0)) for label in labels},
                "after": {label: float(after_scores.get(label, 0.0)) for label in labels},
                "delta": {
                    label: float(after_scores.get(label, 0.0) - before_scores.get(label, 0.0))
                    for label in labels
                },
                "before_window_count": int((before or {}).get("window_count", 0) or 0),
                "after_window_count": int((after or {}).get("window_count", 0) or 0),
                "weight": float((after or before or {}).get("weight", 0.0) or 0.0),
            }
        )

    timestamps_match = bool(matched_keys)
    return {
        "method": "paired_original_enhanced_matched_windows",
        "baseline_audio_path": str(baseline_result.get("audio_path", "")),
        "enhanced_audio_path": str(enhanced_result.get("audio_path", "")),
        "matched_window_count": len(matched_keys),
        "baseline_window_count": len(baseline_keys),
        "enhanced_window_count": len(enhanced_keys),
        "omitted_edge_window_count": max(len(baseline_keys), len(enhanced_keys)) - len(matched_keys),
        "timestamps_match": timestamps_match,
        "class_labels": labels,
        "rows": rows,
        "calibration": {
            "applied": False,
            "reason": "No validation-fitted paired enhancement calibrator is packaged; raw branch outputs are retained.",
        },
        "interpretation": (
            "Negative fault deltas indicate lower measured support after enhancement. "
            "A zero delta is retained when a source remains saturated or unchanged."
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def batch_infer_folder(
    folder: Path,
    run: RunContext,
    config: AppConfig,
    checkpoint_path: Path,
    ensemble_weights: dict[str, float] | None = None,
    sensitivity: int = 50,
) -> dict[str, Any]:
    """Run inference on every supported audio file in a folder."""
    if not folder.exists():
        raise FileNotFoundError(f"Batch inference folder not found: {folder}")
    extensions = {ext.lower() for ext in config.dataset.audio_extensions}
    files = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in extensions)
    if not files:
        raise FileNotFoundError(f"No supported audio files found in {folder}")
    results = [
        predict_audio(path, run, config, checkpoint_path, ensemble_weights, sensitivity)
        for path in files
    ]
    rows = []
    for result in results:
        row = {
            "audio_path": result["audio_path"],
            "prediction_mode": result["prediction_mode"],
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "model_agreement": result["model_agreement"],
            "warning_level": result["warning_level"],
            "recommended_action": result["recommended_action"],
            "multi_fault_detected": result.get("multi_fault_detected", False),
            "multi_fault_possible": result.get("multi_fault_possible", False),
            "multi_fault_status": result.get("multi_fault_summary", {}).get("status", ""),
            "multi_fault_detected_faults": ", ".join(result.get("multi_fault_summary", {}).get("detected_faults", [])),
            "multi_fault_possible_faults": ", ".join(result.get("multi_fault_summary", {}).get("possible_secondary_faults", [])),
            "detected_fault_count": result.get("multi_fault_summary", {}).get("detected_fault_count", 0),
            "sensitivity": result.get("sensitivity", {}).get("value", 50),
        }
        for label, value in result["probabilities"].items():
            row[f"probability_{label}"] = value
        rows.append(row)
    csv_path = save_csv(run, rows, "reports/batch_inference_report.csv")
    json_path = save_json(run, results, "reports/batch_inference_report.json")
    return {"files_analyzed": len(results), "csv_report": str(csv_path), "json_report": str(json_path)}


def build_parser() -> argparse.ArgumentParser:
    """Create parser for direct module execution."""
    parser = argparse.ArgumentParser(description="AeroCom inference module")
    parser.add_argument("--audio", type=Path, required=True, help="Audio file to analyze.")
    parser.add_argument("--checkpoint", type=Path, help="Model checkpoint. Defaults to latest run checkpoint.")
    parser.add_argument("--sensitivity", type=int, choices=range(0, 101), default=50, metavar="0-100")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    checkpoint = args.checkpoint or find_latest_checkpoint(config, exclude_run=run.root)
    if checkpoint is None:
        raise SystemExit("No trained model checkpoint found. Train a model first.")
    result = predict_audio(args.audio, run, config, checkpoint, sensitivity=args.sensitivity)
    print(result)
