from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.fault_metadata import read_wav_fault_metadata, write_wav_fault_metadata

from src.dsp_engine.audio_processing import (
    audio_metadata,
    load_audio_with_info,
    match_level_for_measurement,
    peak_protect_with_gain,
    resample_audio,
    save_audio,
)
from src.dsp_engine.acceptance import (
    apply_physical_guardrails,
    evaluate_acceptance,
    measure_active_speech_preservation,
)
from src.dsp_engine.config import AppConfig, load_config
from src.dsp_engine.evaluation import summarize_improvements
from src.dsp_engine.evidence_schema import plot_definitions
from src.dsp_engine.fault_evidence import (
    analyze_clipping,
    analyze_fault_evidence,
)
from src.dsp_engine.fault_confidence import build_fault_confidence_report
from src.dsp_engine.hum_processing import remove_hum
from src.dsp_engine.neural_enhancement import (
    attenuation_limited_mix,
    enhance_with_clearvoice,
    enhance_with_deepfilter,
    neural_enhancement_available,
)
from src.dsp_engine.noise_estimation import estimate_noise_tracks
from src.dsp_engine.noise_reduction import reduce_noise
from src.dsp_engine.quality_metrics import (
    MetricValue,
    estimate_wada_snr,
    evaluate_reference_metrics,
    evaluate_non_reference_candidates,
    evaluate_non_reference_single,
)
from src.dsp_engine.reference_evaluation import build_reference_evaluation
from src.dsp_engine.research_registry import as_manifest
from src.dsp_engine.run_manager import (
    RunContext,
    artifact_reference,
    create_run_context,
    load_run_result,
    resolve_run_artifact,
    resolve_result_artifacts,
    save_json,
    setup_logging,
)
from src.dsp_engine.signal_analysis import analyze_signal

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnhancementRequest:
    source_audio_path: str
    analysis_only: bool = False
    analysis_report_path: str | None = None
    noise_reduction: bool = True
    noise_method: str = "auto"  # auto | omlsa | spectral_subtraction | wiener | neural_* | off
    noise_strength: int = 70
    spectral_floor_db: float = -26.0
    hum_reduction: bool = True
    hum_mode: str = "auto"  # auto | 50 | 60 | off
    enable_nisqa: bool = True
    enable_dnsmos: bool = True
    compute_device: str = "auto"  # auto | cpu | cuda
    export_plots: bool = False
    clean_reference_audio_path: str | None = None
    clean_reference_trust: str = "unverified"
    source_context: dict[str, Any] | None = None


class EnhancementPipeline:
    """Orchestrates one-input AeroCom analysis/enhancement without GUI dependencies."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._last_progress = 0

    def _emit(
        self, progress: Callable[[int, str], None] | None, p: int, msg: str
    ) -> None:
        LOGGER.info(msg)
        if progress:
            bounded = int(np.clip(int(p), 0, 100))
            self._last_progress = max(self._last_progress, bounded)
            progress(self._last_progress, msg)

    def _noise_recommended(self, analysis: dict[str, Any]) -> tuple[bool, str]:
        snr = analysis.get("estimated_snr_db")
        assessment = str(analysis.get("noise_assessment", "unknown"))
        flatness = float(analysis.get("spectral_flatness", 0.0) or 0.0)
        if (
            isinstance(snr, (int, float))
            and float(snr) < self.config.enhancement.auto_noise_snr_threshold_db
        ):
            tonal_note = " Tonal interference is handled first by the hum stage." if assessment == "tonal_dominant" else ""
            return (
                True,
                f"Estimated SNR {float(snr):.1f} dB is below the {self.config.enhancement.auto_noise_snr_threshold_db:.1f} dB automatic threshold.{tonal_note}",
            )
        if assessment == "tonal_dominant":
            return (
                False,
                "Low-flatness tonal energy is handled by the hum stage; remaining broadband-noise evidence is below the automatic threshold.",
            )
        if assessment in {"high", "moderate"}:
            return True, f"Noise evidence is {assessment}."
        if flatness >= 0.18:
            return (
                True,
                f"Spectral flatness ({flatness:.3f}) supports broadband-noise suppression.",
            )
        return (
            False,
            "Noise evidence is too weak for automatic suppression; the stage is skipped to protect speech.",
        )

    def _selection_snr(self, original: np.ndarray, candidate: np.ndarray, sr: int) -> float:
        """Fast, level-matched operational SNR used only to rank safe candidates."""

        measurement, _ = match_level_for_measurement(original, candidate, sr)
        tracks = estimate_noise_tracks(
            measurement,
            sr,
            n_fft=self.config.spectral.n_fft,
            hop_length=self.config.spectral.hop_length,
            smoothing=self.config.enhancement.noise_smoothing,
            minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
            window=self.config.spectral.window,
        )
        return float(tracks["estimated_snr_db"])

    def _select_quality_candidate(
        self,
        *,
        original: np.ndarray,
        noise_input: np.ndarray,
        requested_work: np.ndarray,
        sample_rate: int,
        request: EnhancementRequest,
        before_signal: dict[str, Any],
        before_fault: dict[str, Any],
        before_wada: Any,
        hum_applied: bool,
        initial_noise_result: dict[str, Any],
        initial_noise_diag: dict[str, np.ndarray],
        recommended: bool,
        gate_reason: str,
        clean_reference: np.ndarray | None,
        clean_reference_sample_rate: int | None,
        progress: Callable[[int, str], None] | None,
    ) -> dict[str, Any]:
        """Generate, batch-score and select the strongest perceptually safe output."""

        enhancement_applied = bool(
            hum_applied or initial_noise_result.get("applied")
        )
        if enhancement_applied:
            requested, requested_safety = peak_protect_with_gain(
                requested_work, self.config.audio.peak_limit
            )
        else:
            requested, requested_safety = original.copy(), 1.0

        records: dict[str, dict[str, Any]] = {}

        def add(
            key: str,
            audio: np.ndarray,
            *,
            mode: str,
            noise_result: dict[str, Any],
            noise_diag: dict[str, np.ndarray],
            applied: bool = True,
        ) -> None:
            protected, safety = peak_protect_with_gain(
                np.asarray(audio, dtype=np.float32), self.config.audio.peak_limit
            )
            records[key] = {
                "audio": protected,
                "mode": mode,
                "safety_gain": float(safety),
                "noise_result": noise_result,
                "noise_diag": noise_diag,
                "enhancement_applied": bool(applied),
            }

        records["requested"] = {
            "audio": requested,
            "mode": "requested",
            "safety_gain": float(requested_safety),
            "noise_result": deepcopy(initial_noise_result),
            "noise_diag": initial_noise_diag,
            "enhancement_applied": enhancement_applied,
        }
        # The unchanged, peak-safe reference is a real candidate, not a hidden
        # fallback. It guarantees that automatic search can explicitly BYPASS
        # enhancement when every processed candidate fails its guardrails.
        records["unchanged_reference"] = {
            "audio": original.copy(),
            "mode": "unchanged_reference",
            "safety_gain": 1.0,
            "noise_result": {
                "applied": False,
                "method": "none",
                "method_label": "Unchanged reference",
                "reason": "No processed candidate was safer and more useful than the source.",
                "recommended_from_analysis": recommended,
                "recommendation_reason": gate_reason,
            },
            "noise_diag": {},
            "enhancement_applied": False,
        }
        neural_note = "Not attempted outside automatic quality-optimized mode."
        automatic_search = bool(
            request.noise_method == "auto"
            and enhancement_applied
            and (request.enable_nisqa or request.enable_dnsmos)
        )
        if automatic_search and initial_noise_result.get("applied"):
            self._emit(
                progress, 68, "Building balanced, graded and neural candidates..."
            )
            balanced_parameters = {
                "strength": min(int(request.noise_strength), 35),
                "spectral_floor_db": max(float(request.spectral_floor_db), -12.0),
                "speech_absence_gain_db": max(
                    float(self.config.enhancement.speech_absence_gain_db), -10.0
                ),
            }
            balanced, balanced_result, balanced_diag = reduce_noise(
                noise_input,
                sample_rate,
                method="auto",
                smoothing=self.config.enhancement.noise_smoothing,
                minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
                n_fft=self.config.spectral.n_fft,
                hop_length=self.config.spectral.hop_length,
                block_seconds=self.config.audio.long_audio_block_seconds,
                decision_directed_alpha=self.config.enhancement.decision_directed_alpha,
                crossfade_seconds=self.config.audio.crossfade_seconds,
                window=self.config.spectral.window,
                progress=lambda fraction, message: self._emit(
                    progress, 68 + int(4 * fraction), f"Balanced candidate: {message}"
                ),
                **balanced_parameters,
            )
            balanced_result.update(
                {
                    "recommended_from_analysis": recommended,
                    "recommendation_reason": gate_reason,
                    "automatic_candidate": "balanced_omlsa",
                }
            )
            add(
                "balanced_omlsa",
                balanced,
                mode="automatic_balanced_omlsa",
                noise_result=balanced_result,
                noise_diag=balanced_diag,
            )

            # Severe ATC noise can remain above the detector threshold after
            # the requested candidate. Evaluate one stronger candidate, but
            # retain it only when the same perceptual and physical guardrails
            # used for every other candidate pass.
            strong_parameters = {
                "strength": max(int(request.noise_strength), 90),
                "spectral_floor_db": min(float(request.spectral_floor_db), -24.0),
                "speech_absence_gain_db": min(
                    float(self.config.enhancement.speech_absence_gain_db), -24.0
                ),
            }
            strong, strong_result, strong_diag = reduce_noise(
                noise_input,
                sample_rate,
                method="auto",
                smoothing=self.config.enhancement.noise_smoothing,
                minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
                n_fft=self.config.spectral.n_fft,
                hop_length=self.config.spectral.hop_length,
                block_seconds=self.config.audio.long_audio_block_seconds,
                decision_directed_alpha=self.config.enhancement.decision_directed_alpha,
                crossfade_seconds=self.config.audio.crossfade_seconds,
                window=self.config.spectral.window,
                progress=lambda fraction, message: self._emit(
                    progress, 72 + int(3 * fraction), f"Strong candidate: {message}"
                ),
                **strong_parameters,
            )
            strong_result.update(
                {
                    "recommended_from_analysis": recommended,
                    "recommendation_reason": gate_reason,
                    "automatic_candidate": "strong_omlsa",
                    "safety_policy": "Eligible only after perceptual and physical acceptance checks",
                }
            )
            add(
                "strong_omlsa",
                strong,
                mode="automatic_strong_omlsa",
                noise_result=strong_result,
                noise_diag=strong_diag,
            )

            maximum_parameters = {
                "strength": 100,
                "spectral_floor_db": min(float(request.spectral_floor_db), -36.0),
                "speech_absence_gain_db": min(
                    float(self.config.enhancement.speech_absence_gain_db), -34.0
                ),
            }
            maximum, maximum_result, maximum_diag = reduce_noise(
                noise_input,
                sample_rate,
                method="auto",
                smoothing=self.config.enhancement.noise_smoothing,
                minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
                n_fft=self.config.spectral.n_fft,
                hop_length=self.config.spectral.hop_length,
                block_seconds=self.config.audio.long_audio_block_seconds,
                decision_directed_alpha=self.config.enhancement.decision_directed_alpha,
                crossfade_seconds=self.config.audio.crossfade_seconds,
                window=self.config.spectral.window,
                progress=lambda fraction, message: self._emit(
                    progress, 75 + int(3 * fraction), f"Maximum candidate: {message}"
                ),
                **maximum_parameters,
            )
            maximum_result.update(
                {
                    "recommended_from_analysis": recommended,
                    "recommendation_reason": gate_reason,
                    "automatic_candidate": "maximum_omlsa",
                    "safety_policy": (
                        "Maximum suppression is eligible only when every available "
                        "perceptual and physical speech-preservation guardrail passes"
                    ),
                }
            )
            add(
                "maximum_omlsa",
                maximum,
                mode="automatic_maximum_omlsa",
                noise_result=maximum_result,
                noise_diag=maximum_diag,
            )

            legacy_safe_parameters = {
                "strength": min(int(request.noise_strength), 10),
                "spectral_floor_db": max(float(request.spectral_floor_db), -6.0),
                "speech_absence_gain_db": max(
                    float(self.config.enhancement.speech_absence_gain_db), -4.0
                ),
            }
            legacy_safe, legacy_safe_result, legacy_safe_diag = reduce_noise(
                noise_input,
                sample_rate,
                method="auto",
                smoothing=self.config.enhancement.noise_smoothing,
                minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
                n_fft=self.config.spectral.n_fft,
                hop_length=self.config.spectral.hop_length,
                block_seconds=self.config.audio.long_audio_block_seconds,
                decision_directed_alpha=self.config.enhancement.decision_directed_alpha,
                crossfade_seconds=self.config.audio.crossfade_seconds,
                window=self.config.spectral.window,
                progress=lambda fraction, message: self._emit(
                    progress,
                    72 + int(2 * fraction),
                    f"Legacy-safe benchmark candidate: {message}",
                ),
                **legacy_safe_parameters,
            )
            legacy_safe_result.update(
                {
                    "recommended_from_analysis": recommended,
                    "recommendation_reason": gate_reason,
                    "automatic_candidate": "legacy_safe",
                    "benchmark_role": "Previous single conservative fallback",
                }
            )
            add(
                "legacy_safe",
                legacy_safe,
                mode="legacy_automatic_conservative_backoff",
                noise_result=legacy_safe_result,
                noise_diag=legacy_safe_diag,
            )

            for alpha in (0.95, 0.90, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10):
                key = f"omlsa_blend_{int(round(alpha * 100)):02d}"
                info = deepcopy(initial_noise_result)
                info.update(
                    {
                        "method_label": "Quality-limited OM-LSA blend",
                        "automatic_candidate": key,
                        "blend_fraction": alpha,
                        "reason": "A graded share of the requested OM-LSA suppression was evaluated by the perceptual controller.",
                    }
                )
                add(
                    key,
                    noise_input + alpha * (requested_work - noise_input),
                    mode="automatic_omlsa_blend",
                    noise_result=info,
                    noise_diag=initial_noise_diag,
                )

            available, neural_note = neural_enhancement_available()
            if available:
                neural_notes: list[str] = []

                def add_neural_family(
                    family: str,
                    neural_full: np.ndarray,
                    neural_result: dict[str, Any],
                ) -> None:
                    for suffix, limit_db in (
                        ("full", None),
                        ("limit_18db", 18.0),
                        ("limit_12db", 12.0),
                        ("limit_6db", 6.0),
                    ):
                        key = f"{family}_{suffix}"
                        audio = (
                            neural_full
                            if limit_db is None
                            else attenuation_limited_mix(requested, neural_full, limit_db)
                        )
                        info = deepcopy(neural_result)
                        info.update(
                            {
                                "recommended_from_analysis": recommended,
                                "recommendation_reason": gate_reason,
                                "automatic_candidate": key,
                                "attenuation_limit_db": limit_db,
                                "candidate_family": family,
                            }
                        )
                        add(
                            key,
                            audio,
                            mode="automatic_dsp_then_ai",
                            noise_result=info,
                            noise_diag={},
                        )

                # Evaluate both installed neural approaches independently. A
                # backend failing must not suppress candidates from the other.
                try:
                    clearvoice_audio, clearvoice_result = enhance_with_clearvoice(
                        requested,
                        sample_rate,
                        compute_device=request.compute_device,
                        block_seconds=self.config.audio.long_audio_block_seconds,
                        crossfade_seconds=max(0.25, self.config.audio.crossfade_seconds),
                        progress=lambda fraction, message: self._emit(
                            progress, 72 + int(3 * fraction), message
                        ),
                    )
                    if clearvoice_result.get("applied"):
                        add_neural_family(
                            "clearvoice", clearvoice_audio, clearvoice_result
                        )
                        neural_notes.append("ClearVoice MossFormerGAN evaluated")
                except Exception as exc:
                    neural_notes.append(f"ClearVoice unavailable: {exc}")

                try:
                    deepfilter_audio, deepfilter_result = enhance_with_deepfilter(
                        requested,
                        sample_rate,
                        block_seconds=self.config.audio.long_audio_block_seconds,
                        crossfade_seconds=max(0.08, self.config.audio.crossfade_seconds),
                        progress=lambda fraction, message: self._emit(
                            progress, 75 + int(3 * fraction), message
                        ),
                    )
                    if deepfilter_result.get("applied"):
                        add_neural_family(
                            "deepfilter", deepfilter_audio, deepfilter_result
                        )
                        neural_notes.append("DeepFilterNet 3 evaluated")
                except Exception as exc:
                    neural_notes.append(f"DeepFilterNet unavailable: {exc}")
                neural_note = "; ".join(neural_notes) or neural_note
        elif automatic_search and hum_applied:
            self._emit(
                progress,
                68,
                "Building quality-limited hum-cancellation candidates...",
            )
            neural_note = "Not used because broadband-noise suppression was not indicated."
            for alpha in (0.95, 0.90, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10):
                key = f"hum_blend_{int(round(alpha * 100)):02d}"
                info = deepcopy(initial_noise_result)
                info.update(
                    {
                        "automatic_candidate": key,
                        "hum_blend_fraction": alpha,
                        "reason": "A graded share of adaptive hum cancellation was evaluated by the perceptual controller.",
                    }
                )
                add(
                    key,
                    original + alpha * (requested_work - original),
                    mode="automatic_hum_blend",
                    noise_result=info,
                    noise_diag={},
                )

        manual_neural = request.noise_method in {
            "neural_auto", "neural_clearvoice", "neural_deepfilter"
        }
        if manual_neural:
            self._emit(progress, 68, "Running the selected neural enhancement after DSP...")
            available, neural_note = neural_enhancement_available()
            neural_notes: list[str] = []

            def add_manual_neural_family(
                family: str,
                neural_full: np.ndarray,
                neural_result: dict[str, Any],
            ) -> None:
                for suffix, limit_db in (
                    ("full", None),
                    ("limit_18db", 18.0),
                    ("limit_12db", 12.0),
                    ("limit_6db", 6.0),
                ):
                    key = f"manual_{family}_{suffix}"
                    audio = neural_full if limit_db is None else attenuation_limited_mix(
                        requested, neural_full, limit_db
                    )
                    info = deepcopy(neural_result)
                    info.update(
                        {
                            "recommended_from_analysis": recommended,
                            "recommendation_reason": gate_reason,
                            "manual_candidate": key,
                            "attenuation_limit_db": limit_db,
                            "candidate_family": family,
                        }
                    )
                    add(
                        key,
                        audio,
                        mode="manual_dsp_then_ai",
                        noise_result=info,
                        noise_diag={},
                    )

            if available:
                if request.noise_method in {"neural_auto", "neural_clearvoice"}:
                    try:
                        audio, info = enhance_with_clearvoice(
                            requested,
                            sample_rate,
                            compute_device=request.compute_device,
                            block_seconds=self.config.audio.long_audio_block_seconds,
                            crossfade_seconds=max(0.25, self.config.audio.crossfade_seconds),
                            progress=lambda fraction, message: self._emit(
                                progress, 69 + int(3 * fraction), message
                            ),
                        )
                        if info.get("applied"):
                            add_manual_neural_family("clearvoice", audio, info)
                            neural_notes.append("ClearVoice MossFormerGAN evaluated")
                    except Exception as exc:
                        neural_notes.append(f"ClearVoice unavailable: {exc}")
                if request.noise_method in {"neural_auto", "neural_deepfilter"}:
                    try:
                        audio, info = enhance_with_deepfilter(
                            requested,
                            sample_rate,
                            block_seconds=self.config.audio.long_audio_block_seconds,
                            crossfade_seconds=max(0.08, self.config.audio.crossfade_seconds),
                            progress=lambda fraction, message: self._emit(
                                progress, 72 + int(3 * fraction), message
                            ),
                        )
                        if info.get("applied"):
                            add_manual_neural_family("deepfilter", audio, info)
                            neural_notes.append("DeepFilterNet 3 evaluated")
                    except Exception as exc:
                        neural_notes.append(f"DeepFilterNet unavailable: {exc}")
            neural_note = "; ".join(neural_notes) or neural_note

        audio_candidates = {key: record["audio"] for key, record in records.items()}
        wadas = {
            key: estimate_wada_snr(
                audio,
                sample_rate,
                target_rate=self.config.audio.wada_sample_rate,
            )
            for key, audio in audio_candidates.items()
        }
        enabled = [
            name
            for name, use in (("NISQA", request.enable_nisqa), ("DNSMOS", request.enable_dnsmos))
            if use
        ]
        message = (
            f"Scoring {len(records)} synchronized candidates with {' and '.join(enabled)}..."
            if enabled
            else "Quality models skipped; retaining only the explicitly requested candidate."
        )
        self._emit(progress, 78, message)
        before_quality, qualities = evaluate_non_reference_candidates(
            original,
            audio_candidates,
            sample_rate,
            enable_nisqa=request.enable_nisqa,
            enable_dnsmos=request.enable_dnsmos,
            before_wada=before_wada,
            after_wada=wadas,
            segment_seconds=self.config.metrics.quality_segment_seconds,
            segment_count=self.config.metrics.quality_segment_count,
            max_total_seconds=self.config.metrics.max_quality_audio_seconds,
            compute_device=request.compute_device,
            progress=lambda fraction, detail: self._emit(
                progress,
                78 + int(5 * fraction),
                detail,
            ),
        )
        for key, record in records.items():
            record["quality"] = qualities[key]
            record["acceptance"] = evaluate_acceptance(
                before_quality,
                qualities[key],
                enhancement_applied=bool(record["enhancement_applied"]),
                thresholds=self.config.acceptance,
            )
            measurement_audio, _ = match_level_for_measurement(
                original, record["audio"], sample_rate
            )
            candidate_fault, _ = analyze_fault_evidence(
                measurement_audio,
                sample_rate,
                self.config.fault_evidence,
            )
            # Clipping must be measured on the delivered samples rather than the
            # level-matched measurement copy used by the other physical checks.
            candidate_clipping, _ = analyze_clipping(
                record["audio"],
                sample_rate,
                near_peak_fraction=self.config.fault_evidence.clipping_near_peak_fraction,
                flat_delta=self.config.fault_evidence.clipping_flat_delta,
                frame_ms=self.config.fault_evidence.clipping_frame_ms,
            )
            candidate_fault["clipping"] = candidate_clipping
            speech_preservation = measure_active_speech_preservation(
                original,
                record["audio"],
                sample_rate,
            )
            record["physical_fault_summary"] = {
                **candidate_fault,
                "speech_preservation": speech_preservation,
            }
            apply_physical_guardrails(
                record["acceptance"],
                before_fault,
                record["physical_fault_summary"],
            )
            record["estimated_snr_db"] = self._selection_snr(
                original, record["audio"], sample_rate
            )
            if clean_reference is not None and clean_reference_sample_rate is not None:
                record["reference_metrics"] = evaluate_reference_metrics(
                    clean_reference,
                    clean_reference_sample_rate,
                    record["audio"],
                    sample_rate,
                    enable_pesq=False,
                    enable_stoi=False,
                )

            loss_value = speech_preservation.get("active_speech_loss_fraction")
            level_value = speech_preservation.get("active_speech_level_mae_db")
            correlation_value = speech_preservation.get(
                "active_speech_envelope_correlation"
            )
            preservation_passed = bool(speech_preservation.get("available")) and (
                isinstance(loss_value, (int, float))
                and float(loss_value) <= 0.05
                and isinstance(level_value, (int, float))
                and float(level_value) <= 4.0
                and isinstance(correlation_value, (int, float))
                and float(correlation_value) >= 0.65
            )
            new_supported_faults: list[str] = []
            physical_deltas: dict[str, dict[str, Any]] = {}
            for label in ("clipping", "band_limited", "frequency_drift", "fading"):
                before_item = before_fault.get(label, {}) if isinstance(before_fault, dict) else {}
                after_item = candidate_fault.get(label, {}) if isinstance(candidate_fault, dict) else {}
                before_score = (
                    float(before_item.get("evidence_score", 0.0) or 0.0)
                    if isinstance(before_item, dict)
                    else 0.0
                )
                after_score = (
                    float(after_item.get("evidence_score", 0.0) or 0.0)
                    if isinstance(after_item, dict)
                    else 0.0
                )
                physically_supported = bool(
                    isinstance(after_item, dict) and after_item.get("supported") is True
                )
                if label == "frequency_drift":
                    physically_supported = physically_supported and bool(
                        after_item.get("physical_drift_available")
                        and after_item.get("mode") == "stable_anchor"
                    )
                    # Denoising can expose a speech F0/formant peak that the
                    # single-ended detector then calls a new stable anchor. If
                    # its trajectory agrees with the original speech-only
                    # fallback, it is the same speech component, not introduced
                    # channel drift. A genuinely new trajectory remains eligible
                    # as physical evidence.
                    if physically_supported and isinstance(before_item, dict):
                        before_mean = before_item.get("mean_tracked_frequency_hz")
                        after_mean = after_item.get("mean_tracked_frequency_hz")
                        before_span = before_item.get("peak_to_peak_deviation_hz")
                        after_span = after_item.get("peak_to_peak_deviation_hz")
                        before_rate = before_item.get("drift_rate_hz_per_s")
                        after_rate = after_item.get("drift_rate_hz_per_s")
                        paired_values = (
                            before_mean,
                            after_mean,
                            before_span,
                            after_span,
                            before_rate,
                            after_rate,
                        )
                        if (
                            not before_item.get("physical_drift_available")
                            and all(isinstance(value, (int, float)) for value in paired_values)
                            and abs(float(after_mean) - float(before_mean))
                            <= max(20.0, 0.15 * abs(float(before_mean)))
                            and float(after_span) <= 1.25 * float(before_span) + 5.0
                            and abs(float(after_rate))
                            <= 1.50 * abs(float(before_rate)) + 0.15
                        ):
                            physically_supported = False
                if label == "fading" and preservation_passed:
                    # A quieter background can raise the whole-recording fading
                    # statistic. It is not a new speech fault when the original-
                    # referenced active-speech envelope remains preserved.
                    physically_supported = False
                introduced = bool(
                    physically_supported
                    and before_score < 0.35
                    and after_score >= 0.65
                    and after_score - before_score >= 0.20
                )
                if introduced:
                    new_supported_faults.append(label)
                physical_deltas[label] = {
                    "before_support": before_score,
                    "after_support": after_score,
                    "after_physically_supported": physically_supported,
                    "introduced": introduced,
                }
            record["new_supported_faults"] = new_supported_faults
            record["physical_fault_deltas"] = physical_deltas

        # Candidate ranking must use one measurement implementation on both
        # sides.  The full report's SNR and the fast selection SNR serve
        # different purposes; mixing them made the unchanged candidate appear
        # to have a non-zero "gain" in the candidate audit.
        base_snr = float(records["unchanged_reference"]["estimated_snr_db"])
        reference_base = records["unchanged_reference"].get("reference_metrics", {})

        def reference_delta(record: dict[str, Any], key: str) -> float:
            before_value = reference_base.get(key, {}).get("value")
            after_value = record.get("reference_metrics", {}).get(key, {}).get("value")
            if isinstance(before_value, (int, float)) and isinstance(after_value, (int, float)):
                return float(after_value - before_value)
            return 0.0

        def quality_delta(
            after: dict[str, Any], group: str, key: str
        ) -> float:
            before_group = before_quality.get(group, {}) if isinstance(before_quality, dict) else {}
            after_group = after.get(group, {}) if isinstance(after, dict) else {}
            before_value = (
                before_group.get("values", {}).get(key)
                if isinstance(before_group, dict) and before_group.get("available")
                else None
            )
            after_value = (
                after_group.get("values", {}).get(key)
                if isinstance(after_group, dict) and after_group.get("available")
                else None
            )
            if isinstance(before_value, (int, float)) and isinstance(after_value, (int, float)):
                return float(after_value - before_value)
            return 0.0

        def utility(item: tuple[str, dict[str, Any]]) -> float:
            """Auditable multi-objective utility for already-safe candidates."""

            record = item[1]
            snr_delta = float(record["estimated_snr_db"]) - base_snr
            mos_delta = quality_delta(record["quality"], "nisqa", "mos")
            noisiness_delta = quality_delta(
                record["quality"], "nisqa", "noisiness"
            )
            background_delta = quality_delta(
                record["quality"], "dnsmos", "mos_background"
            )
            signal_delta = quality_delta(
                record["quality"], "dnsmos", "mos_signal"
            )
            warnings = sum(
                check.get("status") == "warn"
                for check in record["acceptance"].get("checks", [])
            )
            preservation = record.get("physical_fault_summary", {}).get(
                "speech_preservation", {}
            )
            speech_loss = float(preservation.get("active_speech_loss_fraction", 0.0) or 0.0)
            level_error = float(preservation.get("active_speech_level_mae_db", 0.0) or 0.0)
            components = {
                "estimated_snr_delta_db": snr_delta,
                "nisqa_mos_delta": mos_delta,
                "nisqa_noisiness_delta": noisiness_delta,
                "dnsmos_background_delta": background_delta,
                "dnsmos_signal_delta": signal_delta,
                "warning_count": int(warnings),
                "active_speech_loss_fraction": speech_loss,
                "active_speech_level_mae_db": level_error,
                "new_supported_fault_count": len(record.get("new_supported_faults", [])),
                "reference_snr_delta_db": reference_delta(record, "snr_db"),
                "reference_si_sdr_delta_db": reference_delta(record, "si_sdr_db"),
            }
            score = (
                snr_delta
                + 3.0 * mos_delta
                + 2.0 * noisiness_delta
                + 2.0 * background_delta
                + 1.5 * signal_delta
                - 0.50 * warnings
                - 12.0 * speech_loss
                - 0.20 * level_error
                - 25.0 * len(record.get("new_supported_faults", []))
                + 2.0 * components["reference_snr_delta_db"]
                + 3.0 * components["reference_si_sdr_delta_db"]
            )
            record["selection_utility_components"] = components
            record["selection_utility"] = float(score)
            return float(score)

        eligible = [
            item
            for item in records.items()
            if item[0] != "unchanged_reference"
            and item[1]["enhancement_applied"]
            and item[1]["acceptance"]["status"] in {"ACCEPT", "WARN"}
            and reference_delta(item[1], "snr_db") >= -0.25
            and reference_delta(item[1], "si_sdr_db") >= -0.25
        ]
        fault_clean_eligible = [
            item for item in eligible if not item[1].get("new_supported_faults")
        ]
        if fault_clean_eligible:
            eligible = fault_clean_eligible
        if eligible:
            selected_key, selected = max(eligible, key=utility)
        else:
            # The source is a safety fallback only. Allowing its zero-change score
            # to compete with valid processed candidates made automatic mode prefer
            # no processing whenever the quality estimates were slightly noisy.
            selected_key, selected = "unchanged_reference", records["unchanged_reference"]
            utility((selected_key, selected))

        attempts = []
        for number, (key, record) in enumerate(records.items(), start=1):
            if "selection_utility" not in record:
                utility((key, record))
            decision = record["acceptance"]
            info = record["noise_result"]
            attempts.append(
                {
                    "attempt": number,
                    "candidate": key,
                    "mode": record["mode"],
                    "selected": key == selected_key,
                    "status": decision["status"],
                    "reason": decision["reason"],
                    "checks": deepcopy(decision["checks"]),
                    "estimated_snr_db": float(record["estimated_snr_db"]),
                    "estimated_snr_delta_db": float(
                        record["estimated_snr_db"] - base_snr
                    ),
                    "selection_utility": float(record["selection_utility"]),
                    "selection_utility_components": deepcopy(
                        record["selection_utility_components"]
                    ),
                    "noise_parameters": {
                        name: info.get(name)
                        for name in (
                            "strength",
                            "spectral_floor_db",
                            "speech_absence_gain_db",
                            "blend_fraction",
                            "hum_blend_fraction",
                            "attenuation_limit_db",
                        )
                    },
                    "physical_fault_summary": deepcopy(
                        record.get("physical_fault_summary", {})
                    ),
                    "physical_fault_deltas": deepcopy(
                        record.get("physical_fault_deltas", {})
                    ),
                    "new_supported_faults": list(
                        record.get("new_supported_faults", [])
                    ),
                    "reference_metrics": deepcopy(record.get("reference_metrics", {})),
                }
            )

        acceptance = selected["acceptance"]
        if automatic_search or manual_neural:
            acceptance["reason"] = (
                f"Quality-controlled candidate search selected {selected_key} from "
                f"{len(records)} candidates. {acceptance['reason']}"
            )
        acceptance["attempts"] = attempts
        acceptance["selection"] = {
            "policy": (
                "Exclude reverted candidates, then maximize an auditable utility of "
                "level-matched SNR improvement, NISQA/DNSMOS improvement, warning "
                "penalties, and original-referenced active-speech preservation. When "
                "available, candidates without a newly supported physical fault are "
                "preferred before utility ranking. With a verified clean lineage baseline, "
                "candidates that regress reference SNR or SI-SDR are excluded and the "
                "reference improvements contribute to ranking."
            ),
            "selected_candidate": selected_key,
            "candidate_count": len(records),
            "neural_backend_note": neural_note,
        }
        noise_result = selected["noise_result"]
        noise_result.update(
            {
                "automatic_quality_search": automatic_search,
                "manual_neural_search": manual_neural,
                "selected_candidate": selected_key,
                "candidate_count": len(records),
                "neural_backend_note": neural_note,
            }
        )
        method_representatives: dict[str, dict[str, Any]] = {}
        if clean_reference is not None:
            for key, record in records.items():
                if key == "unchanged_reference" or not record.get("enhancement_applied"):
                    continue
                mode = str(record.get("mode", key))
                current = method_representatives.get(mode)
                if current is None or float(record["selection_utility"]) > float(current["selection_utility"]):
                    method_representatives[mode] = {
                        "candidate": key,
                        "audio": record["audio"],
                        "selection_utility": float(record["selection_utility"]),
                        "reference_metrics": deepcopy(record.get("reference_metrics", {})),
                    }
        return {
            "candidate": np.asarray(selected["audio"], dtype=np.float32),
            "final_safety_gain": float(selected["safety_gain"]),
            "candidate_wada": wadas[selected_key],
            "before_quality": before_quality,
            "candidate_quality": selected["quality"],
            "acceptance": acceptance,
            "noise_result": noise_result,
            "noise_diag": selected["noise_diag"],
            "selected_key": selected_key,
            "hum_blend_fraction": noise_result.get("hum_blend_fraction"),
            "reference_method_candidates": method_representatives,
        }

    @staticmethod
    def _serialize(
        prefix: str, tracks: dict[str, np.ndarray], payload: dict[str, np.ndarray]
    ) -> None:
        for k, v in tracks.items():
            payload[f"{prefix}_{k}"] = np.asarray(v, dtype=np.float32)

    @staticmethod
    def _metric(group: dict[str, Any], key: str) -> float | None:
        if not isinstance(group, dict) or not group.get("available"):
            return None
        v = group.get("values", {}).get(key)
        return float(v) if isinstance(v, (int, float)) else None

    @staticmethod
    def _delta(before: Any, after: Any) -> float | None:
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            return float(after - before)
        return None

    @staticmethod
    def _first_not_none(*values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return None

    def _build_comparison(
        self,
        before_signal: dict[str, Any],
        after_signal: dict[str, Any],
        before_quality: dict[str, Any],
        after_quality: dict[str, Any],
        hum_result: dict[str, Any],
    ) -> dict[str, Any]:
        noise = {
            "broadband_noise_temporal_occupancy_percent": {
                "before": before_signal.get("broadband_noise_temporal_occupancy_percent"),
                "after": after_signal.get("broadband_noise_temporal_occupancy_percent"),
                "change": self._delta(
                    before_signal.get("broadband_noise_temporal_occupancy_percent"),
                    after_signal.get("broadband_noise_temporal_occupancy_percent"),
                ),
                "desired": "lower",
                "note": (
                    "Full-recording frame occupancy using the documented low-SNR and "
                    "speech-band-flatness gate after analysis-only hum rejection."
                ),
            },
            "estimated_noise_floor_db": {
                "before": before_signal.get("estimated_noise_floor_db"),
                "after": after_signal.get("estimated_noise_floor_db"),
                "change": self._delta(
                    before_signal.get("estimated_noise_floor_db"),
                    after_signal.get("estimated_noise_floor_db"),
                ),
                "desired": "lower",
            },
            "estimated_noise_psd": {
                "before": before_signal.get("estimated_noise_psd_median_db_hz"),
                "after": after_signal.get("estimated_noise_psd_median_db_hz"),
                "change": self._delta(
                    before_signal.get("estimated_noise_psd_median_db_hz"),
                    after_signal.get("estimated_noise_psd_median_db_hz"),
                ),
                "desired": "lower unwanted power",
                "note": "Scalar summary is median estimated PSD; the full frequency-resolved estimate is shown in the plot.",
            },
            "estimated_snr_db": {
                "before": before_signal.get("estimated_snr_db"),
                "after": after_signal.get("estimated_snr_db"),
                "change": self._delta(
                    before_signal.get("estimated_snr_db"),
                    after_signal.get("estimated_snr_db"),
                ),
                "desired": "higher",
            },
            "wada_snr_db": {
                "before": before_quality.get("wada_snr_db", {}).get("value")
                if before_quality.get("wada_snr_db", {}).get("available")
                else None,
                "after": after_quality.get("wada_snr_db", {}).get("value")
                if after_quality.get("wada_snr_db", {}).get("available")
                else None,
                "desired": "higher when valid",
            },
            "bandwise_noise_power": {},
        }
        noise["wada_snr_db"]["change"] = self._delta(
            noise["wada_snr_db"]["before"], noise["wada_snr_db"]["after"]
        )
        all_bands = sorted(
            set(before_signal.get("bandwise_noise_power", {}))
            & set(after_signal.get("bandwise_noise_power", {}))
        )
        for band in all_bands:
            b = float(before_signal.get("bandwise_noise_power", {}).get(band, 0.0))
            a = float(after_signal.get("bandwise_noise_power", {}).get(band, 0.0))
            noise["bandwise_noise_power"][band] = {
                "before": b,
                "after": a,
                "attenuation_db": float(10 * np.log10(max(b, 1e-20) / max(a, 1e-20))),
                "desired": "lower",
            }

        harmonics = hum_result.get("harmonics", []) if hum_result.get("applied") else []
        before_hum = before_signal.get("hum", {})
        after_hum = after_signal.get("hum", {})
        # Compare like with like. The adaptive canceller's internal narrow-bin
        # power estimate is useful for control but is not interchangeable with
        # the wider detector estimate reported by analyze_signal.
        total_hum_before = self._first_not_none(
            before_hum.get("total_hum_power_db"),
            hum_result.get("total_hum_power_before_db"),
        )
        total_hum_after = self._first_not_none(
            after_hum.get("total_hum_power_db"),
            hum_result.get("total_hum_power_after_db"),
        )
        total_hum_attenuation = None
        if isinstance(total_hum_before, (int, float)) and isinstance(
            total_hum_after, (int, float)
        ):
            total_hum_attenuation = float(total_hum_before - total_hum_after)
        hum = {
            "detected_before": bool(before_hum.get("detected")),
            "detected_after": bool(after_hum.get("detected")),
            "hum_family": self._first_not_none(
                hum_result.get("family_hz"), before_hum.get("family_hz")
            ),
            "fundamental_frequency_hz": self._first_not_none(
                hum_result.get("analysis", {}).get("fundamental_hz"),
                before_hum.get("fundamental_hz"),
            ),
            "fundamental_power_before_db": self._first_not_none(
                before_hum.get("fundamental_power_db"),
                hum_result.get("fundamental_power_before_db"),
                harmonics[0].get("before_power_db") if harmonics else None,
            ),
            "fundamental_power_after_db": self._first_not_none(
                after_hum.get("fundamental_power_db"),
                hum_result.get("fundamental_power_after_db"),
                harmonics[0].get("after_power_db") if harmonics else None,
            ),
            "fundamental_peak_prominence_db": self._first_not_none(
                before_hum.get("fundamental_prominence_db"),
                hum_result.get("fundamental_peak_prominence_db"),
            ),
            "fundamental_peak_prominence_after_db": after_hum.get(
                "fundamental_prominence_db"
            ),
            "frequency_offset_before_millihz": before_hum.get("frequency_offset_millihz"),
            "frequency_offset_after_millihz": after_hum.get("frequency_offset_millihz"),
            "frequency_stability_before_millihz": (
                before_hum.get("stationarity", {}) or {}
            ).get("frequency_std_millihz"),
            "frequency_stability_after_millihz": (
                after_hum.get("stationarity", {}) or {}
            ).get("frequency_std_millihz"),
            "temporal_occupancy_before_percent": (
                before_hum.get("stationarity", {}) or {}
            ).get("temporal_occupancy_percent"),
            "temporal_occupancy_after_percent": (
                after_hum.get("stationarity", {}) or {}
            ).get("temporal_occupancy_percent"),
            "supported_harmonics_before": before_hum.get("supported_harmonic_count"),
            "supported_harmonics_after": after_hum.get("supported_harmonic_count"),
            "hum_to_signal_before_db": before_hum.get("hum_to_signal_ratio_db"),
            "hum_to_signal_after_db": after_hum.get("hum_to_signal_ratio_db"),
            "hum_to_active_speech_before_db": before_hum.get(
                "hum_to_active_speech_ratio_db"
            ),
            "hum_to_active_speech_after_db": after_hum.get(
                "hum_to_active_speech_ratio_db"
            ),
            "hum_power_share_before_percent": before_hum.get("hum_power_percent"),
            "hum_power_share_after_percent": after_hum.get("hum_power_percent"),
            "upper_harmonic_ratio_before_db": before_hum.get(
                "upper_harmonic_to_fundamental_db"
            ),
            "upper_harmonic_ratio_after_db": after_hum.get(
                "upper_harmonic_to_fundamental_db"
            ),
            "total_hum_power_before_db": total_hum_before,
            "total_hum_power_after_db": total_hum_after,
            "total_hum_attenuation_db": total_hum_attenuation,
            "residual_hum_power_db": hum_result.get(
                "residual_hum_power_db", total_hum_after
            ),
            "harmonics": harmonics,
        }

        quality = {
            "nisqa_overall": {
                "before": self._metric(before_quality.get("nisqa", {}), "mos"),
                "after": self._metric(after_quality.get("nisqa", {}), "mos"),
                "desired": "higher",
            },
            "nisqa_noisiness": {
                "before": self._metric(before_quality.get("nisqa", {}), "noisiness"),
                "after": self._metric(after_quality.get("nisqa", {}), "noisiness"),
                "desired": "higher",
            },
            "dnsmos_background": {
                "before": self._metric(
                    before_quality.get("dnsmos", {}), "mos_background"
                ),
                "after": self._metric(
                    after_quality.get("dnsmos", {}), "mos_background"
                ),
                "desired": "higher",
            },
            "dnsmos_overall": {
                "before": self._metric(before_quality.get("dnsmos", {}), "mos_overall"),
                "after": self._metric(after_quality.get("dnsmos", {}), "mos_overall"),
                "desired": "higher",
            },
        }
        preservation = {
            "dnsmos_signal": {
                "before": self._metric(before_quality.get("dnsmos", {}), "mos_signal"),
                "after": self._metric(after_quality.get("dnsmos", {}), "mos_signal"),
                "desired": "same or higher",
            },
            "nisqa_coloration": {
                "before": self._metric(before_quality.get("nisqa", {}), "coloration"),
                "after": self._metric(after_quality.get("nisqa", {}), "coloration"),
                "desired": "must not worsen",
            },
            "nisqa_discontinuity": {
                "before": self._metric(
                    before_quality.get("nisqa", {}), "discontinuity"
                ),
                "after": self._metric(after_quality.get("nisqa", {}), "discontinuity"),
                "desired": "must not worsen",
            },
        }
        for section in (quality, preservation):
            for item in section.values():
                item["change"] = self._delta(item.get("before"), item.get("after"))
        hum["speech_preservation_before"] = preservation["dnsmos_signal"].get("before")
        hum["speech_preservation_after"] = preservation["dnsmos_signal"].get("after")
        hum["speech_preservation_change"] = preservation["dnsmos_signal"].get("change")
        return {
            "noise": noise,
            "hum": hum,
            "speech_quality": quality,
            "speech_preservation": preservation,
        }

    @staticmethod
    def _merge_perceptual_support(
        fault: dict[str, Any], quality: dict[str, Any]
    ) -> None:
        # Shared perceptual metrics are computed once and referenced in relevant fault groups.
        nisqa = quality.get("nisqa", {}) if isinstance(quality, dict) else {}
        vals = nisqa.get("values", {}) if nisqa.get("available") else {}
        fading = fault.get("fading", {})
        if isinstance(fading, dict):
            fading["nisqa_loudness"] = vals.get("loudness")
            fading["perceptual_support_note"] = (
                "NISQA loudness is supporting perceptual evidence, not a second fading detector."
            )

    @staticmethod
    def _healthy_summary(
        before_signal: dict[str, Any], fault: dict[str, Any], quality: dict[str, Any]
    ) -> dict[str, Any]:
        supported: list[str] = []
        for key in ("clipping", "band_limited", "fading", "frequency_drift"):
            item = fault.get(key, {}) if isinstance(fault, dict) else {}
            if isinstance(item, dict) and bool(item.get("supported")):
                supported.append(key)
        if before_signal.get("hum", {}).get("detected"):
            supported.append("hum")
        if str(before_signal.get("noise_assessment")) in {"high", "moderate"}:
            supported.append("noise")
        n_overall = (
            quality.get("nisqa", {}).get("values", {}).get("mos")
            if quality.get("nisqa", {}).get("available")
            else None
        )
        d_overall = (
            quality.get("dnsmos", {}).get("values", {}).get("mos_overall")
            if quality.get("dnsmos", {}).get("available")
            else None
        )
        status = (
            "No strong abnormal evidence"
            if not supported
            else "Abnormal evidence present"
        )
        return {
            "status": status,
            "healthy_supported": not supported,
            "supported_abnormal_evidence": supported,
            "nisqa_overall": n_overall,
            "dnsmos_overall": d_overall,
            "interpretation": "Healthy is a summary of the absence of supported abnormal evidence; it is not a standalone physical scalar.",
        }

    def _analyze_signal(
        self, audio: np.ndarray, sr: int, wada: dict[str, Any], source_sample_rate: int | None = None
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        return analyze_signal(
            audio,
            sr,
            wada=wada,
            source_sample_rate=source_sample_rate,
            frame_ms=self.config.spectral.frame_ms,
            hop_ms=self.config.spectral.frame_hop_ms,
            max_track_points=self.config.spectral.max_track_points,
            noise_n_fft=self.config.spectral.n_fft,
            noise_hop_length=self.config.spectral.hop_length,
            noise_smoothing=self.config.enhancement.noise_smoothing,
            minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
            welch_nperseg=self.config.spectral.welch_nperseg,
            psd_block_seconds=self.config.spectral.psd_block_seconds,
            psd_max_blocks=self.config.spectral.psd_max_blocks,
            noise_window=self.config.spectral.window,
        )

    def _complete_analysis_only(
        self,
        *,
        request: EnhancementRequest,
        run: RunContext,
        source: Path,
        native: np.ndarray,
        native_sr: int,
        input_integrity: dict[str, Any],
        original: np.ndarray,
        analysis_sr: int,
        original_path: Path,
        stamp: str,
        stem: str,
        fault_before: dict[str, Any],
        fault_diag: dict[str, np.ndarray],
        before_signal: dict[str, Any],
        before_tracks: dict[str, np.ndarray],
        before_wada: Any,
        progress: Callable[[int, str], None] | None,
    ) -> dict[str, Any]:
        """Persist a genuine before-only analysis, with no enhancement candidate."""

        self._emit(progress, 58, "Predicting original speech quality once...")
        before_quality = evaluate_non_reference_single(
            original,
            analysis_sr,
            enable_nisqa=request.enable_nisqa,
            enable_dnsmos=request.enable_dnsmos,
            wada=before_wada,
            segment_seconds=self.config.metrics.quality_segment_seconds,
            segment_count=self.config.metrics.quality_segment_count,
            max_total_seconds=self.config.metrics.max_quality_audio_seconds,
            compute_device=request.compute_device,
        )
        self._merge_perceptual_support(fault_before, before_quality)
        fault_confidence = build_fault_confidence_report(
            before_signal,
            before_signal,
            fault_before,
            fault_before,
            before_quality,
            before_quality,
        )
        healthy = self._healthy_summary(before_signal, fault_before, before_quality)

        diagnostics: dict[str, np.ndarray] = {}
        self._serialize("before", before_tracks, diagnostics)
        self._serialize("after", before_tracks, diagnostics)
        self._serialize("fault_before", fault_diag, diagnostics)
        self._serialize("fault_after", fault_diag, diagnostics)
        diagnostics["original_audio"] = np.asarray(original, dtype=np.float32)
        diagnostics["enhanced_audio"] = np.asarray(original, dtype=np.float32)
        diagnostics["enhanced_measurement_audio"] = np.asarray(
            original, dtype=np.float32
        )
        diagnostics["native_sample_rate"] = np.asarray([native_sr], dtype=np.float32)
        diagnostics["analysis_sample_rate"] = np.asarray(
            [analysis_sr], dtype=np.float32
        )
        from src.dsp_engine.plotting import prepare_plot_diagnostics

        prepare_plot_diagnostics(diagnostics, analysis_sr)
        from src.dsp_engine.diagnostics import compact_diagnostics

        diagnostics = compact_diagnostics(
            diagnostics,
            max_track_points=self.config.spectral.max_track_points,
            max_waveform_points=self.config.spectral.max_diagnostic_waveform_points,
        )
        diag_path = run.reports_dir / f"{stamp}_{stem}_diagnostics.npz"
        np.savez_compressed(diag_path, **diagnostics)
        report_path = run.reports_dir / f"{stamp}_{stem}_result.json"
        result: dict[str, Any] = {
            "schema_version": 11,
            "run_id": run.root.name,
            "run_root": str(run.root.resolve()),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_audio_path": str(source.resolve()),
            "operational_mode": "analysis_only",
            "request": asdict(request),
            "input_integrity": input_integrity,
            "audio": {
                "source_native": {
                    "path": str(source.resolve()),
                    **audio_metadata(native, native_sr),
                },
                "original": {
                    "path": artifact_reference(run, original_path),
                    **audio_metadata(original, analysis_sr),
                },
            },
            "analysis": {"before": before_signal},
            "fault_evidence": {"before": fault_before, "healthy": healthy},
            "fault_confidence": {
                "before": fault_confidence.get("before", {}),
                "methodology": fault_confidence.get("methodology", {}),
            },
            "enhancement": {
                "hum": {"applied": False, "reason": "Not run during analysis."},
                "noise": {"applied": False, "reason": "Not run during analysis."},
                "acceptance": {
                    "status": "ANALYZED",
                    "accepted": False,
                    "reverted": False,
                    "reason": "Original analysis complete; enhancement has not run.",
                    "checks": [],
                },
            },
            "quality": {"before": before_quality},
            "comparison": {},
            "diagnostics_path": artifact_reference(run, diag_path),
            "plots": {key: True for key in plot_definitions()},
            "plot_exports": {
                "mode": "interactive_on_demand",
                "directory": "plots",
                "exported": [],
            },
            "research": as_manifest(),
            "report_path": artifact_reference(run, report_path),
            "methodology_notes": [
                "This report contains original-audio analysis only. No enhancement stage ran and no enhanced file was created.",
                "Fault bars are independent evidence scores, not calibrated probabilities.",
                "PESQ, STOI, SI-SDR and true SNR require an independent clean reference and are not claimed here.",
                "WADA-SNR is secondary and is unavailable when its lookup is boundary dominated.",
                "Frequency drift is physical only when a persistent spectral anchor is available; speech-only movement remains conditional.",
            ],
        }
        save_json(run, report_path, result)
        self._save_summary_csv(
            result, run.reports_dir / f"{stamp}_{stem}_summary.csv"
        )
        self._emit(progress, 98, "Original analysis artifacts ready...")
        self._emit(progress, 100, "Analysis complete. No enhancement was run.")
        return resolve_result_artifacts(result, run)

    def _load_analysis_cache(
        self,
        request: EnhancementRequest,
        source: Path,
        source_content_sha256: str,
    ) -> dict[str, Any] | None:
        """Load the exact original evidence produced by the preceding Analyze action."""

        report = str(request.analysis_report_path or "").strip()
        if not report:
            return None
        result, analysis_run = load_run_result(report)
        if result.get("operational_mode") != "analysis_only":
            raise ValueError("Enhancement cache must come from an analysis-only run.")
        if Path(str(result.get("source_audio_path", ""))).resolve() != source.resolve():
            raise ValueError("The selected analysis belongs to a different recording.")
        recorded_hash = str(
            result.get("input_integrity", {}).get("decoded_pcm_sha256", "")
        )
        if not recorded_hash or recorded_hash != source_content_sha256:
            raise ValueError(
                "The recording changed after analysis. Analyze this exact file again before enhancement."
            )
        diagnostics_path = resolve_run_artifact(
            analysis_run, result.get("diagnostics_path")
        )
        if not diagnostics_path.is_file():
            raise FileNotFoundError(
                f"Analysis diagnostics are missing: {diagnostics_path}"
            )
        with np.load(diagnostics_path, allow_pickle=False) as archive:
            before_tracks = {
                key[len("before_") :]: np.asarray(archive[key]).copy()
                for key in archive.files
                if key.startswith("before_")
            }
            fault_diag = {
                key[len("fault_before_") :]: np.asarray(archive[key]).copy()
                for key in archive.files
                if key.startswith("fault_before_")
            }
        quality = result.get("quality", {}).get("before", {})
        wada_data = quality.get("wada_snr_db", {}) if isinstance(quality, dict) else {}
        return {
            "before_signal": deepcopy(result.get("analysis", {}).get("before", {})),
            "before_tracks": before_tracks,
            "fault_before": deepcopy(
                result.get("fault_evidence", {}).get("before", {})
            ),
            "fault_diag": fault_diag,
            "before_wada": MetricValue(
                value=wada_data.get("value")
                if isinstance(wada_data.get("value"), (int, float))
                else None,
                available=bool(wada_data.get("available")),
                note=str(wada_data.get("note", "")),
            ),
            "before_quality": deepcopy(quality),
            "analysis_run_id": result.get("run_id"),
        }

    def run(
        self,
        request: EnhancementRequest,
        run: RunContext,
        progress: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        self._last_progress = 0
        source = Path(request.source_audio_path)
        if not source.exists():
            raise FileNotFoundError(source)
        if source.suffix.lower() not in self.config.audio.supported_extensions:
            raise ValueError(f"Unsupported audio extension: {source.suffix}")

        self._emit(progress, 2, f"Loading source ATC audio: {source.name}")
        native, native_sr, input_integrity = load_audio_with_info(
            source, remove_dc=True
        )
        if native.size < int(native_sr * self.config.audio.minimum_duration_seconds):
            raise ValueError(
                f"Audio must be at least {self.config.audio.minimum_duration_seconds:.2f} s long."
            )

        analysis_sr = self.config.audio.analysis_sample_rate
        resampled = (
            resample_audio(native, native_sr, analysis_sr)
            if native_sr != analysis_sr
            else native.astype(np.float32, copy=True)
        )
        # Polyphase resampling can overshoot sharply around clipped plateaus. Keep
        # the analysis reference and every enhancement candidate in the same legal
        # PCM range before any metric, cache fingerprint, or quality comparison is
        # calculated. Native-rate clipping evidence is still measured separately.
        resampled_peak = float(np.max(np.abs(resampled))) if resampled.size else 0.0
        original, analysis_safety_gain = peak_protect_with_gain(
            resampled, self.config.audio.peak_limit
        )
        source_content_sha256 = hashlib.sha256(
            np.ascontiguousarray(original, dtype=np.float32).view(np.uint8)
        ).hexdigest()
        clean_reference_audio: np.ndarray | None = None
        clean_reference_sr: int | None = None
        clean_reference_path = Path(str(request.clean_reference_audio_path or ""))
        if clean_reference_path.is_file():
            try:
                clean_reference_audio, clean_reference_sr, _ = load_audio_with_info(
                    clean_reference_path, remove_dc=True
                )
            except Exception as exc:
                LOGGER.warning("Ignoring unusable clean reference %s: %s", clean_reference_path, exc)
        input_integrity = {
            **input_integrity,
            "decoded_pcm_sha256": source_content_sha256,
            "fingerprint_scope": (
                "DC-removed mono PCM at the 16 kHz analysis rate after "
                "attenuation-only resampling peak protection"
            ),
            "analysis_rate_peak_before_protection": resampled_peak,
            "analysis_rate_peak_after_protection": float(
                np.max(np.abs(original)) if original.size else 0.0
            ),
            "analysis_rate_peak_safety_gain": float(analysis_safety_gain),
            "analysis_rate_peak_safety_gain_db": float(
                20.0 * np.log10(max(float(analysis_safety_gain), 1e-12))
            ),
        }
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        stem = source.stem[:60]
        original_path = save_audio(
            run.audio_dir / f"{stamp}_{stem}_original_16k.wav", original, analysis_sr
        )

        cached = (
            None
            if request.analysis_only
            else self._load_analysis_cache(
                request, source, source_content_sha256
            )
        )
        if cached is not None and cached.get("before_signal", {}).get("noise_measurement_version") != 2:
            cached = None
        if cached is not None:
            self._emit(
                progress,
                27,
                f"Reusing verified original analysis {cached.get('analysis_run_id')}...",
            )
            fault_before = cached["fault_before"]
            fault_diag = cached["fault_diag"]
            before_wada = cached["before_wada"]
            before_signal = cached["before_signal"]
            before_tracks = cached["before_tracks"]
        else:
            self._emit(
                progress,
                9,
                "Calculating independent clipping, bandwidth, fading and frequency evidence...",
            )
            fault_before, fault_diag = analyze_fault_evidence(
                original,
                analysis_sr,
                self.config.fault_evidence,
                progress=lambda fraction, message: self._emit(
                    progress, 9 + int(7 * fraction), message
                ),
            )
            native_clip, native_clip_diag = analyze_clipping(
                native,
                native_sr,
                near_peak_fraction=self.config.fault_evidence.clipping_near_peak_fraction,
                flat_delta=self.config.fault_evidence.clipping_flat_delta,
                frame_ms=self.config.fault_evidence.clipping_frame_ms,
            )
            native_clip["sample_rate"] = native_sr
            native_clip["measurement_branch"] = "native decoded audio"
            fault_before["clipping"] = native_clip
            for key in list(fault_diag):
                if key.startswith("clipping_"):
                    fault_diag.pop(key, None)
            fault_diag.update(native_clip_diag)
            self._emit(progress, 16, "Analyzing independent DSP evidence...")
            self._emit(
                progress, 27, "Computing original noise, hum, PSD and SNR evidence..."
            )
            before_wada = estimate_wada_snr(
                original, analysis_sr, target_rate=self.config.audio.wada_sample_rate
            )
            before_signal, before_tracks = self._analyze_signal(
                original, analysis_sr, before_wada.to_dict(), source_sample_rate=native_sr
            )

        if request.analysis_only:
            return self._complete_analysis_only(
                request=request,
                run=run,
                source=source,
                native=native,
                native_sr=native_sr,
                input_integrity=input_integrity,
                original=original,
                analysis_sr=analysis_sr,
                original_path=original_path,
                stamp=stamp,
                stem=stem,
                fault_before=fault_before,
                fault_diag=fault_diag,
                before_signal=before_signal,
                before_tracks=before_tracks,
                before_wada=before_wada,
                progress=progress,
            )

        work = original.copy()
        hum_diag: dict[str, np.ndarray] = {}
        hum_result: dict[str, Any] = {
            "applied": False,
            "reason": "Hum removal disabled by request.",
        }
        if request.hum_reduction and request.hum_mode != "off":
            self._emit(
                progress,
                39,
                "Applying evidence-gated adaptive harmonic interference cancellation...",
            )
            work, hum_result, hum_diag = remove_hum(
                work,
                analysis_sr,
                mode=request.hum_mode,
                prominence_threshold_db=self.config.enhancement.hum_prominence_db,
                max_hum_hz=self.config.enhancement.max_hum_hz,
                analysis_hint=before_signal.get("hum"),
                block_seconds=self.config.enhancement.hum_tracking_block_seconds,
                hop_seconds=self.config.enhancement.hum_tracking_hop_seconds,
                search_half_width_hz=self.config.enhancement.hum_search_half_width_hz,
                progress=lambda fraction, message: self._emit(
                    progress, 39 + int(10 * fraction), message
                ),
            )

        self._emit(progress, 49, "Evaluating broadband-noise suppression gate...")
        recommended, gate_reason = self._noise_recommended(before_signal)
        noise_input = work.copy()
        noise_diag: dict[str, np.ndarray] = {}
        noise_result: dict[str, Any] = {
            "applied": False,
            "reason": "Noise removal disabled by request.",
            "recommended_from_analysis": recommended,
            "recommendation_reason": gate_reason,
        }
        if request.noise_reduction and request.noise_method != "off":
            manual_neural = request.noise_method in {
                "neural_auto", "neural_clearvoice", "neural_deepfilter"
            }
            forced = request.noise_method != "auto"
            if recommended or forced:
                dsp_method = "auto" if manual_neural else request.noise_method
                self._emit(
                    progress,
                    56,
                    f"Applying broadband-noise enhancement ({dsp_method})...",
                )
                work, noise_result, noise_diag = reduce_noise(
                    work,
                    analysis_sr,
                    method=dsp_method,
                    strength=request.noise_strength,
                    spectral_floor_db=request.spectral_floor_db,
                    smoothing=self.config.enhancement.noise_smoothing,
                    minimum_statistics_seconds=self.config.enhancement.minimum_statistics_seconds,
                    n_fft=self.config.spectral.n_fft,
                    hop_length=self.config.spectral.hop_length,
                    block_seconds=self.config.audio.long_audio_block_seconds,
                    decision_directed_alpha=self.config.enhancement.decision_directed_alpha,
                    speech_absence_gain_db=self.config.enhancement.speech_absence_gain_db,
                    crossfade_seconds=self.config.audio.crossfade_seconds,
                    window=self.config.spectral.window,
                    progress=lambda fraction, message: self._emit(
                        progress, 56 + int(11 * fraction), message
                    ),
                )
                noise_result["recommended_from_analysis"] = recommended
                noise_result["recommendation_reason"] = gate_reason
            else:
                noise_result = {
                    "applied": False,
                    "reason": gate_reason,
                    "recommended_from_analysis": False,
                    "recommendation_reason": gate_reason,
                    "research_basis": ["martin2001", "cohen2001", "cohen2002"],
                }

        selection = self._select_quality_candidate(
            original=original,
            noise_input=noise_input,
            requested_work=work,
            sample_rate=analysis_sr,
            request=request,
            before_signal=before_signal,
            before_fault=fault_before,
            before_wada=before_wada,
            hum_applied=bool(hum_result.get("applied")),
            initial_noise_result=noise_result,
            initial_noise_diag=noise_diag,
            recommended=recommended,
            gate_reason=gate_reason,
            clean_reference=clean_reference_audio,
            clean_reference_sample_rate=clean_reference_sr,
            progress=progress,
        )
        candidate = selection["candidate"]
        final_safety_gain = selection["final_safety_gain"]
        candidate_wada = selection["candidate_wada"]
        scoring_before_quality = selection["before_quality"]
        before_quality = (
            deepcopy(cached["before_quality"])
            if cached is not None
            else scoring_before_quality
        )
        candidate_quality = selection["candidate_quality"]
        acceptance = selection["acceptance"]
        noise_result = selection["noise_result"]
        noise_diag = selection["noise_diag"]
        selected_key = selection["selected_key"]
        hum_blend_fraction = selection.get("hum_blend_fraction")
        if isinstance(hum_blend_fraction, (int, float)):
            hum_result = deepcopy(hum_result)
            hum_result["unlimited_candidate_metrics"] = {
                key: deepcopy(hum_result.get(key))
                for key in (
                    "harmonics",
                    "total_hum_power_after_db",
                    "total_hum_attenuation_db",
                    "mean_harmonic_attenuation_db",
                    "fundamental_power_after_db",
                    "residual_hum_power_db",
                )
            }
            for key in hum_result["unlimited_candidate_metrics"]:
                hum_result.pop(key, None)
            hum_result.update(
                {
                    "quality_limited_blend_fraction": float(hum_blend_fraction),
                    "reason": "Adaptive hum cancellation was quality-limited to a graded blend; final attenuation is recomputed from the delivered signal.",
                }
            )

        # Physical evidence is recomputed only for the selected candidate. All
        # other candidate decisions and ranking scores remain in the audit trail.
        measurement_candidate, level_match = match_level_for_measurement(
            original, candidate, analysis_sr
        )
        self._emit(
            progress,
            84,
            f"Recomputing matched physical evidence for {selected_key}...",
        )
        candidate_signal, candidate_tracks = self._analyze_signal(
            measurement_candidate, analysis_sr, candidate_wada.to_dict(), source_sample_rate=native_sr
        )
        candidate_fault, candidate_fault_diag = analyze_fault_evidence(
            candidate,
            analysis_sr,
            self.config.fault_evidence,
            progress=lambda fraction, message: self._emit(
                progress, 84 + int(6 * fraction), message
            ),
        )
        candidate_comparison = self._build_comparison(
            before_signal,
            candidate_signal,
            scoring_before_quality,
            candidate_quality,
            hum_result,
        )
        acceptance["candidate_quality"] = candidate_quality
        acceptance["candidate_comparison"] = candidate_comparison
        acceptance["quality_scoring_baseline"] = scoring_before_quality
        acceptance["reported_before_quality_source"] = (
            f"reused analysis {cached.get('analysis_run_id')}"
            if cached is not None
            else "same synchronized candidate batch"
        )


        candidate_path: Path | None = None
        if acceptance["reverted"]:
            candidate_path = save_audio(
                run.audio_dir / f"{stamp}_{stem}_rejected_candidate_16k.wav",
                candidate,
                analysis_sr,
            )
            enhanced = original.copy()
            final_safety_gain = 1.0
            measurement_enhanced = original.copy()
            level_match = {"gain": 1.0, "gain_db": 0.0, "active_frames": 0}
            after_signal = deepcopy(before_signal)
            after_tracks = {
                key: np.asarray(value).copy() for key, value in before_tracks.items()
            }
            fault_after = deepcopy(fault_before)
            fault_after_diag = {
                key: np.asarray(value).copy() for key, value in fault_diag.items()
            }
            after_quality = deepcopy(before_quality)
            final_hum_result: dict[str, Any] = {
                "applied": False,
                "reason": acceptance["reason"],
            }
            acceptance["candidate_audio_path"] = artifact_reference(run, candidate_path)
        else:
            enhanced = candidate
            measurement_enhanced = measurement_candidate
            after_signal = candidate_signal
            after_tracks = candidate_tracks
            fault_after = candidate_fault
            fault_after_diag = candidate_fault_diag
            after_quality = candidate_quality
            final_hum_result = hum_result

        enhanced_path = save_audio(
            run.audio_dir / f"{stamp}_{stem}_enhanced_16k.wav", enhanced, analysis_sr
        )
        source_fault_metadata = read_wav_fault_metadata(source)
        source_lineage: dict[str, Any] = {}
        if isinstance(source_fault_metadata, dict) and source_fault_metadata.get("applied_faults"):
            source_lineage = {
                "artifact_kind": source_fault_metadata.get("artifact_kind", "fault_studio_export"),
                "intensity": source_fault_metadata.get("intensity", source_fault_metadata.get("severity")),
                "applied_faults": source_fault_metadata.get("applied_faults", []),
            }
        write_wav_fault_metadata(
            enhanced_path,
            {
                "artifact_kind": "enhanced_output",
                "label_scope": "source_lineage",
                "source_audio_path": str(source.resolve()),
                "source_fault_lineage": source_lineage,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
        self._merge_perceptual_support(fault_before, before_quality)
        self._merge_perceptual_support(fault_after, after_quality)

        comparison = self._build_comparison(
            before_signal, after_signal, before_quality, after_quality, final_hum_result
        )
        fault_confidence = build_fault_confidence_report(
            before_signal,
            after_signal,
            fault_before,
            fault_after,
            before_quality,
            after_quality,
        )
        healthy = self._healthy_summary(before_signal, fault_before, before_quality)

        self._emit(
            progress, 91, "Saving diagnostics, report and complete evidence contract..."
        )
        diagnostics: dict[str, np.ndarray] = {}
        self._serialize("before", before_tracks, diagnostics)
        self._serialize("after", after_tracks, diagnostics)
        if acceptance["reverted"]:
            # Preserve the rejected candidate's physical tracks for honest
            # on-demand plots. The final "after" tracks correctly describe the
            # delivered (restored) output; candidate tracks are a separate audit
            # surface and must never be confused with an accepted enhancement.
            self._serialize("candidate", candidate_tracks, diagnostics)
        self._serialize("fault_before", fault_diag, diagnostics)
        self._serialize("fault_after", fault_after_diag, diagnostics)
        for k, v in hum_diag.items():
            diagnostics[k] = np.asarray(v, dtype=np.float32)
        for k, v in noise_diag.items():
            diagnostics[f"noise_enhancer_{k}"] = np.asarray(v, dtype=np.float32)
        diagnostics["original_audio"] = np.asarray(original, dtype=np.float32)
        diagnostics["enhanced_audio"] = np.asarray(enhanced, dtype=np.float32)
        diagnostics["enhanced_measurement_audio"] = np.asarray(
            measurement_enhanced, dtype=np.float32
        )
        diagnostics["native_sample_rate"] = np.asarray([native_sr], dtype=np.float32)
        diagnostics["analysis_sample_rate"] = np.asarray(
            [analysis_sr], dtype=np.float32
        )
        # Expensive plot transforms are precomputed here so opening an interactive
        # Matplotlib plot in the GUI never repeats DSP or blocks on STFT/Welch work.
        from src.dsp_engine.plotting import prepare_plot_diagnostics

        prepare_plot_diagnostics(diagnostics, analysis_sr)
        from src.dsp_engine.diagnostics import compact_diagnostics

        diagnostics = compact_diagnostics(
            diagnostics,
            max_track_points=self.config.spectral.max_track_points,
            max_waveform_points=self.config.spectral.max_diagnostic_waveform_points,
        )
        diag_path = run.reports_dir / f"{stamp}_{stem}_diagnostics.npz"
        np.savez_compressed(diag_path, **diagnostics)

        report_path = run.reports_dir / f"{stamp}_{stem}_result.json"
        result: dict[str, Any] = {
            "schema_version": 12,
            "run_id": run.root.name,
            "run_root": str(run.root.resolve()),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_audio_path": str(source.resolve()),
            "operational_mode": (
                "analysis_only" if request.analysis_only else "analysis_and_enhancement"
            ),
            "request": asdict(request),
            "input_integrity": input_integrity,
            "audio": {
                "source_native": {
                    "path": str(source.resolve()),
                    **audio_metadata(native, native_sr),
                },
                "original": {
                    "path": artifact_reference(run, original_path),
                    **audio_metadata(original, analysis_sr),
                },
                "enhanced": {
                    "path": artifact_reference(run, enhanced_path),
                    **audio_metadata(enhanced, analysis_sr),
                },
            },
            "analysis": {"before": before_signal, "after": after_signal},
            "fault_evidence": {
                "before": fault_before,
                "after": fault_after,
                "healthy": healthy,
            },
            "fault_confidence": fault_confidence,
            "enhancement": {
                "processing_order": [
                    "adaptive_hum_cancellation",
                    "broadband_candidate_generation",
                    "batched_quality_acceptance_and_snr_selection",
                ],
                "hum": hum_result,
                "noise": noise_result,
                "acceptance": acceptance,
                "final_peak_safety_gain": float(final_safety_gain),
                "final_peak_safety_gain_db": float(
                    20 * np.log10(max(final_safety_gain, 1e-12))
                ),
                "measurement_level_match": level_match,
            },
            "quality": {
                "before": before_quality,
                "after": after_quality,
                "improvements": summarize_improvements(before_quality, after_quality),
            },
            "comparison": comparison,
            "diagnostics_path": artifact_reference(run, diag_path),
            "plots": {k: True for k in plot_definitions()},
            "plot_exports": {
                "mode": "interactive_on_demand",
                "directory": "plots",
                "exported": [],
            },
            "research": as_manifest(),
            "report_path": artifact_reference(run, report_path),
            "methodology_notes": [
                "This standalone console intentionally excludes the legacy AeroCom AI classifier and reports only the new enhancement, quality and independent DSP evidence functionality.",
                "Clipping evidence is measured on the native decoded waveform before resampling can soften saturation plateaus.",
                "Physical noise before/after metrics use a speech-active level-matched enhanced copy only for measurement; the saved enhanced audio is unchanged.",
                "PESQ, STOI, SI-SDR and true SNR are not reported in one-input operational mode because no independent clean reference exists.",
                "WADA-SNR is secondary and is reported unavailable when its lookup saturates.",
                "Fading evidence describes amplitude/dropout symptoms and does not prove an RF propagation root cause.",
                "Frequency drift uses a stable physical spectral anchor where possible; speech-only pYIN/formant/spectral movement is explicitly labelled conditional fallback evidence.",
                "Fault bars are independent transparent evidence scores, not calibrated event probabilities. A separate reliability value reports metric coverage, estimator trust and cross-metric agreement.",
                "Every enhancement candidate is evaluated by a configurable perceptual acceptance controller. Material regression is automatically reverted while candidate metrics remain auditable.",
                "Automatic mode excludes reverted candidates, then ranks the remaining DSP and neural candidates by level-matched estimated SNR, NISQA/DNSMOS changes, warning count, and original-referenced active-speech preservation; neural enhancement is never retained blindly.",
                "Run artifact paths are relative to the run directory so history remains portable after project moves.",
            ],
        }
        if candidate_path is not None:
            result["audio"]["candidate"] = {
                "path": artifact_reference(run, candidate_path),
                **audio_metadata(candidate, analysis_sr),
                "retained": False,
            }
        clean_reference = Path(str(request.clean_reference_audio_path or ""))
        if clean_reference.is_file():
            self._emit(progress, 92, "Computing controlled clean-reference evaluation...")
            try:
                reference_validation = build_reference_evaluation(
                    run=run,
                    clean_reference_path=clean_reference,
                    degraded_path=source,
                    enhanced_path=enhanced_path,
                    trust=request.clean_reference_trust,
                    request=asdict(request),
                    enhancement=result["enhancement"],
                    method_candidates=selection.get("reference_method_candidates", {}),
                    test_condition=source_lineage,
                )
            except Exception as exc:
                LOGGER.warning("Clean-reference evaluation failed: %s", exc, exc_info=True)
                reference_validation = {
                    "eligible": True,
                    "available": False,
                    "trust": request.clean_reference_trust,
                    "reference_path": str(clean_reference.resolve()),
                    "note": f"Reference evaluation failed: {type(exc).__name__}: {exc}",
                }
            result["automatic_reference_validation"] = reference_validation
            result["reference_evaluation"] = reference_validation
            result["methodology_notes"][3] = (
                "PESQ, STOI, SI-SDR and true SNR were calculated against the verified independent lineage baseline."
            )
        else:
            result["automatic_reference_validation"] = {
                "eligible": False,
                "trust": request.clean_reference_trust,
                "note": "No verified or controlled clean lineage baseline is available.",
            }
        if request.export_plots:
            from src.dsp_engine.plotting import generate_plot

            exported: list[str] = []
            export_errors: list[dict[str, str]] = []
            plot_keys = list(plot_definitions())
            for plot_key in plot_keys:
                self._emit(
                    progress,
                    92 + int(6 * len(exported) / max(1, len(plot_keys))),
                    f"Exporting plot: {plot_key}",
                )
                try:
                    output = generate_plot(
                        result, plot_key, run.plots_dir, diagnostics=diagnostics
                    )
                except Exception as exc:
                    LOGGER.warning(
                        "Skipping failed optional plot %s: %s",
                        plot_key,
                        exc,
                        exc_info=True,
                    )
                    export_errors.append(
                        {"plot": str(plot_key), "error": f"{type(exc).__name__}: {exc}"}
                    )
                    continue
                if isinstance(output, Path):
                    exported.append(artifact_reference(run, output))
            result["plot_exports"] = {
                "mode": "png_bundle",
                "directory": artifact_reference(run, run.plots_dir),
                "exported": exported,
                "errors": export_errors,
            }
        save_json(run, report_path, result)
        self._save_summary_csv(result, run.reports_dir / f"{stamp}_{stem}_summary.csv")

        # Interactive plot data is already precomputed in the diagnostics bundle.
        # No PNG plot bundle is generated or loaded by the GUI.
        self._emit(progress, 99, "Interactive plot data ready...")
        self._emit(
            progress, 100, f"Analysis complete. Disposition: {acceptance['status']}."
        )
        return resolve_result_artifacts(result, run)

    @staticmethod
    def _flatten_scalars(prefix: str, value: Any, row: dict[str, Any]) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                EnhancementPipeline._flatten_scalars(
                    f"{prefix}_{k}" if prefix else str(k), v, row
                )
        elif isinstance(value, (str, int, float, bool)) or value is None:
            row[prefix] = value

    def _save_summary_csv(self, result: dict[str, Any], path: Path) -> None:
        row: dict[str, Any] = {
            "run_id": result["run_id"],
            "source": result["source_audio_path"],
        }
        for section in ("comparison", "fault_evidence"):
            self._flatten_scalars(section, result.get(section, {}), row)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Run the AeroCom one-input enhancement/evidence pipeline."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--noise-method",
        choices=(
            "auto", "neural_auto", "neural_clearvoice", "neural_deepfilter",
            "omlsa", "spectral_subtraction", "wiener", "off",
        ),
        default="auto",
    )
    parser.add_argument(
        "--hum-mode", choices=("auto", "50", "60", "off"), default="auto"
    )
    parser.add_argument(
        "--clean-reference",
        type=Path,
        help="Independent baseline for controlled PESQ/STOI/SI-SDR/SNR evaluation.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root)
    run = create_run_context(cfg.runs_path)
    setup_logging(run)
    req = EnhancementRequest(
        str(args.audio),
        noise_reduction=args.noise_method != "off",
        noise_method=args.noise_method,
        hum_reduction=args.hum_mode != "off",
        hum_mode=args.hum_mode,
        clean_reference_audio_path=(
            str(args.clean_reference.resolve()) if args.clean_reference else None
        ),
        clean_reference_trust="cli_declared_reference" if args.clean_reference else "unverified",
    )
    pipe = EnhancementPipeline(cfg)
    result = pipe.run(req, run, progress=lambda p, m: print(f"[{p:3d}%] {m}"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

