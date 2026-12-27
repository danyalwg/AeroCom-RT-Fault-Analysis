from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True


def _add_qt_logging_rule(rule: str) -> None:
    existing = os.environ.get("QT_LOGGING_RULES", "")
    category = rule.split("=", 1)[0]
    if category in existing:
        return
    os.environ["QT_LOGGING_RULES"] = f"{existing};{rule}" if existing else rule


_add_qt_logging_rule("qt.multimedia.ffmpeg=false")

SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

APP_DIR = Path(__file__).resolve().parent

from src.config import AppConfig, load_config
from src.audio_session import AudioSession, compute_file_digest, enhancement_output_is_usable
from src.dsp_service import enhance_audio_dsp
from src.fault_studio import apply_faults_to_audio
from src.inference import (
    batch_infer_folder,
    build_paired_model_comparison,
    find_latest_checkpoint,
    predict_audio,
)
from src.run_manager import RunContext, create_run_context, save_json, setup_logging
from src.transcription import transcribe_audio


LOGGER = logging.getLogger("rt_analysis_app")
_NATIVE_STDERR_HANDLE: Any | None = None


def requested_audio_path(
    request: dict[str, Any], fallback: Path | None = None
) -> Path | None:
    """Resolve the path explicitly submitted by a page before its cached fallback."""

    source_text = str(request.get("source_audio_path", "")).strip()
    return Path(source_text) if source_text else fallback


def resolve_run_artifact_path(
    result: dict[str, Any], value: object, fallback_run: RunContext | None = None
) -> Path:
    """Resolve an artifact reference saved relative to its numbered run folder."""

    raw_text = str(value or "").strip()
    if not raw_text:
        return Path("__missing_artifact__")
    raw = Path(raw_text)
    if raw.is_absolute():
        return raw
    if raw.is_file():
        return raw.resolve()
    roots: list[Path] = []
    run_root = str(result.get("run_root", "")).strip()
    if run_root:
        roots.append(Path(run_root))
    if fallback_run is not None:
        roots.append(fallback_run.root)
    for root in roots:
        candidate = (root / raw).resolve()
        if candidate.is_file():
            return candidate
    return (roots[0] / raw).resolve() if roots else raw


def redirect_native_stderr_for_gui(run: RunContext) -> None:
    """Keep noisy native decoder messages out of the CMD window in GUI mode."""
    global _NATIVE_STDERR_HANDLE
    if _NATIVE_STDERR_HANDLE is not None or os.environ.get("AEROCOM_SHOW_NATIVE_STDERR") == "1":
        return
    path = run.logs_dir / "native_stderr.log"
    handle = path.open("a", encoding="utf-8", buffering=1)
    handle.write("\n--- Native stderr redirected for AeroCom GUI session ---\n")
    try:
        os.dup2(handle.fileno(), 2)
    except OSError:
        pass
    sys.stderr = handle
    _NATIVE_STDERR_HANDLE = handle
    LOGGER.info("Native decoder stderr redirected to %s", path)


def model_choices(config: AppConfig, exclude_run: Path | None = None) -> list[str]:
    latest_dir = config.project_root / "data" / "models" / "latest"
    choices: list[Path] = []
    for name in ("ensemble_manifest.json", "best_model.pth", "last_model.pth"):
        candidate = latest_dir / name
        if candidate.exists():
            choices.append(candidate)
    seen: set[Path] = set()
    result: list[str] = []
    for path in choices:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(str(path))
    return result


def launch_gui(run: RunContext, config: AppConfig) -> None:
    try:
        from PySide6.QtCore import QObject, QThread, QUrl, Signal
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise RuntimeError("PySide6 is required for the GUI. Install requirements.txt first.") from exc

    from src.gui import AeroComMainWindow

    class Worker(QObject):
        finished = Signal(str, object)
        failed = Signal(str, str)
        progress = Signal(int, str)

        def __init__(self, message: str, job: Callable[..., Any], progress_aware: bool = False) -> None:
            super().__init__()
            self.message = message
            self.job = job
            self.progress_aware = progress_aware

        def run(self) -> None:
            try:
                result = self.job(self.progress.emit) if self.progress_aware else self.job()
                self.finished.emit(self.message, result)
            except Exception as exc:
                error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                LOGGER.exception("GUI task failed")
                self.failed.emit(self.message, error_text)

    class QtLogHandler(logging.Handler, QObject):
        message = Signal(str)

        def __init__(self) -> None:
            logging.Handler.__init__(self)
            QObject.__init__(self)
            # append_log adds the local GUI timestamp; retain source and severity here.
            self.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))

        def emit(self, record: logging.LogRecord) -> None:
            self.message.emit(self.format(record))

    class AppController(QObject):
        def __init__(self, window: AeroComMainWindow) -> None:
            super().__init__()
            self.window = window
            self.selected_audio: Path | None = None
            self.fault_source_audio: Path | None = None
            self.transcription_source_audio: Path | None = None
            self.selected_checkpoint: Path | None = find_latest_checkpoint(config, exclude_run=run.root)
            self.ensemble_weight_overrides: dict[str, float] = {}
            self.sensitivity = 50
            self.latest_result: dict[str, Any] | None = None
            self.audio_session = AudioSession()
            self.thread: QThread | None = None
            self.worker: Worker | None = None
            self.connect_signals()
            self.refresh_status()

        def connect_signals(self) -> None:
            self.window.audio_selected.connect(self.on_audio_selected)
            self.window.analyze_audio_requested.connect(self.on_analyze_audio)
            self.window.model_selected.connect(self.on_model_selected)
            self.window.ensemble_contributions_changed.connect(self.on_ensemble_contributions_changed)
            self.window.ensemble_contributions_reset_requested.connect(self.on_ensemble_contributions_reset)
            self.window.sensitivity_changed.connect(self.on_sensitivity_changed)
            self.window.fault_source_selected.connect(self.on_fault_source_selected)
            self.window.export_fault_audio_requested.connect(self.on_export_fault_audio)
            self.window.transcription_source_selected.connect(self.on_transcription_source_selected)
            self.window.transcription_requested.connect(self.on_transcription_requested)
            self.window.enhancement_requested.connect(self.on_enhancement_requested)
            self.window.analyze_variant_requested.connect(self.on_analyze_audio)
            self.window.audio_variant_activated.connect(self.on_audio_variant_activated)
            self.window.open_run_folder_requested.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.root)))
            )
            self.window.play_audio_requested.connect(self.window.play_audio_file)

        def publish_audio_session(self) -> None:
            active = self.audio_session.active()
            if active is not None:
                active_path = Path(active.path)
                self.selected_audio = active_path
                self.fault_source_audio = active_path
                self.transcription_source_audio = active_path
            payload = self.audio_session.to_dict()
            save_json(run, payload, "metadata/audio_lineage.json")
            self.window.set_audio_session(payload)

        def select_session_root(self, path: Path, *, origin: str, baseline_status: str) -> None:
            """Prepare one shared source without hashing or scanning on the GUI thread."""

            self.selected_audio = path
            self.fault_source_audio = path
            self.transcription_source_audio = path

            def prepare_session() -> dict[str, Any]:
                session = AudioSession()
                session.register(
                    "original",
                    "Original",
                    path,
                    metadata={
                        "baseline_status": baseline_status,
                        "origin": origin,
                        "transformation": "import",
                        "provenance": {"selected_path": str(path.resolve())},
                    },
                )
                return {
                    "result_type": "session_root_prepared",
                    "session": session,
                    "path": str(path),
                    "origin": origin,
                }

            self.run_background("Preparing audio session", prepare_session)

        def on_model_selected(self, text: str) -> None:
            path = Path(text) if text else None
            self.selected_checkpoint = path if path and path.exists() else None
            self.ensemble_weight_overrides = {}
            self.refresh_status()

        def on_ensemble_contributions_changed(self, weights: object) -> None:
            if isinstance(weights, dict):
                self.ensemble_weight_overrides = {
                    str(key): float(value)
                    for key, value in weights.items()
                    if value is not None
                }
                self.window.append_log("Updated ensemble contribution weights for the next inference run.")

        def on_ensemble_contributions_reset(self) -> None:
            self.ensemble_weight_overrides = {}
            self.window.append_log("Reset ensemble contribution weights to the selected model manifest defaults.")

        def on_sensitivity_changed(self, value: int) -> None:
            self.sensitivity = max(0, min(100, int(value)))

        def on_audio_variant_activated(self, key: str) -> None:
            if key not in self.audio_session.variants or key == self.audio_session.active_key:
                return
            self.audio_session.activate(key)
            self.publish_audio_session()
            self.refresh_status()

        def on_audio_selected(self, text: str) -> None:
            self.selected_audio = Path(text)
            self.select_session_root(
                self.selected_audio,
                origin="analysis_import",
                baseline_status="unverified",
            )

        def on_fault_source_selected(self, text: str) -> None:
            self.fault_source_audio = Path(text)
            self.select_session_root(
                self.fault_source_audio,
                origin="fault_studio_import",
                baseline_status="controlled_baseline",
            )

        def on_transcription_source_selected(self, text: str) -> None:
            self.transcription_source_audio = Path(text)
            self.select_session_root(
                self.transcription_source_audio,
                origin="transcription_import",
                baseline_status="unverified",
            )

        def on_export_fault_audio(self, request: object) -> None:
            if not isinstance(request, dict):
                self.window.append_log("ERROR: Invalid fault export request.")
                return
            source = requested_audio_path(request, self.fault_source_audio)
            if source is None or not source.exists():
                self.window.append_log("ERROR: Select a source audio file before exporting faults.")
                self.refresh_status()
                return
            fault_keys = [str(value) for value in request.get("faults", [])]
            severity = str(request.get("intensity", request.get("severity", "medium")))
            parent_key = str(request.get("source_variant", "")) or self.audio_session.active_key or "original"

            def export_faults() -> dict[str, Any]:
                result = apply_faults_to_audio(source, run, config, fault_keys, severity)
                result["session_parent_key"] = parent_key
                exported = Path(str(result.get("exported_audio_path", "")))
                if exported.is_file():
                    result["content_hash"] = compute_file_digest(exported)
                return result

            self.run_background("Exporting faulted audio", export_faults)

        def on_transcription_requested(self, request: object) -> None:
            if not isinstance(request, dict):
                self.window.append_log("ERROR: Invalid transcription request.")
                return
            source = requested_audio_path(request, self.transcription_source_audio)
            if source is None or not source.exists():
                self.window.append_log("ERROR: Select an audio file before transcription.")
                self.refresh_status()
                return
            model_name = str(request.get("model_name", "auto"))
            backend = str(request.get("backend", "auto"))
            self.window.append_log(
                f"Transcription requested | model={model_name} | backend={backend} | source={source.name}"
            )
            self.run_background(
                "Running Whisper transcription",
                lambda: transcribe_audio(source, run, config, model_name=model_name, backend=backend),
            )

        def on_enhancement_requested(self, request: object) -> None:
            if not isinstance(request, dict):
                self.window.append_log("ERROR: Invalid enhancement request.")
                return
            source = Path(str(request.get("source_audio_path", "")))
            if not source.exists():
                self.window.append_log("ERROR: Select an available audio variant before enhancement.")
                return
            parent_key = str(request.get("source_variant", "")) or self.audio_session.active_key or "original"
            parent_variant = self.audio_session.variants.get(parent_key)
            root_key = self.audio_session.root_key(parent_key)
            root = self.audio_session.variants.get(root_key or "")
            trust = str(root.metadata.get("baseline_status", "unverified")) if root else "unverified"
            controlled_fault_lineage = bool(
                parent_variant
                and str(parent_variant.metadata.get("kind", "")).lower() == "faulted"
                and root_key != parent_key
            )
            eligible = bool(
                root
                and root.path
                and Path(root.path).exists()
                and (
                    controlled_fault_lineage
                    or trust in {
                        "known_clean",
                        "generated_clean",
                        "user_declared_clean",
                        "controlled_baseline",
                    }
                )
            )
            if controlled_fault_lineage and trust == "unverified":
                trust = "fault_studio_pre_injection_reference"

            def enhance_and_validate() -> dict[str, Any]:
                result = enhance_audio_dsp(
                    source,
                    run,
                    analysis_report_path=str(request.get("analysis_report_path", "")) or None,
                    noise_reduction=bool(request.get("noise_reduction", True)),
                    noise_method=str(request.get("noise_method", "auto")),
                    noise_strength=int(request.get("noise_strength", 70)),
                    spectral_floor_db=float(request.get("spectral_floor_db", -26.0)),
                    hum_reduction=bool(request.get("hum_reduction", True)),
                    hum_mode=str(request.get("hum_mode", "auto")),
                    enable_nisqa=bool(request.get("enable_nisqa", True)),
                    enable_dnsmos=bool(request.get("enable_dnsmos", True)),
                    clean_reference_audio_path=root.path if eligible and root else None,
                    clean_reference_trust=trust,
                    source_context={
                        "kind": str(parent_variant.metadata.get("kind", "")) if parent_variant else "",
                        "label": str(parent_variant.label) if parent_variant else "",
                        "faults": (
                            list(parent_variant.metadata.get("faults", []))
                            or list(
                                parent_variant.metadata.get("analysis_result", {})
                                .get("fusion", {})
                                .get("detected_faults", [])
                            )
                        ) if parent_variant else [],
                    },
                    progress=request.get("progress") if callable(request.get("progress")) else None,
                )
                result["session_parent_key"] = parent_key
                enhanced_record = result.get("audio", {}).get("enhanced", {})
                enhanced_path = resolve_run_artifact_path(
                    result,
                    enhanced_record.get("path", "")
                    if isinstance(enhanced_record, dict)
                    else "",
                    run,
                )
                if isinstance(enhanced_record, dict) and enhanced_path.is_file():
                    enhanced_record["path"] = str(enhanced_path)
                if enhanced_path.is_file():
                    result["content_hash"] = compute_file_digest(enhanced_path)
                return result

            def enhance_with_progress(progress: Callable[[int, str], None]) -> dict[str, Any]:
                request["progress"] = progress
                return enhance_and_validate()

            self.run_background(
                "Enhancing and validating audio",
                enhance_with_progress,
                progress_aware=True,
            )

        def on_analyze_audio(self, text: str) -> None:
            audio_path = Path(text)
            checkpoint = self.selected_checkpoint or find_latest_checkpoint(config, exclude_run=run.root)
            if checkpoint is None:
                self.window.append_log("ERROR: No local model found. Copy a model bundle into data/models/latest.")
                self.refresh_status()
                return
            self.selected_checkpoint = checkpoint
            variant_key = self.audio_session.key_for_path(audio_path)
            variant = self.audio_session.variants.get(variant_key or "")
            parent_key = variant.parent_key if variant is not None else None
            parent_variant = self.audio_session.variants.get(parent_key or "")
            is_enhanced = bool(
                variant is not None
                and str(variant.metadata.get("kind", "")).lower() == "enhanced"
                and parent_variant is not None
                and Path(parent_variant.path).exists()
            )
            cached_baseline = (
                parent_variant.metadata.get("analysis_result")
                if parent_variant is not None and isinstance(parent_variant.metadata, dict)
                else None
            )

            def compatible_cached_baseline() -> dict[str, Any] | None:
                if not isinstance(cached_baseline, dict) or not cached_baseline.get("segment_predictions"):
                    return None
                try:
                    cached_checkpoint = Path(str(cached_baseline.get("checkpoint", ""))).resolve()
                    selected_checkpoint = checkpoint.resolve()
                except OSError:
                    return None
                cached_sensitivity = int(cached_baseline.get("sensitivity", {}).get("value", 50) or 50)
                cached_weights = cached_baseline.get("ensemble_weight_overrides", {})
                if not isinstance(cached_weights, dict):
                    cached_weights = {}
                requested_weights = {str(key): float(value) for key, value in self.ensemble_weight_overrides.items()}
                normalized_cached = {str(key): float(value) for key, value in cached_weights.items()}
                if (
                    cached_checkpoint != selected_checkpoint
                    or cached_sensitivity != self.sensitivity
                    or normalized_cached != requested_weights
                ):
                    return None
                return cached_baseline

            def analyze(progress: Callable[[int, str], None]) -> dict[str, Any]:
                if not is_enhanced or variant is None or parent_variant is None:
                    return predict_audio(
                        audio_path,
                        run,
                        config,
                        checkpoint,
                        self.ensemble_weight_overrides,
                        self.sensitivity,
                        progress=progress,
                    )

                baseline_result = compatible_cached_baseline()
                if baseline_result is None:
                    progress(1, "Paired analysis: evaluating the pre-enhancement baseline")
                    baseline_result = predict_audio(
                        Path(parent_variant.path),
                        run,
                        config,
                        checkpoint,
                        self.ensemble_weight_overrides,
                        self.sensitivity,
                        progress=lambda value, message: progress(
                            max(1, min(46, int(value * 0.45))),
                            f"Baseline: {message}",
                        ),
                    )
                else:
                    progress(46, "Paired analysis: reusing the compatible baseline result")
                matched_starts = [
                    float(item.get("start_seconds", 0.0) or 0.0)
                    for item in baseline_result.get("segment_predictions", []) or []
                    if isinstance(item, dict)
                ]
                if not matched_starts:
                    raise RuntimeError("The baseline produced no inference windows for paired analysis.")
                progress(48, f"Paired analysis: scoring {len(matched_starts)} identical enhanced windows")
                enhancement_context = (
                    dict(variant.metadata.get("dsp_result"))
                    if isinstance(variant.metadata, dict)
                    and isinstance(variant.metadata.get("dsp_result"), dict)
                    else None
                )
                if enhancement_context is not None:
                    enhancement_context["baseline_inference_result"] = baseline_result
                enhanced_result = predict_audio(
                    audio_path,
                    run,
                    config,
                    checkpoint,
                    self.ensemble_weight_overrides,
                    self.sensitivity,
                    progress=lambda value, message: progress(
                        48 + max(0, min(47, int(value * 0.47))),
                        f"Enhanced: {message}",
                    ),
                    matched_segment_starts=matched_starts,
                    enhancement_context=enhancement_context,
                )
                comparison = build_paired_model_comparison(
                    baseline_result,
                    enhanced_result,
                    list(config.class_labels),
                )
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                comparison_path = save_json(
                    run,
                    comparison,
                    f"reports/paired_enhancement_{audio_path.stem[:70]}_{timestamp}.json",
                )
                enhanced_result["paired_model_comparison"] = comparison
                enhanced_result["paired_comparison_report"] = str(comparison_path)
                enhanced_result["paired_baseline_variant_key"] = parent_key
                enhanced_result["paired_enhanced_variant_key"] = variant_key
                progress(100, "Paired model and DSP comparison is ready")
                return {
                    "result_type": "paired_inference",
                    "baseline_variant_key": parent_key,
                    "enhanced_variant_key": variant_key,
                    "baseline_result": baseline_result,
                    "enhanced_result": enhanced_result,
                }

            self.run_background(
                "Analyzing enhanced audio against its baseline" if is_enhanced else "Analyzing audio",
                analyze,
                progress_aware=True,
            )

        def refresh_status(self) -> None:
            choices = model_choices(config, exclude_run=run.root)
            selected = str(self.selected_checkpoint) if self.selected_checkpoint else ""
            self.window.set_available_models(choices, selected)
            model_ok = self.selected_checkpoint is not None and self.selected_checkpoint.exists()
            self.window.set_model_status(
                "Weighted ensemble loaded"
                if model_ok and self.selected_checkpoint.name == "ensemble_manifest.json"
                else f"Selected: {self.selected_checkpoint.name}"
                if model_ok
                else "No local model selected",
                model_ok,
            )
            self.window.set_button_enabled("analyze_audio", model_ok and self.selected_audio is not None)
            self.window.set_button_enabled("play_audio", self.selected_audio is not None)
            self.window.set_button_enabled("copy_audio_path", self.selected_audio is not None)
            self.window.set_button_enabled("open_audio_folder", self.selected_audio is not None)
            self.window.set_button_enabled("export_fault_audio", self.fault_source_audio is not None)
            self.window.set_button_enabled("play_fault_source", self.fault_source_audio is not None)
            transcription_source_ok = (
                self.transcription_source_audio is not None and self.transcription_source_audio.exists()
            )
            self.window.set_button_enabled("transcribe_audio", transcription_source_ok)
            self.window.set_button_enabled("play_transcription_source", transcription_source_ok)
            self.window.set_button_enabled("copy_transcription_path", transcription_source_ok)
            self.window.set_button_enabled("open_transcription_source_folder", transcription_source_ok)

        def run_background(
            self,
            message: str,
            job: Callable[..., Any],
            *,
            progress_aware: bool = False,
        ) -> None:
            if self.thread is not None:
                self.window.append_log(f"Ignored duplicate task request while another task is active: {message}.")
                return
            self.window.set_busy(True, message, progress_known=progress_aware)
            self.window.append_log(f"{message} started.")
            self.thread = QThread()
            self.worker = Worker(message, job, progress_aware=progress_aware)
            self.worker.moveToThread(self.thread)
            self.worker.progress.connect(self.window.set_task_progress)
            self.thread.started.connect(self.worker.run)
            self.worker.finished.connect(self.finish_task)
            self.worker.failed.connect(self.fail_task)
            self.worker.finished.connect(self.thread.quit)
            self.worker.failed.connect(self.thread.quit)
            self.thread.finished.connect(self.cleanup_thread)
            # CPU-heavy Python/DSP work can otherwise starve the Windows GUI event
            # loop even though it lives in a worker QThread.
            self.thread.start(QThread.Priority.LowPriority)

        def finish_task(self, message: str, result: Any) -> None:
            self.window.set_busy(False, "Ready")
            if isinstance(result, dict) and result.get("result_type") == "session_root_prepared":
                prepared = result.get("session")
                selected_path = Path(str(result.get("path", "")))
                if isinstance(prepared, AudioSession) and selected_path.is_file():
                    self.audio_session = prepared
                    self.selected_audio = selected_path
                    self.fault_source_audio = selected_path
                    self.transcription_source_audio = selected_path
                    self.publish_audio_session()
                    self.window.set_fault_source(selected_path)
                    self.window.set_transcription_source(selected_path)
                    origin = str(result.get("origin", "analysis_import"))
                    source_name = {
                        "analysis_import": "analysis",
                        "fault_studio_import": "Fault Studio",
                        "transcription_import": "transcription",
                    }.get(origin, "audio")
                    self.window.append_log(f"Selected {source_name} audio: {selected_path}")
            elif isinstance(result, dict) and result.get("result_type") == "paired_inference":
                baseline_result = result.get("baseline_result", {})
                enhanced_result = result.get("enhanced_result", {})
                baseline_key = str(result.get("baseline_variant_key", ""))
                enhanced_key = str(result.get("enhanced_variant_key", ""))
                if isinstance(baseline_result, dict) and baseline_key in self.audio_session.variants:
                    self.audio_session.attach_analysis(baseline_key, baseline_result)
                if isinstance(enhanced_result, dict) and enhanced_key in self.audio_session.variants:
                    self.audio_session.attach_analysis(enhanced_key, enhanced_result)
                    self.audio_session.activate(enhanced_key)
                self.latest_result = enhanced_result if isinstance(enhanced_result, dict) else result
                self.publish_audio_session()
                if isinstance(enhanced_result, dict):
                    self.window.set_prediction_result(enhanced_result)
            elif isinstance(result, dict) and "exported_audio_path" in result:
                self.latest_result = result
                exported_audio = Path(str(result.get("exported_audio_path", "")))
                if exported_audio.exists():
                    self.selected_audio = exported_audio
                    parent_key = str(result.get("session_parent_key", ""))
                    if parent_key not in self.audio_session.variants:
                        parent_key = self.audio_session.active_key or "original"
                    self.audio_session.register(
                        "faulted",
                        "Faulted",
                        exported_audio,
                        parent_key=parent_key,
                        metadata={
                            "faults": result.get("applied_faults", []),
                            "intensity": result.get("intensity", result.get("severity", "medium")),
                            "content_hash": result.get("content_hash", ""),
                            "transformation": "fault_injection",
                            "transformation_settings": {
                                "faults": result.get("applied_faults", []),
                                "intensity": result.get("intensity", result.get("severity", "medium")),
                            },
                            "report_path": result.get("report_path", ""),
                            "provenance": {"parent_variant": parent_key},
                        },
                    )
                    self.publish_audio_session()
                self.window.set_fault_result(result)
            elif isinstance(result, dict) and ("native_segments" in result or "english_segments" in result):
                self.latest_result = result
                self.window.set_transcription_result(result)
            elif isinstance(result, dict) and "predicted_class" in result:
                self.latest_result = result
                analyzed_path = Path(str(result.get("audio_path", "")))
                variant_key = self.audio_session.key_for_path(analyzed_path)
                if variant_key is not None:
                    self.audio_session.activate(variant_key)
                    self.audio_session.attach_analysis(variant_key, result)
                    self.publish_audio_session()
                self.window.set_prediction_result(result)
            elif isinstance(result, dict) and result.get("operational_mode") == "analysis_only":
                self.latest_result = result
                self.window.set_dsp_result(result)
            elif isinstance(result, dict) and result.get("operational_mode") == "analysis_and_enhancement":
                self.latest_result = result
                enhanced_record = result.get("audio", {}).get("enhanced", {})
                enhanced_path = resolve_run_artifact_path(
                    result,
                    enhanced_record.get("path", "")
                    if isinstance(enhanced_record, dict)
                    else "",
                    run,
                )
                if isinstance(enhanced_record, dict) and enhanced_path.is_file():
                    enhanced_record["path"] = str(enhanced_path)
                acceptance = result.get("enhancement", {}).get("acceptance", {})
                disposition = str(acceptance.get("status", "")).upper()
                if enhancement_output_is_usable(result, enhanced_path):
                    parent_key = str(result.get("session_parent_key", ""))
                    if parent_key not in self.audio_session.variants:
                        parent_key = self.audio_session.active_key or "original"
                    self.audio_session.register(
                        "enhanced",
                        "Final Output" if disposition == "BYPASS" else "Enhanced",
                        enhanced_path,
                        parent_key=parent_key,
                        metadata={
                            "acceptance": acceptance,
                            "disposition": disposition,
                            "dsp_result": result,
                            "enhancement_completed_at": datetime.now().isoformat(timespec="seconds"),
                            "content_hash": result.get("content_hash", ""),
                            "transformation": (
                                "unchanged_reference"
                                if disposition == "BYPASS"
                                else "dsp_neural_enhancement"
                            ),
                            "enhancement_applied": disposition != "BYPASS",
                            "transformation_settings": result.get("enhancement", {}).get("configuration", {}),
                            "report_path": result.get("report_path", ""),
                            "provenance": {"parent_variant": parent_key},
                        },
                    )
                    enhanced_key = self.audio_session.key_for_path(enhanced_path)
                    if enhanced_key:
                        self.audio_session.activate(enhanced_key)
                    self.selected_audio = enhanced_path
                    self.publish_audio_session()
                elif disposition == "REVERT":
                    self.window.append_log(
                        "No enhanced session version was created because the quality controller "
                        f"returned {disposition}. The active source remains unchanged."
                    )
                self.window.set_enhancement_result(result)
            elif isinstance(result, dict):
                self.latest_result = result
                self.window.append_log(f"Result keys: {', '.join(sorted(result.keys()))}")
            elif isinstance(result, list):
                self.latest_result = {"results": result}
                self.window.append_log(f"Batch returned {len(result)} rows.")
            self.window.append_log(f"{message} complete.")
            self.refresh_status()

        def fail_task(self, message: str, error: str) -> None:
            self.window.set_busy(False, "Ready")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            error_path = run.logs_dir / f"gui_error_{timestamp}.txt"
            try:
                error_path.write_text(error, encoding="utf-8")
            except OSError:
                error_path = run.logs_dir
            first_line = next((line.strip() for line in error.splitlines() if line.strip()), "Unknown error")
            if "transcription" in message.lower():
                self.window.set_transcription_error(
                    f"Transcription failed: {first_line}. Open Logs for the complete technical details."
                )
            self.window.append_log(
                "\n".join(
                    [
                        f"ERROR: {message} failed.",
                        f"Reason: {first_line}",
                        f"Full traceback saved to: {error_path}",
                        "",
                        error,
                    ]
                )
            )
            self.refresh_status()

        def cleanup_thread(self) -> None:
            if self.worker is not None:
                self.worker.deleteLater()
            if self.thread is not None:
                self.thread.deleteLater()
            self.worker = None
            self.thread = None

    app = QApplication.instance() or QApplication(sys.argv)
    window = AeroComMainWindow(app_mode="analysis")
    log_handler = QtLogHandler()
    logging.getLogger().addHandler(log_handler)
    log_handler.message.connect(window.append_log)
    previous_excepthook = sys.excepthook

    def gui_excepthook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
        error_text = "".join(traceback.format_exception(exc_type, exc, tb))
        LOGGER.critical("Unhandled GUI exception\n%s", error_text)

    sys.excepthook = gui_excepthook
    controller = AppController(window)
    window.show()
    try:
        app.exec()
    finally:
        sys.excepthook = previous_excepthook
        logging.getLogger().removeHandler(log_handler)
        controller.cleanup_thread()


def run_cli(args: argparse.Namespace, run: RunContext, config: AppConfig) -> int:
    try:
        if args.infer:
            checkpoint = args.checkpoint or find_latest_checkpoint(config, exclude_run=run.root)
            if checkpoint is None:
                raise FileNotFoundError("No local model found. Copy a model bundle into data/models/latest.")
            result = predict_audio(args.infer, run, config, checkpoint, sensitivity=args.sensitivity)
        elif args.batch_infer:
            checkpoint = args.checkpoint or find_latest_checkpoint(config, exclude_run=run.root)
            if checkpoint is None:
                raise FileNotFoundError("No local model found. Copy a model bundle into data/models/latest.")
            result = batch_infer_folder(args.batch_infer, run, config, checkpoint, sensitivity=args.sensitivity)
        else:
            launch_gui(run, config)
            return 0
    except Exception as exc:
        LOGGER.exception("Command failed: %s", exc)
        print(f"ERROR: {exc}")
        print(f"Run folder: {run.root}")
        return 1

    print(json.dumps(result, indent=2, default=str))
    print(f"Run folder: {run.root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AeroCom RT Analysis Console")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--infer", type=Path, help="Analyze one audio file.")
    actions.add_argument("--batch-infer", type=Path, help="Analyze every supported audio file in a folder.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint or ensemble manifest. Defaults to local latest model.")
    parser.add_argument(
        "--sensitivity",
        type=int,
        choices=range(0, 101),
        default=50,
        metavar="0-100",
        help="Healthy-versus-fault operating point. 50 is neutral.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(project_root=APP_DIR)
    run = create_run_context(config)
    gui_mode = not (args.infer or args.batch_infer)
    setup_logging(run, console=not gui_mode)
    if gui_mode:
        redirect_native_stderr_for_gui(run)
    save_json(run, config.to_serializable_dict(), "metadata/config.json")
    return run_cli(args, run, config)


def report_startup_error(exc: BaseException) -> int:
    """Persist startup errors and show a dialog when possible."""
    error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    error_path = APP_DIR / "startup_error.log"
    try:
        error_path.write_text(error_text, encoding="utf-8")
    except Exception:
        pass
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(
            None,
            "AeroCom RT Analysis Console failed to start",
            f"{exc}\n\nDetails were saved to:\n{error_path}",
        )
        app.quit()
    except Exception:
        pass
    print(f"Startup failed: {exc}")
    print(f"Details: {error_path}")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        raise SystemExit(report_startup_error(exc))
