from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.dsp_engine.config import load_config as load_dsp_config
from src.dsp_engine.pipeline import EnhancementPipeline, EnhancementRequest
from src.dsp_engine.run_manager import RunContext as DspRunContext, resolve_result_artifacts
from src.run_manager import RunContext


def _allocate_stage_root(run: RunContext, stage: str) -> Path:
    parent = (run.root / "dsp").resolve()
    root = run.root.resolve()
    if parent != root and root not in parent.parents:
        raise ValueError(f"DSP output escapes the active run: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    candidate = parent / f"{stamp}_{stage}"
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stamp}_{stage}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=False, exist_ok=False)
    return candidate


def analyze_audio_dsp(
    audio_path: Path,
    run: RunContext,
    *,
    progress: Callable[[int, str], None] | None = None,
    perceptual_models: bool = False,
    export_plots: bool = True,
) -> dict[str, Any]:
    """Run the full independent DSP evidence backend inside the active app run."""

    config = load_dsp_config(run.root.parent.parent)
    dsp_run = DspRunContext(root=_allocate_stage_root(run, "analysis"))
    request = EnhancementRequest(
        source_audio_path=str(audio_path.resolve()),
        analysis_only=True,
        enable_nisqa=perceptual_models,
        enable_dnsmos=perceptual_models,
        compute_device="auto",
        export_plots=bool(export_plots),
    )
    result = EnhancementPipeline(config).run(request, dsp_run, progress=progress)
    result = resolve_result_artifacts(result, dsp_run)
    result["integration"] = {
        "role": "independent_physical_evidence",
        "run_root": str(dsp_run.root),
        "perceptual_models_enabled": perceptual_models,
    }
    return result


def enhance_audio_dsp(
    audio_path: Path,
    run: RunContext,
    *,
    analysis_report_path: str | None = None,
    noise_reduction: bool = True,
    noise_method: str = "auto",
    noise_strength: int = 70,
    spectral_floor_db: float = -26.0,
    hum_reduction: bool = True,
    hum_mode: str = "auto",
    progress: Callable[[int, str], None] | None = None,
    enable_nisqa: bool = True,
    enable_dnsmos: bool = True,
    export_plots: bool = True,
    clean_reference_audio_path: str | None = None,
    clean_reference_trust: str = "unverified",
    source_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run evidence-guided enhancement and preserve before/after validation artifacts."""

    config = load_dsp_config(run.root.parent.parent)
    dsp_run = DspRunContext(root=_allocate_stage_root(run, "enhancement"))
    request = EnhancementRequest(
        source_audio_path=str(audio_path.resolve()),
        analysis_only=False,
        analysis_report_path=analysis_report_path,
        noise_reduction=bool(noise_reduction),
        noise_method=noise_method,
        noise_strength=int(noise_strength),
        spectral_floor_db=float(spectral_floor_db),
        hum_reduction=bool(hum_reduction),
        hum_mode=hum_mode,
        enable_nisqa=bool(enable_nisqa),
        enable_dnsmos=bool(enable_dnsmos),
        compute_device="auto",
        export_plots=bool(export_plots),
        clean_reference_audio_path=clean_reference_audio_path,
        clean_reference_trust=clean_reference_trust,
        source_context=dict(source_context or {}),
    )
    result = EnhancementPipeline(config).run(request, dsp_run, progress=progress)
    result = resolve_result_artifacts(result, dsp_run)
    result["integration"] = {
        "role": "evidence_guided_enhancement",
        "run_root": str(dsp_run.root),
        "perceptual_models_enabled": bool(enable_nisqa or enable_dnsmos),
    }
    return result
