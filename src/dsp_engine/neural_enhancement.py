from __future__ import annotations

import os
import sys
import threading
import types
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.dsp_engine.audio_processing import resample_audio


Progress = Callable[[float, str], None]
_MODEL_LOCK = threading.Lock()
_CLEARVOICE_MODEL = "MossFormerGAN_SE_16K"


def _model_cache_root() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / ".cache"
    return (base / "AeroCom" / "models").resolve()


def _deepfilter_api() -> tuple[Any, Any]:
    """Import DeepFilterNet while tolerating torchaudio's removed metadata alias."""

    try:
        from torchaudio.backend.common import AudioMetaData  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        backend = sys.modules.setdefault(
            "torchaudio.backend", types.ModuleType("torchaudio.backend")
        )
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = object
        sys.modules["torchaudio.backend.common"] = common
        setattr(backend, "common", common)
    from df.enhance import enhance, init_df

    return enhance, init_df


@lru_cache(maxsize=1)
def _deepfilter_bundle() -> tuple[Any, Any, Any]:
    enhance, init_df = _deepfilter_api()
    model, state, _ = init_df(
        log_level="ERROR",
        log_file=None,
    )
    return enhance, model, state


@lru_cache(maxsize=2)
def _clearvoice_bundle(model_name: str, compute_device: str) -> Any:
    """Load one pinned ClearVoice model without relying on the process CWD."""

    import torch
    from clearvoice.network_wrapper import network_wrapper
    from clearvoice.networks import CLS_FRCRN_SE_16K, CLS_MossFormerGAN_SE_16K

    wrapper = network_wrapper()
    wrapper.model_name = model_name
    wrapper.load_args_se()
    wrapper.args.network = model_name
    wrapper.args.checkpoint_dir = str(_model_cache_root() / "clearvoice" / model_name)
    if model_name == "MossFormerGAN_SE_16K":
        model = CLS_MossFormerGAN_SE_16K(wrapper.args)
    elif model_name == "FRCRN_SE_16K":
        model = CLS_FRCRN_SE_16K(wrapper.args)
    else:
        raise ValueError(f"Unsupported ClearVoice enhancement model: {model_name}")

    if compute_device == "cpu" or (compute_device == "cuda" and not torch.cuda.is_available()):
        model.device = torch.device("cpu")
        model.args.use_cuda = 0
        model.model.to(model.device)
    return model


def neural_enhancement_available() -> tuple[bool, str]:
    notes: list[str] = []
    try:
        import clearvoice  # noqa: F401
        import torch

        device = "CUDA" if torch.cuda.is_available() else "CPU"
        return True, f"ClearVoice {_CLEARVOICE_MODEL} is available on {device}."
    except Exception as exc:
        notes.append(f"ClearVoice unavailable: {exc}")
    try:
        import libdf  # noqa: F401
        import torch  # noqa: F401

        _deepfilter_api()
        return True, "DeepFilterNet 3 fallback is available."
    except Exception as exc:
        notes.append(f"DeepFilterNet unavailable: {exc}")
    return False, "; ".join(notes)


def _crossfaded_blocks(
    audio: np.ndarray,
    sample_rate: int,
    process: Callable[[np.ndarray], np.ndarray],
    *,
    block_seconds: float,
    crossfade_seconds: float,
    progress: Progress | None,
    progress_label: str,
) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    block = max(sample_rate, int(round(block_seconds * sample_rate)))
    overlap = min(block // 4, max(1, int(round(crossfade_seconds * sample_rate))))
    hop = max(sample_rate, block - overlap)
    starts: list[int] = []
    start = 0
    while True:
        starts.append(start)
        if start + block >= x.size:
            break
        start += hop
    output = np.zeros_like(x)
    weight = np.zeros_like(x)
    for index, start in enumerate(starts):
        end = min(x.size, start + block)
        chunk = x[start:end]
        if float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) < 1e-6:
            restored = chunk.copy()
        else:
            restored = np.asarray(process(chunk), dtype=np.float32).reshape(-1)
            if restored.size < chunk.size:
                restored = np.pad(restored, (0, chunk.size - restored.size))
            restored = restored[: chunk.size]
        window = np.ones(restored.size, dtype=np.float32)
        fade = min(overlap, restored.size // 4)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if start > 0:
                window[:fade] = ramp
            if end < x.size:
                window[-fade:] = ramp[::-1]
        output[start:end] += restored * window
        weight[start:end] += window
        if progress:
            progress(
                (index + 1) / max(1, len(starts)),
                f"{progress_label} block {index + 1}/{len(starts)}",
            )
        if end >= x.size:
            break
    output /= np.maximum(weight, 1e-6)
    return output.astype(np.float32)


def enhance_with_clearvoice(
    audio: np.ndarray,
    sample_rate: int,
    *,
    model_name: str = _CLEARVOICE_MODEL,
    compute_device: str = "auto",
    block_seconds: float = 30.0,
    crossfade_seconds: float = 0.25,
    progress: Progress | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Enhance an already DSP-cleaned signal with a 16 kHz ClearVoice model."""

    import torch

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < max(256, sample_rate // 2):
        return x.copy(), {
            "applied": False,
            "method": "clearvoice",
            "reason": "Audio is too short for neural enhancement.",
        }
    requested_device = str(compute_device).lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        requested_device = "auto"
    actual_device = (
        "cuda"
        if requested_device != "cpu" and torch.cuda.is_available()
        else "cpu"
    )
    if progress:
        progress(0.0, f"Loading {model_name} on {actual_device.upper()}...")
    model = _clearvoice_bundle(model_name, actual_device)
    model_rate = 16000
    at_model_rate = resample_audio(x, sample_rate, model_rate)

    def process(chunk: np.ndarray) -> np.ndarray:
        batch = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        result = model.decode_data(batch)
        return np.asarray(result, dtype=np.float32).reshape(-1)

    with _MODEL_LOCK:
        enhanced = _crossfaded_blocks(
            at_model_rate,
            model_rate,
            process,
            block_seconds=block_seconds,
            crossfade_seconds=crossfade_seconds,
            progress=progress,
            progress_label="AI enhancement",
        )
    restored = resample_audio(enhanced, model_rate, sample_rate)
    if restored.size < x.size:
        restored = np.pad(restored, (0, x.size - restored.size))
    restored = restored[: x.size].astype(np.float32, copy=False)
    return restored, {
        "applied": True,
        "method": "clearvoice_mossformergan",
        "method_label": f"ClearVoice {model_name} after DSP",
        "model_name": model_name,
        "model_sample_rate": model_rate,
        "device": actual_device,
        "block_seconds": float(block_seconds),
        "crossfade_seconds": float(crossfade_seconds),
        "pipeline_order": "adaptive hum DSP -> broadband-noise DSP -> neural speech enhancement",
        "reason": "Neural enhancement was applied to the DSP-cleaned waveform and remains subject to quality guardrails.",
        "research_basis": ["clearvoice_mossformergan_se_16k"],
    }


def enhance_with_deepfilter(
    audio: np.ndarray,
    sample_rate: int,
    *,
    block_seconds: float = 30.0,
    crossfade_seconds: float = 0.08,
    progress: Progress | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run DeepFilterNet as the bounded-memory neural fallback."""

    import torch

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < max(256, sample_rate // 2):
        return x.copy(), {
            "applied": False,
            "method": "deepfilternet3",
            "reason": "Audio is too short for neural enhancement.",
        }
    enhance, model, state = _deepfilter_bundle()
    model_rate = int(state.sr())
    at_model_rate = resample_audio(x, sample_rate, model_rate)

    def process(chunk: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(chunk[None, :])
        filtered = enhance(model, state, tensor, pad=True)
        return filtered.squeeze(0).detach().cpu().numpy()

    with _MODEL_LOCK:
        enhanced = _crossfaded_blocks(
            at_model_rate,
            model_rate,
            process,
            block_seconds=block_seconds,
            crossfade_seconds=crossfade_seconds,
            progress=progress,
            progress_label="DeepFilterNet fallback",
        )
    restored = resample_audio(enhanced, model_rate, sample_rate)
    if restored.size < x.size:
        restored = np.pad(restored, (0, x.size - restored.size))
    restored = restored[: x.size].astype(np.float32, copy=False)
    return restored, {
        "applied": True,
        "method": "deepfilternet3",
        "method_label": "DeepFilterNet 3 after DSP (fallback)",
        "model_sample_rate": model_rate,
        "block_seconds": float(block_seconds),
        "crossfade_seconds": float(crossfade_seconds),
        "pipeline_order": "adaptive hum DSP -> broadband-noise DSP -> neural speech enhancement",
        "reason": "Fallback neural enhancement was applied to the DSP-cleaned waveform and remains subject to quality guardrails.",
        "research_basis": ["deepfilternet3"],
    }


def enhance_with_ai(
    audio: np.ndarray,
    sample_rate: int,
    *,
    compute_device: str = "auto",
    block_seconds: float = 30.0,
    crossfade_seconds: float = 0.25,
    progress: Progress | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Prefer ClearVoice and fall back to DeepFilterNet without breaking DSP output."""

    errors: list[str] = []
    try:
        return enhance_with_clearvoice(
            audio,
            sample_rate,
            compute_device=compute_device,
            block_seconds=block_seconds,
            crossfade_seconds=crossfade_seconds,
            progress=progress,
        )
    except Exception as exc:
        errors.append(f"ClearVoice failed: {exc}")
    try:
        enhanced, info = enhance_with_deepfilter(
            audio,
            sample_rate,
            block_seconds=block_seconds,
            crossfade_seconds=min(crossfade_seconds, 0.10),
            progress=progress,
        )
        info["fallback_reason"] = errors[0]
        return enhanced, info
    except Exception as exc:
        errors.append(f"DeepFilterNet failed: {exc}")
    return np.asarray(audio, dtype=np.float32).copy(), {
        "applied": False,
        "method": "dsp_only_fallback",
        "method_label": "DSP output retained",
        "reason": "; ".join(errors),
        "pipeline_order": "adaptive hum DSP -> broadband-noise DSP -> AI unavailable -> DSP retained",
    }


def attenuation_limited_mix(
    original: np.ndarray, enhanced: np.ndarray, attenuation_limit_db: float
) -> np.ndarray:
    """Mix an enhanced candidate with its DSP input to cap maximum attenuation."""

    before = np.asarray(original, dtype=np.float32).reshape(-1)
    after = np.asarray(enhanced, dtype=np.float32).reshape(-1)
    size = min(before.size, after.size)
    residual = 10.0 ** (-abs(float(attenuation_limit_db)) / 20.0)
    return (
        before[:size] * residual + after[:size] * (1.0 - residual)
    ).astype(np.float32)
