from __future__ import annotations

import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from typing import Any


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _nvidia_smi_name() -> str | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if completed.returncode == 0:
            names = [
                line.strip() for line in completed.stdout.splitlines() if line.strip()
            ]
            return names[0] if names else None
    except Exception:
        return None
    return None


def torch_device(preference: str = "auto"):
    import torch

    pref = str(preference or "auto").strip().lower()
    if pref in {"cuda", "gpu", "nvidia"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "NVIDIA CUDA was requested but this PyTorch installation cannot access CUDA."
            )
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dnsmos_device(preference: str = "auto") -> str:
    pref = str(preference or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import onnxruntime as ort

        providers = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in providers:
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def configure_cpu_threads() -> dict[str, int]:
    """Choose conservative thread counts to avoid nested numerical-library oversubscription."""
    cores = max(1, os.cpu_count() or 1)
    torch_threads = max(1, min(cores, 8))
    try:
        import torch

        torch.set_num_threads(torch_threads)
        try:
            torch.set_num_interop_threads(max(1, min(4, torch_threads)))
        except RuntimeError:
            pass
    except Exception:
        pass
    return {"logical_cores": cores, "torch_threads": torch_threads}


def runtime_capabilities() -> dict[str, Any]:
    caps: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in (
                "numpy",
                "scipy",
                "torch",
                "torchmetrics",
                "PySide6",
                "librosa",
                "matplotlib",
                "soundfile",
                "onnxruntime",
                "onnxruntime-gpu",
                "deepfilternet",
                "deepfilterlib",
                "pesq",
                "pystoi",
            )
        },
        "nvidia_smi_gpu": _nvidia_smi_name(),
        "cuda_available": False,
        "cuda_device": None,
        "torch_cuda_runtime": None,
        "onnx_providers": [],
    }
    try:
        import torch

        caps["cuda_available"] = bool(torch.cuda.is_available())
        caps["torch_cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            caps["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        caps["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import onnxruntime as ort

        caps["onnx_providers"] = list(ort.get_available_providers())
    except Exception as exc:
        caps["onnx_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from src.dsp_engine.neural_enhancement import neural_enhancement_available

        ready, note = neural_enhancement_available()
        caps["neural_enhancement"] = {
            "available": ready,
            "dependencies_ready": ready,
            "note": note,
        }
    except Exception as exc:
        caps["neural_enhancement"] = {
            "available": False,
            "dependencies_ready": False,
            "note": f"DeepFilterNet unavailable: {exc}",
        }
    caps["recommended_device"] = "cuda" if caps["cuda_available"] else "cpu"
    caps.update(configure_cpu_threads())
    return caps


def _cli() -> int:
    import json

    print(json.dumps(runtime_capabilities(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

