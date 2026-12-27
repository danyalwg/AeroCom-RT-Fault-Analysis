from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
from typing import Any, Callable
import warnings

import numpy as np

from src.dsp_engine.audio_processing import align_pair, resample_audio, sanitize_audio
from src.dsp_engine.runtime import dnsmos_device


# Standard WADA curve for alpha_x = 0.4, SNR -20..100 dB.
_WADA_DB = np.arange(-20.0, 101.0, dtype=np.float64)
_WADA_G = np.array(
    [
        0.40974774,
        0.40986926,
        0.40998566,
        0.40969089,
        0.40986186,
        0.40999006,
        0.41027138,
        0.41052627,
        0.41101024,
        0.41143264,
        0.41231718,
        0.41337272,
        0.41526426,
        0.41781920,
        0.42077252,
        0.42452799,
        0.42918886,
        0.43510373,
        0.44234195,
        0.45161485,
        0.46221153,
        0.47491647,
        0.48883809,
        0.50509236,
        0.52353709,
        0.54372088,
        0.56532427,
        0.58847532,
        0.61346212,
        0.63954496,
        0.66750818,
        0.69583724,
        0.72454762,
        0.75414799,
        0.78323148,
        0.81240985,
        0.84219775,
        0.87166406,
        0.90030504,
        0.92880418,
        0.95655449,
        0.98353490,
        1.01047155,
        1.03620950,
        1.06136425,
        1.08579312,
        1.10948190,
        1.13277995,
        1.15472826,
        1.17627308,
        1.19703503,
        1.21671694,
        1.23535898,
        1.25364313,
        1.27103891,
        1.28718029,
        1.30302865,
        1.31839527,
        1.33294817,
        1.34700935,
        1.36057270,
        1.37345513,
        1.38577122,
        1.39733504,
        1.40856397,
        1.41959619,
        1.42983624,
        1.43958467,
        1.44902176,
        1.45804831,
        1.46669568,
        1.47486938,
        1.48269965,
        1.49034339,
        1.49748214,
        1.50435106,
        1.51076426,
        1.51698915,
        1.52290970,
        1.52857800,
        1.53389835,
        1.53912110,
        1.54390650,
        1.54858517,
        1.55310776,
        1.55744391,
        1.56164927,
        1.56566348,
        1.56938671,
        1.57307767,
        1.57654764,
        1.57980083,
        1.58304129,
        1.58602496,
        1.58880681,
        1.59162477,
        1.59419690,
        1.59693155,
        1.59944600,
        1.60185011,
        1.60408668,
        1.60627134,
        1.60826199,
        1.61004547,
        1.61192472,
        1.61369656,
        1.61534074,
        1.61688905,
        1.61838916,
        1.61985374,
        1.62135878,
        1.62268119,
        1.62390423,
        1.62513143,
        1.62632463,
        1.62740270,
        1.62842767,
        1.62945532,
        1.63033070,
        1.63128026,
        1.63204102,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class MetricValue:
    value: float | None
    available: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "available": self.available, "note": self.note}


def _wada_block_energy(
    block: np.ndarray, epsilon: float = 1e-10
) -> tuple[float, float, bool]:
    """Return WADA-estimated signal/noise energy for one block.

    This follows the reference implementation's important behavior: mean removal,
    energy measured before peak normalization and discrete lookup (no interpolation).
    Boundary values (-20/100 dB) are flagged because they are known WADA edge cases.
    """
    wav = np.asarray(block, dtype=np.float64).reshape(-1)
    if wav.size == 0:
        return 0.0, 0.0, True
    wav = wav - float(np.mean(wav))
    energy = float(np.sum(wav * wav))
    peak = float(np.max(np.abs(wav)))
    if energy <= epsilon or peak <= epsilon:
        return 0.0, 0.0, True
    wav = wav / peak
    abs_wav = np.maximum(np.abs(wav), epsilon)
    v1 = max(epsilon, float(np.mean(abs_wav)))
    v2 = float(np.mean(np.log(abs_wav)))
    v3 = float(np.log(v1) - v2)

    idxs = np.where(_WADA_G < v3)[0]
    if idxs.size == 0:
        snr = float(_WADA_DB[0])
        boundary = True
    else:
        idx = int(idxs.max())
        if idx >= len(_WADA_DB) - 1:
            snr = float(_WADA_DB[-1])
            boundary = True
        else:
            snr = float(_WADA_DB[idx + 1])
            boundary = False

    factor = 10.0 ** (snr / 10.0)
    noise_energy = energy / (1.0 + factor)
    signal_energy = energy * factor / (1.0 + factor)
    return signal_energy, noise_energy, boundary


def estimate_wada_snr(
    audio: np.ndarray,
    sample_rate: int,
    target_rate: int = 8000,
    block_size: int = 100_000,
) -> MetricValue:
    """Blind WADA-SNR estimate with boundary rejection.

    WADA can legitimately hit its lookup boundaries on speech that does not match the
    assumed amplitude model. Returning "100 dB" as if it were a measured SNR is
    misleading, so saturated blocks are excluded and an unavailable result is returned
    when no non-boundary blocks remain.
    """
    wav = sanitize_audio(audio)
    if sample_rate != target_rate:
        wav = resample_audio(wav, sample_rate, target_rate)
    if wav.size < target_rate // 2:
        return MetricValue(
            None, False, "WADA-SNR requires at least about 0.5 s of audio."
        )
    if float(np.max(np.abs(wav))) < 1e-9:
        return MetricValue(None, False, "Signal is effectively silent.")

    acc_signal = 0.0
    acc_noise = 0.0
    valid_blocks = 0
    boundary_blocks = 0
    for start in range(0, wav.size, int(block_size)):
        block = wav[start : start + int(block_size)]
        if block.size < min(target_rate // 2, 512):
            continue
        sig_e, noise_e, boundary = _wada_block_energy(block)
        if boundary:
            boundary_blocks += 1
            continue
        if sig_e > 0.0 and noise_e > 0.0:
            acc_signal += sig_e
            acc_noise += noise_e
            valid_blocks += 1

    if valid_blocks == 0 or acc_noise <= 0.0:
        return MetricValue(
            None,
            False,
            "WADA-SNR reached the method's lookup boundary on all usable blocks; no numeric value is reported.",
        )
    total_blocks = valid_blocks + boundary_blocks
    valid_fraction = valid_blocks / max(1, total_blocks)
    if boundary_blocks and (valid_blocks < 2 or valid_fraction < 0.50):
        return MetricValue(
            None,
            False,
            f"WADA-SNR was rejected because only {valid_blocks}/{total_blocks} usable blocks were inside the lookup range; "
            "the boundary-dominated aggregate is not trustworthy.",
        )
    value = float(10.0 * np.log10(acc_signal / acc_noise))
    note = ""
    if value > 20.0:
        note = (
            "High WADA estimate: above 20 dB the result is more sensitive to the "
            "assumed speech amplitude distribution; it is not a clean-reference SNR. "
        )
    if boundary_blocks:
        note += (
            f"{boundary_blocks} WADA boundary block(s) were excluded from the estimate."
        )
    return MetricValue(value, True, note)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(ref.size, est.size)
    if n == 0:
        return float("nan")
    ref = ref[:n]
    est = est[:n]
    noise = ref - est
    return float(
        10.0 * np.log10((np.sum(ref * ref) + 1e-12) / (np.sum(noise * noise) + 1e-12))
    )


def si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(ref.size, est.size)
    if n == 0:
        return float("nan")
    ref = ref[:n] - np.mean(ref[:n])
    est = est[:n] - np.mean(est[:n])
    target = np.dot(est, ref) * ref / (np.dot(ref, ref) + 1e-12)
    residual = est - target
    return float(
        10.0
        * np.log10(
            (np.sum(target * target) + 1e-12) / (np.sum(residual * residual) + 1e-12)
        )
    )


def si_snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Backward-compatible alias for the former key. Prefer ``si_sdr_db`` in reports."""
    return si_sdr_db(reference, estimate)


def _prepare_reference_pair(
    reference: np.ndarray,
    reference_sr: int,
    test: np.ndarray,
    test_sr: int,
    target_sr: int = 16000,
) -> tuple[np.ndarray, np.ndarray, int]:
    ref = resample_audio(reference, reference_sr, target_sr)
    deg = resample_audio(test, test_sr, target_sr)
    ref, deg, lag = align_pair(ref, deg, target_sr)
    peak = max(float(np.max(np.abs(ref))), float(np.max(np.abs(deg))), 1e-9)
    if peak > 1.0:
        ref = ref / peak
        deg = deg / peak
    return ref.astype(np.float32), deg.astype(np.float32), lag


def evaluate_reference_metrics(
    reference: np.ndarray,
    reference_sr: int,
    test: np.ndarray,
    test_sr: int,
    enable_pesq: bool = True,
    enable_stoi: bool = True,
) -> dict[str, Any]:
    ref, deg, lag = _prepare_reference_pair(
        reference, reference_sr, test, test_sr, 16000
    )
    result: dict[str, Any] = {
        "alignment_lag_samples_16k": int(lag),
        "snr_db": MetricValue(snr_db(ref, deg), True).to_dict(),
        "si_sdr_db": MetricValue(si_sdr_db(ref, deg), True).to_dict(),
        "si_snr_db": MetricValue(
            si_sdr_db(ref, deg),
            True,
            "Compatibility alias; SI-SDR is the preferred report label.",
        ).to_dict(),
    }

    if enable_pesq:
        capability = metric_capabilities()["pesq"]
        if not capability["available"]:
            result["pesq_wb"] = MetricValue(None, False, capability["note"]).to_dict()
        else:
            try:
                from pesq import pesq

                score = float(pesq(16000, ref, deg, "wb"))
                result["pesq_wb"] = MetricValue(score, True).to_dict()
            except Exception as exc:
                result["pesq_wb"] = MetricValue(
                    None, False, f"PESQ unavailable: {exc}"
                ).to_dict()
    else:
        result["pesq_wb"] = MetricValue(None, False, "Disabled by request.").to_dict()

    if enable_stoi:
        try:
            from pystoi import stoi

            score = float(stoi(ref, deg, 16000, extended=False))
            result["stoi"] = MetricValue(score, True).to_dict()
        except Exception as exc:
            result["stoi"] = MetricValue(
                None, False, f"STOI unavailable: {exc}"
            ).to_dict()
    else:
        result["stoi"] = MetricValue(None, False, "Disabled by request.").to_dict()
    return result


def _torchmetrics_cache_root() -> Path:
    return Path("~/.torchmetrics").expanduser()


def metric_capabilities() -> dict[str, dict[str, Any]]:
    """Report dependency and local-weight readiness without loading heavy models.

    TorchMetrics downloads official NISQA/DNSMOS weights on first use. Reporting the
    dependency state separately from cached-weight state prevents the GUI from claiming
    that a metric is fully ready when a network download is still required.
    """
    packages = {
        name: find_spec(name) is not None
        for name in (
            "torch",
            "torchmetrics",
            "requests",
            "librosa",
            "onnxruntime",
            "pesq",
            "pystoi",
        )
    }
    nisqa_missing = [
        x for x in ("torch", "torchmetrics", "requests", "librosa") if not packages[x]
    ]
    dns_missing = [
        x
        for x in ("torch", "torchmetrics", "requests", "librosa", "onnxruntime")
        if not packages[x]
    ]
    metric_root = _torchmetrics_cache_root()
    nisqa_weight = metric_root / "NISQA" / "nisqa.tar"
    dns_root = metric_root / "DNSMOS"
    dns_weights = [
        dns_root / "DNSMOS" / "model_v8.onnx",
        dns_root / "DNSMOS" / "sig_bak_ovr.onnx",
        dns_root / "pDNSMOS" / "sig_bak_ovr.onnx",
    ]
    nisqa_deps = not nisqa_missing
    dns_deps = not dns_missing
    numpy_major = int(str(np.__version__).split(".", 1)[0])
    pesq_present = packages["pesq"]
    pesq_compatible = pesq_present and numpy_major < 2
    stoi_present = packages["pystoi"]
    return {
        "pesq": {
            "available": pesq_compatible,
            "dependencies_ready": pesq_compatible,
            "missing": [] if pesq_present else ["pesq"],
            "note": (
                "PESQ ready."
                if pesq_compatible
                else "PESQ is installed but incompatible with NumPy 2.x; reinstall from the pinned AeroCom requirements."
                if pesq_present
                else "PESQ package is not installed."
            ),
        },
        "stoi": {
            "available": stoi_present,
            "dependencies_ready": stoi_present,
            "missing": [] if stoi_present else ["pystoi"],
            "note": "STOI ready."
            if stoi_present
            else "pystoi package is not installed.",
        },
        "nisqa": {
            "available": nisqa_deps,
            "dependencies_ready": nisqa_deps,
            "weights_cached": nisqa_weight.exists(),
            "download_required": nisqa_deps and not nisqa_weight.exists(),
            "missing": nisqa_missing,
        },
        "dnsmos": {
            "available": dns_deps,
            "dependencies_ready": dns_deps,
            "weights_cached": all(p.exists() for p in dns_weights),
            "download_required": dns_deps and not all(p.exists() for p in dns_weights),
            "missing": dns_missing,
        },
    }


def _representative_segments(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_rate: int = 16000,
    seconds: float = 5.0,
    count: int = 2,
) -> np.ndarray:
    """Select a small set of high-information, non-overlapping segments.

    Long LiveATC recordings can be tens of minutes. Running deep no-reference metrics on
    the whole recording is unnecessarily slow and makes long files dominate the score.
    We therefore sample candidate windows across the file, score them by robust short-time
    energy and retain up to ``count`` non-overlapping windows. The same source positions are
    used for original and enhanced audio by the pair evaluator.
    """
    wav = sanitize_audio(audio)
    if sample_rate != target_rate:
        wav = resample_audio(wav, sample_rate, target_rate)
    seg_len = max(int(target_rate * seconds), target_rate)
    if wav.size <= seg_len:
        return np.pad(wav, (0, max(0, seg_len - wav.size)))[None, :].astype(np.float32)
    selected = _speech_rich_starts(wav, target_rate, seg_len, count)
    return np.stack([wav[s : s + seg_len] for s in selected], axis=0).astype(np.float32)


def _speech_rich_starts(
    audio: np.ndarray,
    sample_rate: int,
    segment_length: int,
    count: int,
) -> list[int]:
    """Search the full recording for robustly energetic, non-overlapping windows."""

    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    block = max(400, int(sample_rate // 4))
    usable = (wav.size // block) * block
    if usable < segment_length:
        return [0]
    blocks = wav[:usable].reshape(-1, block)
    energies = np.mean(np.square(blocks, dtype=np.float64), axis=1)
    window_blocks = max(1, int(np.ceil(segment_length / block)))
    if energies.size < window_blocks:
        return [0]
    windows = np.lib.stride_tricks.sliding_window_view(energies, window_blocks)
    # Percentile rejects isolated clicks; the mean still rewards short ATC calls.
    scores = 0.7 * np.percentile(windows, 65.0, axis=1) + 0.3 * np.mean(windows, axis=1)
    selected: list[int] = []
    for block_index in np.argsort(scores)[::-1]:
        start = min(int(block_index) * block, wav.size - segment_length)
        if all(abs(start - other) >= segment_length for other in selected):
            selected.append(start)
        if len(selected) >= max(1, count):
            break
    return sorted(selected or [0])


def _paired_segments(
    before: np.ndarray,
    after: np.ndarray,
    sample_rate: int,
    *,
    seconds: float,
    count: int,
    target_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose segment positions from the original and apply them to both signals."""
    b = sanitize_audio(before)
    a = sanitize_audio(after)
    if sample_rate != target_rate:
        b = resample_audio(b, sample_rate, target_rate)
        a = resample_audio(a, sample_rate, target_rate)
    n = min(b.size, a.size)
    b, a = b[:n], a[:n]
    seg_len = max(int(target_rate * seconds), target_rate)
    if n <= seg_len:
        bp = np.pad(b, (0, max(0, seg_len - n)))
        ap = np.pad(a, (0, max(0, seg_len - n)))
        return bp[None, :].astype(np.float32), ap[None, :].astype(np.float32)
    selected = _speech_rich_starts(b, target_rate, seg_len, count)
    return (
        np.stack([b[s : s + seg_len] for s in selected]).astype(np.float32),
        np.stack([a[s : s + seg_len] for s in selected]).astype(np.float32),
    )


def _unavailable(prefix: str, exc: Exception | str) -> dict[str, Any]:
    return {"available": False, "values": {}, "note": f"{prefix} unavailable: {exc}"}


def _evaluate_nisqa_batch(
    batch: np.ndarray,
    sample_rate: int,
    compute_device: str = "auto",
) -> np.ndarray:
    """Evaluate NISQA on CUDA when available instead of forcing CPU inference.

    TorchMetrics' public NISQA function delegates feature extraction to Librosa.
    This implementation preserves its STFT/mel parameters and official model,
    while accelerating feature extraction with Torch/CUDA when possible. The
    official network remains on CPU because its packed-sequence implementation
    is not device-safe on CUDA.
    """

    import torch
    import torchmetrics.functional.audio.nisqa as nisqa_module

    nisqa_module.NISQA_DIR = str(_torchmetrics_cache_root() / "NISQA")
    from torchmetrics.functional.audio.nisqa import (
        _load_nisqa_model,
        _segment_specs,
    )

    tensor = torch.from_numpy(batch.astype(np.float32, copy=False))
    preference = str(compute_device or "auto").strip().lower()
    use_cuda = torch.cuda.is_available() and preference != "cpu"
    device = torch.device("cuda" if use_cuda else "cpu")
    model, args = _load_nisqa_model()
    model = model.cpu().eval()

    # This is parameter-equivalent to TorchMetrics' Librosa mel path, but avoids
    # pathological multi-minute Librosa STFT/filter construction seen on some
    # Windows/NumPy stacks. The Slaney mel definition and official NISQA network
    # and weights remain unchanged.
    from torchaudio.functional import melscale_fbanks

    n_fft = int(args["ms_n_fft"])
    hop_length = int(sample_rate * float(args["ms_hop_length"]))
    win_length = int(sample_rate * float(args["ms_win_length"]))
    waveform = tensor.to(device, non_blocking=True)
    window = torch.hann_window(
        win_length, periodic=True, dtype=waveform.dtype, device=device
    )
    with torch.inference_mode():
        magnitude = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        ).abs()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="At least one mel filterbank has all zero values"
            )
            mel_filter = melscale_fbanks(
                n_freqs=(n_fft // 2) + 1,
                f_min=0.0,
                f_max=float(args["ms_fmax"]),
                n_mels=int(args["ms_n_mels"]),
                sample_rate=int(sample_rate),
                norm="slaney",
                mel_scale="slaney",
            )
        mel_filter = mel_filter.to(
            device=device,
            dtype=waveform.dtype,
            non_blocking=True,
        )
        mel = torch.einsum("bft,fm->bmt", magnitude, mel_filter)
        mel_db = 20.0 * torch.log10(torch.clamp(mel, min=1e-4))
        mel_db = torch.maximum(
            mel_db,
            mel_db.amax(dim=(-2, -1), keepdim=True) - 80.0,
        )

    windows, window_counts = _segment_specs(mel_db.cpu(), args)
    windows = windows.cpu()
    # PyTorch packed sequences require lengths to remain a CPU int64 tensor.
    window_counts = window_counts.expand(windows.shape[0]).to(
        device="cpu", dtype=torch.int64
    )
    with torch.inference_mode():
        output = model(windows, window_counts)
    return output.reshape((*tensor.shape[:-1], 5)).detach().cpu().numpy()


def _dnsmos_auto_skip_reason(compute_device: str = "auto") -> str | None:
    """Allow DNSMOS to use its CPU provider when CUDA ONNX is unavailable."""

    del compute_device
    return None


def _evaluate_dnsmos_batch(
    batch: np.ndarray, sample_rate: int, compute_device: str = "auto"
) -> np.ndarray:
    skip_reason = _dnsmos_auto_skip_reason(compute_device)
    if skip_reason:
        raise RuntimeError(skip_reason)
    import torch
    import torchmetrics.functional.audio.dnsmos as dnsmos_module

    dnsmos_module.DNSMOS_DIR = str(_torchmetrics_cache_root() / "DNSMOS")
    from torchmetrics.functional.audio.dnsmos import (
        deep_noise_suppression_mean_opinion_score,
    )

    tensor = torch.from_numpy(batch.astype(np.float32, copy=False))
    with torch.inference_mode():
        return (
            deep_noise_suppression_mean_opinion_score(
                tensor,
                int(sample_rate),
                personalized=False,
                device=dnsmos_device(compute_device),
                cache_session=True,
            )
            .detach()
            .cpu()
            .numpy()
        )


def evaluate_non_reference_pair(
    before: np.ndarray,
    after: np.ndarray,
    sample_rate: int,
    *,
    enable_nisqa: bool = True,
    enable_dnsmos: bool = True,
    before_wada: MetricValue | None = None,
    after_wada: MetricValue | None = None,
    segment_seconds: float = 5.0,
    segment_count: int = 3,
    max_total_seconds: float = 15.0,
    compute_device: str = "auto",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a one-input enhancement pair with research-backed non-reference models.

    NISQA/DNSMOS are always labelled as predictions/estimates. No intrusive PESQ or
    STOI is claimed because the operational workflow has no clean reference signal.
    """
    b_wada = before_wada or estimate_wada_snr(before, sample_rate)
    a_wada = after_wada or estimate_wada_snr(after, sample_rate)
    b: dict[str, Any] = {"wada_snr_db": b_wada.to_dict()}
    a: dict[str, Any] = {"wada_snr_db": a_wada.to_dict()}

    capped_count = max(
        1,
        min(
            int(segment_count),
            int(max(1.0, max_total_seconds) // max(1.0, segment_seconds)),
        ),
    )
    bseg, aseg = _paired_segments(
        before,
        after,
        sample_rate,
        seconds=segment_seconds,
        count=capped_count,
        target_rate=16000,
    )
    count = min(bseg.shape[0], aseg.shape[0])
    batch = np.concatenate([bseg[:count], aseg[:count]], axis=0)
    covered = count * float(segment_seconds)
    common_note = f"Predicted on {count} paired representative speech-rich segment(s) ({covered:.1f} s total) at 16 kHz."

    def store_nisqa(vals: np.ndarray) -> None:
        names = ("mos", "noisiness", "discontinuity", "coloration", "loudness")
        bv, av = np.mean(vals[:count], axis=0), np.mean(vals[count : 2 * count], axis=0)
        b["nisqa"] = {
            "available": True,
            "values": {n: float(v) for n, v in zip(names, bv, strict=False)},
            "note": common_note + " NISQA scores are model predictions, not human MOS.",
        }
        a["nisqa"] = {
            "available": True,
            "values": {n: float(v) for n, v in zip(names, av, strict=False)},
            "note": common_note + " NISQA scores are model predictions, not human MOS.",
        }

    def store_dnsmos(vals: np.ndarray) -> None:
        names = ("p808_mos", "mos_signal", "mos_background", "mos_overall")
        bv, av = np.mean(vals[:count], axis=0), np.mean(vals[count : 2 * count], axis=0)
        b["dnsmos"] = {
            "available": True,
            "values": {n: float(v) for n, v in zip(names, bv, strict=False)},
            "note": common_note + " DNSMOS scores are model predictions.",
        }
        a["dnsmos"] = {
            "available": True,
            "values": {n: float(v) for n, v in zip(names, av, strict=False)},
            "note": common_note + " DNSMOS scores are model predictions.",
        }

    # TorchMetrics lazily imports both backends. Loading them from separate
    # threads can deadlock Python's module loader, so initialize and evaluate
    # them sequentially. Model inference remains batched within each pass.
    if enable_nisqa:
        try:
            store_nisqa(_evaluate_nisqa_batch(batch, 16000, compute_device))
        except Exception as exc:
            b["nisqa"] = _unavailable("NISQA", exc)
            a["nisqa"] = _unavailable("NISQA", exc)
    else:
        b["nisqa"] = a["nisqa"] = {
            "available": False,
            "values": {},
            "note": "Disabled by request.",
        }

    if enable_dnsmos:
        try:
            store_dnsmos(_evaluate_dnsmos_batch(batch, 16000, compute_device))
        except Exception as exc:
            b["dnsmos"] = _unavailable("DNSMOS", exc)
            a["dnsmos"] = _unavailable("DNSMOS", exc)
    else:
        b["dnsmos"] = a["dnsmos"] = {
            "available": False,
            "values": {},
            "note": "Disabled by request.",
        }

    return b, a


def evaluate_non_reference_single(
    audio: np.ndarray,
    sample_rate: int,
    *,
    enable_nisqa: bool = True,
    enable_dnsmos: bool = True,
    wada: MetricValue | None = None,
    segment_seconds: float = 5.0,
    segment_count: int = 3,
    max_total_seconds: float = 15.0,
    compute_device: str = "auto",
) -> dict[str, Any]:
    """Evaluate one recording once, without fabricating an enhancement pair."""

    result: dict[str, Any] = {
        "wada_snr_db": (wada or estimate_wada_snr(audio, sample_rate)).to_dict()
    }
    capped_count = max(
        1,
        min(
            int(segment_count),
            int(max(1.0, max_total_seconds) // max(1.0, segment_seconds)),
        ),
    )
    segments, _ = _paired_segments(
        audio,
        audio,
        sample_rate,
        seconds=segment_seconds,
        count=capped_count,
        target_rate=16000,
    )
    count = int(segments.shape[0])
    common_note = (
        f"Predicted on {count} representative speech-rich segment(s) "
        f"({count * float(segment_seconds):.1f} s total) at 16 kHz."
    )

    def nisqa_job() -> tuple[str, np.ndarray | Exception]:
        try:
            return "nisqa", _evaluate_nisqa_batch(
                segments, 16000, compute_device
            )
        except Exception as exc:  # optional model failure is represented, not fatal
            return "nisqa", exc

    def dnsmos_job() -> tuple[str, np.ndarray | Exception]:
        try:
            return "dnsmos", _evaluate_dnsmos_batch(
                segments, 16000, compute_device
            )
        except Exception as exc:  # optional model failure is represented, not fatal
            return "dnsmos", exc

    jobs = []
    if enable_nisqa:
        jobs.append(nisqa_job)
    if enable_dnsmos:
        jobs.append(dnsmos_job)
    outcomes = [job() for job in jobs]

    outcome_map = dict(outcomes)
    nisqa_values = outcome_map.get("nisqa")
    if isinstance(nisqa_values, np.ndarray):
        values = np.mean(nisqa_values, axis=0)
        keys = ("mos", "noisiness", "discontinuity", "coloration", "loudness")
        result["nisqa"] = {
            "available": True,
            "values": {key: float(value) for key, value in zip(keys, values, strict=False)},
            "note": common_note + " NISQA scores are model predictions, not human MOS.",
        }
    else:
        result["nisqa"] = (
            _unavailable("NISQA", nisqa_values)
            if enable_nisqa
            else {"available": False, "values": {}, "note": "Disabled by request."}
        )
    dnsmos_values = outcome_map.get("dnsmos")
    if isinstance(dnsmos_values, np.ndarray):
        values = np.mean(dnsmos_values, axis=0)
        keys = ("p808_mos", "mos_signal", "mos_background", "mos_overall")
        result["dnsmos"] = {
            "available": True,
            "values": {key: float(value) for key, value in zip(keys, values, strict=False)},
            "note": common_note + " DNSMOS scores are model predictions.",
        }
    else:
        result["dnsmos"] = (
            _unavailable("DNSMOS", dnsmos_values)
            if enable_dnsmos
            else {"available": False, "values": {}, "note": "Disabled by request."}
        )
    return result


def evaluate_non_reference_candidates(
    before: np.ndarray,
    candidates: dict[str, np.ndarray],
    sample_rate: int,
    *,
    enable_nisqa: bool = True,
    enable_dnsmos: bool = True,
    before_wada: MetricValue | None = None,
    after_wada: dict[str, MetricValue] | None = None,
    segment_seconds: float = 5.0,
    segment_count: int = 3,
    max_total_seconds: float = 15.0,
    compute_device: str = "auto",
    progress: Callable[[float, str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Score one original and many synchronized candidates in one model batch.

    The original is inferred only once per model. This is both faster and more
    internally consistent than repeatedly calling ``evaluate_non_reference_pair``
    during automatic enhancement selection.
    """

    if not candidates:
        raise ValueError("At least one candidate is required.")

    def emit(fraction: float, message: str) -> None:
        if progress is not None:
            progress(float(np.clip(fraction, 0.0, 1.0)), message)

    names = list(candidates)
    emit(0.02, f"Preparing {len(names)} synchronized quality candidates")
    b_wada = before_wada or estimate_wada_snr(before, sample_rate)
    supplied_wada = after_wada or {}
    before_result: dict[str, Any] = {"wada_snr_db": b_wada.to_dict()}
    candidate_results: dict[str, dict[str, Any]] = {}
    for name, audio in candidates.items():
        wada = supplied_wada.get(name)
        if wada is None:
            wada = estimate_wada_snr(audio, sample_rate)
        candidate_results[name] = {"wada_snr_db": wada.to_dict()}

    capped_count = max(
        1,
        min(
            int(segment_count),
            int(max(1.0, max_total_seconds) // max(1.0, segment_seconds)),
        ),
    )
    before_segments: np.ndarray | None = None
    candidate_segments: list[np.ndarray] = []
    for name in names:
        bseg, aseg = _paired_segments(
            before,
            candidates[name],
            sample_rate,
            seconds=segment_seconds,
            count=capped_count,
            target_rate=16000,
        )
        count = min(bseg.shape[0], aseg.shape[0])
        bseg, aseg = bseg[:count], aseg[:count]
        if before_segments is None:
            before_segments = bseg
        else:
            count = min(count, before_segments.shape[0])
            before_segments = before_segments[:count]
            candidate_segments = [segment[:count] for segment in candidate_segments]
            aseg = aseg[:count]
        candidate_segments.append(aseg)
    assert before_segments is not None
    count = before_segments.shape[0]
    batch = np.concatenate([before_segments, *candidate_segments], axis=0)
    emit(0.12, f"Prepared {batch.shape[0]} speech-quality segments")
    covered = count * float(segment_seconds)
    common_note = (
        f"Predicted on {count} synchronized representative speech-rich segment(s) "
        f"({covered:.1f} s total) at 16 kHz."
    )

    def store_nisqa(vals: np.ndarray) -> None:
        keys = ("mos", "noisiness", "discontinuity", "coloration", "loudness")
        base = np.mean(vals[:count], axis=0)
        before_result["nisqa"] = {
            "available": True,
            "values": {key: float(value) for key, value in zip(keys, base, strict=False)},
            "note": common_note + " NISQA scores are model predictions, not human MOS.",
        }
        for index, name in enumerate(names, start=1):
            start, end = index * count, (index + 1) * count
            values = np.mean(vals[start:end], axis=0)
            candidate_results[name]["nisqa"] = {
                "available": True,
                "values": {
                    key: float(value) for key, value in zip(keys, values, strict=False)
                },
                "note": common_note + " NISQA scores are model predictions, not human MOS.",
            }

    def store_dnsmos(vals: np.ndarray) -> None:
        keys = ("p808_mos", "mos_signal", "mos_background", "mos_overall")
        base = np.mean(vals[:count], axis=0)
        before_result["dnsmos"] = {
            "available": True,
            "values": {key: float(value) for key, value in zip(keys, base, strict=False)},
            "note": common_note + " DNSMOS scores are model predictions.",
        }
        for index, name in enumerate(names, start=1):
            start, end = index * count, (index + 1) * count
            values = np.mean(vals[start:end], axis=0)
            candidate_results[name]["dnsmos"] = {
                "available": True,
                "values": {
                    key: float(value) for key, value in zip(keys, values, strict=False)
                },
                "note": common_note + " DNSMOS scores are model predictions.",
            }

    def store_unavailable(group: str, prefix: str, error: Exception | str) -> None:
        before_result[group] = _unavailable(prefix, error)
        for result in candidate_results.values():
            result[group] = _unavailable(prefix, error)

    if enable_nisqa:
        emit(0.18, "Running NISQA candidate scoring")
        try:
            store_nisqa(_evaluate_nisqa_batch(batch, 16000, compute_device))
        except Exception as exc:
            store_unavailable("nisqa", "NISQA", exc)
        emit(0.58, "NISQA stage complete")
    else:
        store_unavailable("nisqa", "NISQA", "disabled by request")
        emit(0.58, "NISQA disabled")
    if enable_dnsmos:
        emit(0.62, "Running DNSMOS candidate scoring")
        try:
            store_dnsmos(_evaluate_dnsmos_batch(batch, 16000, compute_device))
        except Exception as exc:
            store_unavailable("dnsmos", "DNSMOS", exc)
        emit(0.98, "DNSMOS stage complete")
    else:
        store_unavailable("dnsmos", "DNSMOS", "disabled by request")
        emit(0.98, "DNSMOS disabled")

    emit(1.0, "Quality candidate scoring complete")
    return before_result, candidate_results


def flatten_quality_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    wada = metrics.get("wada_snr_db", {})
    out["WADA-SNR (dB)"] = wada.get("value") if wada.get("available") else None
    for group, prefix in (("nisqa", "NISQA"), ("dnsmos", "DNSMOS")):
        data = metrics.get(group, {})
        if data.get("available"):
            for key, value in data.get("values", {}).items():
                out[f"{prefix} {key}"] = float(value)
    return out


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path
    from src.dsp_engine.audio_processing import load_audio

    parser = argparse.ArgumentParser(
        description="Calculate AeroCom speech-quality metrics."
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    op = sub.add_parser(
        "operational", help="Single-input non-reference NISQA/DNSMOS/WADA metrics"
    )
    op.add_argument("audio", type=Path)
    op.add_argument("--no-nisqa", action="store_true")
    op.add_argument("--no-dnsmos", action="store_true")
    ref = sub.add_parser("reference", help="Controlled clean-reference metrics")
    ref.add_argument("clean_reference", type=Path)
    ref.add_argument("test_signal", type=Path)
    ref.add_argument("--no-pesq", action="store_true")
    ref.add_argument("--no-stoi", action="store_true")
    args = parser.parse_args()

    if args.mode == "operational":
        x, sr = load_audio(args.audio)
        wada = estimate_wada_snr(x, sr)
        before, _ = evaluate_non_reference_pair(
            x,
            x,
            sr,
            enable_nisqa=not args.no_nisqa,
            enable_dnsmos=not args.no_dnsmos,
            before_wada=wada,
            after_wada=wada,
        )
        print(
            json.dumps(
                {"metrics": before, "capabilities": metric_capabilities()}, indent=2
            )
        )
        return 0

    clean, clean_sr = load_audio(args.clean_reference)
    test, test_sr = load_audio(args.test_signal)
    metrics = evaluate_reference_metrics(
        clean,
        clean_sr,
        test,
        test_sr,
        enable_pesq=not args.no_pesq,
        enable_stoi=not args.no_stoi,
    )
    print(
        json.dumps(
            {
                "metrics": metrics,
                "methodological_note": "The reference must be independently known clean speech; enhanced output is not ground truth.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

