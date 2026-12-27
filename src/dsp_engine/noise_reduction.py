from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import ndimage, signal, special

from src.dsp_engine.audio_processing import peak_protect_with_gain
from src.dsp_engine.noise_estimation import EPS, stft_matrix, track_noise_psd


@dataclass(frozen=True)
class NoiseEnhancementParameters:
    method: str = "auto"
    strength: int = 70
    spectral_floor_db: float = -26.0
    smoothing: float = 0.82
    minimum_statistics_seconds: float = 1.5
    n_fft: int = 512
    hop_length: int = 128
    block_seconds: float = 30.0
    decision_directed_alpha: float = 0.96
    speech_absence_gain_db: float = -18.0
    crossfade_seconds: float = 0.08
    window: str = "hann"


def _floor_gain(strength: int, floor_db: float) -> float:
    x = float(np.clip(strength, 0, 100)) / 100.0
    base = 10.0 ** (float(floor_db) / 20.0)
    return float(np.clip(base * (1.25 - 0.55 * x), 0.025, 0.45))


def _spectral_subtraction_gain(
    power: np.ndarray, noise: np.ndarray, strength: int, floor_gain: float
) -> tuple[np.ndarray, dict[str, float]]:
    x = float(np.clip(strength, 0, 100)) / 100.0
    alpha = 0.9 + 1.7 * x
    floor_power = floor_gain * floor_gain
    clean = np.maximum(power - alpha * noise, floor_power * noise)
    gain = np.sqrt(clean / np.maximum(power, EPS))
    return gain, {"oversubtraction_alpha": float(alpha)}


def _wiener_gain(
    power: np.ndarray, noise: np.ndarray, floor_gain: float
) -> tuple[np.ndarray, dict[str, float]]:
    gamma = power / np.maximum(noise, EPS)
    xi = np.maximum(gamma - 1.0, 0.0)
    gain = xi / (1.0 + xi)
    return np.maximum(gain, floor_gain), {"gain_floor": float(floor_gain)}


def _omlsa_gain(
    power: np.ndarray,
    noise: np.ndarray,
    speech_presence: np.ndarray,
    *,
    floor_gain: float,
    dd_alpha: float,
    strength: int,
    speech_absence_gain_db: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """OM-LSA-style gain with decision-directed a-priori SNR and soft SPP.

    The core LSA gain follows the Ephraim/Malah family used by Cohen's OM-LSA work;
    speech-absence uncertainty is represented by geometric mixing with a bounded gain.
    """
    gamma = np.maximum(power / np.maximum(noise, EPS), 1e-6)
    xi = np.zeros_like(gamma)
    gain = np.ones_like(gamma)
    prev_gain = np.ones(gamma.shape[0], dtype=np.float64)
    prev_gamma = gamma[:, 0].copy()
    a = float(np.clip(dd_alpha, 0.8, 0.995))
    strength_scale = 0.85 + 0.35 * (float(np.clip(strength, 0, 100)) / 100.0)
    for i in range(gamma.shape[1]):
        inst = np.maximum(gamma[:, i] - 1.0, 0.0)
        if i == 0:
            xi_i = inst
        else:
            xi_i = a * (prev_gain**2) * prev_gamma + (1.0 - a) * inst
        xi_i = np.clip(xi_i, 1e-4, 1e3)
        xi[:, i] = xi_i
        v = gamma[:, i] * xi_i / (1.0 + xi_i)
        # LSA amplitude gain: xi/(1+xi) * exp(0.5 E1(v)).
        gh1 = (xi_i / (1.0 + xi_i)) * np.exp(0.5 * special.exp1(np.maximum(v, 1e-8)))
        gh1 = np.clip(gh1, floor_gain, 1.0)
        # Blend tracker SPP with an SNR-derived speech probability.
        p_snr = 1.0 / (1.0 + 0.45 * (1.0 + xi_i) * np.exp(-v))
        p = np.clip(0.55 * speech_presence[:, i] + 0.45 * p_snr, 0.02, 0.995)
        # Explicit speech-absence gain from configuration. Strength adjusts conservatism
        # without allowing the gain to fall below the spectral floor.
        configured_absence = 10.0 ** (float(speech_absence_gain_db) / 20.0)
        absence = float(np.clip(configured_absence**strength_scale, floor_gain, 0.55))
        g = np.exp(
            p * np.log(np.maximum(gh1, EPS)) + (1.0 - p) * np.log(max(absence, EPS))
        )
        g = np.clip(g, floor_gain, 1.0)
        gain[:, i] = g
        prev_gain = g
        prev_gamma = gamma[:, i]
    return gain, {
        "decision_directed_alpha": a,
        "speech_absence_gain": float(absence),
        "speech_absence_gain_db_configured": float(speech_absence_gain_db),
    }


def _enhance_chunk(
    audio: np.ndarray,
    sr: int,
    params: NoiseEnhancementParameters,
    requested_method: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    f, t, z, n_fft, hop = stft_matrix(
        x, sr, params.n_fft, params.hop_length, params.window
    )
    power = np.abs(z) ** 2
    noise, spp, tracker = track_noise_psd(
        power,
        sr,
        hop,
        smoothing=params.smoothing,
        minimum_statistics_seconds=params.minimum_statistics_seconds,
    )
    method = requested_method
    if method == "auto":
        # OM-LSA is the default research method. Very stationary high-SNR material can
        # be handled conservatively by the same method rather than switching heuristically.
        method = "omlsa"
    floor_gain = _floor_gain(params.strength, params.spectral_floor_db)
    if method == "spectral_subtraction":
        gain, details = _spectral_subtraction_gain(
            power, noise, params.strength, floor_gain
        )
        label = "Spectral subtraction"
        basis = ["boll1979", "majid2023"]
    elif method == "wiener":
        gain, details = _wiener_gain(power, noise, floor_gain)
        label = "Wiener spectral gain"
        basis = ["cohen2001"]
    elif method == "omlsa":
        gain, details = _omlsa_gain(
            power,
            noise,
            spp,
            floor_gain=floor_gain,
            dd_alpha=params.decision_directed_alpha,
            strength=params.strength,
            speech_absence_gain_db=params.speech_absence_gain_db,
        )
        label = "OM-LSA + MCRA/IMCRA-inspired noise tracking"
        basis = ["cohen2001", "cohen2002", "cohen2003", "wu2024"]
    else:
        raise ValueError(f"Unsupported noise method: {requested_method}")

    # Modest 2-D smoothing suppresses isolated musical-noise holes without smearing heavily.
    gain = ndimage.median_filter(gain, size=(3, 3), mode="nearest")
    gain = ndimage.uniform_filter1d(gain, size=3, axis=1, mode="nearest")
    gain = np.clip(gain, floor_gain, 1.0)
    enhanced_z = z * gain
    _, y = signal.istft(
        enhanced_z,
        fs=float(sr),
        window=params.window,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        input_onesided=True,
        boundary=True,
    )
    y = np.asarray(y[: x.size], dtype=np.float32)
    if y.size < x.size:
        y = np.pad(y, (0, x.size - y.size))

    noise_profile = np.median(noise, axis=1)
    speech_power = np.maximum(power - noise, EPS)
    frame_noise = np.mean(noise, axis=0)
    frame_speech = np.mean(speech_power, axis=0)
    snr_t = 10.0 * np.log10(
        np.maximum(frame_speech, EPS) / np.maximum(frame_noise, EPS)
    )
    diagnostics = {
        "frequency_hz": f.astype(np.float32),
        "time_s": t.astype(np.float32),
        "noise_profile_psd": noise_profile.astype(np.float32),
        "noise_floor_db": (10.0 * np.log10(np.maximum(frame_noise, EPS))).astype(
            np.float32
        ),
        "estimated_snr_frame_db": snr_t.astype(np.float32),
        "speech_presence_mean": np.mean(spp, axis=0).astype(np.float32),
        "gain_mean_db": (
            20.0 * np.log10(np.maximum(np.mean(gain, axis=0), EPS))
        ).astype(np.float32),
        "gain_matrix_preview": gain[
            :, :: max(1, int(np.ceil(gain.shape[1] / 700)))
        ].astype(np.float32),
    }
    info: dict[str, Any] = {
        "applied": True,
        "method": method,
        "method_label": label,
        "requested_method": requested_method,
        "strength": int(params.strength),
        "spectral_floor_db": float(params.spectral_floor_db),
        "noise_tracker": tracker,
        "mean_gain_db": float(20.0 * np.log10(max(float(np.mean(gain)), EPS))),
        "estimated_noise_floor_db": float(
            10.0 * np.log10(max(float(np.mean(noise_profile)), EPS))
        ),
        "estimated_input_snr_db": float(
            10.0
            * np.log10(
                max(float(np.sum(speech_power)), EPS) / max(float(np.sum(noise)), EPS)
            )
        ),
        "research_basis": basis,
        **details,
    }
    return y.astype(np.float32), info, diagnostics


def _process_long_audio(
    audio: np.ndarray,
    sr: int,
    params: NoiseEnhancementParameters,
    process: Callable[
        [np.ndarray], tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]
    ],
    progress: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, np.ndarray]]:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    block = max(int(params.block_seconds * sr), params.n_fft * 8)
    context = max(int(0.5 * sr), params.n_fft)
    if x.size <= block:
        if progress:
            progress(0.0, "Suppressing noise block 1/1")
        y, info, diag = process(x)
        if progress:
            progress(1.0, "Broadband-noise suppression complete")
        return y, [info], diag
    out = np.zeros_like(x)
    weight = np.zeros_like(x)
    infos: list[dict[str, Any]] = []
    representative: dict[str, np.ndarray] = {}
    best = -1e9
    overlap = max(params.n_fft, int(round(params.crossfade_seconds * sr)))
    hop_block = max(params.n_fft, block - overlap)
    block_starts = list(range(0, x.size, hop_block))
    for index, start in enumerate(block_starts):
        if progress:
            progress(
                index / max(1, len(block_starts)),
                f"Suppressing noise block {index + 1}/{len(block_starts)}",
            )
        end = min(x.size, start + block)
        ext0 = max(0, start - context)
        ext1 = min(x.size, end + context)
        yy, info, diag = process(x[ext0:ext1])
        core0 = start - ext0
        core = yy[core0 : core0 + (end - start)]
        if core.size < end - start:
            core = np.pad(core, (0, end - start - core.size))
        w = np.ones(core.size, dtype=np.float32)
        fade = min(max(1, int(round(params.crossfade_seconds * sr))), core.size // 4)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if start > 0:
                w[:fade] = ramp
            if end < x.size:
                w[-fade:] = ramp[::-1]
        out[start:end] += core[: end - start] * w
        weight[start:end] += w
        infos.append(info)
        sc = float(info.get("estimated_input_snr_db", -999.0))
        if sc > best:
            best = sc
            representative = diag
        if end >= x.size:
            break
    out = out / np.maximum(weight, 1e-6)
    if progress:
        progress(1.0, "Broadband-noise suppression complete")
    return out.astype(np.float32), infos, representative


def reduce_noise(
    audio: np.ndarray,
    sample_rate: int,
    *,
    method: str = "auto",
    strength: int = 70,
    spectral_floor_db: float = -26.0,
    smoothing: float = 0.82,
    minimum_statistics_seconds: float = 1.5,
    n_fft: int = 512,
    hop_length: int = 128,
    block_seconds: float = 30.0,
    decision_directed_alpha: float = 0.96,
    speech_absence_gain_db: float = -18.0,
    crossfade_seconds: float = 0.08,
    window: str = "hann",
    progress: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    if method not in {"auto", "omlsa", "spectral_subtraction", "wiener"}:
        raise ValueError("method must be auto, omlsa, spectral_subtraction or wiener")
    params = NoiseEnhancementParameters(
        method=method,
        strength=int(strength),
        spectral_floor_db=float(spectral_floor_db),
        smoothing=float(smoothing),
        minimum_statistics_seconds=float(minimum_statistics_seconds),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        block_seconds=float(block_seconds),
        decision_directed_alpha=float(decision_directed_alpha),
        speech_absence_gain_db=float(speech_absence_gain_db),
        crossfade_seconds=float(crossfade_seconds),
        window=str(window),
    )
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < max(256, n_fft):
        return (
            x.copy(),
            {"applied": False, "reason": "Audio too short for spectral enhancement."},
            {},
        )
    y, infos, diag = _process_long_audio(
        x,
        sample_rate,
        params,
        lambda c: _enhance_chunk(c, sample_rate, params, method),
        progress=progress,
    )
    y, safety_gain = peak_protect_with_gain(y)
    methods = [str(i.get("method", "")) for i in infos]
    selected = max(set(methods), key=methods.count) if methods else method
    aggregate = {
        "applied": True,
        "method": selected,
        "method_label": infos[0].get("method_label", selected) if infos else selected,
        "requested_method": method,
        "block_count": len(infos),
        "strength": int(strength),
        "spectral_floor_db": float(spectral_floor_db),
        "mean_gain_db": float(np.mean([i.get("mean_gain_db", 0.0) for i in infos]))
        if infos
        else 0.0,
        "output_safety_gain": float(safety_gain),
        "output_safety_gain_db": float(20.0 * np.log10(max(safety_gain, 1e-12))),
        "speech_absence_gain_db": float(speech_absence_gain_db),
        "crossfade_seconds": float(crossfade_seconds),
        "window": str(window),
        "estimated_input_snr_db": float(
            np.mean([i.get("estimated_input_snr_db", 0.0) for i in infos])
        )
        if infos
        else None,
        "reason": "Research-grounded broadband-noise suppression applied.",
        "research_basis": sorted(
            {r for i in infos for r in i.get("research_basis", [])}
        ),
        "implementation_note": "OM-LSA/MCRA path is research-inspired and formula-based; it is not claimed as a byte-for-byte reproduction of a published reference implementation.",
    }
    return y, aggregate, diag


def _cli() -> int:
    import argparse
    import json
    from pathlib import Path
    from src.dsp_engine.audio_processing import load_audio, save_audio

    parser = argparse.ArgumentParser(
        description="Run AeroCom broadband-noise enhancement on one audio file."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--method",
        choices=("auto", "omlsa", "spectral_subtraction", "wiener"),
        default="auto",
    )
    parser.add_argument("--strength", type=int, default=70)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    x, sr = load_audio(args.audio)
    y, info, _ = reduce_noise(x, sr, method=args.method, strength=args.strength)
    out = args.output or args.audio.with_name(args.audio.stem + "_noise_reduced.wav")
    save_audio(out, y, sr)
    print(json.dumps({"output": str(out), "enhancement": info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

