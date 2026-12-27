from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


class AudioLoadError(RuntimeError):
    pass


def _to_mono(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return np.mean(arr, axis=1, dtype=np.float32)
    raise AudioLoadError(f"Unsupported audio shape: {arr.shape}")


def sanitize_audio(audio: np.ndarray, remove_dc: bool = True) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise AudioLoadError("Audio contains no samples.")
    arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if remove_dc:
        arr = arr - float(np.mean(arr))
    return arr.astype(np.float32, copy=False)


COMPRESSED_EXTENSIONS = {".mp3", ".m4a", ".aac", ".ogg"}


def _decoder_diagnostics(decoder: str, stderr: str = "") -> dict[str, object]:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    corruption_patterns = re.compile(
        r"invalid|illegal|error|corrupt|resync|header missing|discarding|conceal",
        re.IGNORECASE,
    )
    warnings = [line for line in lines if corruption_patterns.search(line)]
    return {
        "decoder": decoder,
        "status": "warning" if warnings else "clean",
        "warning_count": len(warnings),
        "warnings": warnings[:20],
        "warnings_truncated": len(warnings) > 20,
        "interpretation": (
            "Decoder recovered the file but reported possible compressed-stream corruption."
            if warnings
            else "No decoder corruption warning was observed."
        ),
    }


def _decode_with_ffmpeg(
    source: Path, remove_dc: bool
) -> tuple[np.ndarray, int, dict[str, object]]:
    import imageio_ffmpeg
    import soundfile as sf

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="aerocom_decode_") as tmp:
        decoded = Path(tmp) / "decoded.wav"
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "warning",
                "-nostdin",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-ac",
                "1",
                "-c:a",
                "pcm_f32le",
                str(decoded),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0 or not decoded.exists():
            detail = (proc.stderr or proc.stdout or "FFmpeg decoding failed.").strip()
            raise AudioLoadError(detail)
        data, sr = sf.read(decoded, dtype="float32", always_2d=True)
        return (
            sanitize_audio(_to_mono(data), remove_dc=remove_dc),
            int(sr),
            _decoder_diagnostics("ffmpeg", proc.stderr),
        )


def load_audio_with_info(
    path: str | Path,
    remove_dc: bool = True,
) -> tuple[np.ndarray, int, dict[str, object]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    ffmpeg_exc: Exception | None = None
    if source.suffix.lower() in COMPRESSED_EXTENSIONS:
        try:
            return _decode_with_ffmpeg(source, remove_dc)
        except Exception as exc:
            ffmpeg_exc = exc
    try:
        import soundfile as sf

        data, sr = sf.read(source, dtype="float32", always_2d=True)
        return (
            sanitize_audio(_to_mono(data), remove_dc=remove_dc),
            int(sr),
            _decoder_diagnostics("soundfile"),
        )
    except Exception as soundfile_exc:
        try:
            return _decode_with_ffmpeg(source, remove_dc)
        except Exception as fallback_ffmpeg_exc:
            ffmpeg_exc = ffmpeg_exc or fallback_ffmpeg_exc
            try:
                import librosa

                data, sr = librosa.load(source, sr=None, mono=True)
                return (
                    sanitize_audio(
                        np.asarray(data, dtype=np.float32), remove_dc=remove_dc
                    ),
                    int(sr),
                    {
                        **_decoder_diagnostics("librosa"),
                        "status": "warning",
                        "warning_count": 1,
                        "warnings": [
                            "Primary SoundFile/FFmpeg decoding failed; librosa fallback was used."
                        ],
                        "interpretation": "Fallback decoding succeeded; verify the source stream before operational use.",
                    },
                )
            except Exception as librosa_exc:
                raise AudioLoadError(
                    f"Could not decode {source.name}. SoundFile: {soundfile_exc}. "
                    f"FFmpeg fallback: {ffmpeg_exc}. Librosa fallback: {librosa_exc}."
                ) from librosa_exc


def load_audio(path: str | Path, remove_dc: bool = True) -> tuple[np.ndarray, int]:
    audio, sample_rate, _ = load_audio_with_info(path, remove_dc=remove_dc)
    return audio, sample_rate


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    import soundfile as sf

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        target, np.asarray(audio, dtype=np.float32), int(sample_rate), subtype="PCM_16"
    )
    return target


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if int(source_rate) == int(target_rate):
        return arr.copy()
    gcd = math.gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // gcd
    down = int(source_rate) // gcd
    result = resample_poly(arr, up, down)
    return np.asarray(result, dtype=np.float32)


def peak_protect(audio: np.ndarray, limit: float = 0.985) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).copy()
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > limit > 0.0:
        arr *= float(limit / peak)
    return arr


def align_pair(
    reference: np.ndarray,
    test: np.ndarray,
    sample_rate: int,
    max_shift_seconds: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align a test signal to a reference using bounded FFT cross-correlation."""
    from scipy.signal import correlate, correlation_lags

    ref = sanitize_audio(reference)
    deg = sanitize_audio(test)
    if min(ref.size, deg.size) < 16:
        length = min(ref.size, deg.size)
        return ref[:length], deg[:length], 0

    max_shift = max(1, int(round(max_shift_seconds * sample_rate)))
    # Use a bounded prefix for speed while retaining enough content for synchronization.
    max_probe = min(ref.size, deg.size, sample_rate * 20)
    a = ref[:max_probe]
    b = deg[:max_probe]
    corr = correlate(b, a, mode="full", method="fft")
    lags = correlation_lags(b.size, a.size, mode="full")
    mask = np.abs(lags) <= max_shift
    if not np.any(mask):
        lag = 0
    else:
        masked_idx = np.argmax(np.abs(corr[mask]))
        lag = int(lags[mask][masked_idx])

    if lag > 0:
        deg = deg[lag:]
    elif lag < 0:
        ref = ref[-lag:]
    length = min(ref.size, deg.size)
    return ref[:length], deg[:length], lag


def audio_metadata(audio: np.ndarray, sample_rate: int) -> dict[str, float | int]:
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(arr), dtype=np.float64))) if arr.size else 0.0
    return {
        "sample_rate": int(sample_rate),
        "samples": int(arr.size),
        "duration_seconds": float(arr.size / max(1, sample_rate)),
        "peak": peak,
        "peak_dbfs": float(20.0 * np.log10(max(peak, 1e-12))),
        "rms": rms,
        "rms_dbfs": float(20.0 * np.log10(max(rms, 1e-12))),
    }


def peak_protect_with_gain(
    audio: np.ndarray, limit: float = 0.985
) -> tuple[np.ndarray, float]:
    """Apply attenuation-only peak protection and return the applied linear gain."""
    arr = np.asarray(audio, dtype=np.float32).copy()
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    gain = float(limit / peak) if peak > limit > 0.0 else 1.0
    if gain < 1.0:
        arr *= gain
    return arr, gain


def match_level_for_measurement(
    reference: np.ndarray, test: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, dict[str, float]]:
    """Level-match *test* to reference on shared speech-active frames for physical comparisons.

    This is used only for physical before/after evidence so an attenuation-only safety
    limiter cannot masquerade as noise/hum reduction. The saved enhanced audio itself is
    never modified by this function.
    """
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    deg = np.asarray(test, dtype=np.float64).reshape(-1)
    n = min(ref.size, deg.size)
    ref = ref[:n]
    deg = deg[:n]
    if n < max(128, sample_rate // 4):
        return deg.astype(np.float32), {"gain": 1.0, "gain_db": 0.0, "active_frames": 0}
    frame = max(128, int(round(0.032 * sample_rate)))
    hop = max(64, int(round(0.016 * sample_rate)))
    starts = np.arange(0, max(1, n - frame + 1), hop, dtype=int)
    rr = []
    dd = []
    for s in starts:
        a = ref[s : s + frame]
        b = deg[s : s + frame]
        rr.append(np.sqrt(np.mean(a * a) + 1e-20))
        dd.append(np.sqrt(np.mean(b * b) + 1e-20))
    rr = np.asarray(rr)
    dd = np.asarray(dd)
    rdb = 20 * np.log10(np.maximum(rr, 1e-12))
    gate = float(np.percentile(rdb, 60.0))
    active = rdb >= gate
    if np.count_nonzero(active) < 3:
        active = np.ones_like(active, dtype=bool)
    ratios = rr[active] / np.maximum(dd[active], 1e-12)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    gain = float(np.median(ratios)) if ratios.size else 1.0
    gain = float(np.clip(gain, 10 ** (-12 / 20), 10 ** (12 / 20)))
    return (deg * gain).astype(np.float32), {
        "gain": gain,
        "gain_db": float(20 * np.log10(max(gain, 1e-12))),
        "active_frames": int(np.count_nonzero(active)),
    }


def _cli() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Decode an audio file and print AeroCom audio metadata."
    )
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    x, sr = load_audio(args.audio)
    print(json.dumps(audio_metadata(x, sr), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
