from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig


LOGGER = logging.getLogger(__name__)


def safe_stem(path: Path) -> str:
    """Return a filesystem-safe stem for generated artifact names."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)[:80]


def normalize_audio(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    """Remove DC offset and safely normalize peak amplitude."""
    audio = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    audio = audio - float(np.mean(audio))
    max_abs = float(np.max(np.abs(audio)))
    if max_abs > 1e-8:
        audio = audio / max_abs * peak
    return np.asarray(audio, dtype=np.float32)


def load_audio(path: Path, config: AppConfig) -> tuple[np.ndarray, int]:
    """Load audio, convert to mono, resample to target rate, and normalize."""
    target_sr = config.audio.sample_rate
    soundfile_error_text = "not attempted"
    try:
        data, sr = sf.read(str(path), always_2d=True)
        mono = np.mean(data, axis=1).astype(np.float32)
        if sr != target_sr:
            divisor = math.gcd(sr, target_sr)
            mono = signal.resample_poly(mono, target_sr // divisor, sr // divisor).astype(np.float32)
        return normalize_audio(mono, config.audio.peak_normalization), target_sr
    except Exception as soundfile_error:
        soundfile_error_text = f"{type(soundfile_error).__name__}: {soundfile_error}"
        LOGGER.warning("soundfile failed for %s: %s. Trying librosa.", path, soundfile_error)

    try:
        import librosa

        audio, _sr = librosa.load(str(path), sr=target_sr, mono=True)
        return normalize_audio(audio, config.audio.peak_normalization), target_sr
    except Exception as librosa_error:
        raise RuntimeError(
            f"Could not load audio with soundfile or librosa: {path}. "
            f"soundfile error: {soundfile_error_text}; librosa error: {librosa_error}"
        ) from librosa_error


def activity_trim_audio(
    audio: np.ndarray,
    sr: int,
    *,
    frame_seconds: float = 0.05,
    hop_seconds: float = 0.025,
    padding_seconds: float = 0.20,
    min_active_seconds: float = 0.75,
) -> tuple[np.ndarray, dict[str, object]]:
    """Remove long inactive regions while preserving a timestamp mapping.

    The model was trained on fixed speech-like clips. Long empty sections can
    dominate segment averages, while clipping, hum, and noise evidence still
    need the original-context signal. This helper returns an active-audio view
    for AI/faults that need speech energy and a report that keeps the operation
    auditable.
    """
    x = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1))
    if x.size == 0:
        return x, {
            "enabled": True,
            "activity_estimate_available": True,
            "trimmed": False,
            "reason": "empty_audio",
            "source_duration_seconds": 0.0,
            "active_duration_seconds": 0.0,
            "active_fraction": 0.0,
            "removed_duration_seconds": 0.0,
            "removed_percent": 0.0,
            "regions": [],
        }

    frame = max(16, int(round(frame_seconds * sr)))
    hop = max(8, int(round(hop_seconds * sr)))
    starts = np.arange(0, max(1, x.size - frame + 1), hop, dtype=np.int64)
    if not starts.size:
        starts = np.array([0], dtype=np.int64)
    rms = np.empty(starts.size, dtype=np.float64)
    for index, start in enumerate(starts):
        chunk = x[int(start) : int(start) + frame]
        if chunk.size < frame:
            chunk = np.pad(chunk, (0, frame - chunk.size))
        rms[index] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    peak_db = float(np.max(rms_db))
    floor_db = float(np.percentile(rms_db, 20.0))
    median_db = float(np.median(rms_db))
    gate_db = max(floor_db + 8.0, median_db + 3.0, peak_db - 42.0)
    active = rms_db >= gate_db

    if active.size >= 5:
        active = signal.medfilt(active.astype(np.float64), kernel_size=5) >= 0.5
    pad = int(round(padding_seconds * sr))
    regions: list[tuple[int, int]] = []
    activity_method = "adaptive_energy_vad"
    if np.any(active):
        start_idx: int | None = None
        for index, is_active in enumerate(active):
            if bool(is_active) and start_idx is None:
                start_idx = int(starts[index])
            elif not bool(is_active) and start_idx is not None:
                end = int(starts[index - 1]) + frame
                regions.append((max(0, start_idx - pad), min(x.size, end + pad)))
                start_idx = None
        if start_idx is not None:
            regions.append((max(0, start_idx - pad), x.size))
    else:
        # A strong stationary fault can flatten frame energy enough that the
        # adaptive gate ends up above every frame. In that case zero activity is
        # not a valid conclusion. Use Faster Whisper's local Silero VAD as an
        # optional speech-domain fallback; analysis remains functional without
        # it and reports the estimate as unavailable instead of false 0% speech.
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            target_sr = 16000
            if sr != target_sr:
                divisor = math.gcd(sr, target_sr)
                vad_audio = signal.resample_poly(
                    x,
                    target_sr // divisor,
                    sr // divisor,
                ).astype(np.float32)
            else:
                vad_audio = x
            timestamps = get_speech_timestamps(
                vad_audio,
                VadOptions(
                    threshold=0.5,
                    min_speech_duration_ms=250,
                    min_silence_duration_ms=500,
                    speech_pad_ms=200,
                ),
                sampling_rate=target_sr,
            )
            for item in timestamps:
                start_seconds = float(item.get("start", 0)) / target_sr
                end_seconds = float(item.get("end", 0)) / target_sr
                start_sample = max(0, int(round(start_seconds * sr)))
                end_sample = min(x.size, int(round(end_seconds * sr)))
                if end_sample > start_sample:
                    regions.append((start_sample, end_sample))
            if regions:
                activity_method = "silero_vad_fallback"
        except Exception:
            regions = []

        if not regions:
            return x, {
                "enabled": True,
                "activity_estimate_available": False,
                "trimmed": False,
                "reason": "no_reliable_activity_gate",
                "source_duration_seconds": round(x.size / float(sr), 6),
                "active_duration_seconds": None,
                "active_fraction": None,
                "analysis_duration_seconds": round(x.size / float(sr), 6),
                "estimated_inactive_duration_seconds": None,
                "estimated_inactive_percent": None,
                "removed_duration_seconds": 0.0,
                "removed_percent": 0.0,
                "activity_gate_db": round(gate_db, 3),
                "activity_method": "unavailable",
                "regions": [],
            }

    merged: list[tuple[int, int]] = []
    for start, end in regions:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))

    active_samples = sum(max(0, end - start) for start, end in merged)
    active_seconds = active_samples / float(sr)
    source_seconds = x.size / float(sr)
    if active_seconds < min_active_seconds or active_samples >= x.size * 0.96:
        reason = "too_little_activity" if active_seconds < min_active_seconds else "already_mostly_active"
        return x, {
            "enabled": True,
            "activity_estimate_available": True,
            "trimmed": False,
            "reason": reason,
            "source_duration_seconds": round(source_seconds, 6),
            "active_duration_seconds": round(active_seconds, 6),
            "active_fraction": round(active_seconds / max(source_seconds, 1e-9), 6),
            "analysis_duration_seconds": round(source_seconds, 6),
            "estimated_inactive_duration_seconds": round(
                max(0.0, source_seconds - active_seconds), 6
            ),
            "estimated_inactive_percent": round(
                100.0 * max(0.0, source_seconds - active_seconds) / max(source_seconds, 1e-9),
                3,
            ),
            "removed_duration_seconds": 0.0,
            "removed_percent": 0.0,
            "activity_gate_db": round(gate_db, 3),
            "activity_method": activity_method,
            "regions": [
                {
                    "start_seconds": round(start / float(sr), 6),
                    "end_seconds": round(end / float(sr), 6),
                }
                for start, end in merged
            ],
        }

    trimmed = np.concatenate([x[start:end] for start, end in merged]).astype(np.float32)
    removed_seconds = max(0.0, source_seconds - active_seconds)
    return trimmed, {
        "enabled": True,
        "activity_estimate_available": True,
        "trimmed": True,
        "reason": "removed_long_inactive_regions",
        "source_duration_seconds": round(source_seconds, 6),
        "active_duration_seconds": round(active_seconds, 6),
        "active_fraction": round(active_seconds / max(source_seconds, 1e-9), 6),
        "analysis_duration_seconds": round(active_seconds, 6),
        "estimated_inactive_duration_seconds": round(removed_seconds, 6),
        "estimated_inactive_percent": round(
            100.0 * removed_seconds / max(source_seconds, 1e-9), 3
        ),
        "removed_duration_seconds": round(removed_seconds, 6),
        "removed_percent": round(100.0 * removed_seconds / max(source_seconds, 1e-9), 3),
        "activity_gate_db": round(gate_db, 3),
        "activity_method": activity_method,
        "regions": [
            {
                "start_seconds": round(start / float(sr), 6),
                "end_seconds": round(end / float(sr), 6),
            }
            for start, end in merged
        ],
    }


def segment_audio(audio: np.ndarray, config: AppConfig) -> list[np.ndarray]:
    """Segment an audio array into fixed-duration clips."""
    sr = config.audio.sample_rate
    clip_len = int(round(config.audio.clip_duration_seconds * sr))
    overlap_len = int(round(config.audio.overlap_seconds * sr))
    step = max(1, clip_len - overlap_len)
    min_len = int(round(config.audio.minimum_clip_seconds * sr))
    if audio.size < min_len:
        return []
    if audio.size < clip_len:
        return [np.pad(audio, (0, clip_len - audio.size)).astype(np.float32)]

    clips: list[np.ndarray] = []
    for start in range(0, audio.size - clip_len + 1, step):
        clips.append(audio[start : start + clip_len].astype(np.float32))
    if not clips:
        clips.append(audio[:clip_len].astype(np.float32))
    return clips


def plot_waveform(audio_path: Path, output_dir: Path, config: AppConfig) -> Path:
    """Save a human-readable waveform plot for an audio file."""
    audio, sr = load_audio(audio_path, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{safe_stem(audio_path)}_waveform.png"
    time = np.arange(audio.size) / float(sr)
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=130)
    ax.plot(time, audio, color="#4cc9f0", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(audio_path.name)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
