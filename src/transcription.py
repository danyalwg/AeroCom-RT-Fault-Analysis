from __future__ import annotations

import logging
from datetime import datetime
from difflib import SequenceMatcher
import importlib.util
import io
import math
import os
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from time import perf_counter
from typing import Any

from src.audio_processing import activity_trim_audio, safe_stem
from src.config import AppConfig
from src.result_presentation import transcription_language_name
from src.run_manager import RunContext, save_json, save_text


LOGGER = logging.getLogger(__name__)
_FASTER_WHISPER_CACHE: dict[tuple[str, str, str], Any] = {}
_OPENAI_WHISPER_CACHE: dict[tuple[str, str], Any] = {}

VAD_PARAMETERS = {
    "threshold": 0.5,
    "min_speech_duration_ms": 250,
    "min_silence_duration_ms": 500,
    "speech_pad_ms": 200,
}


def _format_timestamp(seconds: float) -> str:
    total_millis = max(0, int(round(float(seconds or 0.0) * 1000.0)))
    total_seconds, millis = divmod(total_millis, 1000)
    minutes, sec = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{millis:03d}"


def _detect_runtime() -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": "",
        "gpu_memory_gb": 0.0,
    }
    try:
        import torch

        runtime["cuda_available"] = bool(torch.cuda.is_available())
        if runtime["cuda_available"]:
            runtime["device"] = "cuda"
            runtime["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            runtime["gpu_memory_gb"] = round(float(props.total_memory) / (1024**3), 2)
    except Exception:
        pass
    return runtime


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _speech_profile(audio_path: Path) -> dict[str, Any]:
    """Estimate speech regions without trusting a saturated neural VAD alone."""
    if not _module_available("faster_whisper"):
        return {
            "available": False,
            "speech_detected": None,
            "intervals": [],
            "duration_seconds": 0.0,
            "speech_seconds": 0.0,
        }
    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        sample_rate = 16000
        audio = decode_audio(str(audio_path), sampling_rate=sample_rate)
        timestamps = get_speech_timestamps(
            audio,
            VadOptions(**VAD_PARAMETERS),
            sampling_rate=sample_rate,
        )
        neural_intervals = [
            {
                "start": float(item["start"]) / sample_rate,
                "end": float(item["end"]) / sample_rate,
            }
            for item in timestamps
            if int(item.get("end", 0)) > int(item.get("start", 0))
        ]
        import numpy as np

        audio_array = np.asarray(audio, dtype=np.float32)
        duration_seconds = float(len(audio)) / sample_rate
        _active_audio, acoustic_report = activity_trim_audio(
            audio_array,
            sample_rate,
            min_active_seconds=0.25,
        )
        acoustic_intervals = [
            {
                "start": float(item.get("start_seconds", 0.0) or 0.0),
                "end": float(item.get("end_seconds", 0.0) or 0.0),
            }
            for item in acoustic_report.get("regions", [])
            if float(item.get("end_seconds", 0.0) or 0.0)
            > float(item.get("start_seconds", 0.0) or 0.0)
        ]
        neural_seconds = sum(item["end"] - item["start"] for item in neural_intervals)
        acoustic_seconds = float(acoustic_report.get("active_duration_seconds", 0.0) or 0.0)
        neural_fraction = neural_seconds / max(duration_seconds, 1e-9)
        acoustic_fraction = acoustic_seconds / max(duration_seconds, 1e-9)

        # Continuous radio noise can hold Silero VAD open for an entire file.
        # In that specific disagreement, the adaptive energy regions retain the
        # actual pauses and are a safer guide for both coverage and chunking.
        neural_vad_saturated = neural_fraction >= 0.975
        use_acoustic = bool(
            acoustic_intervals
            and (
                not neural_intervals
                or (neural_vad_saturated and acoustic_fraction < 0.97)
            )
        )
        intervals = acoustic_intervals if use_acoustic else neural_intervals
        speech_seconds = sum(item["end"] - item["start"] for item in intervals)
        rms = float(np.sqrt(np.mean(audio_array**2) + 1e-12)) if audio_array.size else 0.0
        peak = float(np.max(np.abs(audio_array))) if audio_array.size else 0.0
        return {
            "available": True,
            "speech_detected": bool(intervals),
            "intervals": intervals,
            "duration_seconds": duration_seconds,
            "speech_seconds": speech_seconds,
            "speech_fraction": speech_seconds / max(duration_seconds, 1e-9),
            "strategy": (
                "adaptive_energy_fallback_for_saturated_neural_vad"
                if use_acoustic
                else "silero_vad"
            ),
            "neural_vad": {
                "intervals": neural_intervals,
                "speech_seconds": neural_seconds,
                "speech_fraction": neural_fraction,
                "saturated": neural_vad_saturated,
            },
            "acoustic_activity": acoustic_report,
            "rms": rms,
            "peak": peak,
            "likely_silent": rms < 0.0015 and peak < 0.010,
        }
    except Exception as exc:
        LOGGER.warning("Speech preflight failed for %s: %s", audio_path, exc)
        return {
            "available": False,
            "speech_detected": None,
            "intervals": [],
            "duration_seconds": 0.0,
            "speech_seconds": 0.0,
            "error": str(exc),
        }


def _faster_whisper_model_cached(model_name: str) -> bool:
    model_path = Path(model_name)
    if model_path.exists():
        return True
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{model_name}"
    snapshots = cache_root / "snapshots"
    if not snapshots.exists():
        return False
    required = {"config.json", "model.bin", "vocabulary.txt"}
    for snapshot in snapshots.iterdir():
        if not snapshot.is_dir():
            continue
        names = {child.name for child in snapshot.iterdir() if child.is_file()}
        if required.issubset(names):
            return True
    return False


def _load_openai_whisper_model(whisper: Any, model_name: str, device: str) -> Any:
    return whisper.load_model(model_name, device=device)


def recommend_whisper_model() -> dict[str, Any]:
    """Pick the fastest practical local Whisper setup for the current machine."""
    runtime = _detect_runtime()
    faster_available = _module_available("faster_whisper")
    openai_available = _module_available("whisper")
    if runtime["device"] == "cuda":
        memory = float(runtime.get("gpu_memory_gb", 0.0))
        if memory >= 10.0:
            model = "medium"
            reason = "CUDA GPU has enough VRAM for medium quality."
        elif memory >= 5.5:
            model = "small"
            reason = "CUDA GPU has enough VRAM for small with good speed and stable memory use."
        else:
            model = "base"
            reason = "CUDA GPU memory is limited, so base is safer."
    else:
        model = "base"
        reason = "CPU mode is available; base avoids very slow transcription."
    faster_model_cached = faster_available and _faster_whisper_model_cached(model)
    if faster_available:
        recommended_backend = "faster-whisper"
        backend_reason = (
            "The matching Faster Whisper model is cached and ready."
            if faster_model_cached
            else "Faster Whisper is selected; its model is downloaded once and then reused from the local cache."
        )
    elif openai_available:
        recommended_backend = "openai-whisper"
        backend_reason = "Faster Whisper is unavailable, so Auto falls back to OpenAI Whisper."
    else:
        recommended_backend = "none"
        backend_reason = "No local Whisper backend is installed."
    compute_type = "int8_float16" if runtime["device"] == "cuda" and faster_available else ("float16" if runtime["device"] == "cuda" else "int8")
    runtime.update(
        {
            "recommended_model": model,
            "recommended_backend": recommended_backend,
            "recommended_compute_type": compute_type,
            "faster_whisper_available": faster_available,
            "faster_whisper_model_cached": faster_model_cached,
            "openai_whisper_available": openai_available,
            "reason": f"{reason} faster-whisper is the preferred performance backend when cached. {backend_reason}",
        }
    )
    return runtime


def _auto_backend_for_model(model_name: str, recommendation: dict[str, Any]) -> str:
    faster_available = bool(recommendation.get("faster_whisper_available"))
    openai_available = bool(recommendation.get("openai_whisper_available"))
    if faster_available:
        return "faster-whisper"
    if openai_available:
        return "openai-whisper"
    if faster_available:
        return "faster-whisper"
    return "none"


def _segment_rows(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for segment in segments:
        start = float(segment.get("start", 0.0) or 0.0)
        end = float(segment.get("end", start) or start)
        row = {
            "start_seconds": start,
            "end_seconds": end,
            "start": _format_timestamp(start),
            "end": _format_timestamp(end),
            "text": str(segment.get("text", "")).strip(),
        }
        if segment.get("translation_missing"):
            row["translation_missing"] = True
        rows.append(row)
    return rows


def _filter_hallucinated_segments(
    segments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove low-quality and aggressively repeated decoder output."""
    accepted: list[dict[str, Any]] = []
    phrase_counts: dict[str, int] = {}
    rejected: list[dict[str, Any]] = []

    def reject(segment: dict[str, Any], reason: str) -> None:
        item = {
            "start_seconds": float(segment.get("start", 0.0) or 0.0),
            "end_seconds": float(segment.get("end", 0.0) or 0.0),
            "text": str(segment.get("text", "")).strip(),
            "reason": reason,
            "avg_logprob": segment.get("avg_logprob"),
            "no_speech_prob": segment.get("no_speech_prob"),
            "compression_ratio": segment.get("compression_ratio"),
        }
        for key in ("chunk_index", "chunk_start_seconds", "decoding_pass"):
            if segment.get(key) is not None:
                item[key] = segment.get(key)
        rejected.append(item)

    for segment in segments:
        text = str(segment.get("text", "")).strip()
        normalized = " ".join(text.lower().split()).strip(" .,!?:;-")
        if not normalized:
            reject(segment, "empty_text")
            continue
        avg_logprob = segment.get("avg_logprob")
        no_speech_prob = segment.get("no_speech_prob")
        compression_ratio = segment.get("compression_ratio")
        if avg_logprob is not None and float(avg_logprob) < -1.15:
            reject(segment, "average_log_probability_below_-1.15")
            continue
        if (
            no_speech_prob is not None
            and avg_logprob is not None
            and float(no_speech_prob) > 0.7
            and float(avg_logprob) < -0.45
        ):
            reject(segment, "high_no_speech_probability_with_low_log_probability")
            continue
        if compression_ratio is not None and float(compression_ratio) > 2.35:
            reject(segment, "compression_ratio_above_2.35")
            continue
        count = phrase_counts.get(normalized, 0)
        if count >= 2:
            reject(segment, "phrase_repeated_more_than_twice")
            continue
        phrase_counts[normalized] = count + 1
        accepted.append(segment)
    return accepted, rejected


def _translation_clip_timestamps(segments: list[dict[str, Any]]) -> list[float]:
    clips: list[float] = []
    for segment in segments:
        start = max(0.0, float(segment.get("start", 0.0) or 0.0))
        end = max(start, float(segment.get("end", start) or start))
        if end > start:
            clips.extend((start, end))
    return clips


def _seconds_value(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else float(default)
    text = str(value).strip()
    if not text:
        return float(default)
    try:
        return float(text)
    except ValueError:
        pass
    parts = text.split(":")
    if len(parts) not in {2, 3}:
        return float(default)
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return float(default)
    if len(numbers) == 2:
        minutes, seconds = numbers
        return max(0.0, minutes * 60.0 + seconds)
    hours, minutes, seconds = numbers
    return max(0.0, hours * 3600.0 + minutes * 60.0 + seconds)


def _covered_duration_seconds(segments: list[dict[str, Any]]) -> float:
    """Return the interval union so overlapping hypotheses count only once."""

    intervals: list[tuple[float, float]] = []
    for segment in segments:
        start = max(0.0, _seconds_value(segment.get("start_seconds", segment.get("start", 0.0))))
        end = max(start, _seconds_value(segment.get("end_seconds", segment.get("end", start)), start))
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return sum(end - start for start, end in merged)


def _align_translation_segments(
    native_segments: list[dict[str, Any]],
    translated_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Place translated text on the accepted native timeline."""
    if not native_segments:
        return translated_segments
    buckets: list[list[str]] = [[] for _ in native_segments]
    for translated in translated_segments:
        text = str(translated.get("text", "")).strip()
        if not text:
            continue
        start = float(translated.get("start", 0.0) or 0.0)
        end = max(start, float(translated.get("end", start) or start))
        midpoint = 0.5 * (start + end)
        best_index = 0
        best_score = float("-inf")
        for index, native in enumerate(native_segments):
            native_start = float(native.get("start", 0.0) or 0.0)
            native_end = max(
                native_start, float(native.get("end", native_start) or native_start)
            )
            overlap = max(0.0, min(end, native_end) - max(start, native_start))
            native_midpoint = 0.5 * (native_start + native_end)
            score = overlap if overlap > 0.0 else -abs(midpoint - native_midpoint)
            if score > best_score:
                best_score = score
                best_index = index
        buckets[best_index].append(text)

    aligned: list[dict[str, Any]] = []
    for native, texts in zip(native_segments, buckets, strict=False):
        text = " ".join(texts).strip()
        aligned.append(
            {
                "start": float(native.get("start", 0.0) or 0.0),
                "end": float(native.get("end", 0.0) or 0.0),
                "text": text,
                "translation_missing": not bool(text),
            }
        )
    return aligned


def _segment_text_key(segment: dict[str, Any]) -> str:
    return " ".join(str(segment.get("text", "")).lower().split()).strip(" .,!?:;-")


def _looks_like_english_text(text: str) -> bool:
    tokens = {
        token.strip(".,!?;:'\"").lower()
        for token in str(text).split()
        if token.strip(".,!?;:'\"")
    }
    common = {
        "a",
        "also",
        "and",
        "are",
        "contact",
        "good",
        "hello",
        "is",
        "roger",
        "sir",
        "thank",
        "the",
        "to",
        "welcome",
        "you",
        "you're",
        "your",
    }
    return len(tokens & common) >= 2


def _deduplicate_window_segments(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge duplicate hypotheses emitted in overlapping decode windows."""
    selected: list[dict[str, Any]] = []
    for candidate in sorted(
        segments,
        key=lambda item: (
            float(item.get("start", 0.0) or 0.0),
            float(item.get("end", 0.0) or 0.0),
        ),
    ):
        start = float(candidate.get("start", 0.0) or 0.0)
        end = max(start, float(candidate.get("end", start) or start))
        key = _segment_text_key(candidate)
        duplicate_index: int | None = None
        for index, existing in enumerate(selected):
            existing_start = float(existing.get("start", 0.0) or 0.0)
            existing_end = max(
                existing_start,
                float(existing.get("end", existing_start) or existing_start),
            )
            overlap = max(0.0, min(end, existing_end) - max(start, existing_start))
            shorter = max(1e-9, min(end - start, existing_end - existing_start))
            text_similarity = SequenceMatcher(
                None,
                key,
                _segment_text_key(existing),
            ).ratio()
            if overlap / shorter >= 0.45 and text_similarity >= 0.62:
                duplicate_index = index
                break
        if duplicate_index is None:
            selected.append(candidate)
            continue
        existing = selected[duplicate_index]
        candidate_probability = float(candidate.get("avg_logprob", -99.0) or -99.0)
        existing_probability = float(existing.get("avg_logprob", -99.0) or -99.0)
        if candidate_probability > existing_probability:
            selected[duplicate_index] = candidate
    return sorted(selected, key=lambda item: float(item.get("start", 0.0) or 0.0))


def _faster_whisper_decode_windows(
    model: Any,
    audio: Any,
    *,
    task: str,
    language: str | None = None,
    chunk_seconds: float = 10.0,
    overlap_seconds: float = 0.8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode all long-form windows and preserve global timestamps."""
    import numpy as np

    sample_rate = 16000
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    chunk_samples = max(sample_rate, int(round(chunk_seconds * sample_rate)))
    overlap_samples = max(0, int(round(overlap_seconds * sample_rate)))
    step = max(1, chunk_samples - overlap_samples)
    starts = list(range(0, max(1, samples.size), step))
    if starts and starts[-1] > 0 and samples.size - starts[-1] < sample_rate:
        starts.pop()

    raw_segments: list[dict[str, Any]] = []
    rejected_segments: list[dict[str, Any]] = []
    chunk_reports: list[dict[str, Any]] = []
    for chunk_index, start_sample in enumerate(starts):
        end_sample = min(samples.size, start_sample + chunk_samples)
        if end_sample <= start_sample:
            continue
        chunk = samples[start_sample:end_sample]
        offset = start_sample / float(sample_rate)
        iterator, info = model.transcribe(
            chunk,
            task=task,
            language=language,
            beam_size=5,
            best_of=5,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-0.8,
            no_speech_threshold=0.6,
            word_timestamps=True,
            hallucination_silence_threshold=1.0,
        )
        chunk_raw = [
            {
                "start": float(segment.start) + offset,
                "end": min(
                    samples.size / float(sample_rate),
                    float(segment.end) + offset,
                ),
                "text": segment.text,
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
                "compression_ratio": segment.compression_ratio,
                "chunk_index": chunk_index,
                "chunk_start_seconds": offset,
                "decoding_pass": f"windowed_{task}",
            }
            for segment in iterator
        ]
        accepted, rejected = _filter_hallucinated_segments(chunk_raw)
        raw_segments.extend(accepted)
        rejected_segments.extend(rejected)
        chunk_reports.append(
            {
                "chunk_index": chunk_index,
                "start_seconds": offset,
                "end_seconds": end_sample / float(sample_rate),
                "raw_segment_count": len(chunk_raw),
                "accepted_segment_count": len(accepted),
                "rejected_segment_count": len(rejected),
                "language": str(getattr(info, "language", "") or "unknown"),
                "language_probability": float(
                    getattr(info, "language_probability", 0.0) or 0.0
                ),
            }
        )
    return (
        _deduplicate_window_segments(raw_segments),
        rejected_segments,
        chunk_reports,
    )


def _retry_missing_window_translations(
    model: Any,
    audio: Any,
    native_segments: list[dict[str, Any]],
    aligned_segments: list[dict[str, Any]],
    language: str,
) -> tuple[list[dict[str, Any]], int]:
    """Translate any accepted native interval omitted by long-form decoding."""
    import numpy as np

    sample_rate = 16000
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    retry_count = 0
    for index, (native, translated) in enumerate(
        zip(native_segments, aligned_segments, strict=False)
    ):
        if not translated.get("translation_missing"):
            continue
        start = max(0.0, float(native.get("start", 0.0) or 0.0) - 0.25)
        end = min(
            samples.size / float(sample_rate),
            float(native.get("end", start) or start) + 0.25,
        )
        if end <= start:
            continue
        clip = samples[int(start * sample_rate) : int(end * sample_rate)]
        iterator, _info = model.transcribe(
            clip,
            task="translate",
            language=None if language == "unknown" else language,
            beam_size=5,
            best_of=5,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-0.8,
            no_speech_threshold=0.6,
        )
        retry_raw = [
            {
                "start": float(native.get("start", 0.0) or 0.0),
                "end": float(native.get("end", 0.0) or 0.0),
                "text": segment.text,
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
                "compression_ratio": segment.compression_ratio,
                "decoding_pass": "targeted_translation_retry",
            }
            for segment in iterator
        ]
        accepted, _rejected = _filter_hallucinated_segments(retry_raw)
        text = " ".join(str(item.get("text", "")).strip() for item in accepted).strip()
        if not text:
            continue
        aligned_segments[index] = {
            "start": float(native.get("start", 0.0) or 0.0),
            "end": float(native.get("end", 0.0) or 0.0),
            "text": text,
            "translation_missing": False,
            "translation_retry": True,
        }
        retry_count += 1
    return aligned_segments, retry_count


def _openai_whisper_translation_fallback(
    audio_path: Path,
    model_name: str,
    language: str,
    native_segments: list[dict[str, Any]],
    aligned_segments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, str]:
    """Fill unresolved native rows with the alternate local Whisper decoder."""
    if not any(item.get("translation_missing") for item in aligned_segments):
        return aligned_segments, 0, ""
    if not _module_available("whisper"):
        return aligned_segments, 0, "openai-whisper is not installed"
    try:
        import whisper

        runtime = _detect_runtime()
        device = "cuda" if runtime["device"] == "cuda" else "cpu"
        cache_key = (model_name, device)
        model = _OPENAI_WHISPER_CACHE.get(cache_key)
        if model is None:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                model = _load_openai_whisper_model(whisper, model_name, device)
            _OPENAI_WHISPER_CACHE[cache_key] = model
        clips = _translation_clip_timestamps(native_segments)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            translated = model.transcribe(
                str(audio_path),
                task="translate",
                language=None if language == "unknown" else language,
                fp16=device == "cuda",
                verbose=False,
                temperature=0.0,
                condition_on_previous_text=False,
                compression_ratio_threshold=2.2,
                logprob_threshold=-0.8,
                no_speech_threshold=0.6,
                word_timestamps=False,
                clip_timestamps=clips,
            )
        fallback_segments = []
        for segment in list(translated.get("segments", [])):
            text = str(segment.get("text", "")).strip()
            if not text:
                continue
            avg_logprob = segment.get("avg_logprob")
            compression_ratio = segment.get("compression_ratio")
            if avg_logprob is not None and float(avg_logprob) < -2.0:
                continue
            if compression_ratio is not None and float(compression_ratio) > 3.5:
                continue
            fallback_segments.append(segment)
        fallback_aligned = _align_translation_segments(
            native_segments,
            fallback_segments,
        )
        filled = 0
        for index, fallback in enumerate(fallback_aligned):
            if index >= len(aligned_segments):
                break
            if not aligned_segments[index].get("translation_missing"):
                continue
            text = str(fallback.get("text", "")).strip()
            if not text or fallback.get("translation_missing"):
                continue
            aligned_segments[index] = {
                "start": float(native_segments[index].get("start", 0.0) or 0.0),
                "end": float(native_segments[index].get("end", 0.0) or 0.0),
                "text": text,
                "translation_missing": False,
                "translation_backend": "openai-whisper-fallback",
            }
            filled += 1
        return aligned_segments, filled, ""
    except Exception as exc:
        return aligned_segments, 0, f"{type(exc).__name__}: {exc}"


def _faster_whisper_transcribe(
    audio_path: Path,
    model_name: str,
    local_files_only: bool = False,
) -> tuple[str, float | None, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from faster_whisper import WhisperModel

    runtime = _detect_runtime()
    model_reference = model_name
    device = "cuda" if runtime["device"] == "cuda" else "cpu"
    compute_candidates = ["int8_float16", "float16", "int8"] if device == "cuda" else ["int8"]
    errors: list[str] = []
    for compute_type in compute_candidates:
        try:
            cache_key = (model_reference, device, compute_type)
            model = _FASTER_WHISPER_CACHE.get(cache_key)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if model is None:
                    model = WhisperModel(
                        model_reference,
                        device=device,
                        compute_type=compute_type,
                        local_files_only=local_files_only,
                    )
                    _FASTER_WHISPER_CACHE[cache_key] = model
                from faster_whisper.audio import decode_audio

                decoded_audio = decode_audio(str(audio_path), sampling_rate=16000)
                duration_seconds = len(decoded_audio) / 16000.0
                chunk_reports: list[dict[str, Any]] = []
                translation_chunk_reports: list[dict[str, Any]] = []
                translation_retry_count = 0
                alternate_translation_count = 0
                alternate_translation_error = ""
                native_english_copy_count = 0
                if duration_seconds >= 18.0:
                    native_segments, native_rejections, chunk_reports = (
                        _faster_whisper_decode_windows(
                            model,
                            decoded_audio,
                            task="transcribe",
                        )
                    )
                    language_report = max(
                        chunk_reports,
                        key=lambda item: float(
                            item.get("language_probability", 0.0) or 0.0
                        ),
                        default={},
                    )
                    language = str(language_report.get("language") or "unknown")
                    detected_language_probability = float(
                        language_report.get("language_probability", 0.0) or 0.0
                    )
                    decoding_strategy = "overlapping_10_second_windows"
                else:
                    native_segments_iter, native_info = model.transcribe(
                        decoded_audio,
                        task="transcribe",
                        beam_size=5,
                        best_of=5,
                        temperature=0.0,
                        vad_filter=True,
                        vad_parameters=VAD_PARAMETERS,
                        condition_on_previous_text=False,
                        repetition_penalty=1.1,
                        no_repeat_ngram_size=3,
                        compression_ratio_threshold=2.2,
                        log_prob_threshold=-0.8,
                        no_speech_threshold=0.6,
                        word_timestamps=True,
                        hallucination_silence_threshold=1.0,
                        language_detection_threshold=0.55,
                        language_detection_segments=5,
                    )
                    native_raw = [
                        {
                            "start": segment.start,
                            "end": segment.end,
                            "text": segment.text,
                            "avg_logprob": segment.avg_logprob,
                            "no_speech_prob": segment.no_speech_prob,
                            "compression_ratio": segment.compression_ratio,
                            "decoding_pass": "short_file_vad",
                        }
                        for segment in native_segments_iter
                    ]
                    native_segments, native_rejections = _filter_hallucinated_segments(
                        native_raw
                    )
                    language = str(getattr(native_info, "language", "") or "unknown")
                    detected_language_probability = float(
                        getattr(native_info, "language_probability", 0.0) or 0.0
                    )
                    decoding_strategy = "short_file_silero_vad"
                if language.lower().startswith("en"):
                    english_segments = [dict(segment) for segment in native_segments]
                    english_rejections = list(native_rejections)
                else:
                    (
                        english_segments,
                        english_rejections,
                        translation_chunk_reports,
                    ) = _faster_whisper_decode_windows(
                        model,
                        decoded_audio,
                        task="translate",
                        language=None if language == "unknown" else language,
                    )
                    english_segments = _align_translation_segments(
                        native_segments, english_segments
                    )
                    english_segments, translation_retry_count = (
                        _retry_missing_window_translations(
                            model,
                            decoded_audio,
                            native_segments,
                            english_segments,
                            language,
                        )
                    )
                    (
                        english_segments,
                        alternate_translation_count,
                        alternate_translation_error,
                    ) = _openai_whisper_translation_fallback(
                        audio_path,
                        model_name,
                        language,
                        native_segments,
                        english_segments,
                    )
                    for index, (native, translated) in enumerate(
                        zip(native_segments, english_segments, strict=False)
                    ):
                        if not translated.get("translation_missing"):
                            continue
                        native_text = str(native.get("text", "")).strip()
                        if not _looks_like_english_text(native_text):
                            continue
                        english_segments[index] = {
                            "start": float(native.get("start", 0.0) or 0.0),
                            "end": float(native.get("end", 0.0) or 0.0),
                            "text": native_text,
                            "translation_missing": False,
                            "translation_backend": "native-english-pass-through",
                        }
                        native_english_copy_count += 1
            backend = {
                "backend": "faster-whisper",
                "device": device,
                "gpu_name": runtime.get("gpu_name", ""),
                "compute_type": compute_type,
                "model": model_name,
                "local_files_only": local_files_only,
                "language_probability": detected_language_probability,
                "source_duration_seconds": duration_seconds,
                "decoding_strategy": decoding_strategy,
                "decode_chunks": chunk_reports,
                "translation_decode_chunks": translation_chunk_reports,
                "translation_retry_count": translation_retry_count,
                "alternate_translation_count": alternate_translation_count,
                "alternate_translation_error": alternate_translation_error,
                "native_english_copy_count": native_english_copy_count,
                "rejected_native_segments": len(native_rejections),
                "rejected_english_segments": len(english_rejections),
                "native_segment_rejections": native_rejections,
                "english_segment_rejections": english_rejections,
                "translation_timeline": "accepted_native_segments",
            }
            return (
                language,
                detected_language_probability,
                native_segments,
                english_segments,
                backend,
            )
        except Exception as exc:
            errors.append(f"{compute_type}: {exc}")
    raise RuntimeError("faster-whisper could not run with the available compute types. " + " | ".join(errors))


def _openai_whisper_transcribe(
    audio_path: Path,
    model_name: str,
    speech_intervals: list[dict[str, float]] | None = None,
) -> tuple[str, float | None, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    import whisper

    runtime = _detect_runtime()
    device = "cuda" if runtime["device"] == "cuda" else "cpu"
    if device != "cuda" and runtime.get("cuda_available"):
        raise RuntimeError("CUDA was detected but openai-whisper did not select the GPU.")
    decode_options: dict[str, Any] = {
        "fp16": device == "cuda",
        "verbose": False,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "compression_ratio_threshold": 2.2,
        "logprob_threshold": -0.8,
        "no_speech_threshold": 0.6,
        "word_timestamps": True,
        "hallucination_silence_threshold": 1.0,
    }
    if speech_intervals:
        decode_options["clip_timestamps"] = [
            boundary
            for interval in speech_intervals
            for boundary in (float(interval["start"]), float(interval["end"]))
        ]
    cache_key = (model_name, device)
    model = _OPENAI_WHISPER_CACHE.get(cache_key)
    if model is None:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            model = _load_openai_whisper_model(whisper, model_name, device)
        _OPENAI_WHISPER_CACHE[cache_key] = model
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        native = model.transcribe(str(audio_path), task="transcribe", **decode_options)
    language = str(native.get("language") or "unknown")
    native_segments, native_rejections = _filter_hallucinated_segments(
        list(native.get("segments", []))
    )
    if language.lower().startswith("en"):
        english_segments = [dict(segment) for segment in native_segments]
        english_rejections = list(native_rejections)
    else:
        translation_options = dict(decode_options)
        translation_clips = _translation_clip_timestamps(native_segments)
        if translation_clips:
            translation_options["clip_timestamps"] = translation_clips
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            english = model.transcribe(
                str(audio_path),
                task="translate",
                language=None if language == "unknown" else language,
                **translation_options,
            )
        english_segments, english_rejections = _filter_hallucinated_segments(
            list(english.get("segments", []))
        )
        english_segments = _align_translation_segments(native_segments, english_segments)
    backend = {
        "backend": "openai-whisper",
        "device": device,
        "gpu_name": runtime.get("gpu_name", ""),
        "compute_type": "float16" if device == "cuda" else "float32",
        "model": model_name,
        "language_probability": None,
        "speech_intervals_applied": len(speech_intervals or []),
        "rejected_native_segments": len(native_rejections),
        "rejected_english_segments": len(english_rejections),
        "native_segment_rejections": native_rejections,
        "english_segment_rejections": english_rejections,
        "translation_timeline": "accepted_native_segments",
    }
    return (
        language,
        None,
        native_segments,
        english_segments,
        backend,
    )


def _transcript_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Whisper Transcription Report",
        "",
        f"- **Source:** `{Path(str(result.get('source_audio_path', '-'))).name}`",
        f"- **Detected language:** {transcription_language_name(result.get('detected_language', 'unknown'))}",
        f"- **Model:** {result.get('model_name', '-')}",
        f"- **Backend:** {result.get('backend', {}).get('backend', '-')}",
        "",
        "## Native-Language Transcript",
        "",
    ]
    for segment in result.get("native_segments", []):
        lines.append(f"- `{segment['start']} - {segment['end']}` {segment['text']}")
    lines.extend(["", "## English Translation", ""])
    for segment in result.get("english_segments", []):
        text = str(segment.get("text", "")).strip()
        if segment.get("translation_missing"):
            text = "Translation was not reliably decoded for this native interval."
        lines.append(f"- `{segment['start']} - {segment['end']}` {text}")
    return "\n".join(lines)


def _save_transcription_result(
    source_path: Path,
    run: RunContext,
    selected_model: str,
    recommendation: dict[str, Any],
    language: str,
    language_probability: float | None,
    native_segments: list[dict[str, Any]],
    english_segments: list[dict[str, Any]],
    backend_info: dict[str, Any],
    warnings: list[str],
    speech_profile: dict[str, Any],
    started_at: float,
) -> dict[str, Any]:
    source_diagnostics: dict[str, Any] = {"path": str(source_path.resolve())}
    try:
        import soundfile as sf

        source_info = sf.info(str(source_path))
        source_diagnostics.update(
            {
                "duration_seconds": float(source_info.frames)
                / max(1, int(source_info.samplerate)),
                "sample_rate_hz": int(source_info.samplerate),
                "channels": int(source_info.channels),
                "samples_per_channel": int(source_info.frames),
                "format": str(source_info.format),
                "subtype": str(source_info.subtype),
            }
        )
    except Exception as exc:
        source_diagnostics["probe_error"] = f"{type(exc).__name__}: {exc}"
    native_rows = _segment_rows(native_segments)
    english_rows = _segment_rows(english_segments)
    translated_rows = [
        row
        for row in english_rows
        if str(row.get("text", "")).strip() and not row.get("translation_missing")
    ]
    missing_translation_count = sum(
        bool(row.get("translation_missing")) for row in english_rows
    )
    saved_warnings = list(warnings)
    accepted_transcript_seconds = _covered_duration_seconds(native_rows)
    source_duration_seconds = float(
        source_diagnostics.get(
            "duration_seconds", speech_profile.get("duration_seconds", 0.0)
        )
        or 0.0
    )
    accepted_transcript_coverage = accepted_transcript_seconds / max(
        source_duration_seconds, 1e-9
    )
    speech_fraction = float(
        speech_profile.get(
            "speech_fraction",
            float(speech_profile.get("speech_seconds", 0.0) or 0.0)
            / max(float(speech_profile.get("duration_seconds", 0.0) or 0.0), 1e-9),
        )
        or 0.0
    )
    if speech_fraction >= 0.70 and accepted_transcript_coverage < 0.20:
        saved_warnings.append(
            "Acoustic activity was widespread, but reliable intelligible speech covered less "
            "than 20% of the recording. Continuous radio noise can look active without being transcribable."
        )
    if missing_translation_count:
        saved_warnings.append(
            f"English translation was unavailable for {missing_translation_count} accepted native interval(s)."
        )
    transcript_end_seconds = max(
        [float(row.get("end_seconds", 0.0) or 0.0) for row in native_rows + english_rows] or [0.0]
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result: dict[str, Any] = {
        "source_audio_path": str(source_path),
        "source_audio": source_diagnostics,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": selected_model,
        "recommended_model": recommendation,
        "detected_language": language,
        "detected_language_name": transcription_language_name(language),
        "language_probability": language_probability,
        "speech_detected": (
            bool(native_rows)
            if speech_profile.get("speech_detected") is None
            else bool(speech_profile.get("speech_detected"))
        ),
        "speech_profile": speech_profile,
        "native_text": " ".join(row["text"] for row in native_rows).strip(),
        "english_text": " ".join(row["text"] for row in translated_rows).strip(),
        "native_segments": native_rows,
        "english_segments": english_rows,
        "native_segment_count": len(native_rows),
        "english_segment_count": len(translated_rows),
        "english_timeline_row_count": len(english_rows),
        "missing_translation_count": missing_translation_count,
        "accepted_transcript_seconds": accepted_transcript_seconds,
        "accepted_transcript_coverage_percent": 100.0
        * accepted_transcript_coverage,
        "processing_status": "success" if native_rows else "no_accepted_transcript_segments",
        "transcript_end_seconds": transcript_end_seconds,
        "processing_seconds": round(perf_counter() - started_at, 3),
        "backend": backend_info,
        "backend_warnings": saved_warnings,
    }
    LOGGER.info(
        "Transcription result path=%s duration_s=%s sample_rate=%s channels=%s "
        "speech_percent=%.2f native_segments=%d english_segments=%d last_end_s=%.3f status=%s",
        source_diagnostics.get("path"),
        source_diagnostics.get("duration_seconds"),
        source_diagnostics.get("sample_rate_hz"),
        source_diagnostics.get("channels"),
        100.0
        * float(
            speech_profile.get(
                "speech_fraction",
                float(speech_profile.get("speech_seconds", 0.0) or 0.0)
                / max(float(speech_profile.get("duration_seconds", 0.0) or 0.0), 1e-9),
            )
            or 0.0
        ),
        len(native_rows),
        len(translated_rows),
        transcript_end_seconds,
        result["processing_status"],
    )
    json_path = save_json(run, result, f"reports/transcription_{safe_stem(source_path)}_{timestamp}.json")
    markdown = _transcript_markdown(result)
    md_path = save_text(run, markdown, f"reports/transcription_{safe_stem(source_path)}_{timestamp}.md")
    result["json_report"] = str(json_path)
    result["markdown_report"] = str(md_path)
    LOGGER.info("Whisper transcription saved %s", json_path)
    return result


def transcribe_audio(
    source_path: Path,
    run: RunContext,
    config: AppConfig,
    model_name: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run local Whisper transcription and English translation."""
    del config
    started_at = perf_counter()
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Audio file not found: {source_path}")
    recommendation = recommend_whisper_model()
    selected_model = recommendation["recommended_model"] if model_name in {"", "auto"} else model_name
    selected_backend = _auto_backend_for_model(selected_model, recommendation) if backend == "auto" else backend
    speech_profile = _speech_profile(source_path)
    preflight_warnings: list[str] = []
    if speech_profile.get("available") and not speech_profile.get("speech_detected"):
        if bool(speech_profile.get("likely_silent")):
            return _save_transcription_result(
                source_path,
                run,
                selected_model,
                recommendation,
                "unknown",
                None,
                [],
                [],
                {
                    "backend": "speech-vad",
                    "device": "cpu",
                    "model": "Silero VAD",
                    "reason": "No speech intervals passed the speech-presence gate and the file appears silent.",
                },
                ["No speech was detected in a near-silent file, so Whisper decoding was skipped."],
                speech_profile,
                started_at,
            )
        preflight_warnings.append(
            "Speech VAD found no clear intervals, so Whisper decoding was still attempted on the full audio."
        )

    errors: list[str] = []
    language = "unknown"
    language_probability: float | None = None
    native_segments: list[dict[str, Any]] = []
    english_segments: list[dict[str, Any]] = []
    backend_info: dict[str, Any] = {}
    backend_succeeded = False

    backend_order = [selected_backend]
    if selected_backend != "faster-whisper":
        backend_order.append("faster-whisper")
    if selected_backend != "openai-whisper":
        backend_order.append("openai-whisper")

    for backend_name in backend_order:
        if native_segments:
            break
        if backend_name == "faster-whisper":
            try:
                language, language_probability, native_segments, english_segments, backend_info = _faster_whisper_transcribe(
                    source_path,
                    selected_model,
                    local_files_only=False,
                )
                backend_succeeded = True
                if native_segments or backend != "auto":
                    break
                errors.append("faster-whisper returned no reliable transcript segments after quality filtering.")
            except Exception as exc:
                errors.append(f"faster-whisper unavailable or failed: {exc}")
                if backend == "faster-whisper":
                    raise RuntimeError(errors[-1]) from exc
        elif backend_name == "openai-whisper":
            try:
                language, language_probability, native_segments, english_segments, backend_info = _openai_whisper_transcribe(
                    source_path,
                    selected_model,
                    speech_intervals=list(speech_profile.get("intervals") or []),
                )
                backend_succeeded = True
                break
            except Exception as exc:
                errors.append(f"openai-whisper unavailable or failed: {exc}")
                if backend == "openai-whisper":
                    raise RuntimeError(errors[-1]) from exc

    if not backend_succeeded:
        raise RuntimeError(
            "No local Whisper backend is available. Install faster-whisper or openai-whisper, then run again. "
            + " | ".join(errors)
        )
    if speech_profile.get("speech_detected") and not native_segments:
        errors.append("Speech was detected, but no transcript segment met the decoder quality thresholds.")
    return _save_transcription_result(
        source_path,
        run,
        selected_model,
        recommendation,
        language,
        language_probability,
        native_segments,
        english_segments,
        backend_info,
        preflight_warnings + errors,
        speech_profile,
        started_at,
    )
