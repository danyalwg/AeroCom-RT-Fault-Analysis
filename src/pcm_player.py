from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - availability depends on the host audio stack.
    sd = None


class PCMComparisonPlayer:
    """Low-latency, sample-synchronous playback for A/B audio comparison.

    Session variants are decoded in background threads into one common PCM
    format. Switching variants then changes only the active array reference;
    the PortAudio stream and sample cursor remain untouched.
    """

    def __init__(self, sample_rate: int = 16_000) -> None:
        self.sample_rate = int(sample_rate)
        self._buffers: dict[str, np.ndarray] = {}
        self._futures: dict[str, Future[np.ndarray]] = {}
        self._errors: dict[str, str] = {}
        self._active_rms: dict[str, float] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aerocom-pcm")
        self._active_key = ""
        self._active_buffer: np.ndarray | None = None
        self._position_frames = 0.0
        self._playing = False
        self._volume = 0.85
        self._rate = 1.0
        self._level_match_enabled = False
        self._level_match_reference_key = ""
        self._stream = None
        self._output_channels = 1
        self._closed = False

    @property
    def available(self) -> bool:
        return sd is not None and not self._closed

    @property
    def backend_name(self) -> str:
        return "PortAudio synchronized PCM" if self.available else "Qt Multimedia fallback"

    def preload(self, paths: Iterable[Path | str]) -> None:
        if not self.available:
            return
        for path_value in paths:
            path = Path(path_value)
            if not path.is_file():
                continue
            key = self._key(path)
            if key in self._buffers or key in self._futures:
                continue
            future = self._executor.submit(self._decode, path)
            self._futures[key] = future
            future.add_done_callback(lambda completed, source_key=key: self._store(source_key, completed))

    def is_ready(self, path: Path | str) -> bool:
        return self._key(path) in self._buffers

    def error_for(self, path: Path | str) -> str:
        return self._errors.get(self._key(path), "")

    def activate(self, path: Path | str, position_ms: int | None = None) -> bool:
        key = self._key(path)
        buffer = self._buffers.get(key)
        if buffer is None:
            return False
        self._active_key = key
        self._active_buffer = buffer
        if position_ms is not None:
            self.set_position_ms(position_ms)
        else:
            self._position_frames = min(self._position_frames, float(buffer.size))
        return True

    def play(self) -> bool:
        if self._active_buffer is None or not self.available:
            return False
        if self._stream is None:
            try:
                self._open_stream()
            except Exception as exc:  # pragma: no cover - device dependent.
                self._errors[self._active_key or "__device__"] = f"{type(exc).__name__}: {exc}"
                return False
        if not self._stream.active:
            self._stream.start()
        self._playing = True
        return True

    def pause(self) -> None:
        self._playing = False

    def stop(self) -> None:
        self._playing = False
        self._position_frames = 0.0

    def is_playing(self) -> bool:
        return bool(self._playing)

    def position_ms(self) -> int:
        return int(round(self._position_frames * 1000.0 / self.sample_rate))

    def duration_ms(self, path: Path | str | None = None) -> int:
        buffer = self._active_buffer if path is None else self._buffers.get(self._key(path))
        if buffer is None:
            return 0
        return int(round(buffer.size * 1000.0 / self.sample_rate))

    def set_position_ms(self, value: int) -> None:
        duration = self._active_buffer.size if self._active_buffer is not None else 0
        frame = float(max(0, int(value))) * self.sample_rate / 1000.0
        self._position_frames = min(frame, float(duration)) if duration else frame

    def set_volume(self, value: float) -> None:
        self._volume = float(max(0.0, min(1.0, value)))

    def set_rate(self, value: float) -> None:
        self._rate = float(max(0.5, min(2.0, value)))

    def set_level_match(self, enabled: bool, reference_path: Path | str | None = None) -> None:
        """Enable playback-only loudness matching without changing stored PCM."""

        self._level_match_enabled = bool(enabled)
        if reference_path is not None:
            self._level_match_reference_key = self._key(reference_path)

    def gain_for(self, path: Path | str | None = None) -> float:
        if not self._level_match_enabled:
            return 1.0
        key = self._active_key if path is None else self._key(path)
        reference_key = self._level_match_reference_key
        reference_rms = self._active_rms.get(reference_key, 0.0)
        active_rms = self._active_rms.get(key, 0.0)
        if reference_rms <= 1e-9 or active_rms <= 1e-9:
            return 1.0
        return float(np.clip(reference_rms / active_rms, 0.50, 2.0))

    def close(self) -> None:
        self._playing = False
        self._closed = True
        if self._stream is not None:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _open_stream(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is unavailable")
        last_error: Exception | None = None
        for channels in (1, 2):
            try:
                stream = sd.OutputStream(
                    samplerate=self.sample_rate,
                    channels=channels,
                    dtype="float32",
                    latency="low",
                    blocksize=512,
                    callback=self._audio_callback,
                )
                self._output_channels = channels
                self._stream = stream
                return
            except Exception as exc:  # pragma: no cover - device dependent.
                last_error = exc
        raise RuntimeError(f"Could not open a PortAudio output stream: {last_error}")

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time_info: object, _status: object) -> None:
        outdata.fill(0.0)
        buffer = self._active_buffer
        if not self._playing or buffer is None or buffer.size == 0:
            return

        start = float(self._position_frames)
        rate = float(self._rate)
        available = max(0, int(math.ceil((buffer.size - start) / rate)))
        count = min(int(frames), available)
        if count <= 0:
            self._playing = False
            return

        if abs(rate - 1.0) < 1e-9 and start.is_integer():
            first = int(start)
            samples = buffer[first:first + count].astype(np.float32) / 32768.0
        else:
            positions = start + np.arange(count, dtype=np.float64) * rate
            lower = np.floor(positions).astype(np.int64)
            upper = np.minimum(lower + 1, buffer.size - 1)
            fraction = positions - lower
            samples = (
                buffer[lower].astype(np.float32) * (1.0 - fraction)
                + buffer[upper].astype(np.float32) * fraction
            ) / 32768.0

        samples = np.clip(samples * self._volume * self.gain_for(), -1.0, 1.0)
        outdata[:count, 0] = samples
        if self._output_channels > 1:
            outdata[:count, 1:] = samples[:, None]
        self._position_frames = start + count * rate
        if self._position_frames >= buffer.size:
            self._position_frames = float(buffer.size)
            self._playing = False

    def _decode(self, path: Path) -> np.ndarray:
        audio, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1, dtype=np.float32)
        if int(source_rate) != self.sample_rate and mono.size:
            divisor = math.gcd(int(source_rate), self.sample_rate)
            mono = resample_poly(
                mono,
                self.sample_rate // divisor,
                int(source_rate) // divisor,
            ).astype(np.float32, copy=False)
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        if peak > 1.0:
            mono = mono / peak
        return np.ascontiguousarray(np.clip(mono, -1.0, 1.0) * 32767.0, dtype=np.int16)

    def _store(self, key: str, future: Future[np.ndarray]) -> None:
        self._futures.pop(key, None)
        try:
            buffer = future.result()
            self._buffers[key] = buffer
            self._active_rms[key] = self._robust_active_rms(buffer)
        except Exception as exc:
            self._errors[key] = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _key(path: Path | str) -> str:
        try:
            return str(Path(path).resolve())
        except OSError:
            return str(Path(path))

    @staticmethod
    def _robust_active_rms(buffer: np.ndarray) -> float:
        if buffer.size == 0:
            return 0.0
        samples = buffer.astype(np.float32) / 32768.0
        magnitude = np.abs(samples)
        gate = max(0.005, float(np.quantile(magnitude, 0.60)) * 0.50)
        active = samples[magnitude >= gate]
        if active.size < 64:
            active = samples
        return float(np.sqrt(np.mean(np.square(active), dtype=np.float64)))
