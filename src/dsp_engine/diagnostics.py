from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _sample_indices(length: int, max_points: int) -> np.ndarray:
    if length <= max_points:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, max_points, dtype=np.int64)


def compact_diagnostics(
    diagnostics: dict[str, np.ndarray],
    *,
    max_track_points: int = 12_000,
    max_waveform_points: int = 100_000,
) -> dict[str, np.ndarray]:
    """Bound saved diagnostics while preserving the complete recording time span."""

    result: dict[str, np.ndarray] = {}
    paired_time = {
        "fault_before_clipping_waveform": "fault_before_clipping_time_s",
        "fault_before_clipping_mask": "fault_before_clipping_time_s",
        "fault_after_clipping_waveform": "fault_after_clipping_time_s",
        "fault_after_clipping_mask": "fault_after_clipping_time_s",
    }
    waveform_keys = {
        "hum_estimated_waveform",
        *paired_time,
    }
    cached_indices: dict[tuple[int, int], np.ndarray] = {}
    for key, raw in diagnostics.items():
        if key in result:
            continue
        value = np.asarray(raw)
        if value.ndim == 0 or value.size <= 1:
            result[key] = value.astype(np.float32, copy=False)
            continue
        if key in {"original_audio", "enhanced_audio", "enhanced_measurement_audio"}:
            continue
        limit = max_waveform_points if key in waveform_keys else max_track_points
        if value.ndim == 1 and value.size > limit:
            cache_key = (value.size, limit)
            idx = cached_indices.setdefault(
                cache_key, _sample_indices(value.size, limit)
            )
            result[key] = value[idx].astype(np.float32, copy=False)
            time_key = paired_time.get(key)
            if time_key and time_key in diagnostics:
                result[time_key] = np.asarray(diagnostics[time_key])[idx].astype(
                    np.float32, copy=False
                )
        elif value.ndim == 2 and value.shape[-1] > limit:
            idx = _sample_indices(value.shape[-1], limit)
            result[key] = value[..., idx].astype(np.float32, copy=False)
        elif key not in result:
            result[key] = value.astype(np.float32, copy=False)
    return result


class LazyDiagnostics(Mapping[str, np.ndarray]):
    """Read arrays from a compressed NPZ only when a plot requests them."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._archive = np.load(self.path, allow_pickle=False)
        self._keys = tuple(self._archive.files)
        self._cache: dict[str, np.ndarray] = {}

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._cache:
            self._cache[key] = np.asarray(self._archive[key])
        return self._cache[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default

    @property
    def loaded_bytes(self) -> int:
        return sum(value.nbytes for value in self._cache.values())

    def close(self) -> None:
        self._archive.close()
        self._cache.clear()
