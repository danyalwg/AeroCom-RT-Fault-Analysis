from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.audio_processing import activity_trim_audio


@dataclass
class ActivityMap:
    intervals: list[tuple[float, float]] = field(default_factory=list)

    @property
    def speech_duration(self) -> float:
        return sum(max(0.0, end - start) for start, end in self.intervals)

    def speech_to_full(self, seconds: float) -> float:
        remaining = max(0.0, float(seconds))
        for index, (start, end) in enumerate(self.intervals):
            length = max(0.0, end - start)
            is_last = index == len(self.intervals) - 1
            if remaining < length or (is_last and remaining <= length):
                return start + remaining
            remaining -= length
        return self.intervals[-1][1] if self.intervals else 0.0

    def full_to_speech(self, seconds: float) -> float:
        target = max(0.0, float(seconds))
        elapsed = 0.0
        for start, end in self.intervals:
            if target < start:
                return elapsed
            if target <= end:
                return elapsed + target - start
            elapsed += max(0.0, end - start)
        return elapsed


@dataclass
class AudioVariant:
    key: str
    label: str
    path: str
    parent_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class AudioSession:
    """One recording lineage shared by selection, fault injection, enhancement and playback."""

    def __init__(self) -> None:
        self.variants: dict[str, AudioVariant] = {}
        self.active_key: str | None = None
        self.activity_map = ActivityMap()

    def clear(self) -> None:
        self.variants.clear()
        self.active_key = None
        self.activity_map = ActivityMap()

    def next_key(self, kind: str) -> str:
        """Return a stable session key without overwriting an earlier version."""

        base = str(kind or "variant").strip().lower().replace(" ", "_")
        if base not in self.variants:
            return base
        index = 2
        while f"{base}_{index:02d}" in self.variants:
            index += 1
        return f"{base}_{index:02d}"

    def register(
        self,
        key: str,
        label: str,
        path: Path,
        *,
        parent_key: str | None = None,
        metadata: dict[str, Any] | None = None,
        activate: bool = True,
        preserve_key: bool = False,
    ) -> AudioVariant:
        requested_key = str(key)
        variant_key = requested_key if preserve_key else self.next_key(requested_key)
        if parent_key is not None and parent_key not in self.variants:
            raise ValueError(f"Unknown parent audio variant: {parent_key}")
        if parent_key == variant_key:
            raise ValueError("An audio variant cannot be its own parent")
        details = dict(metadata or {})
        details.setdefault("kind", requested_key.split("_", 1)[0])
        details.setdefault("source_name", path.name)
        if not details.get("content_hash"):
            details["content_hash"] = compute_file_digest(path)
        if details.get("kind") == "original":
            details.setdefault("baseline_status", "unverified")
        variant = AudioVariant(
            key=variant_key,
            label=label,
            path=str(path.resolve()),
            parent_key=parent_key,
            metadata=details,
        )
        self.variants[variant_key] = variant
        if activate:
            self.active_key = variant_key
        if details.get("kind") == "original" or not self.activity_map.intervals:
            try:
                self.activity_map = detect_activity_map(path)
            except Exception:
                try:
                    info = sf.info(path)
                    self.activity_map = ActivityMap([(0.0, float(info.duration))])
                except Exception:
                    self.activity_map = ActivityMap()
        return variant

    def latest_key(self, kind: str) -> str | None:
        target = str(kind).strip().lower()
        for key, variant in reversed(list(self.variants.items())):
            if str(variant.metadata.get("kind", "")).lower() == target:
                return key
        return None

    def root_key(self, key: str | None = None) -> str | None:
        current = key or self.active_key
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            variant = self.variants.get(current)
            if variant is None or not variant.parent_key:
                return current if variant is not None else None
            current = variant.parent_key
        return None

    def lineage(self, key: str | None = None) -> list[str]:
        current = key or self.active_key
        chain: list[str] = []
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            variant = self.variants.get(current)
            if variant is None:
                break
            chain.append(current)
            current = variant.parent_key
        return list(reversed(chain))

    def journey_triplet(self) -> tuple[str, str, str] | None:
        """Return the newest real Original -> Faulted -> Enhanced chain, if present."""

        for enhanced_key, enhanced in reversed(list(self.variants.items())):
            if str(enhanced.metadata.get("kind", "")).lower() != "enhanced":
                continue
            faulted_key = enhanced.parent_key
            faulted = self.variants.get(faulted_key or "")
            if faulted is None or str(faulted.metadata.get("kind", "")).lower() != "faulted":
                continue
            original_key = self.root_key(faulted_key)
            original = self.variants.get(original_key or "")
            if original is None or str(original.metadata.get("kind", "")).lower() != "original":
                continue
            return str(original_key), str(faulted_key), str(enhanced_key)
        return None

    def active(self) -> AudioVariant | None:
        return self.variants.get(self.active_key or "")

    def activate(self, key: str) -> AudioVariant:
        """Select an existing variant without rebuilding the session lineage."""

        if key not in self.variants:
            raise ValueError(f"Unknown audio variant: {key}")
        self.active_key = key
        return self.variants[key]

    def key_for_path(self, path: Path) -> str | None:
        """Return the newest variant that resolves to ``path``."""

        try:
            target = path.resolve()
        except OSError:
            return None
        for key, variant in reversed(list(self.variants.items())):
            try:
                if Path(variant.path).resolve() == target:
                    return key
            except OSError:
                continue
        return None

    def attach_analysis(self, key: str, result: dict[str, Any]) -> None:
        """Bind a completed result to the variant that was actually analyzed."""

        variant = self.variants.get(key)
        if variant is None:
            raise ValueError(f"Unknown audio variant: {key}")
        variant.metadata["analysis_result"] = result
        variant.metadata["analysis_completed_at"] = datetime.now().isoformat(timespec="seconds")
        variant.metadata["analysis_provenance"] = {
            "audio_path": str(result.get("audio_path", variant.path)),
            "checkpoint": str(result.get("checkpoint", "")),
            "report_path": str(result.get("report_path", "")),
            "method": str(result.get("fusion", {}).get("method", ""))
            if isinstance(result.get("fusion"), dict)
            else "",
        }

    def to_dict(self) -> dict[str, Any]:
        active = self.active()
        return {
            "active_key": self.active_key,
            "root_key": self.root_key(),
            "active_lineage": self.lineage(),
            "active_path": active.path if active else "",
            "variants": {key: asdict(value) for key, value in self.variants.items()},
            "activity_intervals": self.activity_map.intervals,
            "speech_duration": self.activity_map.speech_duration,
            "journey_triplet": list(self.journey_triplet() or ()),
        }


def detect_activity_map(path: Path, *, frame_ms: float = 30.0, hangover_ms: float = 180.0) -> ActivityMap:
    """Build the silence-skipping map with the app's robust activity pipeline.

    A simple floor multiplier fails on radio recordings with stationary noise or
    hum because the elevated floor can sit above speech. ``activity_trim_audio``
    includes smoothing and an optional local Silero VAD fallback for that case.
    """

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    duration = mono.size / float(sample_rate) if sample_rate else 0.0
    if duration <= 0.0:
        return ActivityMap()

    _active_audio, report = activity_trim_audio(
        mono,
        int(sample_rate),
        frame_seconds=max(0.02, float(frame_ms) / 1000.0),
        hop_seconds=max(0.01, float(frame_ms) / 2000.0),
        padding_seconds=max(0.0, float(hangover_ms) / 1000.0),
        min_active_seconds=min(0.75, max(0.25, duration * 0.02)),
    )
    intervals: list[tuple[float, float]] = []
    for region in report.get("regions", []):
        if not isinstance(region, dict):
            continue
        start = max(0.0, float(region.get("start_seconds", 0.0) or 0.0))
        end = min(duration, float(region.get("end_seconds", 0.0) or 0.0))
        if end > start:
            intervals.append((start, end))

    active_duration = sum(end - start for start, end in intervals)
    minimum_credible_duration = min(0.75, max(0.25, duration * 0.02))
    estimate_available = bool(report.get("activity_estimate_available", False))
    if not estimate_available or active_duration < minimum_credible_duration:
        return ActivityMap([(0.0, duration)])
    return ActivityMap(intervals)


def compute_file_digest(path: Path) -> str:
    """Return a full content digest. Callers should run this off the GUI thread."""

    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def enhancement_output_is_usable(result: dict[str, Any], path: Path) -> bool:
    """Return whether an enhancement run produced a valid final-output artifact.

    ``BYPASS`` is an accepted automatic-search outcome: the quality controller
    deliberately selected the unchanged reference.  It is still a completed
    output that can be played and analyzed, even though no processing was
    applied to the waveform.
    """

    if not path.is_file():
        return False
    enhancement = result.get("enhancement", {})
    acceptance = enhancement.get("acceptance", {}) if isinstance(enhancement, dict) else {}
    if not isinstance(acceptance, dict):
        return False
    status = str(acceptance.get("status", "")).upper()
    accepted = acceptance.get("accepted")
    if accepted is None:
        accepted = status in {"ACCEPT", "WARN", "BYPASS"}
    reverted = bool(acceptance.get("reverted", False)) or status == "REVERT"
    return bool(accepted) and not reverted and status in {"ACCEPT", "WARN", "BYPASS"}


_file_digest = compute_file_digest
