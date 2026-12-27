from __future__ import annotations

import json
from pathlib import Path
from typing import Any


FAULT_METADATA_CHUNK_ID = b"aflt"


def write_wav_fault_metadata(audio_path: Path, metadata: dict[str, Any]) -> None:
    """Append project fault metadata as a private RIFF chunk without changing audio samples."""
    path = Path(audio_path)
    payload = json.dumps(metadata, separators=(",", ":"), default=str).encode("utf-8")
    with path.open("r+b") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return
        handle.seek(0, 2)
        handle.write(FAULT_METADATA_CHUNK_ID)
        handle.write(len(payload).to_bytes(4, "little", signed=False))
        handle.write(payload)
        if len(payload) % 2:
            handle.write(b"\x00")
        file_size = handle.tell()
        handle.seek(4)
        handle.write((file_size - 8).to_bytes(4, "little", signed=False))


def read_wav_fault_metadata(audio_path: Path) -> dict[str, Any] | None:
    """Read project fault metadata from a private RIFF chunk if present."""
    path = Path(audio_path)
    try:
        with path.open("rb") as handle:
            header = handle.read(12)
            if len(header) != 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return None
            metadata: dict[str, Any] | None = None
            while True:
                chunk_header = handle.read(8)
                if len(chunk_header) < 8:
                    return metadata
                chunk_id = chunk_header[:4]
                chunk_size = int.from_bytes(chunk_header[4:8], "little", signed=False)
                payload = handle.read(chunk_size)
                if chunk_size % 2:
                    handle.seek(1, 1)
                if chunk_id == FAULT_METADATA_CHUNK_ID:
                    try:
                        decoded = json.loads(payload.decode("utf-8"))
                    except Exception:
                        continue
                    if isinstance(decoded, dict):
                        metadata = decoded
    except OSError:
        return None
