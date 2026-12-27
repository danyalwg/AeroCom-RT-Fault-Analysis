from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, load_config


RUN_PATTERN = re.compile(r"^(\d{3})_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_run$")


@dataclass(frozen=True)
class RunContext:
    """Paths for one numbered application execution."""

    root: Path
    logs_dir: Path
    metadata_dir: Path
    audio_dir: Path
    healthy_clips_dir: Path
    faults_dir: Path
    features_dir: Path
    spectrograms_dir: Path
    models_dir: Path
    plots_dir: Path
    reports_dir: Path
    exports_dir: Path
    log_file: Path


def get_next_run_number(runs_path: Path) -> int:
    """Inspect the runs folder and return the next numeric run id."""
    if not runs_path.exists():
        return 1
    highest = 0
    for child in runs_path.iterdir():
        if not child.is_dir():
            continue
        match = RUN_PATTERN.match(child.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def create_run_context(config: AppConfig) -> RunContext:
    """Create a numbered date-time stamped run folder with startup subfolders only."""
    config.runs_path.mkdir(parents=True, exist_ok=True)
    run_number = get_next_run_number(config.runs_path)

    while True:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        root = config.runs_path / f"{run_number:03d}_{timestamp}_run"
        try:
            root.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            run_number += 1

    logs_dir = root / "logs"
    metadata_dir = root / "metadata"
    audio_dir = root / "audio"
    healthy_clips_dir = audio_dir / "clips" / "healthy"
    faults_dir = audio_dir / "faults"
    features_dir = root / "features"
    spectrograms_dir = features_dir / "spectrograms"
    models_dir = root / "models"
    plots_dir = root / "plots"
    reports_dir = root / "reports"
    exports_dir = root / "exports"

    for folder in (logs_dir, metadata_dir):
        folder.mkdir(parents=True, exist_ok=True)

    return RunContext(
        root=root,
        logs_dir=logs_dir,
        metadata_dir=metadata_dir,
        audio_dir=audio_dir,
        healthy_clips_dir=healthy_clips_dir,
        faults_dir=faults_dir,
        features_dir=features_dir,
        spectrograms_dir=spectrograms_dir,
        models_dir=models_dir,
        plots_dir=plots_dir,
        reports_dir=reports_dir,
        exports_dir=exports_dir,
        log_file=logs_dir / "run.log",
    )


def setup_logging(run: RunContext, level: int = logging.INFO, console: bool = True) -> None:
    """Configure file logging and optional console logging for the current run."""
    run.logs_dir.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    file_handler = logging.FileHandler(run.log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)


def _resolve_run_output(run: RunContext, relative_path: str | Path) -> Path:
    requested = Path(relative_path)
    path = requested if requested.is_absolute() else run.root / requested
    root = run.root.resolve(strict=False)
    resolved = path.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Output path escapes run folder: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def ensure_run_directory(run: RunContext, relative_path: str | Path) -> Path:
    """Create and return a validated directory inside the current run folder."""
    requested = Path(relative_path)
    path = requested if requested.is_absolute() else run.root / requested
    root = run.root.resolve(strict=False)
    resolved = path.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Output directory escapes run folder: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(run: RunContext, data: Any, relative_path: str | Path) -> Path:
    """Save JSON data inside the current run folder."""
    path = _resolve_run_output(run, relative_path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    return path


def save_text(run: RunContext, text: str, relative_path: str | Path) -> Path:
    """Save a text report inside the current run folder."""
    path = _resolve_run_output(run, relative_path)
    path.write_text(text, encoding="utf-8")
    return path


def save_csv(
    run: RunContext,
    rows: Iterable[dict[str, Any]],
    relative_path: str | Path,
    fieldnames: list[str] | None = None,
) -> Path:
    """Save CSV rows inside the current run folder."""
    path = _resolve_run_output(run, relative_path)
    row_list = list(rows)
    if fieldnames is None:
        fieldnames = sorted({key for row in row_list for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in row_list:
            writer.writerow(row)
    return path


if __name__ == "__main__":
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    save_json(run, config.to_serializable_dict(), "metadata/config.json")
    print(f"Created test run: {run.root}")
