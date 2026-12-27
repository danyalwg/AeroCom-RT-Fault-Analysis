from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


RUN_RE = re.compile(r"^(\d{4})_")


@dataclass(frozen=True)
class RunContext:
    root: Path

    @property
    def audio_dir(self) -> Path:
        path = self.root / "audio"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def plots_dir(self) -> Path:
        path = self.root / "plots"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def reports_dir(self) -> Path:
        path = self.root / "reports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def logs_dir(self) -> Path:
        path = self.root / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path


def create_run_context(runs_path: Path, kind: str = "enhancement") -> RunContext:
    runs_path.mkdir(parents=True, exist_ok=True)
    numbers: list[int] = []
    for item in runs_path.iterdir():
        if not item.is_dir():
            continue
        match = RUN_RE.match(item.name)
        if match:
            numbers.append(int(match.group(1)))
    number = max(numbers, default=0) + 1
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_kind = "analysis" if str(kind).strip().lower() == "analysis" else "enhancement"
    for _ in range(1000):
        root = runs_path / f"{number:04d}_{stamp}_{safe_kind}"
        try:
            root.mkdir(parents=True, exist_ok=False)
            return RunContext(root=root)
        except FileExistsError:
            number += 1
    raise RuntimeError("Could not allocate a unique run directory.")


def setup_logging(run: RunContext) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    file_path = run.logs_dir / "application.log"
    for handler in list(root_logger.handlers):
        if isinstance(handler, logging.FileHandler) and getattr(
            handler, "_aerocom_run_handler", False
        ):
            root_logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler._aerocom_run_handler = True  # type: ignore[attr-defined]
    root_logger.addHandler(file_handler)


def ensure_run_path(run: RunContext, path: Path) -> Path:
    resolved_root = run.root.resolve()
    resolved = path.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(f"Refusing to write outside run directory: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def save_json(run: RunContext, path: Path, payload: dict[str, Any]) -> Path:
    target = ensure_run_path(run, path)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return target


def artifact_reference(run: RunContext, path: str | Path) -> str:
    """Return a portable POSIX-style path relative to the run directory."""

    target = Path(path).resolve()
    return target.relative_to(run.root.resolve()).as_posix()


def resolve_run_artifact(run: RunContext, value: str | Path | None) -> Path:
    """Resolve current relative paths and repair stale absolute paths after moves."""

    if value is None or not str(value).strip():
        return run.root / "__missing__"
    raw = Path(str(value))
    if raw.is_file():
        return raw.resolve()
    if not raw.is_absolute():
        return (run.root / raw).resolve()
    # Legacy reports embedded absolute paths. Recover the stable artifact suffix.
    parts = list(raw.parts)
    for marker in ("audio", "reports", "plots", "logs"):
        if marker in parts:
            repaired = run.root.joinpath(*parts[parts.index(marker) :]).resolve()
            if repaired.exists():
                return repaired
    return raw


def resolve_result_artifacts(data: dict[str, Any], run: RunContext) -> dict[str, Any]:
    """Return an in-memory result with run artifacts resolved to current paths."""

    resolved = deepcopy(data)
    for key in ("diagnostics_path", "report_path"):
        if resolved.get(key):
            resolved[key] = str(resolve_run_artifact(run, resolved[key]))
    audio = resolved.get("audio", {})
    if isinstance(audio, dict):
        for item in audio.values():
            if isinstance(item, dict) and item.get("path"):
                candidate = resolve_run_artifact(run, item["path"])
                if candidate.exists():
                    item["path"] = str(candidate)
    for reference_key in ("reference_evaluation", "automatic_reference_validation"):
        reference = resolved.get(reference_key, {})
        if not isinstance(reference, dict):
            continue
        plots = reference.get("plots", [])
        if isinstance(plots, list):
            reference["plots"] = [
                str(resolve_run_artifact(run, value)) for value in plots
            ]
        artifacts = reference.get("artifacts", {})
        if isinstance(artifacts, dict):
            for name, value in tuple(artifacts.items()):
                artifacts[name] = str(resolve_run_artifact(run, value))
        methods = reference.get("enhancement", {}).get("method_comparison", [])
        if isinstance(methods, list):
            for method in methods:
                if isinstance(method, dict) and method.get("stft_plot"):
                    method["stft_plot"] = str(
                        resolve_run_artifact(run, method["stft_plot"])
                    )
    resolved["run_root"] = str(run.root.resolve())
    return resolved


def list_completed_runs(runs_path: Path, limit: int = 100) -> list[dict[str, Any]]:
    """Return recent run metadata without loading diagnostic arrays."""
    if not runs_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for root in runs_path.iterdir():
        if not root.is_dir():
            continue
        reports = root / "reports"
        candidates = (
            sorted(
                reports.glob("*_result.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if reports.exists()
            else []
        )
        if not candidates:
            continue
        path = candidates[0]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append(
            {
                "run_id": data.get("run_id", root.name),
                "created_at": data.get("created_at"),
                "source_audio_path": data.get("source_audio_path"),
                "healthy_status": data.get("fault_evidence", {})
                .get("healthy", {})
                .get("status"),
                "disposition": data.get("enhancement", {})
                .get("acceptance", {})
                .get("status"),
                "report_path": str(path),
                "run_root": str(root),
            }
        )
    rows.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return rows[: max(1, int(limit))]


def load_run_result(report_path: str | Path) -> tuple[dict[str, Any], RunContext]:
    path = Path(report_path)
    if not path.exists():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    run = RunContext(root=root)
    return resolve_result_artifacts(data, run), run


def migrate_run_report(
    report_path: str | Path, *, dry_run: bool = False
) -> dict[str, Any]:
    """Convert recoverable legacy absolute artifact paths to portable references."""

    path = Path(report_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    run = RunContext(path.parent.parent)
    data = json.loads(path.read_text(encoding="utf-8"))
    changes: list[dict[str, str]] = []

    def convert(container: dict[str, Any], key: str, field: str) -> None:
        value = container.get(key)
        if not isinstance(value, str) or not value:
            return
        resolved = resolve_run_artifact(run, value)
        if not resolved.exists():
            return
        resolved_root = run.root.resolve()
        if resolved != resolved_root and resolved_root not in resolved.parents:
            return
        portable = artifact_reference(run, resolved)
        if value != portable:
            changes.append({"field": field, "before": value, "after": portable})
            container[key] = portable

    for top_key in ("diagnostics_path", "report_path"):
        convert(data, top_key, top_key)
    audio = data.get("audio", {})
    if isinstance(audio, dict):
        for name, item in audio.items():
            if name != "source_native" and isinstance(item, dict):
                convert(item, "path", f"audio.{name}.path")
    if changes and not dry_run:
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return {
        "report": str(path),
        "changed": len(changes),
        "dry_run": dry_run,
        "changes": changes,
    }


def migrate_all_run_reports(
    runs_path: str | Path, *, dry_run: bool = False
) -> dict[str, Any]:
    root = Path(runs_path)
    reports = sorted(root.glob("*/reports/*_result.json")) if root.exists() else []
    results = [migrate_run_report(path, dry_run=dry_run) for path in reports]
    return {
        "reports_scanned": len(results),
        "reports_changed": sum(bool(item["changed"]) for item in results),
        "fields_changed": sum(int(item["changed"]) for item in results),
        "dry_run": dry_run,
        "results": [item for item in results if item["changed"]],
    }


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="List AeroCom completed runs.")
    parser.add_argument(
        "runs_path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "runs",
    )
    args = parser.parse_args()
    print(json.dumps(list_completed_runs(args.runs_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
