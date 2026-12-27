from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.dsp_engine.config import AppConfig
from src.dsp_engine.pipeline import EnhancementRequest


LABEL_ALIASES = {
    "bandwidth": "band_limited",
    "band-limited": "band_limited",
    "bandlimited": "band_limited",
    "clip": "clipping",
    "clipped": "clipping",
    "drift": "frequency_drift",
    "frequency-drift": "frequency_drift",
    "fade": "fading",
    "noise": "noise",
    "hum": "hum",
    "hum_interference": "hum",
    "healthy": "healthy",
    "clean": "healthy",
}


def normalize_label(value: Any) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    return LABEL_ALIASES.get(text, text)


def discover_audio(
    input_path: str | Path, extensions: tuple[str, ...], *, recursive: bool = True
) -> list[Path]:
    source = Path(input_path).resolve()
    if source.is_file():
        return [source] if source.suffix.lower() in extensions else []
    if not source.is_dir():
        raise FileNotFoundError(source)
    iterator = source.rglob("*") if recursive else source.glob("*")
    return sorted(
        (
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in extensions
        ),
        key=lambda p: str(p).lower(),
    )


def load_label_table(path: str | Path | None) -> dict[str, str]:
    """Read flexible file/label CSV or JSON exports from another classifier."""

    if not path:
        return {}
    source = Path(path)
    if source.is_dir():
        candidates = (
            source / "reports" / "all_results.csv",
            source / "reports" / "all_results.json",
            source / "all_results.csv",
            source / "all_results.json",
        )
        source = next(
            (candidate for candidate in candidates if candidate.is_file()), source
        )
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return {
                str(key).lower(): normalize_label(value)
                for key, value in payload.items()
            }
        rows = payload if isinstance(payload, list) else []
    else:
        with source.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    table: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = next(
            (
                row.get(key)
                for key in ("file", "filename", "path", "source", "audio", "name")
                if row.get(key)
            ),
            None,
        )
        label = next(
            (
                row.get(key)
                for key in (
                    "label",
                    "prediction",
                    "predicted_label",
                    "primary_fault",
                    "class",
                    "fault",
                    "category",
                    "folder",
                )
                if row.get(key)
            ),
            None,
        )
        if name is not None and label is not None:
            table[str(name).replace("\\", "/").lower()] = normalize_label(label)
    return table


def _lookup_label(table: dict[str, str], source: Path, root: Path) -> str | None:
    if not table:
        return None
    keys = [
        source.name.lower(),
        source.stem.lower(),
        str(source).replace("\\", "/").lower(),
    ]
    try:
        keys.append(source.relative_to(root).as_posix().lower())
    except ValueError:
        pass
    for key in keys:
        if key in table:
            return table[key]
    return None


def _supported_labels(result: dict[str, Any]) -> list[str]:
    before = result.get("fault_evidence", {}).get("before", {})
    labels = [
        name
        for name in ("clipping", "band_limited", "fading", "frequency_drift")
        if before.get(name, {}).get("supported")
    ]
    analysis = result.get("analysis", {}).get("before", {})
    if analysis.get("hum", {}).get("detected"):
        labels.append("hum")
    if analysis.get("noise_assessment") in {"moderate", "high"}:
        labels.append("noise")
    if not labels:
        labels.append("healthy")
    return labels


def _quality_value(metrics: dict[str, Any], group: str, key: str) -> float | None:
    item = metrics.get(group, {}) if isinstance(metrics, dict) else {}
    value = item.get("values", {}).get(key) if item.get("available") else None
    return float(value) if isinstance(value, (int, float)) else None


def _quality_delta(
    before: dict[str, Any], after: dict[str, Any], group: str, key: str
) -> float | None:
    left = _quality_value(before, group, key)
    right = _quality_value(after, group, key)
    return None if left is None or right is None else right - left


def _extract_json(stdout: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for index, character in enumerate(stdout):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(stdout[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and not stdout[index + end :].strip():
            return value
    raise ValueError("Enhancement subprocess did not return a JSON result.")


def _run_isolated(
    config: AppConfig, source: Path, request: EnhancementRequest
) -> dict[str, Any]:
    """Run one file in a child process so large DSP/model state cannot accumulate."""

    command = [
        sys.executable,
        str(config.project_root / "main.py"),
        "enhance",
        str(source),
        "--noise-method",
        request.noise_method if request.noise_reduction else "off",
        "--noise-strength",
        str(request.noise_strength),
        "--spectral-floor",
        str(request.spectral_floor_db),
        "--hum-mode",
        request.hum_mode if request.hum_reduction else "off",
        "--device",
        request.compute_device,
    ]
    if not request.enable_nisqa:
        command.append("--no-nisqa")
    if not request.enable_dnsmos:
        command.append("--no-dnsmos")
    if request.export_plots:
        command.append("--export-plots")
    completed = subprocess.run(
        command,
        cwd=config.project_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode:
        detail = "\n".join(completed.stderr.splitlines()[-20:])
        raise RuntimeError(
            f"Enhancement subprocess exited {completed.returncode}:\n{detail}"
        )
    return _extract_json(completed.stdout)


def run_batch(
    config: AppConfig,
    input_path: str | Path,
    output_dir: str | Path,
    request_template: EnhancementRequest,
    *,
    recursive: bool = True,
    limit: int | None = None,
    ai_results: str | Path | None = None,
    ground_truth: str | Path | None = None,
    progress: Callable[[int, int, Path, str], None] | None = None,
) -> dict[str, Any]:
    files = discover_audio(
        input_path, config.audio.supported_extensions, recursive=recursive
    )
    if limit is not None:
        files = files[: max(0, int(limit))]
    if not files:
        raise ValueError("No supported audio files were found.")
    root = (
        Path(input_path).resolve()
        if Path(input_path).is_dir()
        else Path(input_path).resolve().parent
    )
    ai_table = load_label_table(ai_results)
    truth_table = load_label_table(ground_truth)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for index, source in enumerate(files, start=1):
        if progress:
            progress(index, len(files), source, "starting")
        try:
            request = EnhancementRequest(
                **{**asdict(request_template), "source_audio_path": str(source)}
            )
            result = _run_isolated(config, source, request)
            labels = _supported_labels(result)
            ai_label = _lookup_label(ai_table, source, root)
            truth_label = _lookup_label(truth_table, source, root)
            acceptance = result.get("enhancement", {}).get("acceptance", {})
            before_quality = result.get("quality", {}).get("before", {})
            candidate_quality = acceptance.get(
                "candidate_quality", result.get("quality", {}).get("after", {})
            )
            diagnostics_path = Path(str(result.get("diagnostics_path", "")))
            row: dict[str, Any] = {
                "source": str(source),
                "run_id": result.get("run_id"),
                "duration_seconds": result.get("audio", {})
                .get("original", {})
                .get("duration_seconds"),
                "disposition": acceptance.get("status"),
                "disposition_reason": acceptance.get("reason"),
                "hum_applied": bool(
                    result.get("enhancement", {}).get("hum", {}).get("applied")
                ),
                "noise_applied": bool(
                    result.get("enhancement", {}).get("noise", {}).get("applied")
                ),
                "decoder_warning_count": result.get("input_integrity", {}).get(
                    "warning_count", 0
                ),
                "diagnostics_mb": diagnostics_path.stat().st_size / (1024 * 1024)
                if diagnostics_path.is_file()
                else None,
                "candidate_nisqa_delta": _quality_delta(
                    before_quality, candidate_quality, "nisqa", "mos"
                ),
                "candidate_dnsmos_signal_delta": _quality_delta(
                    before_quality, candidate_quality, "dnsmos", "mos_signal"
                ),
                "candidate_dnsmos_overall_delta": _quality_delta(
                    before_quality, candidate_quality, "dnsmos", "mos_overall"
                ),
                "aerocom_labels": ";".join(labels),
                "ai_label": ai_label,
                "ai_agrees": None if ai_label is None else ai_label in labels,
                "ground_truth": truth_label,
                "ground_truth_hit": None
                if truth_label is None
                else truth_label in labels,
                "report_path": result.get("report_path"),
            }
            for label in (
                "clipping",
                "band_limited",
                "fading",
                "frequency_drift",
                "hum",
                "noise",
                "healthy",
            ):
                row[label] = label in labels
            rows.append(row)
            if progress:
                progress(index, len(files), source, "complete")
        except Exception as exc:
            errors.append(
                {"source": str(source), "error": f"{type(exc).__name__}: {exc}"}
            )
            if progress:
                progress(index, len(files), source, "failed")

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output / f"batch_{stamp}.csv"
    json_path = output / f"batch_{stamp}.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    ai_rows = [row for row in rows if row["ai_agrees"] is not None]
    truth_rows = [row for row in rows if row["ground_truth_hit"] is not None]
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_path": str(Path(input_path).resolve()),
        "files_discovered": len(files),
        "completed": len(rows),
        "failed": len(errors),
        "dispositions": {
            status: sum(row["disposition"] == status for row in rows)
            for status in ("ACCEPT", "WARN", "REVERT", "BYPASS")
        },
        "ai_comparison": {
            "matched_files": len(ai_rows),
            "agreement_rate": (
                sum(bool(row["ai_agrees"]) for row in ai_rows) / len(ai_rows)
            )
            if ai_rows
            else None,
            "note": "Agreement is not accuracy unless the external AI labels are validated ground truth.",
        },
        "ground_truth_evaluation": {
            "matched_files": len(truth_rows),
            "file_level_hit_rate": (
                sum(bool(row["ground_truth_hit"]) for row in truth_rows)
                / len(truth_rows)
            )
            if truth_rows
            else None,
            "note": "A hit means the expected label appears in AeroCom's multi-label evidence set.",
        },
        "rows": rows,
        "errors": errors,
        "csv_path": str(csv_path) if rows else None,
        "json_path": str(json_path),
    }
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary

