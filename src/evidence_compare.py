from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from src.dsp_engine.presenter import build_view_model
from src.dsp_engine.run_manager import load_run_result
from src.fusion import evidence_weighted_composition


def _result_artifact_path(result: dict[str, Any], value: object) -> Path:
    """Resolve run-relative plot references emitted by the DSP pipeline."""

    raw_text = str(value or "").strip()
    if not raw_text:
        return Path("__missing_artifact__")
    raw = Path(raw_text)
    if raw.is_absolute():
        return raw
    if raw.is_file():
        return raw.resolve()
    run_root = str(result.get("run_root", "")).strip()
    if run_root:
        candidate = (Path(run_root) / raw).resolve()
        if candidate.is_file():
            return candidate
    return raw


def build_high_level_comparison(
    baseline_prediction: dict[str, Any],
    comparison_prediction: dict[str, Any],
    baseline_dsp: dict[str, Any] | None = None,
    comparison_dsp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a direction-aware A/B summary without rewriting source evidence.

    Every assessment names its source quantity and direction. A conclusion is
    positive only when no material regression contradicts the improvements.
    """

    baseline_fusion = _mapping(baseline_prediction.get("fusion"))
    comparison_fusion = _mapping(comparison_prediction.get("fusion"))
    baseline_dsp = _mapping(baseline_dsp or baseline_prediction.get("dsp_analysis"))
    comparison_dsp = _mapping(comparison_dsp or comparison_prediction.get("dsp_analysis"))
    metrics: list[dict[str, Any]] = []

    def add_metric(
        key: str,
        label: str,
        before: float | None,
        after: float | None,
        *,
        direction: str,
        material_delta: float,
        unit: str,
        domain: str,
    ) -> None:
        state = "unavailable"
        delta = None
        relative_delta = None
        if before is not None and after is not None:
            delta = after - before
            if abs(before) > 1e-9:
                relative_delta = delta / abs(before)
            if abs(delta) < material_delta:
                state = "stable"
            elif (direction == "lower" and delta < 0.0) or (direction == "higher" and delta > 0.0):
                state = "improved"
            else:
                state = "regressed"
        metrics.append(
            {
                "key": key,
                "label": label,
                "before": before,
                "after": after,
                "delta": delta,
                "relative_delta": relative_delta,
                "direction": direction,
                "state": state,
                "unit": unit,
                "analysis_domain": domain,
            }
        )

    add_metric(
        "fault_burden_index",
        "Fault Burden Index",
        _number(baseline_fusion.get("fault_burden_index")),
        _number(comparison_fusion.get("fault_burden_index")),
        direction="lower",
        material_delta=0.02,
        unit="ratio",
        domain="active_speech_windows",
    )
    for fault, label in (("noise", "Noise occupancy"), ("hum_interference", "Hum occupancy"), ("clipping", "Clipping occupancy")):
        add_metric(
            f"{fault}_occupancy",
            label,
            _occupancy_value(baseline_fusion, fault),
            _occupancy_value(comparison_fusion, fault),
            direction="lower",
            material_delta=0.03,
            unit="ratio",
            domain=_occupancy_domain(comparison_fusion, fault) or _occupancy_domain(baseline_fusion, fault),
        )
    for fault, label in (("noise", "Noise physical evidence"), ("hum_interference", "Hum physical evidence")):
        add_metric(
            f"{fault}_physical_evidence",
            label,
            _dsp_support(baseline_fusion, baseline_dsp, fault),
            _dsp_support(comparison_fusion, comparison_dsp, fault),
            direction="lower",
            material_delta=0.03,
            unit="ratio",
            domain="full_recording",
        )
    add_metric(
        "estimated_snr_db",
        "Estimated SNR",
        _estimated_snr(baseline_dsp),
        _estimated_snr(comparison_dsp),
        direction="higher",
        material_delta=0.75,
        unit="dB",
        domain="full_recording",
    )
    for key, label in (("nisqa", "NISQA MOS"), ("dnsmos", "DNSMOS overall")):
        add_metric(
            key,
            label,
            _quality_score(baseline_dsp, key),
            _quality_score(comparison_dsp, key),
            direction="higher",
            material_delta=0.10,
            unit="MOS",
            domain="active_speech",
        )

    improved = [item for item in metrics if item["state"] == "improved"]
    regressed = [item for item in metrics if item["state"] == "regressed"]
    available = [item for item in metrics if item["state"] != "unavailable"]
    if improved and regressed:
        status = "mixed"
        conclusion = (
            f"Mixed result: {', '.join(item['label'] for item in improved[:2])} improved, while "
            f"{', '.join(item['label'] for item in regressed[:2])} regressed. Review both physical "
            "residuals and speech quality before accepting the comparison."
        )
    elif improved:
        status = "improved"
        conclusion = (
            f"The measured comparison favors B for {', '.join(item['label'] for item in improved[:3])}. "
            "This is an evidence-based comparison, not a guarantee of perceptual quality."
        )
    elif regressed:
        status = "regressed"
        conclusion = (
            f"The measured comparison favors A for {', '.join(item['label'] for item in regressed[:3])}; "
            "B should not be accepted without further review."
        )
    elif available:
        status = "stable"
        conclusion = "No material directional change was measured across the available comparison metrics."
    else:
        status = "insufficient"
        conclusion = "Insufficient comparable evidence is available to interpret this A/B result."
    return {
        "status": status,
        "conclusion": conclusion,
        "metrics": metrics,
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "available_count": len(available),
    }


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _occupancy_value(fusion: dict[str, Any], fault: str) -> float | None:
    item = _mapping(_mapping(fusion.get("temporal_occupancy")).get(fault))
    return _number(item.get("value"))


def _occupancy_domain(fusion: dict[str, Any], fault: str) -> str:
    item = _mapping(_mapping(fusion.get("temporal_occupancy")).get(fault))
    return str(item.get("analysis_domain", "")).replace("_", " ")


def _dsp_support(
    fusion: dict[str, Any], dsp: dict[str, Any], fault: str
) -> float | None:
    item = _mapping(_mapping(fusion.get("dsp_support")).get(fault))
    value = _number(item.get("support"))
    if value is not None:
        return value
    aliases = {"noise": "broadband_noise", "hum_interference": "hum_interference"}
    for row in _mapping(_mapping(dsp.get("fault_confidence")).get("before")).get("faults", []) or []:
        if isinstance(row, dict) and str(row.get("key")) == aliases.get(fault, fault):
            score = _number(row.get("score_percent"))
            return score / 100.0 if score is not None else None
    return None


def _estimated_snr(dsp: dict[str, Any]) -> float | None:
    analysis = _mapping(_mapping(dsp.get("analysis")).get("before"))
    value = _number(analysis.get("estimated_snr_db"))
    if value is not None:
        return value
    quality = _mapping(_mapping(dsp.get("quality")).get("before"))
    wada = _mapping(quality.get("wada_snr_db"))
    return _number(wada.get("value"))


def _quality_score(dsp: dict[str, Any], key: str) -> float | None:
    quality = _mapping(_mapping(dsp.get("quality")).get("before"))
    item = _mapping(quality.get(key))
    if not item.get("available"):
        return None
    values = _mapping(item.get("values"))
    candidates = (
        ("mos", "mos_pred", "overall_mos")
        if key == "nisqa"
        else ("mos_overall", "ovrl_mos", "overall")
    )
    for candidate in candidates:
        value = _number(values.get(candidate, item.get(candidate)))
        if value is not None:
            return value
    return None


@dataclass(frozen=True)
class EvidenceSection:
    key: str
    title: str
    metric_rows: list[dict[str, Any]]
    plots: list[dict[str, Any]]


SECTIONS: tuple[tuple[str, str], ...] = (
    ("overview", "Overview"),
    ("ai_hybrid", "AI + Fusion"),
    ("noise", "Noise"),
    ("hum", "Hum"),
    ("clipping", "Clipping"),
    ("band_limited", "Band Limited"),
    ("fading", "Fading"),
    ("frequency_drift", "Frequency Drift"),
    ("speech_quality", "Speech Quality"),
)


_CATEGORICAL_METRICS = {
    "analysis status",
    "calibrated probability",
    "data-quality warnings",
    "detected faults",
    "dominant composition class",
    "enhancement disposition",
    "fusion method",
    "hum detected",
    "hum family",
    "noise assessment",
    "primary result",
    "strongest candidate family",
    "strongest temporal occupancy",
}


def _is_categorical_metric(metric: str, left_value: str, right_value: str) -> bool:
    normalized = metric.strip().lower()
    if normalized in _CATEGORICAL_METRICS:
        return True
    if " | " in left_value or " | " in right_value:
        return True
    return normalized.endswith("temporal occupancy")


def _numeric_measurement(value: str) -> tuple[float, str] | None:
    """Parse a single displayed measurement without guessing through prose."""

    # Older reports used ``dB re FS^2/Hz``.  The exponent belongs to the unit,
    # not the measurement, so remove it before counting numeric tokens.
    normalized_value = re.sub(r"fs\^?2", "fs", value, flags=re.IGNORECASE)
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", normalized_value)
    if len(matches) != 1:
        return None
    try:
        number = float(matches[0].replace(",", ""))
    except ValueError:
        return None
    lowered = normalized_value.lower()
    units = (
        ("db re fs/hz", "dB"),
        ("db re fs^2/hz", "dB"),
        ("dbfs/hz", "dB"),
        ("db/hz", "dB/Hz"),
        ("db/khz", "dB/kHz"),
        ("events/min", "events/min"),
        ("mhz", "mHz"),
        ("hz/s", "Hz/s"),
        ("khz", "kHz"),
        ("hz", "Hz"),
        ("db", "dB"),
        ("ms", "ms"),
        ("mos", "MOS"),
        ("events", "events"),
        ("cv", "CV"),
        ("%", "pp"),
        (" s", "s"),
    )
    for token, unit in units:
        if token in lowered:
            return number, unit
    return number, ""


def build_evidence_sections(
    dsp_result: dict[str, Any] | None,
    prediction_result: dict[str, Any] | None,
) -> list[EvidenceSection]:
    dsp = dsp_result if isinstance(dsp_result, dict) else {}
    prediction = prediction_result if isinstance(prediction_result, dict) else {}
    groups: dict[str, dict[str, Any]] = {}
    if dsp:
        try:
            groups = {
                str(group.get("key")): group
                for group in build_view_model(dsp).get("groups", [])
                if isinstance(group, dict)
            }
        except Exception:
            groups = {}

    sections: list[EvidenceSection] = []
    for key, title in SECTIONS:
        if key == "overview":
            rows = _overview_rows(dsp, prediction)
            plots = _overview_plots(groups)
        elif key == "ai_hybrid":
            rows = _ai_rows(prediction)
            plots = _ai_plots(prediction)
        else:
            group = groups.get(key, {})
            rows = [dict(row) for row in group.get("rows", []) if isinstance(row, dict)]
            plots = [dict(plot) for plot in group.get("plots", []) if isinstance(plot, dict)]
            if key == "noise":
                reference = dsp.get("reference_evaluation", {})
                reference_plots = reference.get("plots", []) if isinstance(reference, dict) else []
                titles = {
                    "clean_noisy_enhanced_stft": "Clean Reference / Affected Input / Enhanced Output Spectrogram",
                    "stft_difference_from_clean": "Spectral Difference from Clean Reference",
                    "clean_noisy_enhanced_psd": "Clean Reference / Affected Input / Enhanced Output PSD",
                    "reference_residual_psd": "Reference-Difference PSD",
                }
                for value in reference_plots if isinstance(reference_plots, list) else []:
                    path = _result_artifact_path(dsp, value)
                    if path.is_file():
                        plots.append(
                            {
                                "key": f"inference:reference_{path.stem.lower()}",
                                "title": titles.get(path.stem, path.stem.replace("_", " ").title()),
                                "path": str(path),
                            }
                        )
            if key == "speech_quality":
                preservation = groups.get("speech_preservation", {})
                rows.extend(
                    dict(row)
                    for row in preservation.get("rows", [])
                    if isinstance(row, dict)
                )
                existing = {str(plot.get("key")) for plot in plots}
                plots.extend(
                    dict(plot)
                    for plot in preservation.get("plots", [])
                    if isinstance(plot, dict) and str(plot.get("key")) not in existing
                )
            rows = [
                normalized
                for row in rows
                if _row_has_measurement(
                    normalized := _clarify_metric_row(_with_availability_status(row))
                )
            ]
            if key == "speech_quality":
                quality_before = _mapping(_mapping(dsp.get("quality")).get("before"))
                nisqa_note = str(_mapping(quality_before.get("nisqa")).get("note", "")).strip()
                dnsmos_note = str(_mapping(quality_before.get("dnsmos")).get("note", "")).strip()
                for row in rows:
                    metric_name = str(row.get("metric", "")).lower()
                    if metric_name.startswith("nisqa") and nisqa_note:
                        row["note"] = nisqa_note
                    elif metric_name.startswith("dnsmos") and dnsmos_note:
                        row["note"] = dnsmos_note
                for model_key, model_label, note in (
                    ("nisqa", "NISQA status", nisqa_note),
                    ("dnsmos", "DNSMOS status", dnsmos_note),
                ):
                    model = _mapping(quality_before.get(model_key))
                    already_visible = any(
                        str(row.get("metric", "")).lower().startswith(model_key)
                        for row in rows
                    )
                    if model and not model.get("available") and not already_visible:
                        rows.append(
                            {
                                "metric": model_label,
                                "before": "Unavailable",
                                "after": "",
                                "change": "",
                                "status": "Runtime unavailable",
                                "availability": "Runtime unavailable",
                                "primary": True,
                                "note": note or f"{model_label} produced no values for this run.",
                            }
                        )
        rows = [row for row in rows if _row_has_measurement(row)]
        sections.append(EvidenceSection(key=key, title=title, metric_rows=rows, plots=plots))
    return sections


def list_saved_evidence_runs(runs_path: Path, limit: int = 100) -> list[dict[str, str]]:
    """Discover nested DSP reports without exposing filesystem parsing to the GUI."""

    reports = sorted(
        runs_path.glob("*/dsp/*/reports/*_result.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[: max(1, int(limit))] if runs_path.exists() else []
    rows: list[dict[str, str]] = []
    for report_path in reports:
        try:
            result, _run = load_run_result(report_path)
            source_name = Path(str(result.get("source_audio_path", "audio"))).name
        except Exception:
            source_name = "audio"
        rows.append(
            {
                "report_path": str(report_path),
                "run_id": report_path.parents[3].name,
                "stage": report_path.parents[1].name.rsplit("_", 1)[-1].title(),
                "source_name": source_name,
            }
        )
    return rows


def load_saved_evidence_run(report_path: str | Path) -> dict[str, Any] | None:
    try:
        result, _run = load_run_result(report_path)
        return result
    except Exception:
        return None


def compare_evidence_sections(
    left: list[EvidenceSection], right: list[EvidenceSection]
) -> list[EvidenceSection]:
    """Create A/B value cards and retain the union of comparable plot keys."""

    right_by_key = {section.key: section for section in right}
    compared: list[EvidenceSection] = []
    for section in left:
        other = right_by_key.get(section.key)
        if other is None:
            compared.append(section)
            continue
        left_rows = {str(row.get("metric")): row for row in section.metric_rows}
        right_rows = {str(row.get("metric")): row for row in other.metric_rows}
        rows: list[dict[str, Any]] = []
        for metric in dict.fromkeys((*left_rows.keys(), *right_rows.keys())):
            a = left_rows.get(metric, {})
            b = right_rows.get(metric, {})
            if not _row_has_measurement(a) or not _row_has_measurement(b):
                continue
            direction = str(a.get("direction") or b.get("direction") or "").lower()
            rows.append(
                {
                    "metric": metric,
                    "before": _terminal_value(a),
                    "after": _terminal_value(b),
                    "change": _display_delta(a, b),
                    "status": "comparison",
                    "direction": direction,
                    "delta_state": _delta_state(a, b, direction),
                    "availability": str(b.get("availability") or a.get("availability") or "Measured"),
                    "note": str(b.get("note") or a.get("note") or ""),
                }
            )
        plots = []
        right_plots = {str(plot.get("key")): plot for plot in other.plots}
        for plot in section.plots:
            merged = dict(plot)
            match = right_plots.pop(str(plot.get("key")), None)
            if isinstance(match, dict):
                merged["comparison_path"] = str(match.get("path", ""))
                merged["comparison_title"] = str(match.get("title", ""))
            plots.append(merged)
        plots.extend(dict(plot) for plot in right_plots.values())
        compared.append(
            EvidenceSection(
                key=section.key,
                title=section.title,
                metric_rows=rows,
                plots=plots,
            )
        )
    return compared


def _terminal_value(row: dict[str, Any]) -> str:
    after = str(row.get("after", ""))
    if after not in {"", "N/A", "None", "Not calculable", "Not applicable", "Not a correction target"}:
        return after
    return str(row.get("before", ""))


def _row_has_measurement(row: dict[str, Any]) -> bool:
    """Keep useful measured or descriptive rows and omit failed placeholders."""

    if not isinstance(row, dict):
        return False
    value = _terminal_value(row).strip().lower()
    unavailable = (
        "",
        "n/a",
        "none",
        "not available",
        "not calculable",
        "not applicable",
        "not a correction target",
        "calculation failed",
        "runtime unavailable",
        "reference required",
    )
    return value not in unavailable


def _display_delta(left: dict[str, Any], right: dict[str, Any]) -> str:
    a = _terminal_value(left)
    b = _terminal_value(right)
    metric = str(left.get("metric") or right.get("metric") or "")
    if not _values_are_comparable(left, right):
        return "Not comparable"
    if _is_categorical_metric(metric, a, b):
        return "Changed" if a != b else "No change"
    measurement_a = _numeric_measurement(a)
    measurement_b = _numeric_measurement(b)
    if measurement_a is None or measurement_b is None:
        return "Changed" if a != b else "No change"
    value_a, unit_a = measurement_a
    value_b, unit_b = measurement_b
    if unit_a != unit_b:
        return "Changed" if a != b else "No change"
    absolute = value_b - value_a
    if metric == "Fault Burden Index" and unit_a == "pp":
        relative = absolute / max(abs(value_a), 1e-9) * 100.0
        return f"{absolute:+.2f} pp ({relative:+.1f}% relative)"
    suffix = f" {unit_a}" if unit_a else ""
    return f"{absolute:+.2f}{suffix}"


def _delta_state(left: dict[str, Any], right: dict[str, Any], direction: str) -> str:
    if not _values_are_comparable(left, right):
        return "neutral"
    left_value = _terminal_value(left)
    right_value = _terminal_value(right)
    metric = str(left.get("metric") or right.get("metric") or "")
    if _is_categorical_metric(metric, left_value, right_value):
        return "neutral"
    a = _numeric_measurement(left_value)
    b = _numeric_measurement(right_value)
    if a is None or b is None or a[1] != b[1]:
        return "neutral"
    delta = b[0] - a[0]
    tolerance = max(1e-6, 0.0005 * max(abs(a[0]), abs(b[0]), 1.0))
    if abs(delta) <= tolerance or not direction or any(
        token in direction for token in ("identify", "known", "informational")
    ):
        return "neutral"
    higher_is_better = "higher attenuation" in direction or "higher positive" in direction
    lower_is_better = "lower" in direction and not higher_is_better
    higher_is_better = higher_is_better or ("higher" in direction and not lower_is_better)
    if lower_is_better:
        return "improved" if delta < 0 else "regressed"
    if higher_is_better:
        return "improved" if delta > 0 else "regressed"
    return "neutral"


def _values_are_comparable(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Return false when either side is missing or failed."""

    invalid_tokens = (
        "not available",
        "not calculable",
        "not applicable",
        "runtime unavailable",
        "reference required",
        "calculation failed",
        "failed",
        "error",
    )
    for row in (left, right):
        availability = str(row.get("availability", "")).strip().lower()
        status = str(row.get("status", "")).strip().lower()
        value = _terminal_value(row).strip().lower()
        if any(token in availability or token in status or token in value for token in invalid_tokens):
            return False
    return True


def _overview_rows(dsp: dict[str, Any], prediction: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if prediction:
        fusion = prediction.get("fusion", {}) if isinstance(prediction.get("fusion"), dict) else {}
        standardization = (
            prediction.get("audio_standardization", {})
            if isinstance(prediction.get("audio_standardization"), dict)
            else {}
        )
        segments = fusion.get("segment_results", [])
        if isinstance(segments, list) and segments:
            composition = evidence_weighted_composition(
                segments,
                fusion.get("scores", {}) if isinstance(fusion.get("scores"), dict) else {},
                fusion.get("thresholds", {}) if isinstance(fusion.get("thresholds"), dict) else {},
            )
        else:
            composition = (
                fusion.get("composition", {})
                if isinstance(fusion.get("composition"), dict)
                else {}
            )
        occupancy = (
            fusion.get("temporal_occupancy", {})
            if isinstance(fusion.get("temporal_occupancy"), dict)
            else {}
        )
        duration = _number(standardization.get("source_duration_seconds"))
        active_duration = _number(standardization.get("active_duration_seconds"))
        inactive_duration = (
            max(0.0, duration - active_duration)
            if duration is not None and active_duration is not None
            else None
        )
        burden = fusion.get("fault_burden_index", fusion.get("fault_burden"))
        burden_reliability = fusion.get("fault_burden_index_reliability")
        dominant = max(composition, key=composition.get) if composition else "Not calculable"
        dominant_share = composition.get(dominant) if composition else None
        occupancy_items = [
            (label, item)
            for label, item in occupancy.items()
            if isinstance(item, dict)
        ]
        strongest_occupancy = max(
            occupancy_items,
            key=lambda entry: float(entry[1].get("value", 0.0) or 0.0),
            default=None,
        )
        detected = prediction.get("detected_faults", [])
        warnings = _data_quality_warnings(prediction, dsp)
        detected = prediction.get("detected_faults", [])
        rows.extend(
            (
                _row("Fault Burden Index", _percent(burden), availability="Estimated"),
                _row(
                    "Largest estimated composition share",
                    f"{str(dominant).replace('_', ' ').title()} ({_percent(dominant_share)})"
                    if dominant_share is not None
                    else "Not calculable",
                    availability="Estimated",
                ),
                _row("Recording duration", _with_unit(duration, "s"), availability="Measured"),
                _row("Active analyzed duration", _with_unit(active_duration, "s"), availability="Measured"),
                _row(
                    "Strongest temporal occupancy",
                    _occupancy_summary(strongest_occupancy),
                    availability="Estimated" if strongest_occupancy else "Calculation failed",
                ),
                _row("Burden reliability", _percent(burden_reliability), availability="Estimated"),
                _row(
                    "Primary result",
                    str(prediction.get("predicted_class", "Not calculable")).replace("_", " ").title(),
                    primary=False,
                ),
                _row(
                    "Detected faults",
                    ", ".join(str(item).replace("_", " ").title() for item in detected) if detected else "None",
                    primary=False,
                ),
                _row("Non-active duration", _with_unit(inactive_duration, "s"), availability="Measured", primary=False),
                _row(
                    "Segments analyzed",
                    prediction.get("segment_count", prediction.get("segments_analyzed", "Not calculable")),
                    primary=False,
                ),
                _row(
                    "Data-quality warnings",
                    "; ".join(warnings) if warnings else "None reported",
                    availability="Measured",
                    primary=False,
                ),
            )
        )
    acceptance = dsp.get("enhancement", {}).get("acceptance", {}) if dsp else {}
    if acceptance:
        operational_mode = str(dsp.get("operational_mode", "")).strip().lower()
        rows.append(
            _row(
                "Analysis status" if operational_mode == "analysis_only" else "Enhancement disposition",
                acceptance.get("status", "Not calculable"),
                primary=False,
            )
        )
    analysis = dsp.get("analysis", {}).get("before", {}) if dsp else {}
    if analysis:
        vad_snr = analysis.get("vad_snr_db", {}) if isinstance(analysis.get("vad_snr_db"), dict) else {}
        rows.extend(
            (
                _row("Estimated SNR", _with_unit(analysis.get("estimated_snr_db"), "dB"), availability="Estimated", primary=False),
                _row(
                    "Noise assessment",
                    str(analysis.get("noise_assessment", "Not calculable")).replace("_", " ").title(),
                    availability="Estimated",
                    primary=False,
                ),
                _row(
                    "Hum family",
                    (
                        f"{float(analysis.get('hum', {}).get('family_hz')):.0f} Hz family"
                        if isinstance(analysis.get("hum", {}).get("family_hz"), (int, float))
                        else "Not supported"
                    ),
                    availability="Measured",
                    primary=False,
                ),
                _row("Signal peak level", _with_unit(analysis.get("peak_dbfs"), "dBFS"), availability="Measured", primary=False),
                _row("Signal RMS level", _with_unit(analysis.get("rms_dbfs"), "dBFS"), availability="Measured", primary=False),
                _row("Crest factor", _with_unit(analysis.get("crest_factor_db"), "dB"), availability="Measured", primary=False),
                _row("Zero-crossing rate", _scalar(analysis.get("zero_crossing_rate_mean"), 4), availability="Measured", primary=False),
                _row("Spectral centroid", _with_unit(analysis.get("spectral_centroid_hz"), "Hz"), availability="Measured", primary=False),
                _row("Spectral flatness", _scalar(analysis.get("spectral_flatness"), 4), availability="Measured", primary=False),
                _row("Spectral entropy", _scalar(analysis.get("spectral_entropy"), 4), availability="Measured", primary=False),
                _row("VAD speech level", _with_unit(vad_snr.get("speech_level_dbfs"), "dBFS"), availability="Estimated", primary=False),
                _row("VAD background level", _with_unit(vad_snr.get("noise_level_dbfs"), "dBFS"), availability="Estimated", primary=False),
                _row("VAD level separation", _with_unit(vad_snr.get("value"), "dB"), availability="Estimated", primary=False),
            )
        )
        for band, ratio in (analysis.get("band_power_ratios", {}) or {}).items():
            rows.append(
                _row(
                    f"Signal band-energy share · {str(band).replace('_', '–')} Hz",
                    _percent(ratio),
                    availability="Measured",
                    primary=False,
                )
            )
    return rows or [_row("Status", "Run analysis to populate evidence")]


def _overview_plots(groups: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    preferred = ("spectrogram_compare", "overall_psd", "snr_time", "nisqa_compare")
    by_key: dict[str, dict[str, Any]] = {}
    for group in groups.values():
        for plot in group.get("plots", []):
            if isinstance(plot, dict):
                by_key[str(plot.get("key"))] = dict(plot)
    return [by_key[key] for key in preferred if key in by_key]


def _ai_rows(prediction: dict[str, Any]) -> list[dict[str, Any]]:
    if not prediction:
        return [_row("Status", "Run inference to populate AI and hybrid evidence")]
    rows: list[dict[str, Any]] = []
    summary = prediction.get("fusion", {})
    if isinstance(summary, dict):
        sensitivity = summary.get("sensitivity", prediction.get("sensitivity", 50))
        if isinstance(sensitivity, dict):
            sensitivity = sensitivity.get("value", 50)
        rows.extend(
            (
                _row("Fault Burden Index", _percent(summary.get("fault_burden_index")), availability="Estimated"),
                _row("Burden reliability", _percent(summary.get("fault_burden_index_reliability")), availability="Estimated"),
                _row("Sensitivity", f"{int(sensitivity)}%", availability="Measured"),
                _row(
                    "Fusion method",
                    str(summary.get("method", "Hybrid ensemble")).replace("_", " ").title(),
                    availability="Measured",
                ),
                _row("Calibrated probability", "Yes" if summary.get("calibrated_probability") else "No - support score", availability="Measured"),
            )
        )
        occupancy = summary.get("temporal_occupancy", {})
        if isinstance(occupancy, dict):
            for label, item in sorted(
                occupancy.items(),
                key=lambda pair: float(pair[1].get("value", 0.0) or 0.0) if isinstance(pair[1], dict) else 0.0,
                reverse=True,
            ):
                if not isinstance(item, dict):
                    continue
                rows.append(
                    _row(
                        f"{str(label).replace('_', ' ').title()} temporal occupancy",
                        (
                            f"{_percent(item.get('value'))} | {_with_unit(item.get('affected_duration_seconds'), 's')} "
                            f"of {_with_unit(item.get('relevant_duration_seconds'), 's')} | "
                            f"{_occupancy_threshold_text(item)} | "
                            f"{str(item.get('analysis_domain', '')).replace('_', ' ')}"
                        ),
                        availability="Estimated",
                        primary=False,
                    )
                )
        scores = summary.get("scores", prediction.get("probabilities", {}))
        if isinstance(scores, dict):
            for label, value in sorted(scores.items(), key=lambda item: float(item[1] or 0.0), reverse=True):
                rows.append(
                    _row(
                        f"{str(label).replace('_', ' ').title()} support",
                        _percent(value),
                        availability="Estimated",
                        primary=False,
                    )
                )
    return rows


def _ai_plots(prediction: dict[str, Any]) -> list[dict[str, Any]]:
    plots = prediction.get("plot_paths", []) if isinstance(prediction, dict) else []
    if not isinstance(plots, list):
        return []
    return [
        {
            "key": f"inference:{Path(str(item.get('path', ''))).stem.lower()}",
            "title": str(item.get("title", "Inference plot")),
            "path": str(item.get("path", "")),
        }
        for item in plots
        if isinstance(item, dict) and str(item.get("path", ""))
    ]


def _row(
    metric: str,
    before: Any,
    after: Any = "",
    change: Any = "",
    *,
    availability: str | None = None,
    primary: bool = True,
) -> dict[str, Any]:
    available = _display_value_available(before)
    availability = availability or ("Measured" if available else "Calculation failed")
    return {
        "metric": metric,
        "before": before,
        "after": after,
        "change": change,
        "status": "available" if available else "unavailable",
        "availability": availability,
        "primary": bool(primary),
    }


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _display_value_available(value: Any) -> bool:
    return str(value).strip().lower() not in {
        "", "n/a", "none", "not available", "not calculable", "not applicable",
        "not a correction target", "calculation failed", "runtime unavailable",
    }


def _occupancy_summary(item: tuple[str, dict[str, Any]] | None) -> str:
    if not item:
        return ""
    label, details = item
    return (
        f"{label.replace('_', ' ').title()} {_percent(details.get('value'))} | "
        f"{_with_unit(details.get('affected_duration_seconds'), 's')} of "
        f"{_with_unit(details.get('relevant_duration_seconds'), 's')} | "
        f"{str(details.get('analysis_domain', '')).replace('_', ' ')}"
    )


def _data_quality_warnings(prediction: dict[str, Any], dsp: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    compatibility = prediction.get("model_runtime_compatibility", {})
    if isinstance(compatibility, dict) and compatibility.get("status") == "warning":
        warnings.append("model runtime compatibility warning")
    activity = prediction.get("audio_standardization", {}).get("activity_trim", {})
    if isinstance(activity, dict) and float(activity.get("active_fraction", 1.0) or 1.0) < 0.10:
        warnings.append("very little active audio")
    if dsp and dsp.get("available") is False:
        warnings.append("DSP runtime unavailable")
    return warnings


def _with_availability_status(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    metric = str(normalized.get("metric", "")).lower()
    status = str(normalized.get("status", "")).lower()
    values = " ".join(
        str(normalized.get(key, "")) for key in ("before", "after", "change")
    ).lower()
    if any(name in metric for name in ("pesq", "stoi", "si-sdr", "sisdr")) and any(
        token in values for token in ("not available", "not calculable", "reference")
    ):
        availability = "Reference required"
    elif any(name in metric for name in ("nisqa", "dnsmos")) and any(
        token in values for token in ("not available", "not calculable", "unavailable")
    ):
        availability = "Runtime unavailable"
    elif "not a correction target" in values or "not applicable" in values:
        availability = "Not applicable"
    elif any(token in status or token in values for token in ("not available", "calculation failed", "failed", "error")):
        availability = "Calculation failed"
    elif any(token in status for token in ("predicted", "estimated")) or any(
        name in metric for name in ("estimated", "nisqa", "dnsmos", "snr")
    ):
        availability = "Estimated"
    else:
        availability = "Measured"
    normalized["availability"] = availability
    normalized.setdefault("primary", True)
    return normalized


def _clarify_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    clarified = dict(row)
    if str(clarified.get("metric", "")).strip().lower() == "nisqa noisiness":
        clarified["metric"] = "NISQA noise quality"
        clarified["note"] = (
            "NISQA quality dimension: a higher score means the recording sounds less noisy. "
            "This is not a noise-power measurement."
        )
    return clarified


def _occupancy_threshold_text(item: dict[str, Any]) -> str:
    threshold = _number(item.get("threshold"))
    if threshold is not None:
        return f"reporting threshold {_percent(threshold)}"
    physical = str(item.get("physical_threshold", "")).strip()
    return physical or "physical threshold documented in the detector audit"


def _percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if 0.0 <= number <= 1.0:
        number *= 100.0
    return f"{number:.1f}%"


def _with_unit(value: Any, unit: str) -> str:
    try:
        return f"{float(value):.2f} {unit}"
    except (TypeError, ValueError):
        return ""


def _scalar(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""
