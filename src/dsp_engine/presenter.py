from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from src.dsp_engine.acceptance import apply_physical_guardrails, evaluate_acceptance
from src.dsp_engine.evidence_schema import EVIDENCE_GROUPS, PLOT_DEFINITIONS, evidence_schema
from src.dsp_engine.fault_confidence import build_fault_confidence_report


def _fmt(v: Any, digits: int = 2, unit: str = "") -> str:
    if v is None:
        return "Not available"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, (int, float)):
        if unit == "%" or abs(float(v)) >= 1000:
            text = f"{float(v):,.1f}"
        elif abs(float(v)) < 0.001 and float(v) != 0:
            text = f"{float(v):.3e}"
        else:
            text = f"{float(v):.{digits}f}"
        return text + (
            f" {unit}"
            if unit
            and unit
            not in {
                "ratio",
                "frequency-resolved",
                "predicted score",
                "predicted MOS",
                "dB by band",
            }
            else ""
        )
    return str(v)


def _change(before: Any, after: Any) -> float | None:
    return (
        float(after - before)
        if isinstance(before, (int, float)) and isinstance(after, (int, float))
        else None
    )


def _status(before: Any, after: Any, direction: str) -> str:
    d = _change(before, after)
    if d is None:
        return "Informational"
    direction = direction.lower()
    tol = 0.03
    if "must not worsen" in direction or "same or higher" in direction:
        return "Preserved" if d >= -0.15 else "Regression"
    if "higher" in direction:
        return "Improved" if d > tol else "Stable" if d >= -tol else "Worsened"
    if "lower" in direction:
        return "Improved" if d < -tol else "Stable" if d <= tol else "Worsened"
    return "Informational"


def _row(
    label: str, before: Any, after: Any, unit: str, direction: str, note: str = ""
) -> dict[str, Any]:
    d = _change(before, after)
    delta_unit = "dB" if unit in {"dB/Hz", "dBFS/Hz", "dB re FS^2/Hz", "dB/bin"} else unit
    change_text = (
        ""
        if d is None
        else f"{d:+.2f}"
        + (
            f" {delta_unit}"
            if delta_unit in {"dB", "dBFS", "Hz", "Hz/s", "ms", "%", "harmonics"}
            else ""
        )
    )
    return {
        "metric": label,
        "before": _fmt(before, 2, unit),
        "after": _fmt(after, 2, unit),
        "change": change_text,
        "direction": direction,
        "status": _status(before, after, direction),
        "note": note,
    }


def _comparison_for_display(
    result: dict[str, Any], section: str
) -> tuple[dict[str, Any], bool]:
    """Use rejected-candidate evidence when the final output was reverted."""

    acceptance = result.get("enhancement", {}).get("acceptance", {})
    candidate = acceptance.get("candidate_comparison", {})
    if acceptance.get("reverted") and isinstance(candidate, dict):
        section_data = candidate.get(section, {})
        if isinstance(section_data, dict) and section_data:
            return section_data, True
    final = result.get("comparison", {}).get(section, {})
    return (final if isinstance(final, dict) else {}), False


def _mark_rejected_candidate(row: dict[str, Any]) -> dict[str, Any]:
    effect = str(row.get("status", "Informational"))
    existing_note = str(row.get("note", "")).strip()
    note = (
        f"Candidate effect: {effect}. The quality controller rejected this "
        "candidate, so the saved final output is the unchanged original."
    )
    if existing_note:
        note += f" {existing_note}"
    row.update(
        {
            "after_label": "REJECTED CANDIDATE",
            "status": "Rejected candidate",
            "note": note,
        }
    )
    return row


def _fault_rows(
    group: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> list[dict[str, Any]]:
    del after
    rows = []
    evidence_level = str(before.get("evidence_level", "informational")).title()
    for m in group["metrics"]:
        key = m["key"]
        b = before.get(key)
        unit = m["unit"]
        if b is None:
            continue
        rows.append(
            {
                "metric": m["label"],
                "before": _fmt(b, 2, unit),
                "after": "",
                "change": "",
                "direction": m["direction"],
                "status": evidence_level,
                "note": "Independent physical evidence measured on the selected recording.",
            }
        )
    return rows


def _noise_rows(result: dict[str, Any], group: dict[str, Any]) -> list[dict[str, Any]]:
    comp, rejected = _comparison_for_display(result, "noise")
    analysis_before = result.get("analysis", {}).get("before", {}) or {}
    density_units = "dBFS/Hz" if analysis_before.get("noise_measurement_version") == 2 else "dB/bin"
    if not comp and analysis_before:
        wada = analysis_before.get("wada_snr_db", {})
        wada_value = wada.get("value") if isinstance(wada, dict) and wada.get("available") else None
        direct_values = {
            "broadband_noise_temporal_occupancy_percent": analysis_before.get(
                "broadband_noise_temporal_occupancy_percent"
            ),
            "estimated_noise_floor_db": analysis_before.get("estimated_noise_floor_db"),
            "estimated_noise_psd": analysis_before.get("estimated_noise_psd_median_db_hz"),
            "estimated_snr_db": analysis_before.get("operational_snr_db", analysis_before.get("estimated_snr_db")),
            "wada_snr_db": wada_value,
        }
        meta = {m["key"]: m for m in group["metrics"]}
        rows = []
        labels = {
            "broadband_noise_temporal_occupancy_percent": "Broadband-noise temporal occupancy",
        }
        for key in (
            "broadband_noise_temporal_occupancy_percent",
            "estimated_noise_floor_db",
            "estimated_noise_psd",
            "estimated_snr_db",
            "wada_snr_db",
        ):
            unit = "%" if key == "broadband_noise_temporal_occupancy_percent" else density_units if key == "estimated_noise_psd" else "dB"
            value = direct_values.get(key)
            if value is None:
                continue
            rows.append(
                {
                    "metric": labels[key] if key in labels else meta[key]["label"],
                    "before": _fmt(value, 2, unit),
                    "after": "",
                    "change": "",
                    "direction": "lower" if key in labels else meta[key]["direction"],
                    "status": "Measured",
                    "note": "Measured on the selected audio; no enhancement comparison was requested.",
                }
            )
        for band, power in (analysis_before.get("bandwise_noise_power", {}) or {}).items():
            power_db = 10.0 * __import__("math").log10(max(float(power or 0), 1e-20))
            rows.append(
                {
                    "metric": f"Bandwise noise power · {band.replace('_', '–')} Hz",
                    "before": _fmt(power_db, 2, "dB"),
                    "after": "",
                    "change": "",
                    "direction": "lower",
                    "status": "Measured",
                    "note": "Frequency-band integral of the estimated noise PSD.",
                }
            )
        return rows
    rows = []
    keys = (
        "broadband_noise_temporal_occupancy_percent",
        "estimated_noise_floor_db",
        "estimated_noise_psd",
        "estimated_snr_db",
        "wada_snr_db",
    )
    meta = {m["key"]: m for m in group["metrics"]}
    labels = {
        "broadband_noise_temporal_occupancy_percent": "Broadband-noise temporal occupancy",
    }
    for key in keys:
        x = comp.get(key, {}) if isinstance(comp.get(key), dict) else {}
        if x.get("before") is None or x.get("after") is None:
            continue
        m = meta.get(
            key,
            {
                "label": labels.get(key, key.replace("_", " ").title()),
                "direction": "lower",
            },
        )
        row = _row(
            m["label"],
            x.get("before"),
            x.get("after"),
            "%" if key == "broadband_noise_temporal_occupancy_percent" else "dB" if key != "estimated_noise_psd" else density_units,
            x.get("desired", m["direction"]),
            x.get("note", ""),
        )
        rows.append(_mark_rejected_candidate(row) if rejected else row)
    for band, x in comp.get("bandwise_noise_power", {}).items():
        b = x.get("before")
        a = x.get("after")
        att = x.get("attenuation_db")
        row = {
            "metric": f"Bandwise noise power · {band.replace('_', '–')} Hz",
            "before": _fmt(
                10.0 * __import__("math").log10(max(float(b or 0), 1e-20)), 2, "dB"
            ),
            "after": _fmt(
                10.0 * __import__("math").log10(max(float(a or 0), 1e-20)), 2, "dB"
            ),
            "change": f"{float(att):+.2f} dB attenuation"
            if isinstance(att, (int, float))
            else "-",
            "direction": "lower",
            "status": "Improved"
            if isinstance(att, (int, float)) and att > 0
            else "Informational",
            "note": "Frequency-band integral of the estimated noise PSD.",
        }
        rows.append(_mark_rejected_candidate(row) if rejected else row)
    return rows


def _hum_rows_legacy(result: dict[str, Any], group: dict[str, Any]) -> list[dict[str, Any]]:
    h, rejected = _comparison_for_display(result, "hum")
    rows = []
    analysis_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
    # Even when a candidate family does not pass the final coherence threshold,
    # retain the measured family, prominence, occupancy and stability evidence.
    # Collapsing all of that into one "not supported" row made the Hum page look
    # broken and prevented reviewers from seeing why the decision was negative.
    if analysis_hum and (not h or not h.get("detected_before")):
        families = [item for item in analysis_hum.get("families", []) if isinstance(item, dict)]
        strongest = max(families, key=lambda item: float(item.get("score", 0.0)), default={})
        harmonics = [item for item in strongest.get("harmonics", []) if isinstance(item, dict)]
        fundamental = harmonics[0] if harmonics else {}
        rows.extend(
            [
                {
                    "metric": "Hum detected",
                    "before": "Yes" if analysis_hum.get("detected") else "No",
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "A detection requires a coherent stationary fundamental and supporting harmonics.",
                },
                {
                    "metric": "Strongest candidate family",
                    "before": _fmt(strongest.get("nominal_hz"), 1, "Hz"),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "The strongest tested 50 Hz, 60 Hz, or 400 Hz family, whether or not it crosses the detection threshold.",
                },
                {
                    "metric": "Estimated family fundamental",
                    "before": _fmt(
                        analysis_hum.get("fundamental_hz", fundamental.get("frequency_hz")),
                        3,
                        "Hz",
                    ),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Family-frequency estimate derived from the strongest supported harmonic.",
                },
                {
                    "metric": "Fundamental prominence",
                    "before": _fmt(analysis_hum.get("fundamental_prominence_db"), 2, "dB"),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Peak prominence above its neighboring spectrum.",
                },
                {
                    "metric": "Supported harmonics",
                    "before": str(int(analysis_hum.get("supported_harmonic_count", 0) or 0)),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Harmonics that crossed the configured prominence threshold.",
                },
                {
                    "metric": "Frequency offset from nominal",
                    "before": _fmt(analysis_hum.get("frequency_offset_millihz"), 1, "mHz"),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Signed offset of the tracked fundamental from the nominal family frequency.",
                },
                {
                    "metric": "Frequency stability",
                    "before": _fmt(
                        (analysis_hum.get("stationarity", {}) or {}).get("frequency_std_millihz"),
                        1,
                        "mHz SD",
                    ),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Standard deviation of the tracked fundamental across representative four-second blocks.",
                },
                {
                    "metric": "Temporal occupancy",
                    "before": _fmt(
                        (analysis_hum.get("stationarity", {}) or {}).get("temporal_occupancy_percent"),
                        1,
                        "%",
                    ),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Share of analyzed blocks where the tonal family crosses the prominence criterion.",
                },
                {
                    "metric": "Hum-to-signal ratio",
                    "before": _fmt(analysis_hum.get("hum_to_signal_ratio_db"), 2, "dB"),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Integrated supported-family power relative to full-recording signal power.",
                },
                {
                    "metric": "Hum power share",
                    "before": _fmt(analysis_hum.get("hum_power_percent"), 3, "%"),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Linear supported-family power as a share of signal power; not a fault probability.",
                },
            ]
        )
        for family in families:
            rows.append(
                {
                    "metric": f"{float(family.get('nominal_hz', 0.0)):.0f} Hz family score",
                    "before": _fmt(family.get("score"), 2),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": f"Aggregate harmonic support; threshold {float(family.get('threshold_db', 0.0)):.1f} dB prominence.",
                }
            )
        if analysis_hum.get("total_hum_power_db") is not None:
            rows.append(
                {
                    "metric": "Integrated hum-family level",
                    "before": _fmt(analysis_hum.get("total_hum_power_db"), 2, "dBFS"),
                    "after": "",
                    "change": "",
                    "status": "Measured",
                    "note": "Local-floor-subtracted power integrated around all supported harmonics.",
                }
            )
        return rows
    if not h.get("detected_before"):
        return [
            {
                "metric": "Hum family",
                "before": "No coherent family detected",
                "after": "",
                "change": "",
                "direction": "identify",
                "status": "No supported hum",
                "note": "No coherent stationary hum family met the detection criteria.",
            }
        ]
    rows.append(
        {
            "metric": "Hum family",
            "before": _fmt(h.get("hum_family"), 2, "Hz"),
            "after": "Same tracked family",
            "change": "N/A",
            "direction": "identify",
            "status": "Detected",
            "note": "",
        }
    )
    rows.append(
        {
            "metric": "Fundamental frequency",
            "before": _fmt(h.get("fundamental_frequency_hz"), 2, "Hz"),
            "after": "Tracked",
            "change": "N/A",
            "direction": "stable/known",
            "status": "Tracked",
            "note": "",
        }
    )
    rows.append(
        _row(
            "Integrated fundamental level",
            h.get("fundamental_power_before_db"),
            h.get("fundamental_power_after_db"),
            "dBFS",
            "lower",
        )
    )
    rows.append(
        {
            "metric": "Peak prominence",
            "before": _fmt(h.get("fundamental_peak_prominence_db"), 2, "dB"),
            "after": "See residual PSD",
            "change": "N/A",
            "direction": "lower after suppression",
            "status": "Informational",
            "note": "Prominence of the tracked fundamental before cancellation.",
        }
    )
    rows.append(
        _row(
            "Hum-to-signal ratio",
            h.get("hum_to_signal_before_db"),
            h.get("hum_to_signal_after_db"),
            "dB",
            "lower",
        )
    )
    rows.append(
        _row(
            "Hum power share",
            h.get("hum_power_share_before_percent"),
            h.get("hum_power_share_after_percent"),
            "%",
            "lower",
        )
    )
    rows.append(
        _row(
            "Temporal occupancy",
            h.get("temporal_occupancy_before_percent"),
            h.get("temporal_occupancy_after_percent"),
            "%",
            "lower",
        )
    )
    rows.append(
        _row(
            "Frequency stability",
            h.get("frequency_stability_before_millihz"),
            h.get("frequency_stability_after_millihz"),
            "mHz SD",
            "lower",
        )
    )
    rows.append(
        {
            "metric": "Frequency offset from nominal",
            "before": _fmt(h.get("frequency_offset_before_millihz"), 1, "mHz"),
            "after": _fmt(h.get("frequency_offset_after_millihz"), 1, "mHz"),
            "change": "Tracked, not a quality direction",
            "direction": "identify",
            "status": "Measured",
            "note": "Signed offset from the nominal 50, 60, or 400 Hz family.",
        }
    )
    rows.append(
        _row(
            "Integrated hum-family level",
            h.get("total_hum_power_before_db"),
            h.get("total_hum_power_after_db"),
            "dBFS",
            "lower",
        )
    )
    rows.append(
        {
            "metric": "Residual hum power",
            "before": "N/A",
            "after": _fmt(h.get("residual_hum_power_db"), 2, "dBFS"),
            "change": "N/A",
            "direction": "lower",
            "status": "Residual",
            "note": "Modeled hum-family power remaining after processing.",
        }
    )
    for item in h.get("harmonics", []):
        rows.append(
            {
                "metric": f"H{item.get('harmonic_index')} · {float(item.get('frequency_hz', 0)):.2f} Hz",
                "before": _fmt(item.get("before_power_db"), 2, "dBFS"),
                "after": _fmt(item.get("after_power_db"), 2, "dBFS"),
                "change": _fmt(item.get("attenuation_db"), 2, "dB") + " attenuation",
                "direction": "lower power / higher attenuation",
                "status": "Improved"
                if float(item.get("attenuation_db", 0)) > 0
                else "Check",
                "note": "Per-harmonic power and measured attenuation.",
            }
        )
    return [_mark_rejected_candidate(row) for row in rows] if rejected else rows


def _hum_rows(result: dict[str, Any], group: dict[str, Any]) -> list[dict[str, Any]]:
    """Present a compact, detection-gated hum measurement contract."""

    del group
    comparison, rejected = _comparison_for_display(result, "hum")
    before = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
    after = result.get("analysis", {}).get("after", {}).get("hum", {}) or {}
    detected_before = bool(comparison.get("detected_before", before.get("detected")))
    detected_after = bool(comparison.get("detected_after", after.get("detected")))
    has_comparison = bool(comparison) and not bool(result.get("analysis_only"))

    def measured(value: Any, digits: int, unit: str, *, detected: bool) -> str:
        return _fmt(value, digits, unit) if detected and value is not None else "Below detection"

    before_family = before.get("family_hz") if detected_before else None
    after_family = after.get("family_hz") if detected_after else None
    status_row = {
        "metric": "Hum status and family",
        "before": (
            f"Detected | {float(before_family):.0f} Hz family"
            if before_family is not None
            else "Not detected"
        ),
        "after": (
            f"Detected | {float(after_family):.0f} Hz family"
            if has_comparison and after_family is not None
            else "Not detected" if has_comparison else ""
        ),
        "change": (
            "Removed" if has_comparison and detected_before and not detected_after
            else "Introduced" if has_comparison and not detected_before and detected_after
            else "Unchanged" if has_comparison else ""
        ),
        "direction": "not detected after processing",
        "status": (
            "Improved" if has_comparison and detected_before and not detected_after
            else "Worsened" if has_comparison and not detected_before and detected_after
            else "Detected" if detected_before else "Clear"
        ),
        "note": "A positive result requires a coherent 50, 60, or 400 Hz family that passes the prominence and harmonic gate.",
    }

    before_ratio = comparison.get(
        "hum_to_active_speech_before_db", before.get("hum_to_active_speech_ratio_db")
    )
    after_ratio = comparison.get(
        "hum_to_active_speech_after_db", after.get("hum_to_active_speech_ratio_db")
    )
    before_signal = result.get("analysis", {}).get("before", {}) or {}
    after_signal = result.get("analysis", {}).get("after", {}) or {}
    if before_ratio is None:
        speech_level = (before_signal.get("vad_snr_db", {}) or {}).get("speech_level_dbfs")
        if isinstance(before.get("total_hum_power_db"), (int, float)) and isinstance(speech_level, (int, float)):
            before_ratio = float(before["total_hum_power_db"] - speech_level)
    if after_ratio is None:
        speech_level = (after_signal.get("vad_snr_db", {}) or {}).get("speech_level_dbfs")
        if isinstance(after.get("total_hum_power_db"), (int, float)) and isinstance(speech_level, (int, float)):
            after_ratio = float(after["total_hum_power_db"] - speech_level)
    before_occupancy = comparison.get(
        "temporal_occupancy_before_percent",
        (before.get("stationarity", {}) or {}).get("temporal_occupancy_percent"),
    )
    after_occupancy = comparison.get(
        "temporal_occupancy_after_percent",
        (after.get("stationarity", {}) or {}).get("temporal_occupancy_percent"),
    )
    before_level = comparison.get("total_hum_power_before_db", before.get("total_hum_power_db"))
    after_level = comparison.get("total_hum_power_after_db", after.get("total_hum_power_db"))
    before_count = comparison.get("supported_harmonics_before", before.get("supported_harmonic_count"))
    after_count = comparison.get("supported_harmonics_after", after.get("supported_harmonic_count"))
    before_prominence = comparison.get(
        "fundamental_peak_prominence_db", before.get("fundamental_prominence_db")
    )
    after_prominence = comparison.get(
        "fundamental_peak_prominence_after_db", after.get("fundamental_prominence_db")
    )

    rows = [status_row]
    for label, b, a, unit, digits, direction, valid_before, valid_after, note in (
        (
            "Hum-to-active-speech ratio", before_ratio, after_ratio, "dB", 2, "lower",
            detected_before, detected_after,
            "Supported hum-family power relative to adaptive-VAD active speech level; lower is better.",
        ),
        (
            "Hum occupancy", before_occupancy, after_occupancy, "%", 1, "lower",
            isinstance(before_occupancy, (int, float)),
            isinstance(after_occupancy, (int, float)),
            "Share of four-second blocks in which the detected family remains above its prominence gate.",
        ),
        (
            "Integrated hum-family level", before_level, after_level, "dBFS", 2, "lower",
            detected_before, detected_after,
            "Local-floor-subtracted power integrated across all supported harmonics.",
        ),
        (
            "Supported harmonics", before_count, after_count, "harmonics", 0, "lower",
            isinstance(before_count, (int, float)), isinstance(after_count, (int, float)),
            "Number of coherent family harmonics that pass the prominence criterion.",
        ),
        (
            "Fundamental prominence", before_prominence, after_prominence, "dB", 2, "lower",
            isinstance(before_prominence, (int, float)),
            isinstance(after_prominence, (int, float)),
            "Height of the fundamental above its local spectral neighbourhood.",
        ),
    ):
        row = _row(label, b if valid_before else None, a if valid_after else None, unit, direction, note)
        row["before"] = measured(b, digits, unit, detected=valid_before)
        row["after"] = measured(a, digits, unit, detected=valid_after) if has_comparison else ""
        if not has_comparison:
            row["change"] = ""
            row["status"] = "Measured" if valid_before else "Clear"
        rows.append(row)

    attenuation = comparison.get("total_hum_attenuation_db") if has_comparison else None
    attenuation_row = {
        "metric": "Hum attenuation",
        "before": "",
        "after": "",
        "change": _fmt(attenuation, 2, "dB") if attenuation is not None else "",
        "direction": "higher positive",
        "status": "Improved" if isinstance(attenuation, (int, float)) and attenuation > 0.25 else "Measured",
        "note": "Positive values mean the integrated supported hum family was reduced.",
    }
    rows.append(attenuation_row)

    speech_before = comparison.get("speech_preservation_before")
    speech_after = comparison.get("speech_preservation_after")
    speech_row = _row(
        "Speech preservation",
        speech_before,
        speech_after,
        "predicted MOS",
        "same or higher",
        "DNSMOS speech-signal quality checks that hum removal did not damage speech.",
    )
    if not has_comparison or speech_before is None or speech_after is None:
        speech_row.update({"before": "", "after": "", "change": "", "status": "Not measured"})
    rows.append(speech_row)

    diagnostics = (
        (
            "Estimated family fundamental",
            comparison.get("fundamental_frequency_hz", before.get("fundamental_hz")),
            after.get("fundamental_hz"),
            "Hz",
            3,
            "identify",
            detected_before,
            detected_after,
            "Fundamental-frequency estimate reconstructed from the strongest supported family harmonic.",
        ),
        (
            "Frequency offset from nominal",
            comparison.get("frequency_offset_before_millihz", before.get("frequency_offset_millihz")),
            comparison.get("frequency_offset_after_millihz", after.get("frequency_offset_millihz")),
            "mHz",
            1,
            "diagnostic",
            detected_before,
            detected_after,
            "Signed displacement of the estimated family fundamental from its nominal frequency.",
        ),
        (
            "Frequency stability",
            comparison.get("frequency_stability_before_millihz", (before.get("stationarity", {}) or {}).get("frequency_std_millihz")),
            comparison.get("frequency_stability_after_millihz", (after.get("stationarity", {}) or {}).get("frequency_std_millihz")),
            "mHz SD",
            1,
            "lower",
            detected_before,
            detected_after,
            "Standard deviation of the tracked family frequency across representative blocks.",
        ),
        (
            "Fundamental level",
            comparison.get("fundamental_power_before_db", before.get("fundamental_power_db")),
            comparison.get("fundamental_power_after_db", after.get("fundamental_power_db")),
            "dBFS",
            2,
            "lower",
            detected_before,
            detected_after,
            "Local-floor-subtracted narrow-band power of the family fundamental.",
        ),
        (
            "Hum-to-signal ratio",
            comparison.get("hum_to_signal_before_db", before.get("hum_to_signal_ratio_db")),
            comparison.get("hum_to_signal_after_db", after.get("hum_to_signal_ratio_db")),
            "dB",
            2,
            "lower",
            detected_before,
            detected_after,
            "Integrated supported hum power relative to full-recording signal power.",
        ),
        (
            "Hum power share",
            comparison.get("hum_power_share_before_percent", before.get("hum_power_percent")),
            comparison.get("hum_power_share_after_percent", after.get("hum_power_percent")),
            "%",
            3,
            "lower",
            detected_before,
            detected_after,
            "Linear supported-family power expressed as a share of total signal power.",
        ),
        (
            "Upper-harmonic to fundamental ratio",
            comparison.get("upper_harmonic_ratio_before_db", before.get("upper_harmonic_to_fundamental_db")),
            comparison.get("upper_harmonic_ratio_after_db", after.get("upper_harmonic_to_fundamental_db")),
            "dB",
            2,
            "diagnostic",
            detected_before,
            detected_after,
            "Combined supported upper-harmonic power relative to the fundamental.",
        ),
    )
    for label, b, a, unit, digits, direction, valid_before, valid_after, note in diagnostics:
        row = _row(label, b if valid_before else None, a if valid_after else None, unit, direction, note)
        row["before"] = measured(b, digits, unit, detected=valid_before)
        row["after"] = measured(a, digits, unit, detected=valid_after) if has_comparison else ""
        if not has_comparison:
            row["change"] = ""
            row["status"] = "Measured" if valid_before else "Clear"
        rows.append(row)

    if has_comparison and comparison.get("residual_hum_power_db") is not None:
        rows.append(
            {
                "metric": "Residual hum power",
                "before": "",
                "after": _fmt(comparison.get("residual_hum_power_db"), 2, "dBFS"),
                "change": "",
                "direction": "lower",
                "status": "Residual",
                "note": "Modeled hum-family power remaining after the selected processing stage.",
            }
        )

    harmonic_rows = comparison.get("harmonics", []) if has_comparison else before.get("detected_harmonics", [])
    for item in harmonic_rows if isinstance(harmonic_rows, list) else []:
        if not isinstance(item, dict):
            continue
        harmonic_index = int(item.get("harmonic_index", 0) or 0)
        frequency_hz = item.get("frequency_hz")
        label = (
            f"H{harmonic_index} · {float(frequency_hz):.2f} Hz level"
            if isinstance(frequency_hz, (int, float))
            else f"H{harmonic_index} level"
        )
        before_power = item.get("before_power_db", item.get("tone_power_dbfs"))
        after_power = item.get("after_power_db")
        attenuation_db = item.get("attenuation_db")
        rows.append(
            {
                "metric": label,
                "before": _fmt(before_power, 2, "dBFS"),
                "after": _fmt(after_power, 2, "dBFS") if has_comparison and after_power is not None else "",
                "change": f"{float(attenuation_db):+.2f} dB attenuation" if isinstance(attenuation_db, (int, float)) else "",
                "direction": "lower power / higher attenuation",
                "status": "Improved" if isinstance(attenuation_db, (int, float)) and attenuation_db > 0 else "Measured",
                "note": "Absolute narrow-band harmonic level and synchronized attenuation when available.",
            }
        )

    return [_mark_rejected_candidate(row) for row in rows] if rejected else rows


def _comparison_rows(
    result: dict[str, Any], group: dict[str, Any]
) -> list[dict[str, Any]]:
    sec, rejected = _comparison_for_display(result, str(group["key"]))
    meta = {m["key"]: m for m in group["metrics"]}
    if not sec and str(group["key"]) in {"speech_quality", "speech_preservation"}:
        quality = result.get("quality", {}).get("before", {}) or {}
        nisqa = quality.get("nisqa", {}) if isinstance(quality.get("nisqa"), dict) else {}
        dnsmos = quality.get("dnsmos", {}) if isinstance(quality.get("dnsmos"), dict) else {}
        nisqa_values = nisqa.get("values", {}) if nisqa.get("available") else {}
        dnsmos_values = dnsmos.get("values", {}) if dnsmos.get("available") else {}
        direct = {
            "nisqa_overall": nisqa_values.get("mos"),
            "nisqa_noisiness": nisqa_values.get("noisiness"),
            "nisqa_coloration": nisqa_values.get("coloration"),
            "nisqa_discontinuity": nisqa_values.get("discontinuity"),
            "nisqa_loudness": nisqa_values.get("loudness"),
            "dnsmos_background": dnsmos_values.get("mos_background"),
            "dnsmos_overall": dnsmos_values.get("mos_overall"),
            "dnsmos_signal": dnsmos_values.get("mos_signal"),
        }
        return [
            {
                "metric": item["label"],
                "before": _fmt(direct.get(key), 2, item["unit"]),
                "after": "",
                "change": "",
                "direction": item["direction"],
                "status": "Predicted" if direct.get(key) is not None else "Not available",
                "note": "No-reference quality-model estimate for the selected audio.",
            }
            for key, item in meta.items()
        ]
    rows = []
    for key, m in meta.items():
        x = sec.get(key, {}) if isinstance(sec.get(key), dict) else {}
        if not x and key == "nisqa_loudness":
            before_quality = result.get("quality", {}).get("before", {}) or {}
            after_quality = result.get("quality", {}).get("after", {}) or {}
            before_nisqa = before_quality.get("nisqa", {}) if isinstance(before_quality.get("nisqa"), dict) else {}
            after_nisqa = after_quality.get("nisqa", {}) if isinstance(after_quality.get("nisqa"), dict) else {}
            x = {
                "before": (before_nisqa.get("values", {}) or {}).get("loudness") if before_nisqa.get("available") else None,
                "after": (after_nisqa.get("values", {}) or {}).get("loudness") if after_nisqa.get("available") else None,
                "desired": "higher",
            }
        row = _row(
            m["label"],
            x.get("before"),
            x.get("after"),
            m["unit"],
            x.get("desired", m["direction"]),
        )
        rows.append(_mark_rejected_candidate(row) if rejected else row)
    return rows


def _group_note(result: dict[str, Any], key: str) -> tuple[str, str]:
    acceptance = result.get("enhancement", {}).get("acceptance", {})
    reverted = bool(acceptance.get("reverted"))
    rejection = str(acceptance.get("reason", "")).strip()
    if key == "noise":
        n = result.get("enhancement", {}).get("noise", {})
        method = str(n.get("method_label", n.get("method", "Not applied")))
        note = str(n.get("reason", "")) + (
            " " + str(n.get("recommendation_reason", ""))
            if n.get("recommendation_reason")
            else ""
        )
        if n.get("automatic_backoff_applied"):
            note += (
                " Automatic quality-safe backoff retained this result at "
                f"strength {n.get('strength')}, spectral floor {n.get('spectral_floor_db')} dB, "
                f"and speech-absence gain {n.get('speech_absence_gain_db')} dB."
            )
        selection = acceptance.get("selection", {})
        if int(selection.get("candidate_count", 0) or 0) > 1:
            note += (
                f" Auto selected {selection.get('selected_candidate')} from "
                f"{selection.get('candidate_count')} synchronized candidates."
            )
        if reverted:
            return f"REVERTED · {method}", f"{rejection} {note}".strip()
        return method, note
    if key == "hum":
        h = result.get("enhancement", {}).get("hum", {})
        return str(h.get("method_label", "Not applied")), str(h.get("reason", ""))
    if key in {"speech_quality", "speech_preservation"}:
        if reverted:
            return (
                "REVERTED · Candidate quality audit",
                f"{rejection} Values below compare the original with the rejected candidate; the saved final output is the original.",
            )
        return (
            "Non-reference prediction",
            "NISQA and DNSMOS values are model predictions, not human MOS.",
        )
    if key == "healthy":
        h = result.get("fault_evidence", {}).get("healthy", {})
        return str(h.get("status", "No summary")), str(h.get("interpretation", ""))
    f = result.get("fault_evidence", {}).get("before", {}).get(key, {})
    return (
        f"Evidence level: {f.get('evidence_level', 'unavailable')}",
        str(f.get("interpretation") or f.get("reason") or "")
        + " This group independently characterizes the original recording; it is not treated as an enhancement target.",
    )


def build_view_model(
    result: dict[str, Any], schema: dict[str, Any] | None = None
) -> dict[str, Any]:
    result = deepcopy(result)
    # Schema 9 predates coloration and physical-signal acceptance checks. Re-audit
    # those completed runs for display without rewriting their immutable reports.
    if int(result.get("schema_version", 0) or 0) == 9:
        enhancement = result.get("enhancement", {})
        old_acceptance = enhancement.get("acceptance", {})
        applied = bool(
            enhancement.get("noise", {}).get("applied")
            or enhancement.get("hum", {}).get("applied")
        )
        if applied and not old_acceptance.get("reverted"):
            candidate_quality = old_acceptance.get("candidate_quality") or result.get(
                "quality", {}
            ).get("after", {})
            audited = evaluate_acceptance(
                result.get("quality", {}).get("before", {}),
                candidate_quality,
                enhancement_applied=True,
            )
            apply_physical_guardrails(
                audited,
                result.get("fault_evidence", {}).get("before", {}),
                result.get("fault_evidence", {}).get("after", {}),
            )
            previous = str(old_acceptance.get("status", "LEGACY"))
            if audited.get("status") != previous:
                audited["reason"] = (
                    f"Legacy run re-audited under current guardrails ({previous} → "
                    f"{audited.get('status')}). {audited.get('reason', '')}"
                )
            enhancement["acceptance"] = {**old_acceptance, **audited}

    confidence = result.get("fault_confidence")
    if not isinstance(confidence, dict) or not confidence.get("before"):
        analysis = result.get("analysis", {})
        faults = result.get("fault_evidence", {})
        quality = result.get("quality", {})
        confidence = build_fault_confidence_report(
            analysis.get("before", {}) or {},
            analysis.get("after", {}) or {},
            faults.get("before", {}) or {},
            faults.get("after", {}) or {},
            quality.get("before", {}) or {},
            quality.get("after", {}) or {},
        )
    groups = []
    group_defs = (
        schema.get("groups", EVIDENCE_GROUPS)
        if isinstance(schema, dict)
        else EVIDENCE_GROUPS
    )
    for src in group_defs:
        g = deepcopy(src)
        key = g["key"]
        if key == "noise":
            rows = _noise_rows(result, g)
        elif key == "hum":
            rows = _hum_rows(result, g)
        elif key in {"speech_quality", "speech_preservation"}:
            rows = _comparison_rows(result, g)
        elif key == "healthy":
            h = result.get("fault_evidence", {}).get("healthy", {})
            rows = []
            for fault in h.get("supported_abnormal_evidence", []):
                rows.append(
                    {
                        "metric": "Supported abnormal evidence",
                        "before": str(fault).replace("_", " ").title(),
                        "after": "N/A",
                        "change": "N/A",
                        "direction": "summary",
                        "status": "Review",
                        "note": "",
                    }
                )
            if not rows:
                rows = [
                    {
                        "metric": "Abnormal evidence",
                        "before": "None strongly supported",
                        "after": "N/A",
                        "change": "N/A",
                        "direction": "summary",
                        "status": "Healthy supported",
                        "note": "Healthy is a summary, not a physical scalar.",
                    }
                ]
        else:
            before = (
                result.get("fault_evidence", {}).get("before", {}).get(key, {}) or {}
            )
            after = result.get("fault_evidence", {}).get("after", {}).get(key, {}) or {}
            rows = _fault_rows(g, before, after)
        note_title, note = _group_note(result, key)
        plots = []
        available_plots = (
            result.get("plots", {}) if isinstance(result.get("plots"), dict) else {}
        )
        for pk in g["plots"]:
            meta = PLOT_DEFINITIONS[pk]
            plots.append(
                {
                    "key": pk,
                    "title": meta["title"],
                    "description": meta["description"],
                    "research": meta["research"],
                    "generated": bool(available_plots.get(pk, False)),
                }
            )
        g.update({"rows": rows, "note_title": note_title, "note": note, "plots": plots})
        groups.append(g)

    comp = result.get("comparison", {})
    healthy = result.get("fault_evidence", {}).get("healthy", {})
    snr = comp.get("noise", {}).get("estimated_snr_db", {})
    hum = comp.get("hum", {})
    q = comp.get("speech_quality", {}).get("nisqa_overall", {})
    sig = comp.get("speech_preservation", {}).get("dnsmos_signal", {})
    acceptance = result.get("enhancement", {}).get("acceptance", {})
    integrity = result.get("input_integrity", {})
    warning_count = int(integrity.get("warning_count", 0) or 0)
    disposition = str(acceptance.get("status") or "LEGACY")
    disposition_detail = str(
        acceptance.get("reason")
        or healthy.get("status")
        or "No acceptance decision in this legacy run."
    )
    if warning_count:
        disposition_detail += f" Source decoder reported {warning_count} warning(s)."
    reverted = bool(acceptance.get("reverted"))
    if reverted:
        decision_banner = (
            f"REVERT - {disposition_detail} The final output is an exact restoration "
            "of the original. Metric cards show the rejected candidate so its effect remains auditable."
        )
        for group in groups:
            if group.get("key") in {
                "noise",
                "hum",
                "speech_quality",
                "speech_preservation",
            }:
                group["decision_banner"] = decision_banner
                group["disposition_state"] = "bad"
    cards = [
        {
            "title": "Estimated SNR",
            "value": _fmt(snr.get("after"), 1, "dB"),
            "detail": (
                "Final output restored to original"
                if reverted
                else f"{_fmt(snr.get('before'), 1, 'dB')} → {_fmt(snr.get('after'), 1, 'dB')}"
            ),
        },
        {
            "title": "Hum reduction",
            "value": _fmt(hum.get("total_hum_attenuation_db"), 1, "dB")
            if hum.get("detected_before")
            else "No supported hum",
            "detail": f"Family {_fmt(hum.get('hum_family'), 1, 'Hz')}"
            if hum.get("detected_before")
            else "Cancellation not required",
        },
        {
            "title": "Predicted quality",
            "value": _fmt(q.get("after"), 2),
            "detail": f"NISQA overall change {_fmt(_change(q.get('before'), q.get('after')), 2)}",
        },
        {
            "title": "Speech preservation",
            "value": _fmt(sig.get("after"), 2),
            "detail": f"DNSMOS SIG change {_fmt(_change(sig.get('before'), sig.get('after')), 2)}",
        },
        {"title": "Disposition", "value": disposition, "detail": disposition_detail},
    ]
    audio = result.get("audio", {})
    methods = []
    for k in ("hum", "noise"):
        x = result.get("enhancement", {}).get(k, {})
        decision = str(x.get("reason", ""))
        if k == "noise" and x.get("automatic_backoff_applied"):
            decision += (
                " Automatic conservative backoff was applied after the first candidate "
                "failed the perceptual guardrail."
            )
        methods.append(
            {
                "stage": k.title(),
                "method": x.get("method_label", x.get("method", "Not applied")),
                "decision": decision,
                "research_basis": ", ".join(x.get("research_basis", [])),
                "implementation_note": x.get("implementation_note", ""),
            }
        )
    attempts = acceptance.get("attempts", [])
    selection = acceptance.get("selection", {})
    if len(attempts) > 1:
        audit = "; ".join(
            f"{attempt.get('candidate')}: {attempt.get('status')} "
            f"({float(attempt.get('estimated_snr_delta_db', 0.0)):+.2f} dB)"
            for attempt in attempts
        )
        methods.append(
            {
                "stage": "Automatic selection",
                "method": str(selection.get("selected_candidate", "Not recorded")),
                "decision": str(selection.get("policy", "")),
                "research_basis": "NISQA, DNSMOS, level-matched minimum-statistics SNR",
                "implementation_note": f"Candidate audit — {audit}",
            }
        )
    methods.append(
        {
            "stage": "Acceptance",
            "method": "Perceptual regression controller",
            "decision": disposition_detail,
            "research_basis": "",
            "implementation_note": "Material regression is automatically reverted; minor regression is retained only with an explicit warning.",
        }
    )
    return {
        "run_id": result.get("run_id"),
        "created_at": result.get("created_at"),
        "source": result.get("source_audio_path"),
        "request": result.get("request", {}),
        "report_path": result.get("report_path"),
        "run_root": str(
            result.get("run_root")
            or (
                Path(str(result.get("report_path", ""))).parent.parent
                if result.get("report_path")
                else ""
            )
        ),
        "audio": {
            "original_path": audio.get("original", {}).get("path"),
            "enhanced_path": audio.get("enhanced", {}).get("path"),
            "candidate_path": audio.get("candidate", {}).get("path"),
            "duration_seconds": audio.get("original", {}).get("duration_seconds"),
            "sample_rate": audio.get("original", {}).get("sample_rate"),
        },
        "acceptance": {
            "status": disposition,
            "reverted": reverted,
            "reason": disposition_detail,
        },
        "cards": cards,
        "fault_confidence": confidence,
        "groups": groups,
        "methods": methods,
        "methodology_notes": result.get("methodology_notes", []),
        "research": result.get("research", {}),
    }


def _cli() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Build the AeroCom GUI-neutral presentation model from a result report."
    )
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = json.loads(args.report.read_text(encoding="utf-8"))
    print(json.dumps(build_view_model(result, evidence_schema()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

