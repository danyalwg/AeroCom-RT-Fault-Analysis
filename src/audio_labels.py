"""Context-aware, truthful display labels for audio variants and comparisons."""
from __future__ import annotations

from typing import Any, Iterable


FAULT_LABELS = {
    "noise": "Noise",
    "hum": "Hum",
    "hum_interference": "Hum",
    "clipping": "Clipping",
    "band_limited": "Band Limiting",
    "bandlimited": "Band Limiting",
    "fading": "Fading",
    "frequency_drift": "Frequency Drift",
}


def _fault_key(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("fault") or value.get("key") or value.get("label") or ""
    return str(value or "").strip().casefold().replace("-", "_").replace(" ", "_")


def fault_names(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    names: list[str] = []
    for value in values:
        key = _fault_key(value)
        name = FAULT_LABELS.get(key, str(value.get("label", "") if isinstance(value, dict) else "").strip())
        if name and name not in names:
            names.append(name)
    return names


def _join(names: Iterable[str]) -> str:
    values = list(names)
    if len(values) <= 2:
        return " + ".join(values)
    return ", ".join(values[:-1]) + " + " + values[-1]


def affected_input_label(faults: Any) -> str:
    names = fault_names(faults)
    if not names:
        return "Selected Recording"
    if names == ["Noise"]:
        return "Noisy Input"
    return f"{_join(names)}-Affected Input"


def _parent_faults(variant: dict[str, Any], variants: dict[str, Any]) -> list[str]:
    parent_key = str(variant.get("parent_key", "") or "")
    parent = variants.get(parent_key, {}) if parent_key else {}
    metadata = parent.get("metadata", {}) if isinstance(parent, dict) else {}
    return _metadata_faults(metadata)


def _metadata_faults(metadata: dict[str, Any]) -> list[str]:
    names = fault_names(metadata.get("faults", []))
    if names:
        return names
    analysis = metadata.get("analysis_result", {})
    fusion = analysis.get("fusion", {}) if isinstance(analysis, dict) else {}
    return fault_names(fusion.get("detected_faults", [])) if isinstance(fusion, dict) else []


def variant_display_label(
    variant: dict[str, Any], variants: dict[str, Any] | None = None
) -> str:
    variants = variants or {}
    metadata = variant.get("metadata", {}) if isinstance(variant, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    kind = str(metadata.get("kind", "variant")).casefold()

    if kind == "faulted":
        return affected_input_label(_metadata_faults(metadata))
    if kind == "enhanced":
        if str(metadata.get("disposition", "")).upper() == "BYPASS" or not metadata.get(
            "enhancement_applied", True
        ):
            return "Source Retained"
        corrected = [
            name for name in _parent_faults(variant, variants) if name in {"Noise", "Hum"}
        ]
        if corrected:
            return f"{_join(corrected)}-Reduced Output"
        return "Enhanced Output"
    if kind == "original":
        detected = _metadata_faults(metadata)
        if detected:
            return affected_input_label(detected)
        trust = str(metadata.get("baseline_status", "unverified")).casefold()
        if trust in {"known_clean", "generated_clean", "user_declared_clean", "controlled_baseline"}:
            return "Healthy Source"
        return "Source Recording"
    return str(variant.get("label", kind.replace("_", " ").title()))


def result_comparison_labels(result: dict[str, Any]) -> tuple[str, str]:
    request = result.get("request", {}) if isinstance(result, dict) else {}
    context = request.get("source_context", {}) if isinstance(request, dict) else {}
    context = context if isinstance(context, dict) else {}
    faults = context.get("faults", [])
    if not fault_names(faults):
        reference = result.get("reference_evaluation", {})
        condition = reference.get("test_condition", {}) if isinstance(reference, dict) else {}
        if isinstance(condition, dict):
            faults = condition.get("applied_faults", [])
    source = affected_input_label(faults)
    if source == "Selected Recording":
        source = "Analyzed Recording" if str(result.get("operational_mode", "")) == "analysis_only" else source

    acceptance = result.get("enhancement", {}).get("acceptance", {}) if isinstance(result, dict) else {}
    if acceptance.get("reverted"):
        return source, "Rejected Enhancement Candidate"
    if str(acceptance.get("status", "")).upper() == "BYPASS":
        return source, "Source Retained"
    corrected = [name for name in fault_names(faults) if name in {"Noise", "Hum"}]
    output = f"{_join(corrected)}-Reduced Output" if corrected else "Enhanced Output"
    return source, output
