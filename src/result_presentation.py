from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import CLASS_LABELS
from src.fusion import evidence_weighted_composition


def title_label(value: Any) -> str:
    return str(value).replace("_", " ").title()


def class_color(label: str) -> str:
    colors = {
        "healthy": "#31dcc9",
        "noise": "#7dd3fc",
        "clipping": "#f59e0b",
        "frequency_drift": "#8b5cf6",
        "fading": "#22c55e",
        "band_limited": "#38bdf8",
        "hum_interference": "#f472b6",
    }
    return colors.get(str(label), "#94a3b8")


def status_text(value: Any) -> str:
    labels = {
        "known_fault_studio_multi_fault": "Multi-Fault Result",
        "known_fault_studio_fault": "Fault Result",
        "hybrid_multi_fault_detected": "Hybrid Multi-Fault Detected",
        "single_fault_likely": "Single Fault Likely",
        "healthy_or_unclear": "Healthy Or Unclear",
        "possible_secondary_faults": "Possible Secondary Faults",
    }
    return labels.get(str(value), title_label(value))


def short_path_text(value: Any) -> str:
    if not value:
        return "-"
    path = Path(str(value))
    if path.name:
        parent = path.parent.name
        return f"{path.name} ({parent})" if parent else path.name
    return str(value)


def intensity_label(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    labels = {
        "low": "Low intensity",
        "medium": "Medium intensity",
        "high": "High intensity",
    }
    return labels.get(normalized, title_label(value) if value else "Unknown intensity")


def _fault_payload_from_sidecar(audio_path: Path) -> dict[str, Any] | None:
    for sidecar in (audio_path.with_suffix(".faults.json"), audio_path.with_suffix(".json")):
        if not sidecar.exists():
            continue
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("applied_faults"):
            return payload
    return None


def fault_payload_for_audio_path(path: Path | str) -> dict[str, Any] | None:
    audio_path = Path(path)
    payload = _fault_payload_from_sidecar(audio_path)
    if payload is not None:
        return payload
    try:
        from src.fault_metadata import read_wav_fault_metadata

        payload = read_wav_fault_metadata(audio_path)
    except Exception:
        payload = None
    if isinstance(payload, dict) and payload.get("applied_faults"):
        return payload
    return None


def faulted_audio_description(result: dict[str, Any] | None) -> str:
    if not isinstance(result, dict):
        return ""
    faults = []
    intensity = str(result.get("intensity") or result.get("severity") or "")
    for fault in result.get("applied_faults", []) or []:
        if not isinstance(fault, dict):
            continue
        label = str(fault.get("label") or title_label(fault.get("fault", ""))).strip()
        if label and label not in faults:
            faults.append(label)
        if not intensity:
            intensity = str(fault.get("intensity") or fault.get("severity") or "")
    if not faults:
        return ""
    return f"Faulted audio | {' + '.join(faults)} | {intensity_label(intensity)}"


def faulted_audio_description_for_path(path: Path | str) -> str:
    return faulted_audio_description(fault_payload_for_audio_path(path))


def percent(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "--"


def number(value: Any) -> str:
    try:
        return f"{float(value):.3f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "--"


def float_or_zero(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def audio_metadata_text(path: Path | str) -> str:
    audio_path = Path(path)
    parts = [f"Type: {audio_path.suffix.lower() or 'unknown'}"]
    try:
        size_mb = audio_path.stat().st_size / (1024 * 1024)
        parts.append(f"Size: {size_mb:.2f} MB")
    except OSError:
        pass
    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        duration = info.frames / float(info.samplerate) if info.samplerate else 0.0
        parts.extend(
            [
                f"Duration: {duration:.2f}s",
                f"Source rate: {info.samplerate} Hz",
                f"Channels: {info.channels}",
            ]
        )
    except Exception:
        parts.append("Detailed audio metadata will be available after standardization.")
    return "   |   ".join(parts)


def model_summary_text(path_text: str) -> str:
    if not path_text:
        return "No model selected."
    path = Path(path_text)
    if not path.exists():
        return f"Model file not found: {path.name or path_text}"
    if path.suffix.lower() != ".json":
        return f"Checkpoint: {path.name}"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return f"Could not read ensemble manifest: {exc}"

    members = manifest.get("members", [])
    ensemble_type = str(manifest.get("type", "ensemble")).replace("aerocom_", "").replace("_", " ").title()
    fusion = "weighted average"
    if manifest.get("stacker"):
        fusion += " + stacker"
    return f"{ensemble_type} | {len(members)} members | {fusion}"


def ensemble_contribution_rows(path_text: str) -> tuple[list[tuple[str, str, float]], str | None]:
    if not path_text:
        return [], "Contribution controls are available for ensemble manifests."
    path = Path(path_text)
    if not path.exists() or path.suffix.lower() != ".json":
        return [], "Contribution controls are available for ensemble manifests."
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return [], f"Could not load contribution controls: {exc}"
    members = list(manifest.get("members", []))
    total = sum(max(0.0, float_or_zero(member.get("weight", 0.0))) for member in members) or 1.0
    rows: list[tuple[str, str, float]] = []
    for member in members:
        key = str(member.get("name") or Path(str(member.get("path", ""))).name)
        percent_value = max(0.0, float_or_zero(member.get("weight", 0.0))) / total * 100.0
        rows.append((key, vote_model_display_name(key), percent_value))
    return rows, None


def probable_probability_items(probabilities: dict[str, Any], threshold: float = 0.01) -> list[tuple[str, float]]:
    parsed: list[tuple[str, float]] = []
    for label in CLASS_LABELS:
        parsed.append((label, float_or_zero(probabilities.get(label, 0.0))))
    parsed.sort(key=lambda item: item[1], reverse=True)
    visible = [item for item in parsed if item[1] >= threshold]
    for item in parsed[:2]:
        if item not in visible:
            visible.append(item)
    visible.sort(key=lambda item: item[1], reverse=True)
    return visible


def confidence_basis_values(item: dict[str, Any]) -> dict[str, float]:
    basis = item.get("confidence_basis", {})
    if isinstance(basis, dict) and basis:
        return {
            "reference": float_or_zero(basis.get("reference_support")),
            "average": float_or_zero(basis.get("model_average_support")),
            "peak": float_or_zero(basis.get("model_peak_support")),
            "segments": float_or_zero(basis.get("segment_support")),
            "signal": float_or_zero(basis.get("signal_support")),
        }
    average_probability = float_or_zero(item.get("average_probability"))
    peak_probability = float_or_zero(item.get("peak_segment_probability"))
    segment_share = float_or_zero(item.get("segment_share"))
    signal_score = float_or_zero(item.get("signal_score"))
    signal_support = signal_score if bool(item.get("signal_detected")) else signal_score * 0.50
    return {
        "reference": 0.0,
        "average": min(1.0, average_probability / 0.25) if average_probability > 0 else 0.0,
        "peak": min(1.0, peak_probability / 0.50) if peak_probability > 0 else 0.0,
        "segments": max(0.0, min(1.0, segment_share)),
        "signal": max(0.0, min(1.0, signal_support)),
    }


def evidence_display_confidence(item: dict[str, Any]) -> float:
    reported = float_or_zero(item.get("report_confidence", item.get("evidence_score", 0.0)))
    return float(max(0.0, min(0.98, reported)))


def healthy_confidence_item(result: dict[str, Any], has_fault_items: bool) -> tuple[str, float, str] | None:
    probabilities = result.get("probabilities", {})
    healthy_probability = float_or_zero(probabilities.get("healthy")) if isinstance(probabilities, dict) else 0.0
    predicted = str(result.get("predicted_class", ""))
    multi = result.get("multi_fault_summary", {})
    status = str(multi.get("status", "")) if isinstance(multi, dict) else ""
    should_show = (
        predicted == "healthy"
        or status == "healthy_or_unclear"
        or healthy_probability >= 0.05
        or not has_fault_items
    )
    if not should_show:
        return None
    label = "Healthy" if predicted == "healthy" or status == "healthy_or_unclear" else "Healthy Evidence"
    return ("healthy", float(max(0.0, min(1.0, healthy_probability))), label)


def fault_confidence_items(result: dict[str, Any]) -> list[tuple[str, float, str]]:
    multi = result.get("multi_fault_summary", {})
    evidence = multi.get("class_evidence", []) if isinstance(multi, dict) else []
    predicted = str(result.get("predicted_class", ""))
    probabilities = result.get("probabilities", {})
    if not isinstance(probabilities, dict):
        probabilities = {}
    items: list[tuple[str, float, str]] = []
    if isinstance(evidence, list):
        for item in evidence:
            label = str(item.get("class_name", ""))
            if label not in CLASS_LABELS:
                continue
            decision = str(item.get("decision", "not_reported"))
            if decision not in {"confirmed", "detected", "possible"}:
                continue
            display_decision = {
                "confirmed": "Confirmed",
                "detected": "Detected",
                "possible": "Possible",
            }.get(decision, "Model")
            if predicted == "healthy" and label != "healthy" and display_decision in {"Detected", "Possible"}:
                display_decision = "Review"
            class_probability = float(max(0.0, min(1.0, float_or_zero(probabilities.get(label)))))
            items.append((label, class_probability, display_decision))

    # A reporting threshold determines the decision, not whether a nonzero
    # model probability exists. Keep the strongest secondary probabilities in
    # view so low sensitivity cannot make the composition falsely read 100%
    # Healthy while the ensemble still assigns probability to fault classes.
    if probabilities:
        existing_labels = {label for label, _value, _decision in items}
        fault_probabilities = sorted(
            (
                (label, float(max(0.0, min(1.0, float_or_zero(probabilities.get(label))))))
                for label in CLASS_LABELS
                if label != "healthy" and label not in existing_labels
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        strongest_fault = max(
            (float(max(0.0, min(1.0, float_or_zero(probabilities.get(label))))) for label in CLASS_LABELS if label != "healthy"),
            default=0.0,
        )
        visibility_floor = max(0.01, strongest_fault * 0.25)
        visible_secondary = [item for item in fault_probabilities if item[1] >= visibility_floor][:3]
        strongest_remaining = fault_probabilities[0][1] if fault_probabilities else 0.0
        if not visible_secondary and strongest_remaining >= 0.001:
            visible_secondary = fault_probabilities[:1]
        items.extend((label, value, "Model") for label, value in visible_secondary)

    healthy_item = healthy_confidence_item(result, bool(items))
    if healthy_item is not None:
        items.append(healthy_item)
    if not items:
        return [(label, value, "Model") for label, value in probable_probability_items(probabilities)]
    order = {"Healthy": 4, "Confirmed": 3, "Detected": 2, "Review": 1, "Possible": 1, "Model": 0}
    items.sort(key=lambda item: (1 if item[0] == predicted else 0, order.get(item[2], 0), item[1]), reverse=True)
    return items


def normalized_composition_items(
    result: dict[str, Any],
    confidence_items: list[tuple[str, float, str]] | None = None,
) -> list[tuple[str, float, float, str]]:
    fusion = result.get("fusion", {})
    composition = fusion.get("composition", {}) if isinstance(fusion, dict) else {}
    composition_mode = str(fusion.get("composition_mode", "")) if isinstance(fusion, dict) else ""
    fused_segments = fusion.get("segment_results", []) if isinstance(fusion, dict) else []
    if isinstance(fused_segments, list) and fused_segments:
        composition = evidence_weighted_composition(
            fused_segments,
            fusion.get("scores", {}) if isinstance(fusion.get("scores"), dict) else {},
            fusion.get("thresholds", {}) if isinstance(fusion.get("thresholds"), dict) else {},
        )
        composition_mode = "evidence_weighted_probability_allocation"
    if isinstance(composition, dict) and composition and composition_mode != "overlapping_temporal_presence":
        include_all_classes = composition_mode == "evidence_weighted_probability_allocation"
        items = [
            (label, float_or_zero(result.get("probabilities", {}).get(label)), float_or_zero(share), "Analyzed Share")
            for label, share in composition.items()
            if label in CLASS_LABELS and (include_all_classes or float_or_zero(share) > 0.0005)
        ]
        total = sum(item[2] for item in items)
        if total > 0:
            normalized = [
                (label, score, min(1.0, max(0.0, share / total)), decision)
                for label, score, share, decision in items
            ]
            normalized.sort(key=lambda item: item[2], reverse=True)
            return normalized

    # Older saved Fault Studio reports used overlapping metadata presence for
    # composition. Rebuild those views from their stored raw fused segment
    # scores so reopening history still produces a genuine 100% allocation.
    if composition_mode == "overlapping_temporal_presence" and isinstance(fused_segments, list):
        legacy_totals = {label: 0.0 for label in CLASS_LABELS}
        total_duration = 0.0
        for segment in fused_segments:
            if not isinstance(segment, dict):
                continue
            duration = max(
                0.0,
                float_or_zero(segment.get("end_seconds")) - float_or_zero(segment.get("start_seconds")),
            )
            scores = segment.get("scores", {})
            if duration <= 0.0 or not isinstance(scores, dict):
                continue
            bounded = {label: max(0.0, float_or_zero(scores.get(label))) for label in CLASS_LABELS}
            score_total = sum(bounded.values())
            if score_total <= 0.0:
                continue
            for label, score in bounded.items():
                legacy_totals[label] += duration * score / score_total
            total_duration += duration
        if total_duration > 0.0:
            rebuilt = [
                (label, share / total_duration, share / total_duration, "Analyzed Share")
                for label, share in legacy_totals.items()
                if share / total_duration > 0.0005
            ]
            normalized_total = sum(item[2] for item in rebuilt)
            rebuilt = [
                (label, score, share / normalized_total, decision)
                for label, score, share, decision in rebuilt
            ]
            rebuilt.sort(key=lambda item: item[2], reverse=True)
            return rebuilt

    segments = result.get("segment_predictions", [])
    standardization = result.get("audio_standardization", {})
    active_duration = 0.0
    if isinstance(standardization, dict):
        active_duration = float_or_zero(
            standardization.get("active_duration_seconds", standardization.get("source_duration_seconds"))
        )
    if isinstance(segments, list) and segments:
        duration_totals: dict[str, float] = {label: 0.0 for label in CLASS_LABELS}
        for index, segment in enumerate(segments):
            if not isinstance(segment, dict):
                continue
            label = str(segment.get("predicted_class", ""))
            if label not in duration_totals:
                continue
            start = float_or_zero(segment.get("start_seconds"))
            end = float_or_zero(segment.get("end_seconds"))
            if active_duration > 0:
                start = min(max(0.0, start), active_duration)
                end = min(max(start, end), active_duration)
            duration = max(0.0, end - start)
            if duration <= 0:
                duration = 1.0
            duration_totals[label] += duration
        total_duration = sum(duration_totals.values())
        if total_duration > 0:
            items_from_time = [
                (label, duration / total_duration, duration / total_duration, "Time Share")
                for label, duration in duration_totals.items()
                if duration > 0
            ]
            items_from_time.sort(key=lambda item: item[2], reverse=True)
            return items_from_time

    fallback_items = confidence_items if confidence_items is not None else fault_confidence_items(result)
    usable = [
        (label, float(max(0.0, min(1.0, value))), decision)
        for label, value, decision in fallback_items
        if float(max(0.0, min(1.0, value))) > 0
    ]
    total = sum(score for _label, score, _decision in usable)
    if total <= 0:
        return []
    normalized = [(label, score, score / total, decision) for label, score, decision in usable]
    normalized.sort(key=lambda item: item[2], reverse=True)
    return normalized


def normalized_ensemble_confidence_items(
    result: dict[str, Any],
    confidence_items: list[tuple[str, float, str]] | None = None,
) -> list[tuple[str, float, float]]:
    """Return raw fused support and its relative share for the confidence pie."""
    fusion = result.get("fusion", {})
    scores = fusion.get("scores", {}) if isinstance(fusion, dict) else {}
    if not isinstance(scores, dict) or not scores:
        scores = result.get("probabilities", {})
    if not isinstance(scores, dict):
        return []

    items = confidence_items if confidence_items is not None else fault_confidence_items(result)
    visible_labels = [label for label, _value, _decision in items if label in CLASS_LABELS]
    if not visible_labels:
        visible_labels = [label for label in CLASS_LABELS if float_or_zero(scores.get(label)) > 0]

    unique_labels = list(dict.fromkeys(visible_labels))
    raw_items = [
        (label, float(max(0.0, min(1.0, float_or_zero(scores.get(label))))))
        for label in unique_labels
    ]
    total = sum(score for _label, score in raw_items)
    if total <= 0:
        return []
    normalized = [(label, score, score / total) for label, score in raw_items]
    normalized.sort(key=lambda item: item[2], reverse=True)
    return normalized


def display_confidence_value(result: dict[str, Any]) -> float:
    raw_confidence = float_or_zero(result.get("confidence", 0.0))
    if str(result.get("predicted_class", "")) == "healthy":
        return float(max(0.0, min(1.0, raw_confidence)))
    multi = result.get("multi_fault_summary", {})
    detected = set(str(label) for label in multi.get("detected_faults", []) or []) if isinstance(multi, dict) else set()
    target_labels = detected
    evidence = multi.get("class_evidence", []) if isinstance(multi, dict) else []
    values: list[float] = []
    if isinstance(evidence, list) and target_labels:
        for item in evidence:
            if str(item.get("class_name", "")) not in target_labels:
                continue
            if str(item.get("decision", "")) not in {"confirmed", "detected", "possible"}:
                continue
            values.append(evidence_display_confidence(item))
    if values:
        return float(max(0.0, min(1.0, sum(values) / len(values))))
    return float(max(0.0, min(1.0, raw_confidence)))


def branch_label_stats(label: str, votes: list[dict[str, Any]]) -> dict[str, Any]:
    total = max(1, len(votes))
    top_votes = [vote for vote in votes if str(vote.get("predicted_class")) == label]
    class_probabilities: list[float] = []
    for vote in votes:
        probabilities = vote.get("display_probabilities") or vote.get("probabilities", {})
        if isinstance(probabilities, dict) and label in probabilities:
            class_probabilities.append(float_or_zero(probabilities.get(label)))
    if class_probabilities:
        return {
            "total": total,
            "top_count": len(top_votes),
            "has_probabilities": True,
            "mean_probability": sum(class_probabilities) / len(class_probabilities),
            "peak_probability": max(class_probabilities),
            "probability_count": sum(1 for value in class_probabilities if value >= 0.20),
            "mean_top_confidence": 0.0,
        }
    mean_top_confidence = (
        sum(float_or_zero(vote.get("confidence")) for vote in top_votes) / len(top_votes)
        if top_votes else 0.0
    )
    return {
        "total": total,
        "top_count": len(top_votes),
        "has_probabilities": False,
        "mean_probability": 0.0,
        "peak_probability": 0.0,
        "probability_count": 0,
        "mean_top_confidence": mean_top_confidence,
    }


def branch_basis_text(feature: str) -> str:
    normalized = feature.lower()
    if "stft" in normalized:
        return "short-time frequency texture and transient patterns"
    if "mel" in normalized:
        return "perceptual frequency-band energy and broad spectral shape"
    if "hand" in normalized or "enhanced" in normalized:
        return "engineered acoustic statistics, clipping, hum, bandwidth, and drift cues"
    if "binary_classifier" in normalized:
        return "six validation-thresholded one-vs-rest acoustic classifiers"
    if "dsp" in normalized:
        return "independent physical measurements with per-fault reliability"
    if "fusion" in normalized:
        return "scope-aware weighted support from AI, fault classifiers, and physical DSP evidence"
    return "member probability and segment-level agreement"


def branch_vote_summary(
    model_name: str,
    model_votes: list[dict[str, Any]],
    grouped: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    predictions = Counter(str(vote.get("predicted_class", "unknown")) for vote in model_votes)
    top_prediction, top_count = predictions.most_common(1)[0]
    mean_confidence = sum(float_or_zero(vote.get("confidence")) for vote in model_votes) / max(1, len(model_votes))
    contribution = float_or_zero(model_votes[0].get("normalized_weight", model_votes[0].get("weight", 1.0)))
    if contribution > 1.0:
        total_weight = sum(float_or_zero(group[0].get("weight", 0.0)) for group in grouped.values()) or contribution
        contribution = contribution / total_weight
    feature = str(model_votes[0].get("feature_type", "unknown")).upper()
    return {
        "model": str(model_name),
        "feature": feature,
        "contribution": float(max(0.0, min(1.0, contribution))),
        "vote": top_prediction,
        "agreement_count": top_count,
        "segment_count": len(model_votes),
        "mean_confidence": mean_confidence,
        "basis": branch_basis_text(feature),
    }


def vote_model_display_name(model_name: str) -> str:
    normalized = str(model_name).lower()
    if "enhanced" in normalized or "feature classifier" in normalized or "handcrafted" in normalized:
        return "Feature Model"
    if "stft" in normalized:
        return "STFT CNN"
    if "mel" in normalized:
        return "Mel CNN"
    if "classifier" in normalized:
        return "Fault Classifiers"
    if "dsp" in normalized:
        return "DSP Evidence"
    if "fusion" in normalized:
        return "Final Fusion"
    return str(model_name)


def selected_vote_labels(result: dict[str, Any]) -> list[str]:
    labels: list[str] = []

    def add(label: Any) -> None:
        text = str(label)
        if text in CLASS_LABELS and text not in labels:
            labels.append(text)

    add(result.get("predicted_class", ""))
    multi = result.get("multi_fault_summary", {})
    if isinstance(multi, dict):
        for label in multi.get("detected_faults", []) or []:
            add(label)
        for label in multi.get("possible_secondary_faults", []) or []:
            add(label)
    for label, _confidence, _decision in fault_confidence_items(result):
        add(label)
    grouped_votes: dict[str, list[dict[str, Any]]] = {}
    for vote in result.get("model_votes", []) or []:
        if isinstance(vote, dict):
            grouped_votes.setdefault(str(vote.get("model", "source")), []).append(vote)
    source_candidates: list[tuple[str, float]] = []
    for source_votes in grouped_votes.values():
        means = {
            label: branch_label_stats(label, source_votes)["mean_probability"]
            for label in CLASS_LABELS
        }
        ranked = sorted(means.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            continue
        add(ranked[0][0])
        strongest = ranked[0][1]
        source_candidates.extend(
            (label, score)
            for label, score in ranked[1:]
            if score >= max(0.10, strongest * 0.35)
        )
    for label, _score in sorted(source_candidates, key=lambda item: item[1], reverse=True):
        add(label)
    if not labels:
        probabilities = result.get("probabilities", {})
        for label, _value in probable_probability_items(probabilities if isinstance(probabilities, dict) else {})[:3]:
            add(label)
    return labels[:5]


def combined_vote_items(result: dict[str, Any]) -> list[tuple[str, float, str]]:
    probabilities = result.get("display_probabilities") or result.get("probabilities", {})
    if not isinstance(probabilities, dict):
        probabilities = {}
    confidence_items = {label: decision for label, _value, decision in fault_confidence_items(result)}
    items: list[tuple[str, float, str]] = []
    for label in selected_vote_labels(result):
        if label in probabilities:
            items.append((label, float_or_zero(probabilities.get(label)), confidence_items.get(label, "Model")))
    if items:
        return items
    probabilities = result.get("probabilities", {})
    return [
        (label, value, "Model")
        for label, value in probable_probability_items(probabilities if isinstance(probabilities, dict) else {})[:5]
    ]


def ordered_vote_labels(result: dict[str, Any]) -> list[str]:
    labels = selected_vote_labels(result)
    combined_map = {label: confidence for label, confidence, _decision in combined_vote_items(result)}
    return sorted(labels, key=lambda label: combined_map.get(label, 0.0), reverse=True)


def model_display_vote_label(model_votes: list[dict[str, Any]], selected_labels: list[str]) -> str:
    display_predictions = [str(vote.get("display_predicted_class", "")) for vote in model_votes if vote.get("display_predicted_class")]
    if display_predictions:
        return Counter(display_predictions).most_common(1)[0][0]
    scores = {label: branch_label_stats(label, model_votes)["mean_probability"] for label in CLASS_LABELS}
    if any(value > 0 for value in scores.values()):
        return max(scores, key=lambda label: scores[label])
    predictions = Counter(str(vote.get("predicted_class", "unknown")) for vote in model_votes)
    return predictions.most_common(1)[0][0] if predictions else "unknown"


def fault_report_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Fault Export Report",
        "",
        f"**Exported file:** `{result.get('exported_audio_path', '-')}`",
        f"**Source file:** `{result.get('source_audio_path', '-')}`",
        "",
        "## Export Settings",
        "",
        f"- Intensity: {intensity_label(result.get('intensity', result.get('severity', '-')))}",
        f"- Duration: {number(result.get('duration_seconds'))} seconds",
        f"- Sample rate: {result.get('sample_rate', '-')} Hz",
        f"- Channels: {result.get('channels', '-')}",
        "",
        "## Applied Faults",
        "",
    ]
    for fault in result.get("applied_faults", []):
        intensity = fault.get("intensity", fault.get("severity", "-"))
        lines.append(f"- **{fault.get('label', fault.get('fault', '-'))}** at `{intensity}` intensity")
    lines.extend(["", "The exported file is selected as the inference input."])
    return "\n".join(lines)


def transcription_report_markdown(result: dict[str, Any]) -> str:
    backend = result.get("backend", {})
    if not isinstance(backend, dict):
        backend = {}
    lines = [
        "# Whisper Transcription Report",
        "",
        f"- **Source file:** `{short_path_text(result.get('source_audio_path'))}`",
        f"- **Detected language:** {transcription_language_name(result.get('detected_language', 'unknown'))}",
        f"- **Model:** {result.get('model_name', '-')}",
        f"- **Backend:** {backend.get('backend', '-')}",
        f"- **Device:** {backend.get('device', '-')}",
        "",
        "## Native-Language Transcript",
        "",
    ]
    native_segments = result.get("native_segments", [])
    if native_segments:
        for segment in native_segments:
            lines.append(f"- `{segment.get('start')} - {segment.get('end')}` {segment.get('text', '')}")
    else:
        lines.append("- No native transcript segments returned.")
    lines.extend(["", "## English Translation", ""])
    english_segments = result.get("english_segments", [])
    if english_segments:
        for segment in english_segments:
            lines.append(f"- `{segment.get('start')} - {segment.get('end')}` {segment.get('text', '')}")
    else:
        lines.append("- No English translation segments returned.")
    warnings = result.get("backend_warnings", [])
    if warnings:
        lines.extend(["", "## Backend Notes", ""])
        for warning in warnings:
            lines.append(f"- {warning}")
    return "\n".join(lines)


def transcription_language_name(value: Any) -> str:
    """Resolve Whisper language codes to readable names when possible."""
    code = str(value or "unknown").strip().lower()
    try:
        from whisper.tokenizer import LANGUAGES

        name = LANGUAGES.get(code)
        if name:
            return str(name).title()
    except Exception:
        pass
    fallback = {
        "en": "English",
        "ur": "Urdu",
        "fr": "French",
        "de": "German",
        "es": "Spanish",
        "ar": "Arabic",
        "hi": "Hindi",
        "zh": "Chinese",
        "ru": "Russian",
        "tr": "Turkish",
        "pt": "Portuguese",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
    }
    return fallback.get(code, code.replace("_", " ").title())


def transcription_segments_text(segments: Any) -> str:
    """Return a portable timestamped transcript for clipboard/export use."""
    if not isinstance(segments, list):
        return ""
    lines: list[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text", "")).strip()
        if not text or segment.get("translation_missing"):
            continue
        start = str(segment.get("start", "00:00:00.000"))
        end = str(segment.get("end", start))
        lines.append(f"[{start} - {end}] {text}")
    return "\n".join(lines)


def transcription_segments_html(segments: Any, empty_message: str) -> str:
    """Render timestamped segments as readable blocks without HTML tables."""
    if not isinstance(segments, list):
        segments = []
    blocks: list[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        missing_translation = bool(segment.get("translation_missing"))
        text = html.escape(str(segment.get("text", "")).strip())
        if not text and not missing_translation:
            continue
        start = html.escape(str(segment.get("start", "00:00:00.000")))
        end = html.escape(str(segment.get("end", start)))
        content = (
            "<span style='color:#7f91a8;font-style:italic;'>"
            "No reliable translation for this native interval.</span>"
            if missing_translation
            else f"<span style='color:#edf4ff;'>{text}</span>"
        )
        blocks.append(
            "<p style='margin:0 0 12px 0;'>"
            f"<span style='color:#61e6ff;font-weight:700;'>[{start} - {end}]</span><br>"
            f"{content}"
            "</p>"
        )
    if not blocks:
        return f"<p style='color:#7f91a8;'>{html.escape(empty_message)}</p>"
    return "".join(blocks)
