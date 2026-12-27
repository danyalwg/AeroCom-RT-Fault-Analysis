from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np


FAULTS = ("noise", "clipping", "frequency_drift", "fading", "band_limited", "hum_interference")
MIN_REPORTING_OCCUPANCY = {
    # Clipping is sparse by construction: a recording can be severely clipped
    # even though only waveform peaks form saturation plateaus.
    "clipping": 0.005,
    # The other faults need evidence spanning a meaningful portion of the
    # analyzed recording before they become reportable.
    "noise": 0.075,
    "frequency_drift": 0.10,
    "fading": 0.10,
    "band_limited": 0.10,
    "hum_interference": 0.10,
}
DSP_ALIASES = {
    "broadband_noise": "noise",
    "clipping": "clipping",
    "frequency_drift": "frequency_drift",
    "fading_dropout": "fading",
    "band_limited": "band_limited",
    "hum_interference": "hum_interference",
}


def _clip(value: float) -> float:
    return float(np.clip(float(value), 1e-5, 1.0 - 1e-5))


def _logit(value: float) -> float:
    value = _clip(value)
    return math.log(value / (1.0 - value))


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + math.exp(-float(np.clip(value, -30.0, 30.0)))))


def _component_numeric_value(components: Any, key: str) -> float | None:
    if not isinstance(components, list):
        return None
    for component in components:
        if not isinstance(component, dict) or component.get("key") != key:
            continue
        value = component.get("value")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def _physical_temporal_occupancy(
    label: str,
    *,
    components: Any,
    dsp_result: dict[str, Any] | None,
) -> tuple[float | None, str | None, str | None]:
    """Return a literal time-occupancy measurement only when DSP measured one.

    DSP ``coverage_percent`` describes measurement completeness. It is not the
    duration affected by a fault and must never be reused as temporal occupancy.
    """

    if label == "clipping":
        value = _component_numeric_value(components, "clipped_frame_percent")
        if value is not None:
            return (
                float(np.clip(value / 100.0, 0.0, 1.0)),
                "fraction of full-recording analysis frames containing clipped samples",
                "clipped_frame_percent",
            )
    if label == "fading":
        value = _component_numeric_value(components, "low_level_occupancy")
        if value is not None:
            if value > 1.0:
                value /= 100.0
            return (
                float(np.clip(value, 0.0, 1.0)),
                "fraction of full-recording analysis frames below the adaptive level threshold",
                "low_level_occupancy",
            )
    if label == "hum_interference":
        hum = (dsp_result or {}).get("analysis", {}).get("before", {}).get("hum", {})
        if not isinstance(hum, dict) or not bool(hum.get("detected", False)):
            return None, None, None
        stationarity = hum.get("stationarity", {})
        value = stationarity.get("temporal_occupancy_percent") if isinstance(stationarity, dict) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return (
                float(np.clip(float(value) / 100.0, 0.0, 1.0)),
                "fraction of full-recording tracking blocks with a coherent supported hum family",
                "hum.stationarity.temporal_occupancy_percent",
            )
    if label == "noise":
        before = ((dsp_result or {}).get("analysis", {}).get("before", {}))
        value = before.get("broadband_noise_temporal_occupancy_percent")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return (
                float(np.clip(float(value) / 100.0, 0.0, 1.0)),
                (
                    "fraction of full-recording frames meeting the documented low-SNR and "
                    "broadband-flatness criteria after analysis-only harmonic rejection"
                ),
                "broadband_noise_temporal_occupancy_percent",
            )
    return None, None, None


def extract_dsp_support(dsp_result: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    before = (dsp_result or {}).get("fault_confidence", {}).get("before", {})
    for item in before.get("faults", []) if isinstance(before, dict) else []:
        label = DSP_ALIASES.get(str(item.get("key", "")))
        score = item.get("score_percent")
        if label is None or score is None or not item.get("available", True):
            continue
        support = float(np.clip(float(score) / 100.0, 0.0, 1.0))
        components = item.get("components", [])
        # Spectral prominence alone can make a very faint radio carrier look like
        # severe mains hum. Hum must also be audible relative to the signal.
        if label == "hum_interference" and isinstance(components, list):
            relative = next(
                (
                    component.get("support")
                    for component in components
                    if isinstance(component, dict)
                    and component.get("key") == "hum_to_active_speech_ratio"
                ),
                None,
            )
            if isinstance(relative, (int, float)):
                audibility = float(np.clip(float(relative), 0.0, 1.0))
                support *= 0.10 + 0.90 * audibility
        temporal_occupancy, occupancy_method, occupancy_metric = _physical_temporal_occupancy(
            label,
            components=components,
            dsp_result=dsp_result,
        )
        output[label] = {
            "support": support,
            "raw_support": float(np.clip(float(score) / 100.0, 0.0, 1.0)),
            "reliability": float(np.clip(float(item.get("reliability_percent", 0.0)) / 100.0, 0.0, 1.0)),
            "measurement_coverage": float(
                np.clip(float(item.get("coverage_percent", 0.0)) / 100.0, 0.0, 1.0)
            ),
            # Retained as an explicitly named compatibility field for older
            # report readers. Fusion never treats this as affected duration.
            "coverage": float(np.clip(float(item.get("coverage_percent", 0.0)) / 100.0, 0.0, 1.0)),
            "temporal_occupancy": temporal_occupancy,
            "temporal_occupancy_method": occupancy_method,
            "temporal_occupancy_metric": occupancy_metric,
            "level": str(item.get("level", "unknown")),
            "components": components,
            "limitation": str(item.get("limitation", "")),
        }
    return output


def _branch_probabilities(votes: list[dict[str, Any]], segment_index: int) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for vote in votes:
        if int(vote.get("segment_index", -1)) != segment_index:
            continue
        feature = str(vote.get("feature_type", "")).lower()
        if feature not in {"stft", "mel", "audio_features", "handcrafted_enhanced"}:
            continue
        branch = "feature" if feature in {"audio_features", "handcrafted_enhanced"} else feature
        probabilities = vote.get("probabilities", {})
        if isinstance(probabilities, dict):
            output[branch] = {str(key): float(value) for key, value in probabilities.items()}
    return output


def _pool(sources: list[dict[str, Any]]) -> tuple[float, float]:
    available = [source for source in sources if source.get("available", True) and float(source.get("weight", 0.0)) > 0.0]
    total = sum(float(source["weight"]) * float(source.get("reliability", 1.0)) for source in available)
    if total <= 1e-9:
        return 0.0, 0.0
    # Preserve disagreement. Log-odds pooling made a near-zero correlated CNN
    # output an absolute veto against independent DSP or one-vs-rest evidence.
    pooled = sum(
        float(source["weight"]) * float(source.get("reliability", 1.0)) * float(source["support"])
        for source in available
    ) / total
    disagreement = sum(
        float(source["weight"]) * float(source.get("reliability", 1.0)) * abs(float(source["support"]) - pooled)
        for source in available
    ) / total
    agreement = float(np.clip(1.0 - disagreement / 0.5, 0.0, 1.0))
    return pooled, agreement


def _fuse_group_support(
    label: str,
    *,
    ai_support: float | None,
    classifier_support: float | None,
    dsp_item: dict[str, Any] | None,
    active_fraction: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Fuse three source groups with explicit weights and scope applicability."""

    base_weights = {"ai_ensemble": 0.45, "fault_classifiers": 0.25, "dsp_evidence": 0.30}
    active_fraction = float(np.clip(active_fraction, 0.0, 1.0))
    scope = {"ai_ensemble": 1.0, "fault_classifiers": 1.0, "dsp_evidence": 1.0}
    if label == "noise":
        scope["ai_ensemble"] = max(0.08, active_fraction)
        scope["fault_classifiers"] = max(0.08, active_fraction)
    elif label in {"clipping", "hum_interference"}:
        scope["ai_ensemble"] = max(0.25, active_fraction)
        scope["fault_classifiers"] = max(0.25, active_fraction)

    raw: dict[str, float] = {}
    effective: dict[str, float] = {}
    if ai_support is not None:
        value = float(np.clip(ai_support, 0.0, 1.0))
        raw["ai_ensemble"] = value
        effective["ai_ensemble"] = base_weights["ai_ensemble"] * scope["ai_ensemble"] * 0.975
    if classifier_support is not None:
        value = float(np.clip(classifier_support, 0.0, 1.0))
        raw["fault_classifiers"] = value
        effective["fault_classifiers"] = base_weights["fault_classifiers"] * scope["fault_classifiers"] * 0.99
    if dsp_item is not None:
        value = float(np.clip(dsp_item.get("support", 0.0), 0.0, 1.0))
        reliability = float(np.clip(dsp_item.get("reliability", 0.0), 0.0, 1.0))
        raw["dsp_evidence"] = value
        effective["dsp_evidence"] = base_weights["dsp_evidence"] * (0.75 + 0.25 * reliability)
    total = sum(effective.values())
    if total <= 1e-9:
        return 0.0, {}
    score = sum(effective[key] * raw[key] for key in effective) / total
    return float(np.clip(score, 0.0, 1.0)), {
        **raw,
        **{f"effective_weight_{key}": value / total for key, value in effective.items()},
    }


def _temporal_summary(values: list[float]) -> float:
    """Summarize recording-wide support without treating one peak as the whole file."""

    if not values:
        return 0.0
    array = np.asarray(values, dtype=np.float64)
    return float(np.clip(0.65 * np.mean(array) + 0.35 * np.quantile(array, 0.90), 0.0, 1.0))


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted((max(0.0, start), max(start, end)) for start, end in intervals)
    total = 0.0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


def _threshold_calibrated_presence(score: float, threshold: float) -> float:
    """Map independent support to a bounded presence estimate.

    Reporting thresholds are deliberately conservative. Treating every raw
    residual score as literal duration makes healthy recordings look heavily
    faulted, while discarding every sub-threshold score makes them read 100%
    healthy. This continuous mapping keeps weak residual evidence visible and
    gives evidence at the reporting threshold a neutral 50% presence value.
    """

    support = float(np.clip(score, 0.0, 1.0))
    gate = float(np.clip(threshold, 1e-6, 1.0 - 1e-6))
    if support <= gate:
        return float(0.5 * (support / gate) ** 2.5)
    above_gate = (support - gate) / (1.0 - gate)
    return float(np.clip(0.5 + 0.5 * above_gate**0.75, 0.0, 1.0))


def evidence_weighted_composition(
    segment_outputs: list[dict[str, Any]],
    recording_scores: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, float]:
    """Allocate Healthy plus every fault into one auditable 100% estimate.

    Each fault support is calibrated around its own reporting threshold. The
    duration-weighted window estimate is combined with recording-scope fused
    evidence (which can include whole-recording DSP) by retaining the stronger
    estimate. A noisy-or complement defines Healthy; the non-healthy share is
    distributed between faults in proportion to their calibrated evidence.
    """

    duration_total = 0.0
    window_totals = {label: 0.0 for label in FAULTS}
    for item in segment_outputs:
        if not isinstance(item, dict):
            continue
        duration = max(
            0.0,
            float(item.get("end_seconds", 0.0) or 0.0)
            - float(item.get("start_seconds", 0.0) or 0.0),
        )
        scores = item.get("scores", {})
        if duration <= 0.0 or not isinstance(scores, dict):
            continue
        duration_total += duration
        for label in FAULTS:
            gate = float(thresholds.get(label, 0.585) or 0.585)
            window_totals[label] += duration * _threshold_calibrated_presence(
                float(scores.get(label, 0.0) or 0.0),
                gate,
            )

    calibrated_faults: dict[str, float] = {}
    for label in FAULTS:
        gate = float(thresholds.get(label, 0.585) or 0.585)
        window_presence = (
            window_totals[label] / duration_total if duration_total > 1e-9 else 0.0
        )
        recording_presence = _threshold_calibrated_presence(
            float(recording_scores.get(label, 0.0) or 0.0),
            gate,
        )
        calibrated_faults[label] = float(
            np.clip(max(window_presence, recording_presence), 0.0, 1.0)
        )

    healthy = float(np.prod([1.0 - value for value in calibrated_faults.values()]))
    occupied = float(np.clip(1.0 - healthy, 0.0, 1.0))
    evidence_total = sum(calibrated_faults.values())
    composition: dict[str, float] = {"healthy": healthy}
    for label in FAULTS:
        composition[label] = (
            occupied * calibrated_faults[label] / evidence_total
            if evidence_total > 1e-12
            else 0.0
        )
    total = sum(composition.values())
    if total <= 1e-12:
        return {"healthy": 1.0, **{label: 0.0 for label in FAULTS}}
    return {label: float(value / total) for label, value in composition.items()}


def _window_fault_burden(
    fault_scores: dict[str, float],
    fault_reliability: dict[str, float],
) -> tuple[float, float, float]:
    """Return noisy-or-style burden, healthy evidence, and audit reliability.

    The inputs are bounded evidence scores, not independent probabilities. The
    noisy-or expression is therefore reported as a composite index and is never
    described as literal fault duration or a calibrated probability.
    """

    evidence = {
        label: float(np.clip(fault_scores.get(label, 0.0), 0.0, 1.0))
        for label in FAULTS
    }
    healthy_evidence = float(np.prod([1.0 - value for value in evidence.values()]))
    burden = float(np.clip(1.0 - healthy_evidence, 0.0, 1.0))
    evidence_total = sum(evidence.values())
    if evidence_total <= 1e-9:
        reliability = (
            float(np.mean([float(np.clip(value, 0.0, 1.0)) for value in fault_reliability.values()]))
            if fault_reliability
            else 0.0
        )
    else:
        reliability = sum(
            evidence[label] * float(np.clip(fault_reliability.get(label, 0.0), 0.0, 1.0))
            for label in FAULTS
        ) / evidence_total
    return burden, healthy_evidence, float(np.clip(reliability, 0.0, 1.0))


def fuse_segments(
    *,
    ai_votes: list[dict[str, Any]],
    classifier_segments: list[dict[str, Any]],
    dsp_result: dict[str, Any] | None,
    segment_records: list[dict[str, Any]],
    sensitivity: int = 50,
) -> dict[str, Any]:
    """Fuse independent sources while preserving every source value and limitation."""

    dsp = extract_dsp_support(dsp_result)
    segment_outputs: list[dict[str, Any]] = []
    source_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    branch_weights = {"stft": 0.58, "mel": 0.34, "feature": 0.08}
    branch_reliability = {"stft": 0.90, "mel": 0.90, "feature": 0.75}
    observed_weights: dict[str, float] = {}
    for vote in ai_votes:
        feature = str(vote.get("feature_type", "")).lower()
        branch = "feature" if feature in {"audio_features", "handcrafted_enhanced"} else feature
        if branch not in branch_weights or vote.get("normalized_weight") is None:
            continue
        observed_weights[branch] = max(0.0, float(vote.get("normalized_weight", 0.0)))
    observed_total = sum(observed_weights.values())
    if observed_total > 0.0:
        branch_weights = {
            branch: float(observed_weights.get(branch, 0.0) / observed_total)
            for branch in branch_weights
        }

    for index, segment in enumerate(segment_records):
        branches = _branch_probabilities(ai_votes, int(segment["segment_index"]))
        classifier = classifier_segments[index] if index < len(classifier_segments) else {}
        fault_scores: dict[str, float] = {}
        fault_sources: dict[str, list[dict[str, Any]]] = {}
        fault_agreements: dict[str, float] = {}
        fault_reliability: dict[str, float] = {}
        for fault in FAULTS:
            sources: list[dict[str, Any]] = []
            for branch, probabilities in branches.items():
                if fault in probabilities:
                    sources.append(
                        {
                            "source": {"stft": "STFT CNN", "mel": "Mel CNN", "feature": "Feature Model"}[branch],
                            "support": float(probabilities[fault]),
                            "weight": branch_weights[branch] * 0.45,
                            "reliability": branch_reliability[branch],
                            "basis": "multiclass model probability",
                        }
                    )
            member = next((item for item in classifier.get("members", []) if item.get("fault") == fault), None)
            if member is not None:
                sources.append(
                    {
                        "source": "Fault Classifier",
                        "support": float(member["threshold_centered_support"]),
                        "raw_probability": float(member["probability"]),
                        "threshold": float(member["threshold"]),
                        "weight": 0.25,
                        "reliability": float(member["reliability"]),
                        "basis": "one-vs-rest classifier, centered on its validation threshold",
                    }
                )
            ai_sources = [source for source in sources if source.get("source") in {"STFT CNN", "Mel CNN", "Feature Model"}]
            classifier_sources = [source for source in sources if source.get("source") == "Fault Classifier"]
            score, _groups = _fuse_group_support(
                fault,
                ai_support=_pool(ai_sources)[0] if ai_sources else None,
                classifier_support=_pool(classifier_sources)[0] if classifier_sources else None,
                dsp_item=None,
                active_fraction=1.0,
            )
            agreement = _pool(sources)[1]
            fault_scores[fault] = score
            fault_sources[fault] = sources
            fault_agreements[fault] = agreement
            source_weight = sum(float(source.get("weight", 0.0)) for source in sources)
            mean_source_reliability = (
                sum(
                    float(source.get("weight", 0.0))
                    * float(source.get("reliability", 0.0))
                    for source in sources
                )
                / source_weight
                if source_weight > 1e-9
                else 0.0
            )
            fault_reliability[fault] = float(
                np.clip(mean_source_reliability * (0.55 + 0.45 * agreement), 0.0, 1.0)
            )
            source_rows[fault].extend(sources)

        healthy_sources: list[dict[str, Any]] = []
        for branch, probabilities in branches.items():
            if "healthy" in probabilities:
                healthy_sources.append(
                    {
                        "source": {"stft": "STFT CNN", "mel": "Mel CNN", "feature": "Feature Model"}[branch],
                        "support": float(probabilities["healthy"]),
                        "weight": branch_weights[branch] * 0.45,
                        "reliability": branch_reliability[branch],
                        "basis": "multiclass healthy probability",
                    }
                )
        classifier_reliabilities = [
            float(item.get("reliability", 0.0))
            for item in classifier.get("members", [])
            if item.get("reliability") is not None
        ]
        if classifier_reliabilities:
            healthy_sources.append(
                {
                    "source": "Fault Classifier Bank",
                    "support": float(classifier.get("healthy_support", 0.0)),
                    "weight": 0.25,
                    "reliability": float(np.mean(classifier_reliabilities)),
                    "basis": "complement of strongest threshold-centered fault support",
                }
            )
        ai_healthy_sources = [source for source in healthy_sources if source.get("source") != "Fault Classifier Bank"]
        classifier_healthy_sources = [source for source in healthy_sources if source.get("source") == "Fault Classifier Bank"]
        healthy_score, _healthy_groups = _fuse_group_support(
            "healthy",
            ai_support=_pool(ai_healthy_sources)[0] if ai_healthy_sources else None,
            classifier_support=_pool(classifier_healthy_sources)[0] if classifier_healthy_sources else None,
            dsp_item=None,
            active_fraction=1.0,
        )
        healthy_agreement = _pool(healthy_sources)[1]
        scores = {"healthy": healthy_score, **fault_scores}
        predicted = max(scores, key=scores.get)
        window_burden, window_healthy_evidence, window_burden_reliability = _window_fault_burden(
            fault_scores,
            fault_reliability,
        )
        segment_outputs.append(
            {
                "segment_index": int(segment["segment_index"]),
                "start_seconds": float(segment["start_seconds"]),
                "end_seconds": float(segment["end_seconds"]),
                "predicted_class": predicted,
                "confidence": scores[predicted],
                "scores": scores,
                "source_evidence": {"healthy": healthy_sources, **fault_sources},
                "agreement": {"healthy": healthy_agreement, **fault_agreements},
                "fault_reliability": fault_reliability,
                "fault_burden_index": window_burden,
                "healthy_evidence_index": window_healthy_evidence,
                "fault_burden_reliability": window_burden_reliability,
            }
        )

    duration = max(
        [float(item.get("source_duration_seconds", 0.0)) for item in segment_records]
        + [float(item["end_seconds"]) for item in segment_outputs]
        + [0.0]
    )
    aggregate: dict[str, float] = {}
    aggregate_sources: dict[str, list[dict[str, Any]]] = {}
    coverage: dict[str, float] = {}
    temporal_occupancy: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}
    effective_minimum_occupancies: dict[str, float] = {}
    reporting_gate_audit: dict[str, dict[str, Any]] = {}
    for label in ("healthy", *FAULTS):
        recording_sources: list[dict[str, Any]] = []
        ai_values: list[float] = []
        classifier_values: list[float] = []
        classifier_reliabilities: list[float] = []
        for item in segment_outputs:
            segment_sources = item.get("source_evidence", {}).get(label, [])
            ai_sources = [
                source for source in segment_sources
                if source.get("source") in {"STFT CNN", "Mel CNN", "Feature Model"}
            ]
            classifier_sources = [
                source for source in segment_sources
                if source.get("source") in {"Fault Classifier", "Fault Classifier Bank"}
            ]
            if ai_sources:
                ai_values.append(_pool(ai_sources)[0])
            if classifier_sources:
                classifier_values.append(_pool(classifier_sources)[0])
                classifier_reliabilities.extend(
                    float(source.get("reliability", 0.0)) for source in classifier_sources
                )
        if ai_values:
            recording_sources.append(
                {
                    "source": "AI Ensemble",
                    "support": _temporal_summary(ai_values),
                    "weight": 0.45,
                    "reliability": 0.90,
                    "basis": "65% segment mean plus 35% segment 90th percentile of weighted AI branches",
                }
            )
        if classifier_values:
            recording_sources.append(
                {
                    "source": "Fault Classifier Bank",
                    "support": _temporal_summary(classifier_values),
                    "weight": 0.25,
                    "reliability": float(np.mean(classifier_reliabilities)),
                    "basis": "65% segment mean plus 35% segment 90th percentile of one-vs-rest support",
                }
            )
        if label == "healthy" and dsp:
            dsp_faults = [item for item in dsp.values() if float(item.get("reliability", 0.0)) > 0.0]
            if dsp_faults:
                recording_sources.append(
                    {
                        "source": "DSP Evidence",
                        "support": 1.0 - max(float(item["support"]) for item in dsp_faults),
                        "weight": 0.30,
                        "reliability": float(np.mean([item["reliability"] for item in dsp_faults])),
                        "basis": "complement of strongest reliable whole-recording DSP fault support",
                    }
                )
        elif label in dsp:
            recording_sources.append(
                {
                    "source": "DSP Evidence",
                    "support": float(dsp[label]["support"]),
                    "weight": 0.30,
                    "reliability": float(dsp[label]["reliability"]),
                    "basis": "whole-recording physical evidence, fused once after segment aggregation",
                    "limitation": dsp[label]["limitation"],
                }
            )
        ai_item = next((item for item in recording_sources if item.get("source") == "AI Ensemble"), None)
        classifier_item = next((item for item in recording_sources if item.get("source") == "Fault Classifier Bank"), None)
        dsp_item = next((item for item in recording_sources if item.get("source") == "DSP Evidence"), None)
        aggregate[label], group_support = _fuse_group_support(
            label,
            ai_support=float(ai_item["support"]) if ai_item else None,
            classifier_support=float(classifier_item["support"]) if classifier_item else None,
            dsp_item=(
                {"support": float(dsp_item["support"]), "reliability": float(dsp_item.get("reliability", 0.0))}
                if dsp_item
                else None
            ),
            active_fraction=(
                float(segment_records[0].get("active_fraction", 1.0))
                if segment_records
                else 1.0
            ),
        )
        source_keys = {
            "AI Ensemble": "ai_ensemble",
            "Fault Classifier Bank": "fault_classifiers",
            "DSP Evidence": "dsp_evidence",
        }
        for source in recording_sources:
            source["group_fusion_support"] = float(group_support.get(source_keys.get(str(source.get("source")), ""), 0.0))
        aggregate_sources[label] = recording_sources
        sensitivity_value = float(np.clip(float(sensitivity), 0.0, 100.0))
        threshold = (0.72 - 0.27 * sensitivity_value / 100.0) if label != "healthy" else 0.55
        thresholds[label] = threshold
        all_model_intervals = [
            (float(item["start_seconds"]), float(item["end_seconds"]))
            for item in segment_outputs
        ]
        active_window_duration = _union_duration(all_model_intervals)
        model_active = _union_duration(
            [
                (float(item["start_seconds"]), float(item["end_seconds"]))
                for item in segment_outputs
                if float(item["scores"].get(label, 0.0)) >= threshold
            ]
        )
        model_coverage = float(
            np.clip(model_active / max(active_window_duration, 1e-9), 0.0, 1.0)
        )
        dsp_item_for_occupancy = dsp.get(label)
        dsp_coverage = (
            float(np.clip(dsp_item_for_occupancy.get("temporal_occupancy"), 0.0, 1.0))
            if dsp_item_for_occupancy is not None
            and isinstance(dsp_item_for_occupancy.get("temporal_occupancy"), (int, float))
            else None
        )
        dsp_reliability = (
            float(np.clip(dsp_item_for_occupancy.get("reliability", 0.0), 0.0, 1.0))
            if dsp_item_for_occupancy is not None
            else 0.0
        )
        model_reliability_values = [
            float(item.get("fault_reliability", {}).get(label, 0.0))
            for item in segment_outputs
            if float(item.get("scores", {}).get(label, 0.0)) >= threshold
        ]
        model_reliability = (
            float(np.mean(model_reliability_values)) if model_reliability_values else 0.0
        )
        positive_window_scores = [
            float(item.get("scores", {}).get(label, 0.0))
            for item in segment_outputs
            if float(item.get("scores", {}).get(label, 0.0)) >= threshold
        ]
        localized_support = (
            float(np.mean(positive_window_scores)) if positive_window_scores else 0.0
        )
        minimum_occupancy = float(MIN_REPORTING_OCCUPANCY.get(label, 0.10))
        window_durations = [
            max(0.0, float(item["end_seconds"]) - float(item["start_seconds"]))
            for item in segment_outputs
        ]
        occupancy_quantum = (
            float(np.median(window_durations)) / max(active_window_duration, 1e-9)
            if window_durations
            else 0.0
        )
        strong_localized_evidence = bool(
            len(positive_window_scores) >= min(2, len(segment_outputs))
            and localized_support >= max(0.80, threshold + 0.20)
            and model_reliability >= 0.70
        )
        # Occupancy is measured in complete analysis windows. A real class can
        # therefore land less than one window below a percentage threshold even
        # when several windows contain strong, reliable evidence. Apply at most
        # one-window tolerance only to that high-quality evidence; ordinary weak
        # or isolated predictions must still meet the configured threshold.
        occupancy_tolerance = (
            min(0.02, occupancy_quantum) if strong_localized_evidence else 0.0
        )
        effective_minimum_occupancy = max(0.0, minimum_occupancy - occupancy_tolerance)
        effective_minimum_occupancies[label] = effective_minimum_occupancy
        localized_gate_passed = bool(
            label != "healthy"
            and model_coverage >= effective_minimum_occupancy
            and len(positive_window_scores) >= min(2, len(segment_outputs))
            and localized_support >= threshold
            and model_reliability >= 0.50
        )
        localized_floor = 0.0
        if localized_gate_passed:
            # Presence confidence is the mean support of windows that already
            # passed the class threshold. Temporal coverage and reliability are
            # mandatory, separately reported gates and must not discount that
            # same evidence a second time.
            localized_floor = localized_support
        model_estimate = {
            "value": model_coverage,
            "threshold": threshold,
            "reporting_threshold": threshold,
            "affected_duration_seconds": model_active,
            "relevant_duration_seconds": active_window_duration,
            "analysis_domain": "active_speech_windows",
            "method": "union of model/classifier windows whose fused support crosses the reporting threshold",
            "reliability": model_reliability,
        }
        dsp_estimate = None
        if dsp_coverage is not None:
            dsp_estimate = {
                "value": dsp_coverage,
                "threshold": None,
                "reporting_threshold": threshold,
                "physical_threshold": dsp_item_for_occupancy.get("temporal_occupancy_metric"),
                "affected_duration_seconds": dsp_coverage * duration,
                "relevant_duration_seconds": duration,
                "analysis_domain": "full_recording",
                "method": str(dsp_item_for_occupancy.get("temporal_occupancy_method") or ""),
                "reliability": dsp_reliability,
                "measurement_coverage": float(
                    dsp_item_for_occupancy.get("measurement_coverage", 0.0)
                ),
            }
        dsp_support_value = (
            float(np.clip(dsp_item_for_occupancy.get("support", 0.0), 0.0, 1.0))
            if dsp_item_for_occupancy is not None
            else 0.0
        )
        measurement_coverage = (
            float(np.clip(dsp_item_for_occupancy.get("measurement_coverage", 0.0), 0.0, 1.0))
            if dsp_item_for_occupancy is not None
            else 0.0
        )
        weighted_group_score = float(aggregate[label])
        if localized_gate_passed:
            aggregate[label] = max(weighted_group_score, localized_floor)
        # Reliable, time-localized physical evidence must not be erased by
        # correlated single-label models. The floor is unavailable without
        # literal occupancy and adequate measurement coverage, preventing a
        # stationary hum spectrum from being relabelled as broadband noise.
        physical_gate_support = min(0.90, threshold + 0.12)
        physical_floor = 0.0
        # Reliability is an uncertainty estimate, not a hard validity switch.
        # The previous 0.55 cliff discarded strong, well-covered broadband-noise
        # measurements at 0.54 reliability while accepting nearly identical
        # measurements at 0.55. Require moderate reliability and measurement
        # coverage, then carry both continuously into the support floor.
        physical_evidence_quality = float(
            np.clip(
                dsp_support_value
                * (0.55 * dsp_reliability + 0.45 * measurement_coverage),
                0.0,
                1.0,
            )
        )
        physical_gate_passed = bool(
            dsp_coverage is not None
            and dsp_coverage >= minimum_occupancy
            and dsp_reliability >= 0.45
            and measurement_coverage >= 0.50
            and dsp_support_value >= physical_gate_support
            and physical_evidence_quality >= 0.50
        )
        if physical_gate_passed:
            physical_floor = float(
                np.clip(
                    dsp_support_value
                    * (
                        0.45
                        + 0.35 * dsp_reliability
                        + 0.20 * measurement_coverage
                    ),
                    0.0,
                    1.0,
                )
            )
            aggregate[label] = max(float(aggregate[label]), physical_floor)
        reporting_gate_audit[label] = {
            "weighted_group_score": weighted_group_score,
            "localized_segment_gate_passed": localized_gate_passed,
            "localized_segment_support": localized_support,
            "localized_segment_support_floor": localized_floor,
            "localized_segment_count": len(positive_window_scores),
            "localized_segment_reliability": model_reliability,
            "minimum_temporal_occupancy": minimum_occupancy,
            "effective_minimum_temporal_occupancy": effective_minimum_occupancy,
            "temporal_occupancy_quantization_tolerance": occupancy_tolerance,
            "strong_localized_evidence": strong_localized_evidence,
            "physical_gate_passed": physical_gate_passed,
            "physical_support_floor": physical_floor,
            "physical_support": dsp_support_value,
            "physical_reliability": dsp_reliability,
            "physical_temporal_occupancy": dsp_coverage,
            "physical_measurement_coverage": measurement_coverage,
            "physical_evidence_quality": physical_evidence_quality,
            "minimum_physical_support": physical_gate_support,
            "minimum_physical_reliability": 0.45,
            "minimum_physical_evidence_quality": 0.50,
        }
        dsp_is_meaningful = (
            dsp_estimate is not None
            and dsp_reliability >= 0.40
            and dsp_support_value >= threshold
        )
        selected_estimate = (
            dict(dsp_estimate)
            if dsp_is_meaningful
            else dict(model_estimate)
        )
        selected_estimate["selected_source"] = (
            "dsp_physical_evidence"
            if dsp_is_meaningful
            else "model_classifier_windows"
        )
        selected_estimate["independent_overlap_note"] = (
            "Each fault is thresholded independently; occupancies may overlap and do not sum to 100%."
        )
        selected_estimate["model_active_speech_estimate"] = model_estimate
        selected_estimate["dsp_full_recording_estimate"] = dsp_estimate
        temporal_occupancy[label] = selected_estimate
        coverage[label] = float(selected_estimate["value"])

    detected = [
        fault
        for fault in FAULTS
        if aggregate[fault] >= thresholds[fault]
        and coverage[fault]
        >= effective_minimum_occupancies.get(
            fault, float(MIN_REPORTING_OCCUPANCY.get(fault, 0.10))
        )
    ]

    composition = evidence_weighted_composition(segment_outputs, aggregate, thresholds)
    healthy_share = float(composition.get("healthy", 0.0))
    burden_windows: list[dict[str, Any]] = []
    burden_weighted_total = 0.0
    burden_reliability_total = 0.0
    burden_duration = 0.0
    for item in segment_outputs:
        window_duration = max(
            0.0,
            float(item.get("end_seconds", 0.0)) - float(item.get("start_seconds", 0.0)),
        )
        if window_duration <= 0.0:
            continue
        burden = float(np.clip(item.get("fault_burden_index", 0.0), 0.0, 1.0))
        reliability = float(np.clip(item.get("fault_burden_reliability", 0.0), 0.0, 1.0))
        burden_weighted_total += burden * window_duration
        burden_reliability_total += reliability * window_duration
        burden_duration += window_duration
        burden_windows.append(
            {
                "segment_index": int(item.get("segment_index", len(burden_windows) + 1)),
                "start_seconds": float(item.get("start_seconds", 0.0)),
                "end_seconds": float(item.get("end_seconds", 0.0)),
                "duration_seconds": window_duration,
                "fault_evidence": {
                    label: float(np.clip(item.get("scores", {}).get(label, 0.0), 0.0, 1.0))
                    for label in FAULTS
                },
                "healthy_evidence_index": float(item.get("healthy_evidence_index", 1.0)),
                "fault_burden_index": burden,
                "reliability": reliability,
            }
        )
    fault_burden_index = (
        burden_weighted_total / burden_duration if burden_duration > 1e-9 else 0.0
    )
    fault_burden_reliability = (
        burden_reliability_total / burden_duration if burden_duration > 1e-9 else 0.0
    )
    soft_fault_occupancy = {
        label: float(temporal_occupancy.get(label, {}).get("value", 0.0))
        for label in FAULTS
    }
    composition_mode = "evidence_weighted_probability_allocation"
    composition_note = (
        "Every fault support is calibrated around its reporting threshold. Duration-weighted window "
        "evidence is combined with recording-scope fused evidence, the noisy-or complement defines "
        "Healthy, and the remaining share is allocated proportionally between all six faults. The "
        "display totals 100%; reporting decisions and raw source confidences remain separate."
    )

    predicted = max(aggregate, key=aggregate.get)
    if detected and predicted == "healthy" and max(aggregate[fault] for fault in detected) >= aggregate["healthy"] - 0.04:
        predicted = max(detected, key=aggregate.get)
    result = {
        "method": "scope_aware_group_fusion_v5",
        "calibrated_probability": False,
        "method_note": "Correlated AI branches are reduced to one group opinion. Fault classifiers and whole-recording DSP remain independent groups. A second independent group adds corroboration; weak or inapplicable sources cannot veto strong physical evidence.",
        "scores": aggregate,
        "predicted_class": predicted,
        "confidence": aggregate[predicted],
        "detected_faults": detected,
        "timeline_coverage": coverage,
        "fault_burden_index": float(np.clip(fault_burden_index, 0.0, 1.0)),
        "fault_burden_index_reliability": float(np.clip(fault_burden_reliability, 0.0, 1.0)),
        "fault_burden_index_details": {
            "name": "Fault Burden Index",
            "formula": "per window: 1 - product(1 - e_i); recording: duration-weighted mean of window indices",
            "analysis_domain": "active_speech_windows",
            "relevant_duration_seconds": burden_duration,
            "interpretation": (
                "Composite multi-fault evidence index. Inputs are bounded support scores, not assumed-independent "
                "probabilities, so this is not literal fault duration or a calibrated probability."
            ),
            "windows": burden_windows,
        },
        "fault_burden": float(np.clip(fault_burden_index, 0.0, 1.0)),
        "healthy_share": float(np.clip(healthy_share, 0.0, 1.0)),
        "soft_fault_occupancy": soft_fault_occupancy,
        "temporal_occupancy": temporal_occupancy,
        "composition": composition,
        "composition_mode": composition_mode,
        "composition_note": composition_note,
        "composition_calibration": {
            "formula": (
                "p=0.5*(s/t)^2.5 for s<=t; p=0.5+0.5*((s-t)/(1-t))^0.75 for s>t; "
                "healthy=product(1-p_c); fault_c=(1-healthy)*p_c/sum(p)"
            ),
            "window_aggregation": "duration-weighted mean",
            "recording_scope_rule": "maximum of window estimate and recording-scope fused estimate",
            "classes": ["healthy", *FAULTS],
        },
        "thresholds": thresholds,
        "reporting_gate_audit": reporting_gate_audit,
        "sensitivity": int(np.clip(int(sensitivity), 0, 100)),
        "sensitivity_note": "Sensitivity changes only fault reporting thresholds; source scores and model outputs are not altered.",
        "ai_branch_weights": branch_weights,
        "source_group_weights": {"ai_ensemble": 0.45, "fault_classifiers": 0.25, "dsp_evidence": 0.30},
        "weight_audit": {
            "sum": 1.0,
            "ai_branch_absolute_weights": {
                branch: float(0.45 * weight) for branch, weight in branch_weights.items()
            },
            "formula": (
                "score = sum(base_weight * scope_applicability * reliability_factor * support) / "
                "sum(base_weight * scope_applicability * reliability_factor). Base group weights are "
                "AI 45%, fault classifiers 25%, and DSP 30%. AI branches are reduced to one opinion first."
            ),
            "interpretation": (
                "Class scores are independent multi-label support values. Audio composition is a "
                "separate threshold-calibrated 100% allocation calculated from those same reconciled "
                "scores. Strong physical evidence is reliability-weighted continuously instead of "
                "being accepted or rejected at a brittle reliability boundary."
            ),
        },
        "segment_results": segment_outputs,
        "aggregate_source_evidence": aggregate_sources,
        "dsp_support": dsp,
    }
    return reconcile_composition_with_reported_faults(result, detected)


def reconcile_composition_with_reported_faults(
    fusion: dict[str, Any], reported_faults: list[str] | tuple[str, ...]
) -> dict[str, Any]:
    """Attach the calibrated 100% estimate without changing report decisions."""

    result = dict(fusion)
    allowed = tuple(dict.fromkeys(label for label in reported_faults if label in FAULTS))
    composition = evidence_weighted_composition(
        result.get("segment_results", [])
        if isinstance(result.get("segment_results"), list)
        else [],
        result.get("scores", {}) if isinstance(result.get("scores"), dict) else {},
        result.get("thresholds", {}) if isinstance(result.get("thresholds"), dict) else {},
    )
    result.update(
        {
            "detected_faults": list(allowed),
            "composition": composition,
            "healthy_share": float(composition.get("healthy", 0.0)),
            "composition_mode": "evidence_weighted_probability_allocation",
            "composition_note": (
                "Threshold-calibrated evidence from every class is allocated into one 100% recording "
                "estimate. Weak residual faults remain visible without becoming detections. Independent "
                "confidence and reporting decisions remain available in Detailed Analysis."
            ),
        }
    )
    return result
