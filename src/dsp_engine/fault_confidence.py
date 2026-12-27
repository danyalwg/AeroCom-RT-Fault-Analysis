from __future__ import annotations

import math
from typing import Any


EPS = 1e-9


FAULT_ORDER = (
    "broadband_noise",
    "hum_interference",
    "clipping",
    "band_limited",
    "fading_dropout",
    "frequency_drift",
)


FAULT_LABELS = {
    "broadband_noise": "Broadband noise",
    "hum_interference": "Hum interference",
    "clipping": "Clipping / saturation",
    "band_limited": "Restricted bandwidth",
    "fading_dropout": "Fading / dropouts",
    "frequency_drift": "Frequency drift",
}


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, value)))


def _smoothstep(value: float) -> float:
    x = _clip(value)
    return x * x * (3.0 - 2.0 * x)


def _ascending(value: float | None, normal: float, severe: float) -> float | None:
    """Map a metric where larger values support a fault onto (0.02, 0.98)."""

    if value is None or not math.isfinite(float(value)) or severe <= normal:
        return None
    x = _smoothstep((float(value) - normal) / (severe - normal))
    return 0.02 + 0.96 * x


def _descending(value: float | None, normal: float, severe: float) -> float | None:
    """Map a metric where smaller values support a fault onto (0.02, 0.98)."""

    if value is None or not math.isfinite(float(value)) or severe >= normal:
        return None
    x = _smoothstep((normal - float(value)) / (normal - severe))
    return 0.02 + 0.96 * x


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _quality_value(quality: dict[str, Any], model: str, metric: str) -> float | None:
    payload = quality.get(model, {}) if isinstance(quality, dict) else {}
    if not isinstance(payload, dict) or not payload.get("available"):
        return None
    values = payload.get("values", {})
    return _number(values.get(metric)) if isinstance(values, dict) else None


def _component(
    key: str,
    label: str,
    value: float | None,
    unit: str,
    support: float | None,
    weight: float,
    reliability: float,
    rationale: str,
    research_basis: list[str],
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "value": value,
        "unit": unit,
        "support": support,
        "weight": float(weight),
        "reliability": _clip(float(reliability)),
        "rationale": rationale,
        "research_basis": research_basis,
    }


def _level(score: float | None) -> str:
    if score is None:
        return "not_calculable"
    if score >= 75.0:
        return "very_high"
    if score >= 55.0:
        return "high"
    if score >= 35.0:
        return "moderate"
    if score >= 15.0:
        return "low"
    return "minimal"


def _fuse(
    key: str,
    components: list[dict[str, Any]],
    *,
    method_reliability: float,
    limitation: str,
    force_unavailable: str = "",
) -> dict[str, Any]:
    total_weight = sum(float(item["weight"]) for item in components)
    valid = [item for item in components if item.get("support") is not None]
    effective_total = sum(
        float(item["weight"]) * float(item["reliability"]) for item in valid
    )
    coverage = effective_total / max(total_weight, EPS)

    score: float | None = None
    agreement = 0.0
    reliability = 0.0
    if not force_unavailable and effective_total > EPS:
        weighted_log_odds = 0.0
        for item in valid:
            support = _clip(float(item["support"]), 0.02, 0.98)
            effective = float(item["weight"]) * float(item["reliability"])
            weighted_log_odds += effective * math.log(support / (1.0 - support))
        pooled_log_odds = weighted_log_odds / effective_total
        pooled = 1.0 / (1.0 + math.exp(-pooled_log_odds))
        score = 100.0 * pooled
        weighted_deviation = sum(
            float(item["weight"])
            * float(item["reliability"])
            * abs(float(item["support"]) - pooled)
            for item in valid
        ) / effective_total
        agreement = _clip(1.0 - weighted_deviation / 0.5)
        reliability = (
            100.0
            * coverage
            * (0.65 + 0.35 * agreement)
            * _clip(method_reliability)
        )

        absolute_total = sum(
            abs(
                float(item["weight"])
                * float(item["reliability"])
                * math.log(
                    _clip(float(item["support"]), 0.02, 0.98)
                    / (1.0 - _clip(float(item["support"]), 0.02, 0.98))
                )
            )
            for item in valid
        )
        for item in valid:
            support = _clip(float(item["support"]), 0.02, 0.98)
            signed = (
                float(item["weight"])
                * float(item["reliability"])
                * math.log(support / (1.0 - support))
            )
            item["signed_influence_percent"] = (
                100.0 * signed / absolute_total if absolute_total > EPS else 0.0
            )
            item["effective_weight_percent"] = (
                100.0
                * float(item["weight"])
                * float(item["reliability"])
                / effective_total
            )

    for item in components:
        item["available"] = item.get("support") is not None
        if not item["available"]:
            item["signed_influence_percent"] = None
            item["effective_weight_percent"] = 0.0

    return {
        "key": key,
        "label": FAULT_LABELS[key],
        "score_percent": round(score, 2) if score is not None else None,
        "reliability_percent": round(reliability, 2),
        "coverage_percent": round(100.0 * coverage, 2),
        "agreement_percent": round(100.0 * agreement, 2),
        "level": _level(score),
        "available": score is not None,
        "unavailable_reason": force_unavailable,
        "components": components,
        "limitation": limitation,
    }


def _noise(signal: dict[str, Any], quality: dict[str, Any]) -> dict[str, Any]:
    wada = signal.get("wada_snr_db", {})
    vad = signal.get("vad_snr_db", {})
    duration = max(0.0, _number(signal.get("duration_seconds")) or 0.0)
    duration_reliability = _clip(duration / 8.0, 0.35, 1.0)
    components = [
        _component(
            "minimum_statistics_snr",
            "Minimum-statistics/MCRA SNR",
            _number(signal.get("estimated_snr_db")),
            "dB",
            _descending(_number(signal.get("estimated_snr_db")), 24.0, 6.0),
            0.35,
            0.92 * duration_reliability,
            "Lower tracked speech-to-noise separation supports stronger broadband-noise evidence.",
            ["martin2001", "cohen2002", "cohen2003"],
        ),
        _component(
            "wada_snr",
            "WADA-SNR",
            _number(wada.get("value")) if isinstance(wada, dict) and wada.get("available") else None,
            "dB",
            _descending(
                _number(wada.get("value"))
                if isinstance(wada, dict) and wada.get("available")
                else None,
                25.0,
                5.0,
            ),
            0.22,
            0.82 * duration_reliability,
            "A second single-ended SNR estimator reduces dependence on one noise model.",
            ["kim2008"],
        ),
        _component(
            "vad_snr",
            "Active-speech VAD SNR",
            _number(vad.get("value")) if isinstance(vad, dict) and vad.get("available") else None,
            "dB",
            _descending(
                _number(vad.get("value"))
                if isinstance(vad, dict) and vad.get("available")
                else None,
                24.0,
                6.0,
            ),
            0.18,
            0.78 * duration_reliability,
            "Speech-active and low-energy frame separation is a complementary time-domain check.",
            ["itu_p8632"],
        ),
        _component(
            "nisqa_noisiness",
            "NISQA noisiness",
            _quality_value(quality, "nisqa", "noisiness"),
            "predicted MOS-N",
            _descending(
                _quality_value(quality, "nisqa", "noisiness"), 4.2, 2.0
            ),
            0.13,
            0.72,
            "Perceptual noisiness is supporting evidence and is not allowed to dominate physical estimators.",
            ["mittag2021", "itu_p8632"],
        ),
        _component(
            "dnsmos_background",
            "DNSMOS background quality",
            _quality_value(quality, "dnsmos", "mos_background"),
            "predicted MOS-BAK",
            _descending(
                _quality_value(quality, "dnsmos", "mos_background"), 4.0, 2.0
            ),
            0.12,
            0.72,
            "A second perceptual background estimate supports, but cannot replace, DSP evidence.",
            ["reddy2022", "itu_p835"],
        ),
    ]
    return _fuse(
        "broadband_noise",
        components,
        method_reliability=0.90,
        limitation="Single-ended noise scores depend on speech/noise assumptions; no clean reference is available.",
    )


def _hum(signal: dict[str, Any]) -> dict[str, Any]:
    hum = signal.get("hum", {}) if isinstance(signal, dict) else {}
    hum = hum if isinstance(hum, dict) else {}
    prominence = _number(hum.get("fundamental_prominence_db"))
    count = _number(hum.get("supported_harmonic_count"))
    detected = bool(hum.get("detected"))
    relative_power = _number(hum.get("hum_to_active_speech_ratio_db"))
    power_share = _number(hum.get("hum_power_percent"))
    occupancy = _number((hum.get("stationarity", {}) or {}).get("temporal_occupancy_percent"))
    threshold = _number(hum.get("prominence_threshold_db")) or 8.0
    components = [
        _component(
            "hum_to_active_speech_ratio",
            "Hum level relative to active speech",
            relative_power if detected else None,
            "dB",
            _ascending(relative_power, -20.0, 0.0) if detected else None,
            0.42,
            0.90,
            "Normalizing supported hum-family power to active speech makes the value comparable across recording gains.",
            ["itu_p56", "welch1967", "tashev2007"],
        ),
        _component(
            "hum_power_share",
            "Hum-family power share",
            power_share if detected else None,
            "%",
            _ascending(power_share, 5.0, 55.0) if detected else None,
            0.28,
            0.88,
            "A persistent harmonic is only severe when it occupies a material share of the measured signal power.",
            ["welch1967", "itu_o41", "itu_bs468"],
        ),
        _component(
            "hum_occupancy",
            "Hum occupancy",
            occupancy if detected else None,
            "%",
            _ascending(occupancy, 10.0, 90.0) if detected else None,
            0.12,
            0.90,
            "Persistent blockwise support distinguishes sustained electrical hum from incidental tonal speech content.",
            ["karantaidis2021", "tashev2007"],
        ),
        _component(
            "fundamental_prominence",
            "Fundamental peak prominence",
            prominence if detected else None,
            "dB",
            _ascending(prominence, threshold + 4.0, threshold + 37.0) if detected else None,
            0.10,
            0.95,
            "A valid stationary narrow peak must rise materially above its local spectral neighbourhood.",
            ["welch1967", "tashev2007"],
        ),
        _component(
            "harmonic_coherence",
            "Supported harmonic count",
            count if detected else None,
            "harmonics",
            _ascending(count, 1.0, 5.0) if detected else None,
            0.08,
            0.94,
            "A coherent harmonic family is harder to confuse with an isolated speech formant or whistle.",
            ["tashev2007"],
        ),
    ]
    return _fuse(
        "hum_interference",
        components,
        method_reliability=0.93,
        limitation="The detector supports coherent 50/60/400-Hz tone families; other tonal interference may require separate review.",
        force_unavailable=(
            "No coherent 50/60/400-Hz harmonic family passed the detection gate."
            if not detected
            else ""
        ),
    )


def _clipping(fault: dict[str, Any], duration_seconds: float) -> dict[str, Any]:
    duration_minutes = max(duration_seconds / 60.0, 1.0 / 60.0)
    event_count = _number(fault.get("event_count"))
    event_rate = event_count / duration_minutes if event_count is not None else None
    available = bool(fault.get("available"))
    components = [
        _component(
            "clipped_sample_percent",
            "Clipped samples",
            _number(fault.get("clipped_sample_percent")) if available else None,
            "%",
            _ascending(
                _number(fault.get("clipped_sample_percent")) if available else None,
                0.01,
                0.40,
            ),
            0.32,
            0.95,
            "Accepted recurrent plateau samples are the most direct saturation evidence.",
            ["harvilla2015", "xia2018"],
        ),
        _component(
            "clipping_event_rate",
            "Clipping events per minute",
            event_rate,
            "events/min",
            _ascending(event_rate, 0.5, 32.0),
            0.25,
            0.88,
            "Rate normalization prevents long recordings from appearing worse only because they contain more samples.",
            ["harvilla2015", "xia2018"],
        ),
        _component(
            "clipped_frame_percent",
            "Affected frames",
            _number(fault.get("clipped_frame_percent")) if available else None,
            "%",
            _ascending(
                _number(fault.get("clipped_frame_percent")) if available else None,
                0.10,
                8.0,
            ),
            0.18,
            0.86,
            "Frame occupancy distinguishes isolated plateaus from sustained distortion.",
            ["xia2018"],
        ),
        _component(
            "maximum_plateau_run",
            "Longest clipping plateau",
            _number(fault.get("max_run_ms")) if available else None,
            "ms",
            _ascending(
                _number(fault.get("max_run_ms")) if available else None, 0.20, 2.0
            ),
            0.17,
            0.90,
            "Long flat runs are less compatible with ordinary smooth waveform peaks.",
            ["harvilla2015"],
        ),
        _component(
            "peak_occupancy",
            "Estimated threshold occupancy",
            _number(fault.get("peak_occupancy")) if available else None,
            "ratio",
            _ascending(
                _number(fault.get("peak_occupancy")) if available else None,
                0.0002,
                0.01,
            ),
            0.08,
            0.72,
            "Threshold occupancy is supporting evidence because natural signals can cluster near peaks.",
            ["harvilla2015"],
        ),
    ]
    return _fuse(
        "clipping",
        components,
        method_reliability=0.92,
        limitation="This detects hard saturation plateaus; soft limiting and codec distortion are separate phenomena.",
        force_unavailable="Clipping analysis was unavailable."
        if not available
        else "",
    )


def _bandwidth(fault: dict[str, Any], quality: dict[str, Any]) -> dict[str, Any]:
    available = bool(fault.get("available"))
    components = [
        _component(
            "upper_cutoff",
            "Estimated upper cutoff",
            _number(fault.get("estimated_upper_cutoff_hz")) if available else None,
            "Hz",
            _descending(
                _number(fault.get("estimated_upper_cutoff_hz")) if available else None,
                3400.0,
                1600.0,
            ),
            0.31,
            0.90,
            "Usable upper edge is the primary physical indicator of restricted speech bandwidth.",
            ["itu_p8632"],
        ),
        _component(
            "effective_bandwidth",
            "Effective occupied bandwidth",
            _number(fault.get("effective_bandwidth_hz")) if available else None,
            "Hz",
            _descending(
                _number(fault.get("effective_bandwidth_hz")) if available else None,
                3200.0,
                1400.0,
            ),
            0.25,
            0.86,
            "Effective span cross-checks the cutoff estimate without relying on one edge.",
            ["itu_p8632"],
        ),
        _component(
            "high_frequency_energy",
            "High-frequency energy ratio",
            _number(fault.get("high_frequency_energy_ratio")) if available else None,
            "ratio",
            _descending(
                _number(fault.get("high_frequency_energy_ratio")) if available else None,
                0.05,
                0.002,
            ),
            0.18,
            0.80,
            "Very little upper-band energy supports, but alone cannot prove, a channel cutoff.",
            ["itu_p8632"],
        ),
        _component(
            "band_edge_attenuation",
            "Band-edge attenuation",
            _number(fault.get("band_edge_attenuation_db")) if available else None,
            "dB",
            _ascending(
                _number(fault.get("band_edge_attenuation_db")) if available else None,
                6.0,
                25.0,
            ),
            0.14,
            0.76,
            "A pronounced spectral edge supports a restriction rather than naturally weak high-frequency content.",
            ["itu_p8632"],
        ),
        _component(
            "nisqa_coloration",
            "NISQA coloration",
            _quality_value(quality, "nisqa", "coloration"),
            "predicted MOS-C",
            _descending(
                _quality_value(quality, "nisqa", "coloration"), 4.2, 2.0
            ),
            0.12,
            0.68,
            "Perceived coloration is low-weight support because it has causes other than bandwidth restriction.",
            ["mittag2021", "itu_p8632"],
        ),
    ]
    return _fuse(
        "band_limited",
        components,
        method_reliability=0.84,
        limitation="ATC radio is intentionally narrowband; this score describes the symptom and does not by itself mean equipment failure.",
        force_unavailable="Bandwidth analysis was unavailable."
        if not available
        else "",
    )


def _fading(fault: dict[str, Any], quality: dict[str, Any]) -> dict[str, Any]:
    available = bool(fault.get("available"))
    components = [
        _component(
            "dropout_rate",
            "Accepted dropouts per minute",
            _number(fault.get("dropout_rate_per_minute")) if available else None,
            "events/min",
            _ascending(
                _number(fault.get("dropout_rate_per_minute")) if available else None,
                12.0,
                60.0,
            ),
            0.27,
            0.82,
            "Only low-level runs bounded by expected speech activity are counted as dropout candidates.",
            ["itu_p563", "itu_p8632"],
        ),
        _component(
            "low_level_occupancy",
            "Dropout occupancy in expected speech",
            _number(fault.get("low_level_occupancy")) if available else None,
            "ratio",
            _ascending(
                _number(fault.get("low_level_occupancy")) if available else None,
                0.03,
                0.15,
            ),
            0.23,
            0.86,
            "Occupancy expresses how much expected-active time is materially attenuated.",
            ["itu_p563", "itu_p8632"],
        ),
        _component(
            "dropout_depth",
            "Mean dropout depth",
            _number(fault.get("mean_dropout_depth_db")) if available else None,
            "dB",
            _ascending(
                _number(fault.get("mean_dropout_depth_db")) if available else None,
                14.0,
                28.0,
            ),
            0.19,
            0.82,
            "Deeper losses are less likely to be mild speech-envelope modulation.",
            ["itu_p563"],
        ),
        _component(
            "gain_variation",
            "Active-speech gain variation",
            _number(fault.get("gain_variation_std_db")) if available else None,
            "dB",
            _ascending(
                _number(fault.get("gain_variation_std_db")) if available else None,
                7.0,
                14.0,
            ),
            0.14,
            0.68,
            "Gain variability is supporting evidence because ordinary speech is naturally amplitude-modulated.",
            ["itu_p8632"],
        ),
        _component(
            "nisqa_discontinuity",
            "NISQA discontinuity",
            _quality_value(quality, "nisqa", "discontinuity"),
            "predicted MOS-D",
            _descending(
                _quality_value(quality, "nisqa", "discontinuity"), 4.2, 2.0
            ),
            0.11,
            0.67,
            "Perceptual discontinuity is supporting evidence, not a second physical dropout detector.",
            ["mittag2021", "itu_p8632"],
        ),
        _component(
            "nisqa_loudness",
            "NISQA loudness",
            _quality_value(quality, "nisqa", "loudness"),
            "predicted MOS-L",
            _descending(_quality_value(quality, "nisqa", "loudness"), 4.2, 2.0),
            0.06,
            0.60,
            "Loudness is weak support because low level has many non-fading causes.",
            ["mittag2021", "itu_p8632"],
        ),
    ]
    return _fuse(
        "fading_dropout",
        components,
        method_reliability=0.78,
        limitation="The score detects fading/dropout symptoms inside likely speech, not an RF propagation root cause; VAD errors remain possible.",
        force_unavailable="Fading analysis was unavailable."
        if not available
        else "",
    )


def _frequency_drift(fault: dict[str, Any]) -> dict[str, Any]:
    physical = bool(
        fault.get("available")
        and fault.get("physical_drift_available", not fault.get("conditional", False))
        and fault.get("evidence_score") is not None
    )
    anchor = _number(
        fault.get("anchor_frequency_hz", fault.get("mean_tracked_frequency_hz"))
    )
    rate = _number(fault.get("drift_rate_hz_per_s"))
    rms = _number(fault.get("rms_frequency_deviation_hz"))
    rate_percent = (
        100.0 * abs(rate) / anchor
        if rate is not None and anchor is not None and anchor > EPS
        else None
    )
    rms_percent = (
        100.0 * rms / anchor
        if rms is not None and anchor is not None and anchor > EPS
        else None
    )
    components = [
        _component(
            "relative_peak_to_peak",
            "Relative peak-to-peak deviation",
            _number(fault.get("relative_peak_to_peak_percent")) if physical else None,
            "%",
            _ascending(
                _number(fault.get("relative_peak_to_peak_percent")) if physical else None,
                0.25,
                1.5,
            ),
            0.38,
            0.90,
            "Drift severity is normalized by anchor frequency so different carriers are comparable.",
            ["stark2008", "itu_p863"],
        ),
        _component(
            "relative_drift_rate",
            "Relative linear drift rate",
            rate_percent if physical else None,
            "%/s",
            _ascending(rate_percent if physical else None, 0.02, 0.25),
            0.34,
            0.86,
            "A sustained trend is stronger physical evidence than ordinary frame-to-frame jitter.",
            ["stark2008", "itu_p863"],
        ),
        _component(
            "relative_rms_deviation",
            "Relative RMS frequency deviation",
            rms_percent if physical else None,
            "%",
            _ascending(rms_percent if physical else None, 0.10, 0.80),
            0.28,
            0.84,
            "RMS deviation cross-checks the peak-to-peak and linear-trend measurements.",
            ["stark2008"],
        ),
    ]
    track_coverage = _number(fault.get("track_coverage")) or 0.0
    prominence = _number(fault.get("median_track_prominence_db")) or 0.0
    method_reliability = 0.90 * _clip(track_coverage / 0.85) * _clip(prominence / 16.0)
    reason = ""
    if not physical:
        reason = str(
            fault.get("primary_anchor_reason")
            or "No persistent physical spectral anchor was available; natural speech pitch/formant movement is not channel drift evidence."
        )
    return _fuse(
        "frequency_drift",
        components,
        method_reliability=method_reliability,
        limitation="A score is issued only from a persistent physical spectral anchor. Speech-only pYIN/formant motion is deliberately excluded.",
        force_unavailable=reason,
    )


def score_stage(
    signal: dict[str, Any], fault_evidence: dict[str, Any], quality: dict[str, Any]
) -> dict[str, Any]:
    duration = _number(signal.get("duration_seconds")) or 0.0
    fault_evidence = fault_evidence if isinstance(fault_evidence, dict) else {}
    faults = [
        _noise(signal, quality),
        _hum(signal),
        _clipping(fault_evidence.get("clipping", {}) or {}, duration),
        _bandwidth(fault_evidence.get("band_limited", {}) or {}, quality),
        _fading(fault_evidence.get("fading", {}) or {}, quality),
        _frequency_drift(fault_evidence.get("frequency_drift", {}) or {}),
    ]
    return {
        "faults": faults,
        "available_count": sum(bool(item["available"]) for item in faults),
        "total_fault_count": len(faults),
    }


def build_fault_confidence_report(
    before_signal: dict[str, Any],
    after_signal: dict[str, Any],
    before_fault: dict[str, Any],
    after_fault: dict[str, Any],
    before_quality: dict[str, Any],
    after_quality: dict[str, Any],
) -> dict[str, Any]:
    before = score_stage(before_signal, before_fault, before_quality)
    after = score_stage(after_signal, after_fault, after_quality)
    before_map = {item["key"]: item for item in before["faults"]}
    for item in after["faults"]:
        prior = before_map.get(item["key"], {})
        previous = prior.get("score_percent")
        current = item.get("score_percent")
        item["before_score_percent"] = previous
        item["change_percent_points"] = (
            round(float(current) - float(previous), 2)
            if current is not None and previous is not None
            else None
        )
    return {
        "version": "1.0",
        "calibration_status": "transparent_uncalibrated_evidence_score",
        "scale_note": (
            "Each fault is scored independently from 0 to 100. Scores do not sum to 100 and are not calibrated event probabilities. "
            "Reliability separately reflects metric availability, estimator trust and cross-metric agreement."
        ),
        "fusion_formula": (
            "support_i = bounded monotonic severity mapping; pooled = sigmoid(sum(w_i*r_i*logit(support_i))/sum(w_i*r_i)); "
            "reliability = coverage*(0.65+0.35*agreement)*method_reliability"
        ),
        "contribution_note": (
            "Signed influence is each metric's share of the total absolute weighted log-odds: positive supports the fault; negative argues against it."
        ),
        "before": before,
        "after": after,
    }
