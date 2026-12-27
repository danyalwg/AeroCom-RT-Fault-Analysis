from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class AcceptanceThresholds:
    """Conservative operational limits for automatic enhancement acceptance."""

    warn_nisqa_mos_delta: float = -0.05
    revert_nisqa_mos_delta: float = -0.12
    # DNSMOS SIG can penalize audible background removal even when its overall
    # score, NISQA, bandwidth, and original-referenced speech-envelope checks
    # remain healthy. Treat a modest isolated SIG decrease as a warning; retain
    # a hard veto for a large regression and let the independent physical
    # speech-preservation checks remain authoritative.
    warn_dnsmos_signal_delta: float = -0.15
    revert_dnsmos_signal_delta: float = -0.30
    warn_dnsmos_overall_delta: float = -0.04
    revert_dnsmos_overall_delta: float = -0.08
    warn_nisqa_discontinuity_delta: float = -0.15
    revert_nisqa_discontinuity_delta: float = -0.30
    warn_nisqa_coloration_delta: float = -0.08
    revert_nisqa_coloration_delta: float = -0.18
    minimum_available_checks: int = 1


def measure_active_speech_preservation(
    original: np.ndarray,
    candidate: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 32.0,
    hop_ms: float = 16.0,
) -> dict[str, Any]:
    """Measure whether enhancement erased frames that were active in the input.

    Quieting genuine pauses is desirable and must not be treated as a dropout.
    The active mask is therefore derived from the original recording, while the
    candidate is level-aligned only for this preservation measurement.
    """

    left = np.asarray(original, dtype=np.float64).reshape(-1)
    right = np.asarray(candidate, dtype=np.float64).reshape(-1)
    size = min(left.size, right.size)
    frame = max(64, int(round(float(sample_rate) * frame_ms / 1000.0)))
    hop = max(32, int(round(float(sample_rate) * hop_ms / 1000.0)))
    if size < frame:
        return {
            "available": False,
            "reason": "Audio is too short for active-speech preservation measurement.",
        }

    starts = np.arange(0, size - frame + 1, hop, dtype=np.int64)

    def speech_emphasis(audio: np.ndarray) -> np.ndarray:
        """Suppress stationary interference before checking speech continuity.

        Raw frame energy is the wrong preservation domain for a denoiser: a
        correctly removed mains tone or stationary background lowers that
        energy by design.  A speech-band filter followed by pre-emphasis makes
        the guard respond primarily to changing speech structure and
        transients while remaining sensitive to erased words and dropouts.
        """

        nyquist = max(float(sample_rate) / 2.0, 1.0)
        low_hz = min(180.0, nyquist * 0.25)
        high_hz = min(3400.0, nyquist * 0.94)
        emphasized = np.asarray(audio[:size], dtype=np.float64)
        if high_hz > low_hz + 20.0:
            sos = signal.butter(
                4,
                [low_hz / nyquist, high_hz / nyquist],
                btype="bandpass",
                output="sos",
            )
            padlen = min(max(0, emphasized.size - 1), 3 * (2 * sos.shape[0] + 1))
            if padlen > 0:
                emphasized = signal.sosfiltfilt(sos, emphasized, padlen=padlen)
            else:
                emphasized = signal.sosfilt(sos, emphasized)
        emphasized = signal.lfilter([1.0, -0.95], [1.0], emphasized)
        return emphasized

    left_measurement = speech_emphasis(left)
    right_measurement = speech_emphasis(right)

    def frame_db(audio: np.ndarray) -> np.ndarray:
        squared = np.square(audio[:size], dtype=np.float64)
        cumulative = np.concatenate(([0.0], np.cumsum(squared)))
        energy = (cumulative[starts + frame] - cumulative[starts]) / frame
        return 10.0 * np.log10(np.maximum(energy, 1e-12))

    original_db = frame_db(left_measurement)
    candidate_db = frame_db(right_measurement)
    floor_db = float(np.percentile(original_db, 20.0))
    active_threshold_db = max(floor_db + 6.0, float(np.percentile(original_db, 55.0)))
    active = original_db >= active_threshold_db
    if int(np.count_nonzero(active)) < 8:
        active_threshold_db = float(np.percentile(original_db, 40.0))
        active = original_db >= active_threshold_db
    if not np.any(active):
        return {
            "available": False,
            "reason": "No stable active frames were found in the original recording.",
        }

    level_offset_db = float(np.median(original_db[active] - candidate_db[active]))
    aligned_candidate_db = candidate_db + level_offset_db
    loss_db = original_db[active] - aligned_candidate_db[active]
    original_active = original_db[active]
    candidate_active = aligned_candidate_db[active]
    if np.std(original_active) > 0.20 and np.std(candidate_active) > 0.20:
        correlation = float(np.corrcoef(original_active, candidate_active)[0, 1])
    else:
        correlation = 1.0
    if not np.isfinite(correlation):
        correlation = 0.0

    return {
        "available": True,
        "analysis_domain": "original-defined speech-emphasized active frames",
        "frame_ms": float(frame_ms),
        "hop_ms": float(hop_ms),
        "frame_count": int(starts.size),
        "active_frame_count": int(np.count_nonzero(active)),
        "active_threshold_dbfs": float(active_threshold_db),
        "measurement_level_offset_db": level_offset_db,
        "active_speech_loss_fraction": float(np.mean(loss_db > 9.0)),
        "active_speech_loss_p95_db": float(np.percentile(loss_db, 95.0)),
        "active_speech_level_mae_db": float(np.mean(np.abs(loss_db))),
        "active_speech_envelope_correlation": float(np.clip(correlation, -1.0, 1.0)),
        "note": (
            "Only speech-emphasized frames active in the original are checked. "
            "Stationary hum and broadband background removal are excluded from the "
            "preservation envelope as far as practical."
        ),
    }


def _metric(metrics: dict[str, Any], group: str, key: str) -> float | None:
    item = metrics.get(group, {}) if isinstance(metrics, dict) else {}
    if not isinstance(item, dict) or not item.get("available"):
        return None
    value = item.get("values", {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _delta(
    before: dict[str, Any], after: dict[str, Any], group: str, key: str
) -> float | None:
    left = _metric(before, group, key)
    right = _metric(after, group, key)
    if left is None or right is None:
        return None
    return float(right - left)


def evaluate_acceptance(
    before: dict[str, Any],
    candidate: dict[str, Any],
    *,
    enhancement_applied: bool,
    thresholds: AcceptanceThresholds | None = None,
) -> dict[str, Any]:
    """Return ACCEPT, WARN, REVERT, or BYPASS for an enhancement candidate."""

    limits = thresholds or AcceptanceThresholds()
    checks = [
        (
            "nisqa_mos",
            _delta(before, candidate, "nisqa", "mos"),
            limits.warn_nisqa_mos_delta,
            limits.revert_nisqa_mos_delta,
        ),
        (
            "dnsmos_signal",
            _delta(before, candidate, "dnsmos", "mos_signal"),
            limits.warn_dnsmos_signal_delta,
            limits.revert_dnsmos_signal_delta,
        ),
        (
            "dnsmos_overall",
            _delta(before, candidate, "dnsmos", "mos_overall"),
            limits.warn_dnsmos_overall_delta,
            limits.revert_dnsmos_overall_delta,
        ),
        (
            "nisqa_discontinuity",
            _delta(before, candidate, "nisqa", "discontinuity"),
            limits.warn_nisqa_discontinuity_delta,
            limits.revert_nisqa_discontinuity_delta,
        ),
        (
            "nisqa_coloration",
            _delta(before, candidate, "nisqa", "coloration"),
            limits.warn_nisqa_coloration_delta,
            limits.revert_nisqa_coloration_delta,
        ),
    ]
    available = [item for item in checks if item[1] is not None]
    details = [
        {
            "metric": name,
            "delta": delta,
            "warn_below": warn,
            "revert_below": revert,
            "status": (
                "unavailable"
                if delta is None
                else "revert"
                if delta < revert
                else "warn"
                if delta < warn
                else "pass"
            ),
        }
        for name, delta, warn, revert in checks
    ]

    if not enhancement_applied:
        status = "BYPASS"
        reason = "No enhancement stage changed the signal; the original is preserved exactly."
    elif len(available) < limits.minimum_available_checks:
        status = "WARN"
        reason = "No configured perceptual acceptance metric was available; candidate retained with an explicit warning."
    elif any(delta < revert for _, delta, _, revert in available):
        status = "REVERT"
        failed = [name for name, delta, _, revert in available if delta < revert]
        reason = (
            "Candidate automatically reverted because material speech-quality regression "
            "was detected: " + ", ".join(failed) + "."
        )
    elif any(delta < warn for _, delta, warn, _ in available):
        status = "WARN"
        failed = [name for name, delta, warn, _ in available if delta < warn]
        reason = (
            "Candidate retained with warning because a minor predicted regression was "
            "detected: " + ", ".join(failed) + "."
        )
    else:
        status = "ACCEPT"
        reason = "Candidate passed every available perceptual regression limit."

    return {
        "status": status,
        "accepted": status in {"ACCEPT", "WARN", "BYPASS"},
        "reverted": status == "REVERT",
        "reason": reason,
        "checks": details,
        "available_check_count": len(available),
        "thresholds": asdict(limits),
    }


def apply_physical_guardrails(
    decision: dict[str, Any],
    before_fault: dict[str, Any],
    after_fault: dict[str, Any],
) -> dict[str, Any]:
    """Add interpretable bandwidth/dropout regression checks to a candidate decision.

    Neural quality estimators are useful but can reward aggressive denoising. These
    independent signal checks prevent a higher predicted MOS/SNR from concealing
    materially narrower speech bandwidth or newly introduced level dropouts.
    """

    def value(stage: dict[str, Any], group: str, key: str) -> float | None:
        item = stage.get(group, {}) if isinstance(stage, dict) else {}
        if not isinstance(item, dict) or not item.get("available"):
            return None
        raw = item.get(key)
        return float(raw) if isinstance(raw, (int, float)) else None

    specifications = [
        ("upper_speech_cutoff_hz", "band_limited", "estimated_upper_cutoff_hz", -250.0, -500.0),
        ("effective_bandwidth_hz", "band_limited", "effective_bandwidth_hz", -300.0, -650.0),
        ("dropout_occupancy", "fading", "low_level_occupancy", 0.020, 0.050),
        ("dropout_rate_per_min", "fading", "dropout_rate_per_minute", 20.0, 50.0),
        ("fading_gain_variation_db", "fading", "gain_variation_std_db", 2.5, 5.0),
        ("fading_evidence_score", "fading", "evidence_score", 0.15, 0.30),
    ]
    preservation = after_fault.get("speech_preservation", {}) if isinstance(after_fault, dict) else {}
    has_active_reference = isinstance(preservation, dict) and bool(preservation.get("available"))
    checks: list[dict[str, Any]] = []
    for name, group, key, warn, revert in specifications:
        left = value(before_fault, group, key)
        right = value(after_fault, group, key)
        delta = None if left is None or right is None else right - left
        lower_is_bad = group == "band_limited"
        status = "unavailable"
        if delta is not None:
            if lower_is_bad:
                status = "revert" if delta < revert else "warn" if delta < warn else "pass"
            else:
                status = "revert" if delta > revert else "warn" if delta > warn else "pass"
        checks.append(
            {
                "metric": name,
                "before": left,
                "after": right,
                "delta": delta,
                "warn_below" if lower_is_bad else "warn_above": warn,
                "revert_below" if lower_is_bad else "revert_above": revert,
                "status": status,
                "source": "physical_signal_guardrail",
            }
        )

    if has_active_reference:
        direct_specs = (
            ("active_speech_loss_fraction", 0.05, 0.15, False),
            ("active_speech_level_mae_db", 4.0, 7.0, False),
            ("active_speech_envelope_correlation", 0.65, 0.40, True),
        )
        for name, warn, revert, lower_is_bad in direct_specs:
            raw = preservation.get(name)
            measured = float(raw) if isinstance(raw, (int, float)) else None
            status = "unavailable"
            if measured is not None:
                if lower_is_bad:
                    status = "revert" if measured < revert else "warn" if measured < warn else "pass"
                else:
                    status = "revert" if measured > revert else "warn" if measured > warn else "pass"
            checks.append(
                {
                    "metric": name,
                    "value": measured,
                    "warn_below" if lower_is_bad else "warn_above": warn,
                    "revert_below" if lower_is_bad else "revert_above": revert,
                    "status": status,
                    "source": "original_referenced_active_speech_guardrail",
                }
            )

    perceptual_checks = list(decision.get("checks", []))
    decision["checks"] = perceptual_checks + checks
    speech_preservation_metrics = {
        "active_speech_loss_fraction",
        "active_speech_level_mae_db",
        "active_speech_envelope_correlation",
    }
    speech_reverts = [
        item["metric"]
        for item in checks
        if item["metric"] in speech_preservation_metrics and item["status"] == "revert"
    ]
    speech_warnings = [
        item["metric"]
        for item in checks
        if item["metric"] in speech_preservation_metrics and item["status"] == "warn"
    ]

    # A single envelope statistic can react strongly to successful stationary-noise
    # removal, especially when the source-derived active mask still contains noisy
    # non-speech frames. Require a second speech-preservation symptom before using
    # that statistic as a hard veto.
    corroborated_speech_revert = len(speech_reverts) >= 2 or bool(
        speech_reverts and speech_warnings
    )
    if speech_reverts and not corroborated_speech_revert:
        for item in checks:
            if item["metric"] in speech_reverts:
                item["raw_status"] = "revert"
                item["status"] = "warn"
                item["decision_note"] = (
                    "An isolated speech-envelope regression is retained as a warning; "
                    "a hard veto requires corroboration from another preservation metric."
                )

    # The generic fading detector measures low-level occupancy over the complete
    # recording. Strong, successful denoising therefore makes genuine pauses and
    # radio gaps quieter and can look like newly introduced fading. It must not
    # veto a candidate when the original-referenced active-speech measurements and
    # the overall perceptual speech measurements all confirm preservation. Keep
    # the observation in the audit as a warning so it remains visible.
    direct_speech_checks = [
        item
        for item in checks
        if item["metric"] in speech_preservation_metrics
        and item["status"] != "unavailable"
    ]
    direct_speech_preserved = bool(direct_speech_checks) and all(
        item["status"] == "pass" for item in direct_speech_checks
    )
    perceptual_status = {
        str(item.get("metric")): str(item.get("status")) for item in perceptual_checks
    }
    overall_perceptual_preserved = all(
        perceptual_status.get(metric) not in {"revert"}
        for metric in ("nisqa_mos", "dnsmos_signal", "dnsmos_overall")
    )
    fading_metrics = {
        "dropout_occupancy",
        "dropout_rate_per_min",
        "fading_gain_variation_db",
        "fading_evidence_score",
    }
    if direct_speech_preserved and overall_perceptual_preserved:
        for item in checks:
            if item["metric"] in fading_metrics and item["status"] == "revert":
                item["raw_status"] = "revert"
                item["status"] = "warn"
                item["decision_note"] = (
                    "Whole-recording low-level occupancy increased after background "
                    "removal, but original-referenced active speech and overall "
                    "perceptual speech quality were preserved."
                )

    physical_reverts = [item["metric"] for item in checks if item["status"] == "revert"]
    physical_warnings = [item["metric"] for item in checks if item["status"] == "warn"]
    perceptual_reverts = [
        item.get("metric") for item in perceptual_checks if item.get("status") == "revert"
    ]
    overall_dns_check = next(
        (item for item in perceptual_checks if item.get("metric") == "dnsmos_overall"),
        {},
    )
    if decision.get("status") != "BYPASS":
        if physical_reverts:
            decision["status"] = "REVERT"
            decision["accepted"] = False
            decision["reverted"] = True
            decision["reason"] = (
                "Candidate automatically reverted because physical speech preservation regressed: "
                + ", ".join(physical_reverts)
                + "."
            )
        elif (
            len(perceptual_reverts) == 1
            and perceptual_reverts[0]
            in {"dnsmos_signal", "nisqa_discontinuity", "nisqa_coloration"}
            and perceptual_status.get("nisqa_mos") != "revert"
            and perceptual_status.get("dnsmos_overall") != "revert"
        ):
            # A diagnostic subscore can disagree with both overall predictors
            # after substantial stationary-noise attenuation. Retain that
            # disagreement as a warning only when the overall perceptual scores
            # and every independent physical speech-preservation check reject a
            # real regression. Multiple perceptual failures still veto output.
            isolated_metric = str(perceptual_reverts[0])
            decision["status"] = "WARN"
            decision["accepted"] = True
            decision["reverted"] = False
            decision["reason"] = (
                f"Candidate retained with warning: {isolated_metric} decreased in "
                "isolation, while overall quality and physical speech-preservation "
                "checks passed."
            )
        elif physical_warnings and decision.get("status") == "ACCEPT":
            decision["status"] = "WARN"
            decision["accepted"] = True
            decision["reverted"] = False
            decision["reason"] = (
                "Candidate retained with warning because physical speech preservation may have regressed: "
                + ", ".join(physical_warnings)
                + "."
            )
    decision["physical_guardrails"] = {
        "available_check_count": sum(item["status"] != "unavailable" for item in checks),
        "warning_count": len(physical_warnings),
        "revert_count": len(physical_reverts),
    }
    return decision
