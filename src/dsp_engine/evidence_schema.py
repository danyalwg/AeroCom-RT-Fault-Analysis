from __future__ import annotations

from copy import deepcopy
from typing import Any

# Central presentation/evidence contract. Backend modules and the controller use this
# contract; src/gui.py receives it as data and does not import DSP/business logic.

PLOT_DEFINITIONS: dict[str, dict[str, str]] = {
    "spectrogram_compare": {
        "title": "Spectrogram",
        "group": "noise",
        "research": "wu2024/liang2025",
        "description": "Time-frequency comparison using identical axes and dB limits.",
    },
    "overall_psd": {
        "title": "Welch PSD",
        "group": "noise",
        "research": "welch1967",
        "description": "Global spectrum showing broadband changes and tonal peaks.",
    },
    "noise_psd": {
        "title": "Estimated noise PSD",
        "group": "noise",
        "research": "martin2001/cohen2002/cohen2003",
        "description": "Estimated background-noise spectrum produced by the single-channel noise tracker.",
    },
    "noise_floor_time": {
        "title": "Noise floor",
        "group": "noise",
        "research": "martin2001/cohen2002",
        "description": "Tracks whether background reduction persists through the recording.",
    },
    "snr_time": {
        "title": "Estimated SNR",
        "group": "noise",
        "research": "kim2008/martin2001",
        "description": "Local single-input SNR estimate before and after enhancement.",
    },
    "band_noise_power": {
        "title": "Bandwise noise power",
        "group": "noise",
        "research": "martin2001/cohen2002",
        "description": "Noise estimate integrated over speech-relevant frequency bands.",
    },
    "hum_region_psd": {
        "title": "Harmonic Spectrum A/B",
        "group": "hum",
        "research": "tashev2007/welch1967",
        "description": "Narrow synchronized views around the detected hum family and its supported harmonics.",
    },
    "hum_harmonic_power": {
        "title": "Per-Harmonic Levels",
        "group": "hum",
        "research": "tashev2007",
        "description": "Absolute narrow-band power of each tracked harmonic.",
    },
    "hum_attenuation": {
        "title": "Per-Harmonic Change",
        "group": "hum",
        "research": "tashev2007",
        "description": "Measured reduction achieved for each tracked tone in dB.",
    },
    "hum_frequency_time": {
        "title": "Hum Level Over Time",
        "group": "hum",
        "research": "karantaidis2021/tashev2007",
        "description": "Blockwise hum-family level relative to active speech, before and after processing.",
    },
    "hum_stationarity": {
        "title": "Hum Occupancy Timeline",
        "group": "hum",
        "research": "karantaidis2021/welch1967",
        "description": "Blockwise detected/not-detected state used to distinguish persistent hum from incidental tones.",
    },
    "hum_low_frequency_spectrogram": {
        "title": "Low-Frequency Spectrogram A/B",
        "group": "hum",
        "research": "tashev2007/welch1967",
        "description": "Time-frequency view below 500 Hz showing persistent hum lines and their reduction.",
    },
    "nisqa_compare": {
        "title": "NISQA comparison",
        "group": "speech_quality",
        "research": "mittag2021/wu2024",
        "description": "Predicted multidimensional speech-quality comparison.",
    },
    "dnsmos_compare": {
        "title": "DNSMOS P.835 comparison",
        "group": "speech_quality",
        "research": "reddy2022/wu2024",
        "description": "Predicted SIG, BAK and OVRL comparison.",
    },
    "clipping_waveform": {
        "title": "Clipping waveform",
        "group": "clipping",
        "research": "harvilla2015/xia2018",
        "description": "Detected saturation plateaus highlighted on the original waveform.",
    },
    "clipping_threshold_overlay": {
        "title": "Clipping thresholds",
        "group": "clipping",
        "research": "harvilla2015/xia2018",
        "description": "Focused waveform view with estimated positive/negative saturation thresholds.",
    },
    "clipping_ratio_time": {
        "title": "Clipping ratio",
        "group": "clipping",
        "research": "harvilla2015",
        "description": "Frame-wise clipping occupancy.",
    },
    "clipping_run_hist": {
        "title": "Clipping durations",
        "group": "clipping",
        "research": "harvilla2015",
        "description": "Distribution of accepted clipping plateau durations.",
    },
    "bandwidth_psd": {
        "title": "Bandwidth PSD",
        "group": "band_limited",
        "research": "itu_p8632",
        "description": "Smoothed spectrum with estimated lower and upper cutoffs.",
    },
    "band_energy": {
        "title": "Band energy",
        "group": "band_limited",
        "research": "itu_p8632",
        "description": "Relative low-, speech- and high-band energy.",
    },
    "bandwidth_rolloff": {
        "title": "Band-edge roll-off",
        "group": "band_limited",
        "research": "itu_p8632",
        "description": "Detailed response around the estimated upper band edge.",
    },
    "bandwidth_spectrogram": {
        "title": "Bandwidth spectrogram",
        "group": "band_limited",
        "research": "itu_p8632",
        "description": "Time-frequency view with estimated usable-band boundaries.",
    },
    "fading_envelope": {
        "title": "Speech envelope",
        "group": "fading",
        "research": "itu_p563/itu_p8632",
        "description": "Frame level, local baseline and supported dropout regions.",
    },
    "fading_gain": {
        "title": "Gain variation",
        "group": "fading",
        "research": "itu_p8632",
        "description": "Level deviation from the local expected speech/channel level.",
    },
    "fading_dropout_timeline": {
        "title": "Dropout timeline",
        "group": "fading",
        "research": "itu_p563/itu_p8632",
        "description": "Supported dropout intervals along the recording timeline.",
    },
    "fading_dropouts": {
        "title": "Dropout depth vs duration",
        "group": "fading",
        "research": "itu_p563",
        "description": "Depth-duration distribution for accepted dropout events.",
    },
    "drift_frequency": {
        "title": "Tracked frequency",
        "group": "frequency_drift",
        "research": "stark2008/mauch2014/itu_p863",
        "description": "Stable spectral-anchor track or clearly labelled speech-only F0 fallback.",
    },
    "drift_deviation": {
        "title": "Frequency deviation",
        "group": "frequency_drift",
        "research": "stark2008/mauch2014/itu_p863",
        "description": "Deviation of the tracked trajectory from its robust baseline.",
    },
    "drift_rate": {
        "title": "Drift rate",
        "group": "frequency_drift",
        "research": "stark2008/mauch2014/itu_p863",
        "description": "Smoothed local rate of change in Hz/s.",
    },
    "drift_spectrogram_ridge": {
        "title": "Drift spectrogram",
        "group": "frequency_drift",
        "research": "stark2008/mauch2014/itu_p863",
        "description": "Tracked frequency trajectory overlaid on the spectrogram.",
    },
}

EVIDENCE_GROUPS: list[dict[str, Any]] = [
    {
        "key": "noise",
        "title": "Noise Reduction",
        "short_title": "Noise",
        "category": "Enhancement evidence",
        "description": "How much broadband/background noise is present and how much is removed?",
        "metrics": [
            {
                "key": "estimated_noise_floor_db",
                "label": "Estimated noise floor",
                "unit": "dB",
                "direction": "lower",
            },
            {
                "key": "estimated_noise_psd",
                "label": "Estimated noise PSD",
                "unit": "frequency-resolved",
                "direction": "lower unwanted power",
            },
            {
                "key": "estimated_snr_db",
                "label": "Estimated SNR",
                "unit": "dB",
                "direction": "higher",
            },
            {
                "key": "wada_snr_db",
                "label": "WADA-SNR",
                "unit": "dB",
                "direction": "higher when valid",
            },
            {
                "key": "bandwise_noise_power",
                "label": "Bandwise noise power",
                "unit": "dB by band",
                "direction": "lower",
            },
        ],
        "plots": [
            "spectrogram_compare",
            "overall_psd",
            "noise_psd",
            "noise_floor_time",
            "snr_time",
            "band_noise_power",
        ],
    },
    {
        "key": "hum",
        "title": "Hum Reduction",
        "short_title": "Hum",
        "category": "Enhancement evidence",
        "description": "Is a persistent tonal/harmonic family present and how much is removed?",
        "metrics": [
            {
                "key": "hum_status_family",
                "label": "Hum status and family",
                "unit": "state / Hz",
                "direction": "not detected after processing",
            },
            {
                "key": "hum_to_active_speech_ratio_db",
                "label": "Hum-to-active-speech ratio",
                "unit": "dB",
                "direction": "lower",
            },
            {
                "key": "hum_occupancy_percent",
                "label": "Hum occupancy",
                "unit": "%",
                "direction": "lower",
            },
            {
                "key": "total_hum_power_db",
                "label": "Integrated hum-family level",
                "unit": "dBFS",
                "direction": "lower",
            },
            {
                "key": "supported_harmonics",
                "label": "Supported harmonics",
                "unit": "harmonics",
                "direction": "lower",
            },
            {
                "key": "fundamental_prominence_db",
                "label": "Fundamental prominence",
                "unit": "dB",
                "direction": "lower",
            },
            {
                "key": "hum_attenuation_db",
                "label": "Hum attenuation",
                "unit": "dB",
                "direction": "higher positive",
            },
            {
                "key": "speech_preservation",
                "label": "Speech preservation",
                "unit": "predicted MOS",
                "direction": "same or higher",
            },
        ],
        "plots": [
            "hum_region_psd",
            "hum_harmonic_power",
            "hum_attenuation",
            "hum_frequency_time",
            "hum_stationarity",
            "hum_low_frequency_spectrogram",
        ],
    },
    {
        "key": "speech_quality",
        "title": "Speech Quality",
        "short_title": "Quality",
        "category": "Enhancement validation",
        "description": "Does the enhanced recording have better predicted perceptual quality?",
        "metrics": [
            {
                "key": "nisqa_overall",
                "label": "NISQA overall MOS",
                "unit": "predicted MOS",
                "direction": "higher",
            },
            {
                "key": "nisqa_noisiness",
                "label": "NISQA noisiness",
                "unit": "predicted score",
                "direction": "higher",
            },
            {
                "key": "nisqa_loudness",
                "label": "NISQA loudness",
                "unit": "predicted score",
                "direction": "higher",
            },
            {
                "key": "dnsmos_background",
                "label": "DNSMOS BAK",
                "unit": "predicted MOS",
                "direction": "higher",
            },
            {
                "key": "dnsmos_overall",
                "label": "DNSMOS OVRL",
                "unit": "predicted MOS",
                "direction": "higher",
            },
        ],
        "plots": ["nisqa_compare", "dnsmos_compare"],
    },
    {
        "key": "speech_preservation",
        "title": "Speech Preservation",
        "short_title": "Preservation",
        "category": "Enhancement validation",
        "description": "Did enhancement preserve the wanted speech while cleaning the background?",
        "metrics": [
            {
                "key": "dnsmos_signal",
                "label": "DNSMOS SIG",
                "unit": "predicted MOS",
                "direction": "same or higher",
            },
            {
                "key": "nisqa_coloration",
                "label": "NISQA coloration",
                "unit": "predicted score",
                "direction": "must not worsen",
            },
            {
                "key": "nisqa_discontinuity",
                "label": "NISQA discontinuity",
                "unit": "predicted score",
                "direction": "must not worsen",
            },
        ],
        # Shared plots are calculated once and reused rather than duplicated.
        "plots": ["nisqa_compare", "dnsmos_compare"],
    },
    {
        "key": "clipping",
        "title": "Clipping",
        "short_title": "Clipping",
        "category": "Independent fault evidence",
        "description": "Independent waveform evidence for saturation/flat-topping.",
        "metrics": [
            {
                "key": "clipped_sample_percent",
                "label": "Clipped sample ratio",
                "unit": "%",
                "direction": "low",
            },
            {
                "key": "clipped_frame_percent",
                "label": "Affected frame ratio",
                "unit": "%",
                "direction": "low",
            },
            {
                "key": "positive_threshold",
                "label": "Positive clipping threshold",
                "unit": "amplitude",
                "direction": "diagnostic",
            },
            {
                "key": "negative_threshold",
                "label": "Negative clipping threshold",
                "unit": "amplitude",
                "direction": "diagnostic",
            },
            {
                "key": "event_count",
                "label": "Clipping event count",
                "unit": "events",
                "direction": "low",
            },
            {
                "key": "mean_run_ms",
                "label": "Mean clipped-run duration",
                "unit": "ms",
                "direction": "low",
            },
            {
                "key": "max_run_ms",
                "label": "Maximum clipped-run duration",
                "unit": "ms",
                "direction": "low",
            },
            {
                "key": "peak_occupancy",
                "label": "Peak occupancy",
                "unit": "ratio",
                "direction": "low",
            },
        ],
        "plots": [
            "clipping_waveform",
            "clipping_threshold_overlay",
            "clipping_ratio_time",
            "clipping_run_hist",
        ],
    },
    {
        "key": "band_limited",
        "title": "Band-Limited",
        "short_title": "Bandwidth",
        "category": "Independent fault evidence",
        "description": "Independent spectral evidence for restricted usable bandwidth.",
        "metrics": [
            {
                "key": "estimated_lower_cutoff_hz",
                "label": "Estimated lower cutoff",
                "unit": "Hz",
                "direction": "diagnostic",
            },
            {
                "key": "estimated_upper_cutoff_hz",
                "label": "Estimated upper cutoff",
                "unit": "Hz",
                "direction": "diagnostic",
            },
            {
                "key": "effective_bandwidth_hz",
                "label": "Effective bandwidth",
                "unit": "Hz",
                "direction": "context dependent",
            },
            {
                "key": "high_frequency_energy_ratio",
                "label": "High-frequency energy ratio",
                "unit": "ratio",
                "direction": "context dependent",
            },
            {
                "key": "low_frequency_energy_ratio",
                "label": "Low-frequency energy ratio",
                "unit": "ratio",
                "direction": "context dependent",
            },
            {
                "key": "out_of_band_energy_ratio",
                "label": "Out-of-band energy ratio",
                "unit": "ratio",
                "direction": "context dependent",
            },
            {
                "key": "band_edge_attenuation_db",
                "label": "Band-edge attenuation",
                "unit": "dB",
                "direction": "diagnostic",
            },
            {
                "key": "upper_rolloff_db_per_khz",
                "label": "Roll-off slope",
                "unit": "dB/kHz",
                "direction": "diagnostic",
            },
        ],
        "plots": [
            "bandwidth_psd",
            "band_energy",
            "bandwidth_rolloff",
            "bandwidth_spectrogram",
        ],
    },
    {
        "key": "fading",
        "title": "Fading",
        "short_title": "Fading",
        "category": "Independent fault evidence",
        "description": "Independent amplitude-envelope and dropout evidence. This does not prove an RF root cause.",
        "metrics": [
            {
                "key": "active_speech_envelope_cv",
                "label": "Active-speech envelope variation",
                "unit": "CV",
                "direction": "low",
            },
            {
                "key": "gain_variation_std_db",
                "label": "Gain variation",
                "unit": "dB",
                "direction": "low",
            },
            {
                "key": "modulation_depth_db",
                "label": "Modulation depth",
                "unit": "dB",
                "direction": "low",
            },
            {
                "key": "dropout_count",
                "label": "Dropout count",
                "unit": "events",
                "direction": "low",
            },
            {
                "key": "dropout_rate_per_minute",
                "label": "Dropout rate",
                "unit": "events/min",
                "direction": "low",
            },
            {
                "key": "mean_dropout_duration_ms",
                "label": "Mean dropout duration",
                "unit": "ms",
                "direction": "low",
            },
            {
                "key": "max_dropout_duration_ms",
                "label": "Maximum dropout duration",
                "unit": "ms",
                "direction": "low",
            },
            {
                "key": "mean_dropout_depth_db",
                "label": "Mean dropout depth",
                "unit": "dB",
                "direction": "low",
            },
            {
                "key": "max_dropout_depth_db",
                "label": "Maximum dropout depth",
                "unit": "dB",
                "direction": "low",
            },
            {
                "key": "low_level_occupancy",
                "label": "Low-level occupancy",
                "unit": "ratio",
                "direction": "low",
            },
            {
                "key": "nisqa_loudness",
                "label": "NISQA loudness",
                "unit": "predicted score",
                "direction": "supporting only",
            },
        ],
        "plots": [
            "fading_envelope",
            "fading_gain",
            "fading_dropout_timeline",
            "fading_dropouts",
        ],
    },
    {
        "key": "frequency_drift",
        "title": "Frequency Drift",
        "short_title": "Drift",
        "category": "Independent fault evidence",
        "description": "Stable-anchor tracking where available, with a clearly labelled speech-only fallback when no physical anchor exists.",
        "metrics": [
            {
                "key": "mean_tracked_frequency_hz",
                "label": "Mean tracked frequency",
                "unit": "Hz",
                "direction": "diagnostic",
            },
            {
                "key": "frequency_std_hz",
                "label": "Frequency standard deviation",
                "unit": "Hz",
                "direction": "low for stable anchor",
            },
            {
                "key": "peak_to_peak_deviation_hz",
                "label": "Peak-to-peak deviation",
                "unit": "Hz",
                "direction": "low for stable anchor",
            },
            {
                "key": "rms_frequency_deviation_hz",
                "label": "RMS frequency deviation",
                "unit": "Hz",
                "direction": "low for stable anchor",
            },
            {
                "key": "drift_rate_hz_per_s",
                "label": "Drift rate",
                "unit": "Hz/s",
                "direction": "near zero for stable anchor",
            },
            {
                "key": "relative_peak_to_peak_percent",
                "label": "Relative drift",
                "unit": "%",
                "direction": "low for stable anchor",
            },
            {
                "key": "speech_f0_std_hz",
                "label": "Speech-only F0 variation",
                "unit": "Hz",
                "direction": "conditional fallback",
            },
            {
                "key": "formant_variation_percent",
                "label": "Formant-trajectory variation",
                "unit": "%",
                "direction": "conditional fallback",
            },
            {
                "key": "spectral_scale_variation_percent",
                "label": "Spectral-scale variation",
                "unit": "%",
                "direction": "conditional fallback",
            },
            {
                "key": "frequency_warp_rms_hz",
                "label": "Frame-to-frame frequency-warp estimate",
                "unit": "Hz",
                "direction": "conditional fallback",
            },
        ],
        "plots": [
            "drift_frequency",
            "drift_deviation",
            "drift_rate",
            "drift_spectrogram_ridge",
        ],
    },
    {
        "key": "healthy",
        "title": "Healthy Summary",
        "short_title": "Healthy",
        "category": "Overall status",
        "description": "A summary of the absence of supported abnormal evidence, not a standalone physical metric.",
        "metrics": [],
        "plots": [],
    },
]

GROUP_BY_KEY = {g["key"]: g for g in EVIDENCE_GROUPS}


def evidence_schema() -> dict[str, Any]:
    return {"groups": deepcopy(EVIDENCE_GROUPS), "plots": deepcopy(PLOT_DEFINITIONS)}


def plot_definitions() -> dict[str, dict[str, str]]:
    return deepcopy(PLOT_DEFINITIONS)


def _cli() -> int:
    import json

    print(json.dumps(evidence_schema(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
