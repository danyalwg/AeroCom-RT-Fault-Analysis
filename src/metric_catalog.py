from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class MetricInfo:
    group: str
    group_description: str
    description: str
    formula: str
    symbols: tuple[tuple[str, str], ...]
    interpretation: str
    scope: str
    source_file: str
    source_function: str
    limitation: str


GROUPS = {
    "summary": ("Result summary", "Overall decision, coverage, and analysis context"),
    "detection": ("Detection", "Presence and recording coverage"),
    "strength": ("Spectral strength", "Energy around the fundamental or fault signature"),
    "stability": ("Stability and residual", "Persistence, consistency, and remaining burden"),
    "thresholds": ("Signal thresholds", "Estimated limits used to identify the condition"),
    "events": ("Event structure", "Count, duration, depth, and occupancy of events"),
    "band": ("Band structure", "Usable frequency limits and energy distribution"),
    "track": ("Frequency track", "Tracked centre frequency and its movement"),
    "quality": ("Predicted quality", "No-reference speech-quality model outputs"),
    "fusion": ("Ensemble result", "Fused model support and temporal evidence"),
    "signal": ("Signal level", "Absolute level and amplitude distribution"),
    "spectral": ("Spectral profile", "Frequency distribution and tonal character"),
    "activity": ("Activity context", "Speech/background separation used by dependent metrics"),
    "bands": ("Frequency-band detail", "Power or energy resolved across named frequency ranges"),
    "condition": ("Signal condition", "Noise separation and coherent tonal-family context"),
    "harmonics": ("Harmonic detail", "Individual members of the detected tonal family"),
    "quality_overall": ("Overall quality", "Combined no-reference quality estimates"),
    "quality_background": ("Noise and background", "Perceived background-noise quality"),
    "quality_preservation": ("Speech preservation", "Speech integrity, coloration, continuity, and loudness"),
    "fallback": ("Speech-only fallback", "Conditional drift evidence used when no physical anchor is available"),
    "passband": ("Usable passband", "Estimated lower edge, upper edge, and occupied width"),
    "energy": ("Energy distribution", "Relative power inside and outside relevant bands"),
    "edge": ("Band-edge behavior", "Attenuation and roll-off around the usable boundary"),
}


def _info(
    group: str,
    description: str,
    formula: str,
    symbols: tuple[tuple[str, str], ...],
    interpretation: str,
    scope: str,
    source_file: str,
    source_function: str,
    limitation: str,
) -> MetricInfo:
    title, group_description = GROUPS[group]
    return MetricInfo(
        title,
        group_description,
        description,
        formula,
        symbols,
        interpretation,
        scope,
        source_file,
        source_function,
        limitation,
    )


COMMON_LIMIT = "Treat this measurement as evidence alongside the other rows, not as a standalone diagnosis."
MODEL_LIMIT = "This is a no-reference model estimate, not a laboratory or listener-panel MOS measurement."


CATALOG: dict[str, MetricInfo] = {
    "fault burden index": _info("summary", "Combined severity of the supported fault evidence.", r"B=100\sum_k w_k s_k", ((r"s_k", "normalized support for fault k"), (r"w_k", "reliability weight for fault k")), "Higher values mean stronger aggregate fault evidence.", "All analyzed active-audio windows.", "src/evidence_compare.py", "_overview_rows", COMMON_LIMIT),
    "burden reliability": _info("summary", "Reliability of the evidence used by the burden estimate.", r"R=100\frac{\sum_k w_k r_k}{\sum_k w_k}", ((r"r_k", "availability/reliability of source k"),), "Higher values mean more of the intended evidence was available.", "Evidence sources available for this run.", "src/evidence_compare.py", "_overview_rows", "Reliability describes evidence coverage, not audio quality."),
    "recording duration": _info("summary", "Total decoded duration of the selected recording.", r"T=\frac{N}{f_s}", ((r"N", "decoded samples"), (r"f_s", "sample rate")), "Longer duration provides more potential analysis windows.", "Entire decoded recording.", "src/evidence_compare.py", "_overview_rows", "Duration alone does not indicate how much speech was analyzable."),
    "active analyzed duration": _info("summary", "Duration retained as active audio by the activity detector.", r"T_{active}=\sum_i m_i\Delta t", ((r"m_i", "active-window indicator"), (r"\Delta t", "window duration")), "Higher coverage generally improves confidence in speech-dependent metrics.", "Activity-qualified windows.", "src/evidence_compare.py", "_overview_rows", "Activity detection can include non-speech transmissions or exclude very weak speech."),
    "non-active duration": _info("summary", "Recording time not included in active-audio analysis.", r"T_{idle}=T-T_{active}", ((r"T", "recording duration"), (r"T_{active}", "active analyzed duration")), "Large values indicate substantial silence or idle channel time.", "Entire decoded recording.", "src/evidence_compare.py", "_overview_rows", "Non-active audio is not necessarily unusable or faulty."),
    "segments analyzed": _info("summary", "Number of standardized windows passed through the analysis pipeline.", r"N_{seg}=\sum_i \mathbf{1}[i\;accepted]", ((r"\mathbf{1}", "accepted-window indicator"),), "More representative windows reduce sensitivity to a single moment.", "Standardized active-audio windows.", "src/evidence_compare.py", "_overview_rows", "Adjacent windows may contain correlated content."),
    "estimated snr": _info("strength", "Estimated separation between active speech level and background noise level.", r"\widehat{SNR}_{dB}=L_{speech}-L_{noise}", ((r"L_{speech}", "estimated active-speech level in dB"), (r"L_{noise}", "estimated noise level in dB")), "Higher is cleaner; compare synchronized versions for enhancement change.", "Activity-qualified frames across the selected recording.", "src/dsp_engine/signal_analysis.py", "analyze_signal", "This is a single-ended operational estimate, not reference-based SNR."),
    "estimated noise floor": _info("strength", "Background level estimated from noise-dominant time-frequency regions.", r"L_N=10\log_{10}\!\left(\operatorname{median}_{t,f}\widehat{P}_N(t,f)\right)", ((r"\widehat{P}_N", "estimated noise power"),), "Lower values indicate a quieter estimated background.", "Noise-tracker output over the full recording.", "src/dsp_engine/signal_analysis.py", "analyze_signal", "Speech leakage into the noise estimate can raise this value."),
    "estimated noise psd": _info("strength", "Median power spectral density of the estimated background noise.", r"\widehat{S}_N(f)=\operatorname{median}_t\widehat{P}_N(t,f)", ((r"f", "frequency"), (r"t", "analysis frame")), "Lower PSD means less estimated noise per unit bandwidth.", "Full recording, frequency resolved.", "src/dsp_engine/noise_estimation.py", "estimate_noise_psd", "A scalar display summarizes a frequency-resolved estimate."),
    "broadband-noise temporal occupancy": _info("detection", "Share of eligible frames containing broadband-noise evidence.", r"O_N=100\frac{\sum_t\mathbf{1}[q_t>\tau_N]}{N_t}", ((r"q_t", "frame noise evidence"), (r"\tau_N", "noise gate")), "Higher occupancy means noise persists through more of the recording.", "Eligible analysis frames.", "src/dsp_engine/signal_analysis.py", "analyze_signal", "The result depends on activity and noise gates."),
    "wada-snr": _info("quality", "Single-ended SNR estimate derived from the amplitude distribution.", r"\widehat{SNR}_{WADA}=g^{-1}(\gamma_x)", ((r"\gamma_x", "observed amplitude-distribution statistic"), (r"g^{-1}", "WADA calibration mapping")), "Higher generally indicates cleaner speech when the model assumptions hold.", "Representative audio samples.", "src/dsp_engine/quality_metrics.py", "estimate_wada_snr", "Can be biased by radio compression, clipping, and non-speech audio."),
    "hum status and family": _info("detection", "Whether a coherent 50, 60, or 400 Hz harmonic family passes all hum gates.", r"D_H=\mathbf{1}[P_1>\tau_P\wedge K\geq\tau_K\wedge O_H>\tau_O]", ((r"P_1", "fundamental prominence"), (r"K", "supported harmonics"), (r"O_H", "temporal occupancy")), "Detected identifies the nominal family; not detected means the joint gate was not passed.", "Full recording and representative four-second blocks.", "src/dsp_engine/signal_analysis.py", "detect_hum", "A weak or intermittent tone can remain below the coherent-family gate."),
    "hum-to-active-speech ratio": _info("strength", "Integrated hum-family power relative to active speech power.", r"H2S=10\log_{10}\!\left(\frac{P_{hum}}{P_{speech}}\right)", ((r"P_{hum}", "supported harmonic-family power"), (r"P_{speech}", "active-speech power")), "More negative is better; a reduction means hum became weaker relative to speech.", "Supported harmonics and activity-qualified speech.", "src/dsp_engine/signal_analysis.py", "detect_hum", "Undefined when a coherent hum family or active speech cannot be established."),
    "hum occupancy": _info("stability", "Percentage of analysis blocks where the same hum family remains supported.", r"O_H=100\frac{\sum_b\mathbf{1}[H_b\;supported]}{N_b}", ((r"H_b", "hum decision in block b"), (r"N_b", "analyzed blocks")), "Lower after enhancement means the tone is present for less of the recording.", "Representative four-second blocks.", "src/dsp_engine/signal_analysis.py", "_track_hum_stationarity", "Short recordings provide fewer blocks and a coarser percentage."),
    "integrated hum-family level": _info("strength", "Local-floor-subtracted power integrated over all supported harmonics.", r"L_H=10\log_{10}\!\left(\sum_{k\in\mathcal{K}}\max(P_k-P_{floor,k},\epsilon)\right)", ((r"\mathcal{K}", "supported harmonic set"), (r"P_k", "power near harmonic k")), "Lower values indicate less absolute hum-family energy.", "Detected harmonic family over the full recording.", "src/dsp_engine/signal_analysis.py", "detect_hum", "Absolute dBFS level depends on recording gain."),
    "supported harmonics": _info("detection", "Count of harmonically related peaks that pass the prominence criterion.", r"K=\sum_k\mathbf{1}[P_k>\tau_P]", ((r"P_k", "prominence of harmonic k"), (r"\tau_P", "prominence threshold")), "More supported harmonics strengthen evidence that a tonal family is true hum.", "Candidate 50, 60, and 400 Hz families.", "src/dsp_engine/signal_analysis.py", "detect_hum", "Bandwidth limits can hide higher harmonics."),
    "fundamental prominence": _info("strength", "Height of the fundamental peak above its local spectral neighbourhood.", r"\Pi_1=10\log_{10}\!\left(\frac{P(f_1)}{\operatorname{median}_{f\in\mathcal{N}_1}P(f)}\right)", ((r"f_1", "estimated fundamental"), (r"\mathcal{N}_1", "local neighbouring frequencies")), "Higher means a more distinct tonal fundamental; lower after suppression is better.", "Narrow spectral region around the candidate fundamental.", "src/dsp_engine/signal_analysis.py", "_local_peak", "Nearby speech harmonics can temporarily increase prominence."),
    "hum attenuation": _info("stability", "Reduction in integrated hum-family level from baseline to comparison.", r"A_H=L_{H,before}-L_{H,after}", ((r"L_H", "integrated hum-family level in dBFS"),), "Positive values mean successful hum reduction.", "Synchronized baseline and comparison recordings.", "src/dsp_engine/pipeline.py", "_build_comparison", "Only meaningful when the same family is measured consistently in both versions."),
    "speech preservation": _info("quality", "DNSMOS speech-signal quality used to check that hum removal preserves speech.", r"\Delta SIG=SIG_{after}-SIG_{before}", ((r"SIG", "DNSMOS speech-signal estimate"),), "Near-zero or positive change indicates preserved speech quality.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "evaluate_non_reference_pair", MODEL_LIMIT),
    "estimated family fundamental": _info("detection", "Estimated fundamental of the selected coherent hum family.", r"\widehat f_0=\operatorname{median}_{k\in\mathcal{K}}\frac{f_k}{k}", ((r"f_k", "measured harmonic frequency"), (r"k", "harmonic index")), "It should remain close to the nominal 50, 60, or 400 Hz family.", "Supported harmonics of the selected family.", "src/dsp_engine/signal_analysis.py", "detect_hum", COMMON_LIMIT),
    "frequency offset from nominal": _info("stability", "Signed displacement of the estimated fundamental from the nominal family.", r"\Delta f_0=1000(\widehat f_0-f_{nom})", ((r"\widehat f_0", "estimated family fundamental"), (r"f_{nom}", "nominal family frequency")), "Values near zero indicate correct family alignment; this is diagnostic rather than severity by itself.", "Detected hum family.", "src/dsp_engine/signal_analysis.py", "detect_hum", COMMON_LIMIT),
    "frequency stability": _info("stability", "Standard deviation of the blockwise tracked family frequency.", r"\sigma_f=1000\sqrt{\frac{1}{N}\sum_b(f_b-\bar f)^2}", ((r"f_b", "blockwise frequency estimate"),), "Lower values indicate a more stationary tonal source.", "Representative four-second blocks.", "src/dsp_engine/signal_analysis.py", "_track_hum_stationarity", COMMON_LIMIT),
    "fundamental level": _info("strength", "Local-floor-subtracted narrow-band power of the fundamental.", r"L_1=10\log_{10}\!\left(\max(P_1-P_{floor,1},\epsilon)\right)", ((r"P_1", "integrated fundamental-band power"),), "Lower comparison levels indicate removal of the fundamental tone.", "Detected family fundamental.", "src/dsp_engine/signal_analysis.py", "_integrated_tone_power", COMMON_LIMIT),
    "hum-to-signal ratio": _info("strength", "Supported hum-family power relative to full-recording signal power.", r"H2X=10\log_{10}\!\left(\frac{P_{hum}}{P_x}\right)", ((r"P_x", "full-recording signal power"),), "More negative values mean hum contributes less total signal power.", "Full recording.", "src/dsp_engine/signal_analysis.py", "detect_hum", COMMON_LIMIT),
    "hum power share": _info("strength", "Linear percentage of total signal power attributed to the supported hum family.", r"S_H=100\frac{P_{hum}}{P_x}", ((r"P_{hum}", "supported family power"), (r"P_x", "signal power")), "Lower values mean hum occupies a smaller share of recorded energy.", "Full recording.", "src/dsp_engine/signal_analysis.py", "detect_hum", COMMON_LIMIT),
    "upper-harmonic to fundamental ratio": _info("strength", "Combined upper-harmonic power relative to fundamental power.", r"R_{H/F}=10\log_{10}\!\left(\frac{\sum_{k>1}P_k}{P_1}\right)", ((r"P_k", "supported harmonic power"),), "Describes family shape; use it with total level and prominence.", "Supported hum harmonics.", "src/dsp_engine/signal_analysis.py", "detect_hum", COMMON_LIMIT),
    "residual hum power": _info("stability", "Estimated hum-family power remaining after processing.", r"L_{res}=10\log_{10}(P_{hum,after})", ((r"P_{hum,after}", "post-processing supported-family power"),), "Lower residual power indicates a cleaner output.", "Processed recording at the tracked family.", "src/dsp_engine/pipeline.py", "_build_comparison", COMMON_LIMIT),
    "clipped sample ratio": _info("detection", "Percentage of samples belonging to supported saturation plateaus.", r"C_s=100\frac{N_{clip}}{N}", ((r"N_{clip}", "clipped samples"), (r"N", "total samples")), "Higher values indicate more waveform saturation.", "Full decoded waveform.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", COMMON_LIMIT),
    "affected frame ratio": _info("detection", "Percentage of frames containing accepted clipping evidence.", r"C_f=100\frac{N_{frames,clip}}{N_{frames}}", ((r"N_{frames,clip}", "affected frames"),), "Higher values mean clipping is spread across more of the recording.", "Fixed-duration waveform frames.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", COMMON_LIMIT),
    "positive clipping threshold": _info("thresholds", "Estimated upper saturation level.", r"T_+=Q_{high}(x)", ((r"Q_{high}", "robust upper-tail level estimate"),), "A repeated plateau near this level supports positive clipping.", "Full waveform amplitude distribution.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", "Automatic gain control can produce dense peaks without hard clipping."),
    "negative clipping threshold": _info("thresholds", "Estimated lower saturation level.", r"T_-=Q_{low}(x)", ((r"Q_{low}", "robust lower-tail level estimate"),), "A repeated plateau near this level supports negative clipping.", "Full waveform amplitude distribution.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", "Asymmetric audio may produce different positive and negative thresholds."),
    "clipping event count": _info("events", "Number of accepted contiguous clipping plateaus.", r"N_e=|\{(s_i,e_i)\}|", ((r"(s_i,e_i)", "accepted clipped runs"),), "More events indicate repeated saturation.", "Full waveform.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", COMMON_LIMIT),
    "mean clipped-run duration": _info("events", "Average duration of accepted clipped runs.", r"\bar{d}=\frac{1000}{f_sN_e}\sum_i(e_i-s_i)", ((r"f_s", "sample rate"), (r"N_e", "event count")), "Longer runs are stronger flat-top evidence.", "Accepted clipping events.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", COMMON_LIMIT),
    "maximum clipped-run duration": _info("events", "Longest accepted clipping plateau.", r"d_{max}=\frac{1000}{f_s}\max_i(e_i-s_i)", ((r"f_s", "sample rate"),), "A large maximum identifies the strongest individual saturation event.", "Accepted clipping events.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", COMMON_LIMIT),
    "estimated lower cutoff": _info("passband", "Estimated lower usable frequency boundary.", r"f_L=\min\{f:E(f)>\tau_E\}", ((r"E(f)", "smoothed active-speech spectral energy"), (r"\tau_E", "relative energy gate")), "A high lower cutoff indicates missing low-frequency content.", "Active-speech Welch spectrum.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "estimated upper cutoff": _info("passband", "Estimated upper usable frequency boundary.", r"f_U=\max\{f:E(f)>\tau_E\}", ((r"E(f)", "smoothed active-speech spectral energy"),), "A low upper cutoff indicates restricted high-frequency content.", "Active-speech Welch spectrum.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "effective bandwidth": _info("passband", "Width of the estimated usable passband.", r"BW=f_U-f_L", ((r"f_U", "upper cutoff"), (r"f_L", "lower cutoff")), "Narrower bandwidth supports band-limiting evidence.", "Estimated active-speech passband.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", "Expected bandwidth depends on the radio channel and sample rate."),
    "active-speech envelope variation": _info("stability", "Coefficient of variation of the active-speech amplitude envelope.", r"CV_A=\frac{\sigma(A)}{\mu(A)}", ((r"A", "active-speech frame RMS envelope"),), "Higher variation can support fading when reinforced by dropout evidence.", "Activity-qualified frames.", "src/dsp_engine/fault_evidence.py", "analyze_fading", "Natural speech dynamics also vary the envelope."),
    "gain variation": _info("stability", "Standard deviation of frame gain around a robust local baseline.", r"\sigma_G=\sqrt{\frac{1}{N}\sum_t(G_t-\bar{G})^2}", ((r"G_t", "frame gain deviation in dB"),), "Higher values indicate less stable level.", "Active-speech frames.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "modulation depth": _info("stability", "Robust peak-to-trough spread of the speech envelope.", r"D_M=Q_{95}(G)-Q_{5}(G)", ((r"G", "gain-envelope level in dB"),), "Higher depth indicates stronger amplitude modulation.", "Active-speech gain trajectory.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "dropout count": _info("events", "Number of accepted low-level speech dropouts.", r"N_D=|\{(s_i,e_i):G_i<\tau_D\}|", ((r"\tau_D", "adaptive dropout gate"),), "More events indicate repeated fading or interruption.", "Active-speech envelope.", "src/dsp_engine/fault_evidence.py", "analyze_fading", "Speech pauses are rejected where activity evidence permits."),
    "dropout rate": _info("events", "Accepted dropout events normalized by analyzed duration.", r"R_D=60\frac{N_D}{T_{active}}", ((r"N_D", "dropout count"), (r"T_{active}", "active duration in seconds")), "Higher values indicate more frequent interruptions.", "Activity-qualified duration.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "mean dropout duration": _info("events", "Average duration of accepted dropout events.", r"\bar{d}_D=\frac{1}{N_D}\sum_i d_i", ((r"d_i", "dropout duration"),), "Longer events are generally more disruptive.", "Accepted dropout events.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "maximum dropout duration": _info("events", "Duration of the longest accepted dropout.", r"d_{D,max}=\max_i d_i", ((r"d_i", "dropout duration"),), "Identifies the strongest single interruption by duration.", "Accepted dropout events.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "mean tracked frequency": _info("track", "Mean frequency of the stable spectral anchor used for drift analysis.", r"\bar{f}=\frac{1}{N}\sum_t f_t", ((r"f_t", "tracked anchor frequency"),), "This is a reference centre; deviation metrics describe instability.", "Valid anchor-track frames.", "src/dsp_engine/fault_evidence.py", "analyze_frequency_drift", COMMON_LIMIT),
    "frequency standard deviation": _info("track", "Standard deviation of the tracked frequency.", r"\sigma_f=\sqrt{\frac{1}{N}\sum_t(f_t-\bar{f})^2}", ((r"f_t", "tracked frequency"),), "Lower values indicate a more stable anchor.", "Valid anchor-track frames.", "src/dsp_engine/fault_evidence.py", "analyze_frequency_drift", COMMON_LIMIT),
    "peak-to-peak deviation": _info("track", "Full observed span of the tracked frequency.", r"D_{pp}=\max_t f_t-\min_t f_t", ((r"f_t", "tracked frequency"),), "Higher values indicate a wider drift excursion.", "Valid anchor-track frames.", "src/dsp_engine/fault_evidence.py", "analyze_frequency_drift", "Sensitive to isolated tracking errors; interpret with RMS deviation."),
    "rms frequency deviation": _info("track", "Root-mean-square displacement from the robust frequency baseline.", r"D_{rms}=\sqrt{\frac{1}{N}\sum_t(f_t-\widetilde{f})^2}", ((r"\widetilde{f}", "robust baseline frequency"),), "Higher values indicate persistent frequency instability.", "Valid anchor-track frames.", "src/dsp_engine/fault_evidence.py", "analyze_frequency_drift", COMMON_LIMIT),
    "drift rate": _info("stability", "Average local rate of change of the tracked frequency.", r"R_f=\operatorname{median}_t\left|\frac{\Delta f_t}{\Delta t}\right|", ((r"f_t", "smoothed frequency track"),), "Values near zero indicate a stable anchor.", "Smoothed valid track.", "src/dsp_engine/fault_evidence.py", "analyze_frequency_drift", COMMON_LIMIT),
    "nisqa overall mos": _info("quality_overall", "NISQA prediction of overall perceived speech quality.", r"MOS_{NISQA}=F_{NISQA}(x)", ((r"x", "single degraded recording"),), "Higher predicted MOS is better.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_nisqa_batch", MODEL_LIMIT),
    "nisqa noisiness": _info("quality_background", "NISQA estimate of perceived noisiness quality.", r"Q_{noise}=F_{NISQA,noise}(x)", ((r"x", "single degraded recording"),), "Higher score means less objectionable perceived noise.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_nisqa_batch", MODEL_LIMIT),
    "nisqa coloration": _info("quality_preservation", "NISQA estimate of spectral coloration quality.", r"Q_{color}=F_{NISQA,color}(x)", ((r"x", "single degraded recording"),), "Higher is better; a drop can indicate speech timbre damage.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_nisqa_batch", MODEL_LIMIT),
    "nisqa discontinuity": _info("quality_preservation", "NISQA estimate of discontinuity and interruption quality.", r"Q_{disc}=F_{NISQA,disc}(x)", ((r"x", "single degraded recording"),), "Higher is better; a drop can indicate processing artifacts.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_nisqa_batch", MODEL_LIMIT),
    "dnsmos bak": _info("quality_background", "DNSMOS P.835 estimate of background-noise quality.", r"BAK=F_{DNSMOS,BAK}(x)", ((r"x", "single degraded recording"),), "Higher means the background is predicted to be less intrusive.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_dnsmos_batch", MODEL_LIMIT),
    "dnsmos ovrl": _info("quality_overall", "DNSMOS P.835 estimate of overall speech quality.", r"OVRL=F_{DNSMOS,OVRL}(x)", ((r"x", "single degraded recording"),), "Higher predicted quality is better.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_dnsmos_batch", MODEL_LIMIT),
    "dnsmos sig": _info("quality_preservation", "DNSMOS P.835 estimate of speech-signal quality.", r"SIG=F_{DNSMOS,SIG}(x)", ((r"x", "single degraded recording"),), "Higher means the speech itself is predicted to be better preserved.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_dnsmos_batch", MODEL_LIMIT),
    "analysis status": _info("summary", "Processing state recorded for the selected analysis result.", r"S=g(\mathrm{pipeline\;completion},\mathrm{available\;evidence})", ((r"S", "reported analysis state"),), "ANALYZED means the pipeline completed and produced displayable evidence.", "Selected saved result.", "src/evidence_compare.py", "_overview_rows", "This state reports processing completion, not audio condition."),
    "enhancement disposition": _info("summary", "Quality-controller decision for the generated enhancement candidate.", r"D=g(\Delta Q,\Delta E,\mathcal{G})", ((r"\Delta Q", "quality-model changes"), (r"\mathcal{G}", "physical preservation gates")), "The state explains whether the candidate was retained, warned, or reverted.", "Generated enhancement candidate and its source.", "src/dsp_engine/acceptance.py", "evaluate_acceptance", "Disposition is a safety decision, not a fault score."),
    "noise assessment": _info("summary", "Human-readable category derived from the operational noise measurements.", r"A_N=g(\widehat{SNR},L_N,O_N)", ((r"\widehat{SNR}", "estimated SNR"), (r"L_N", "noise floor"), (r"O_N", "noise occupancy")), "The label summarizes the measured noise state; inspect Noise for its components.", "Selected recording.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT),
    "hum family": _info("detection", "Nominal mains or aircraft-power family associated with coherent harmonic evidence.", r"f_H=\arg\max_{f_0\in\{50,60,400\}}S(f_0)", ((r"S(f_0)", "candidate family score"),), "A family is reported only when its joint detection gate is met.", "Candidate 50, 60, and 400 Hz families.", "src/dsp_engine/signal_analysis.py", "detect_hum", "A reported family identifies spectral structure, not its physical source with certainty."),
    "status": _info("summary", "Availability state for the selected evidence workspace.", r"S=\mathbf{1}[\mathrm{required\;result\;available}]", ((r"S", "workspace availability state"),), "Run the required analysis or inference when the workspace is not populated.", "Selected result and workspace.", "src/evidence_compare.py", "build_evidence_sections", "This is a UI availability state, not an audio measurement."),
    "peak occupancy": _info("events", "Largest clipping proportion observed in any analysis frame.", r"C_{peak}=\max_t\frac{N_{clip,t}}{N_t}", ((r"N_{clip,t}", "clipped samples in frame t"), (r"N_t", "samples in frame t")), "Higher values identify frames dominated by saturation.", "Fixed-duration waveform frames.", "src/dsp_engine/fault_evidence.py", "analyze_clipping", COMMON_LIMIT),
    "high-frequency energy ratio": _info("energy", "Share of active-speech spectral power in the configured high band.", r"R_{HF}=\frac{\int_{f_h}^{f_N}P(f)\,df}{\int_0^{f_N}P(f)\,df}", ((r"f_h", "high-band boundary"), (r"f_N", "Nyquist frequency")), "A very low ratio can support upper-band restriction.", "Active-speech Welch spectrum.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "low-frequency energy ratio": _info("energy", "Share of active-speech spectral power in the configured low band.", r"R_{LF}=\frac{\int_0^{f_l}P(f)\,df}{\int_0^{f_N}P(f)\,df}", ((r"f_l", "low-band boundary"),), "Interpret with both cutoff estimates and channel expectations.", "Active-speech Welch spectrum.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "out-of-band energy ratio": _info("energy", "Power outside the estimated usable passband relative to total power.", r"R_{OOB}=\frac{\int_{f<f_L\;\vee\;f>f_U}P(f)\,df}{\int_0^{f_N}P(f)\,df}", ((r"f_L,f_U", "estimated passband limits"),), "Low out-of-band energy with a narrow passband supports filtering evidence.", "Active-speech Welch spectrum.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "band-edge attenuation": _info("edge", "Level drop across the estimated band edge.", r"A_E=10\log_{10}\!\left(\frac{P_{inside}}{P_{outside}}\right)", ((r"P_{inside}", "power inside the passband"), (r"P_{outside}", "power beyond the edge")), "Greater attenuation indicates a sharper spectral boundary.", "Spectrum around the estimated upper edge.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "roll-off slope": _info("edge", "Rate at which spectral level falls beyond the upper band edge.", r"m=\frac{\sum_i(f_i-\bar f)(L_i-\bar L)}{\sum_i(f_i-\bar f)^2}", ((r"L_i", "spectral level in dB"), (r"f_i", "frequency in kHz")), "A steeper negative slope supports strong low-pass restriction.", "Bins around and above the upper cutoff.", "src/dsp_engine/fault_evidence.py", "analyze_bandwidth", COMMON_LIMIT),
    "low-level occupancy": _info("events", "Share of eligible speech frames below the adaptive low-level gate.", r"O_L=\frac{1}{N}\sum_t\mathbf{1}[G_t<\tau_L]", ((r"G_t", "frame level relative to baseline"), (r"\tau_L", "low-level gate")), "Higher occupancy means weak-level intervals occur more often.", "Activity-qualified speech frames.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "mean dropout depth": _info("events", "Average level loss of accepted dropout events.", r"\bar{D}=\frac{1}{N_D}\sum_i(B_i-L_i)", ((r"B_i", "local baseline level"), (r"L_i", "dropout level")), "Greater depth means stronger average attenuation.", "Accepted dropout events.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "maximum dropout depth": _info("events", "Largest level loss among accepted dropout events.", r"D_{max}=\max_i(B_i-L_i)", ((r"B_i", "local baseline level"), (r"L_i", "dropout level")), "Identifies the strongest individual attenuation event.", "Accepted dropout events.", "src/dsp_engine/fault_evidence.py", "analyze_fading", COMMON_LIMIT),
    "nisqa loudness": _info("quality_preservation", "NISQA estimate of perceived loudness quality.", r"Q_{loud}=F_{NISQA,loud}(x)", ((r"x", "single degraded recording"),), "Higher predicts more acceptable loudness behavior.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_nisqa_batch", MODEL_LIMIT),
    "relative drift": _info("track", "Peak-to-peak frequency excursion normalized by the mean anchor frequency.", r"D_{rel}=100\frac{D_{pp}}{\bar f}", ((r"D_{pp}", "peak-to-peak deviation"), (r"\bar f", "mean tracked frequency")), "Lower values indicate better relative frequency stability.", "Valid anchor-track frames.", "src/dsp_engine/fault_evidence.py", "analyze_frequency_drift", COMMON_LIMIT),
    "speech-only f0 variation": _info("fallback", "Variation of speech fundamental frequency when no stable physical anchor exists.", r"\sigma_{F0}=\sqrt{\frac{1}{N}\sum_t(F0_t-\overline{F0})^2}", ((r"F0_t", "estimated speech pitch"),), "Used only as supporting fallback evidence, not a direct oscillator measurement.", "Voiced speech frames.", "src/dsp_engine/fault_evidence.py", "_speech_frequency_fallback", "Natural prosody causes F0 variation and limits fault specificity."),
    "formant-trajectory variation": _info("fallback", "Relative variation of tracked speech formant trajectories.", r"V_F=100\operatorname{median}_j\frac{\sigma(F_j)}{\mu(F_j)}", ((r"F_j", "tracked formant j"),), "Large coordinated movement can support a speech-only drift fallback.", "Voiced speech frames with valid formants.", "src/dsp_engine/fault_evidence.py", "_speech_frequency_fallback", "Speaker articulation naturally moves formants."),
    "spectral-scale variation": _info("fallback", "Framewise variation in the estimated frequency-axis scale.", r"V_s=100\frac{\sigma(s_t)}{\mu(s_t)}", ((r"s_t", "frame spectral-scale estimate"),), "Higher values support unstable frequency scaling when other fallback evidence agrees.", "Speech frames with stable spectral structure.", "src/dsp_engine/fault_evidence.py", "_speech_frequency_fallback", COMMON_LIMIT),
    "frame-to-frame frequency-warp estimate": _info("fallback", "RMS frequency displacement inferred between adjacent spectral frames.", r"W_{rms}=\sqrt{\frac{1}{N}\sum_t\Delta f_t^2}", ((r"\Delta f_t", "estimated frame-to-frame spectral displacement"),), "Higher values indicate greater spectral-axis movement.", "Adjacent eligible speech frames.", "src/dsp_engine/fault_evidence.py", "_speech_frequency_fallback", "Speech content changes can resemble small frequency warps."),
    "nisqa noise quality": _info("quality_background", "NISQA prediction of perceived noise-related quality.", r"Q_{noise}=F_{NISQA,noise}(x)", ((r"x", "single degraded recording"),), "Higher values predict less objectionable noise.", "Representative active-speech segments.", "src/dsp_engine/quality_metrics.py", "_evaluate_nisqa_batch", MODEL_LIMIT),
    "signal peak level": _info("signal", "Maximum absolute sample level relative to digital full scale.", r"L_{peak}=20\log_{10}(\max_n|x[n]|)", ((r"x[n]", "normalized waveform sample"),), "Values near 0 dBFS indicate little peak headroom.", "Full decoded waveform.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT),
    "signal rms level": _info("signal", "Root-mean-square signal level relative to digital full scale.", r"L_{RMS}=20\log_{10}\sqrt{\frac{1}{N}\sum_nx[n]^2}", ((r"N", "sample count"),), "Higher values indicate a louder average recording level.", "Full decoded waveform.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT),
    "crest factor": _info("signal", "Peak-to-RMS ratio of the waveform.", r"CF=L_{peak}-L_{RMS}", ((r"L_{peak}", "peak level"), (r"L_{RMS}", "RMS level")), "Low crest factor can support compression or clipping evidence.", "Full decoded waveform.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT),
    "zero-crossing rate": _info("signal", "Average fraction of adjacent samples with a sign change.", r"ZCR=\frac{1}{N-1}\sum_n\mathbf{1}[x_nx_{n-1}<0]", ((r"x_n", "waveform sample"),), "Higher values often indicate more high-frequency or noise-like content.", "Frame-averaged full recording.", "src/dsp_engine/signal_analysis.py", "frame_features", COMMON_LIMIT),
    "spectral centroid": _info("spectral", "Power-weighted centre of the spectrum.", r"f_c=\frac{\sum_k f_kP_k}{\sum_kP_k}", ((r"P_k", "spectral power at frequency bin k"),), "Higher values indicate energy concentrated at higher frequencies.", "Full-recording spectral estimate.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT),
    "spectral flatness": _info("spectral", "Geometric-to-arithmetic mean ratio of spectral power.", r"SF=\frac{\exp(\frac{1}{K}\sum_k\ln P_k)}{\frac{1}{K}\sum_kP_k}", ((r"P_k", "spectral power"),), "Values near one are noise-like; values near zero are tonal.", "Frame-averaged speech-band spectrum.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT),
    "spectral entropy": _info("spectral", "Normalized entropy of the spectral power distribution.", r"H=-\frac{\sum_kp_k\ln p_k}{\ln K}", ((r"p_k", "normalized spectral power"),), "Higher values indicate a more diffuse spectrum.", "Frame-averaged spectrum.", "src/dsp_engine/signal_analysis.py", "frame_features", COMMON_LIMIT),
    "vad speech level": _info("activity", "Estimated level of frames classified as active speech.", r"L_S=10\log_{10}(\operatorname{median}_{t\in\mathcal{S}}P_t)", ((r"\mathcal{S}", "active-speech frames"),), "Provides the speech reference used by relative measurements.", "Activity-qualified frames.", "src/dsp_engine/signal_analysis.py", "estimate_vad_snr_from_tracks", COMMON_LIMIT),
    "vad background level": _info("activity", "Estimated level of background-dominant frames.", r"L_B=10\log_{10}(\operatorname{median}_{t\in\mathcal{B}}P_t)", ((r"\mathcal{B}", "background frames"),), "Lower values indicate a quieter estimated background.", "Background-qualified frames.", "src/dsp_engine/signal_analysis.py", "estimate_vad_snr_from_tracks", COMMON_LIMIT),
    "vad level separation": _info("activity", "Level separation between VAD speech and background groups.", r"\Delta L_{VAD}=L_S-L_B", ((r"L_S", "VAD speech level"), (r"L_B", "VAD background level")), "Higher separation usually indicates clearer active speech.", "Activity and background frame groups.", "src/dsp_engine/signal_analysis.py", "estimate_vad_snr_from_tracks", "The energy-quantile fallback is not equivalent to a trained speech VAD."),
}


def _normalise(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower().replace("–", "-").replace("—", "-"))


def metric_info(section: str, label: str, direction: str = "", note: str = "") -> MetricInfo:
    key = _normalise(label)
    if section == "overview" and key in {"estimated snr", "noise assessment", "hum family"}:
        base = CATALOG[key]
        return MetricInfo(
            *GROUPS["condition"],
            base.description,
            base.formula,
            base.symbols,
            base.interpretation,
            base.scope,
            base.source_file,
            base.source_function,
            base.limitation,
        )
    if key in CATALOG:
        return CATALOG[key]
    if key.startswith("bandwise noise power"):
        return _info("bands", "Estimated noise power integrated over the named frequency band.", r"P_{N,[f_1,f_2]}=10\log_{10}\!\left(\int_{f_1}^{f_2}\widehat{S}_N(f)\,df\right)", ((r"\widehat{S}_N", "estimated noise PSD"), (r"f_1,f_2", "band limits")), "Lower values indicate less estimated noise in that band.", "Named frequency band over the full recording.", "src/dsp_engine/signal_analysis.py", "_band_integral", COMMON_LIMIT)
    if key.startswith("signal band-energy share"):
        return _info("spectral", "Share of total signal power contained in the named frequency band.", r"R_{[f_1,f_2]}=100\frac{\int_{f_1}^{f_2}P(f)\,df}{\int_0^{f_N}P(f)\,df}", ((r"P(f)", "signal power spectrum"), (r"f_N", "Nyquist frequency")), "The set of displayed bands describes where the recording's energy is concentrated.", "Named frequency band over the full recording.", "src/dsp_engine/signal_analysis.py", "analyze_signal", COMMON_LIMIT)
    if re.match(r"h\d+\s*[·-]", key):
        return _info("harmonics", "Narrow-band power measured at one supported hum harmonic.", r"L_{H_k}=10\log_{10}(P_k)", ((r"P_k", "local-floor-subtracted harmonic power"),), "Lower comparison power and positive attenuation indicate removal.", "Named harmonic of the detected hum family.", "src/dsp_engine/signal_analysis.py", "_integrated_tone_power", COMMON_LIMIT)
    if key.endswith("temporal occupancy"):
        return _info("fusion", "Share of relevant windows where this class passes its class-specific gate.", r"O_k=100\frac{\sum_i d_{i,k}\Delta t_i}{\sum_i\Delta t_i}", ((r"d_{i,k}", "window detection for class k"),), "Higher means the condition is present through more relevant audio.", "Class-relevant standardized windows.", "src/evidence_compare.py", "_ai_rows", "Occupancy is duration evidence, not model confidence.")
    if key.endswith(" support"):
        return _info("fusion", "Final ensemble support assigned to the named class.", r"S_k=\frac{\sum_j w_j s_{j,k}}{\sum_j w_j}", ((r"s_{j,k}", "source j support for class k"), (r"w_j", "configured source weight")), "Higher support means stronger agreement for that class.", "Available AI and DSP evidence sources.", "src/dsp_engine/fault_confidence.py", "_fuse", "Support scores are not guaranteed to be calibrated probabilities.")
    source, function = {
        "clipping": ("src/dsp_engine/fault_evidence.py", "analyze_clipping"),
        "band_limited": ("src/dsp_engine/fault_evidence.py", "analyze_bandwidth"),
        "fading": ("src/dsp_engine/fault_evidence.py", "analyze_fading"),
        "frequency_drift": ("src/dsp_engine/fault_evidence.py", "analyze_frequency_drift"),
        "noise": ("src/dsp_engine/signal_analysis.py", "analyze_signal"),
        "hum": ("src/dsp_engine/signal_analysis.py", "detect_hum"),
        "speech_quality": ("src/dsp_engine/quality_metrics.py", "evaluate_non_reference_single"),
        "overview": ("src/evidence_compare.py", "_overview_rows"),
        "ai_hybrid": ("src/dsp_engine/fault_confidence.py", "build_fault_confidence_report"),
    }.get(section, ("src/dsp_engine/presenter.py", "build_view_model"))
    group = "quality" if section == "speech_quality" else "fusion" if section == "ai_hybrid" else "events" if section in {"clipping", "fading"} else "summary"
    readable_direction = direction.strip() or "context dependent"
    return _info(group, note or f"Reported measurement for {label}.", r"M=f(x)", ((r"x", "selected audio and the metric-specific analysis inputs"),), f"Preferred direction: {readable_direction}.", "The analysis domain defined for this metric.", source, function, COMMON_LIMIT)
