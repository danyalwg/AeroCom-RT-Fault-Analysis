from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class ResearchReference:
    key: str
    title: str
    authors: str
    year: int
    venue: str
    doi: str | None = None
    url: str | None = None
    role: str = ""

    def citation(self) -> str:
        tail = self.doi or self.url or ""
        return (
            f"{self.authors} ({self.year}). {self.title}. {self.venue}. {tail}".strip()
        )


REFERENCES: tuple[ResearchReference, ...] = (
    ResearchReference(
        "majid2023",
        "Speech Enhancement of Real-Time Radio Communication Between Aircraft and Air Traffic Control Based on Spectral Subtraction and Deep Learning",
        "M. Majid, A. Iqbal, N. Aafaq, and Z. Ali",
        2024,
        "Springer, ICASET proceedings",
        "10.1007/978-981-99-7775-8_13",
        role="ATC spectral-subtraction/deep-learning baseline; SNR, PESQ and human MOS evaluation.",
    ),
    ResearchReference(
        "wu2024",
        "Air Traffic Control Speech Enhancement Method Based on Improved DNN-IRM",
        "Y. Wu, P. Li, and S. Zhang",
        2024,
        "Aerospace 11(7), 581",
        "10.3390/aerospace11070581",
        role="Advisor/evaluator paper; ATC DNN-IRM and reference/non-reference evaluation with PESQ, STOI, SI-SDR, NISQA and DNSMOS.",
    ),
    ResearchReference(
        "liang2025",
        "DeCGAN: Speech Enhancement Algorithm for Air Traffic Control",
        "H. Liang, Y. He, H. Chang, and J. Kong",
        2025,
        "Algorithms 18(5), 245",
        "10.3390/a18050245",
        role="ATC-specific phase-aware magnitude/complex spectral enhancement direction.",
    ),
    ResearchReference(
        "boll1979",
        "Suppression of Acoustic Noise in Speech Using Spectral Subtraction",
        "S. F. Boll",
        1979,
        "IEEE TASSP 27(2), 113-120",
        "10.1109/TASSP.1979.1163209",
        role="Classical spectral subtraction.",
    ),
    ResearchReference(
        "martin2001",
        "Noise Power Spectral Density Estimation Based on Optimal Smoothing and Minimum Statistics",
        "R. Martin",
        2001,
        "IEEE Trans. Speech and Audio Processing 9(5), 504-512",
        "10.1109/89.928915",
        role="Single-channel time-varying noise PSD tracking.",
    ),
    ResearchReference(
        "cohen2001",
        "Speech Enhancement for Non-Stationary Noise Environments",
        "I. Cohen and B. Berdugo",
        2001,
        "Signal Processing 81(11), 2403-2418",
        "10.1016/S0165-1684(01)00128-1",
        role="OM-LSA speech enhancement in nonstationary noise.",
    ),
    ResearchReference(
        "cohen2002",
        "Noise Estimation by Minima Controlled Recursive Averaging for Robust Speech Enhancement",
        "I. Cohen and B. Berdugo",
        2002,
        "IEEE Signal Processing Letters 9(1), 12-15",
        "10.1109/97.988717",
        role="MCRA noise tracking.",
    ),
    ResearchReference(
        "cohen2003",
        "Noise Spectrum Estimation in Adverse Environments: Improved Minima Controlled Recursive Averaging",
        "I. Cohen",
        2003,
        "IEEE Trans. Speech and Audio Processing 11(5), 466-475",
        "10.1109/TSA.2003.811544",
        role="IMCRA noise spectrum estimation.",
    ),
    ResearchReference(
        "tashev2007",
        "Stationary-Tones Interference Cancellation Using Adaptive Tracking",
        "I. Tashev and H. S. Malvar",
        2007,
        "ICASSP",
        "10.1109/ICASSP.2007.366651",
        role="Adaptive cancellation of stationary 50/60/400 Hz tones and harmonics.",
    ),
    ResearchReference(
        "welch1967",
        "The Use of Fast Fourier Transform for the Estimation of Power Spectra",
        "P. D. Welch",
        1967,
        "IEEE Trans. Audio and Electroacoustics 15(2), 70-73",
        "10.1109/TAU.1967.1161901",
        role="PSD estimation.",
    ),
    ResearchReference(
        "karantaidis2021",
        "Blackman-Tukey Spectral Estimation and Electric Network Frequency Matching from Power Mains and Speech Recordings",
        "G. Karantaidis et al.",
        2021,
        "IET Signal Processing",
        "10.1049/sil2.12039",
        role="50/60 Hz electric-network-frequency evidence and harmonic spectral estimation in speech recordings.",
    ),
    ResearchReference(
        "itu_o41",
        "Recommendation O.41: Psophometer for Use on Telephone-Type Circuits",
        "ITU-T",
        1994,
        "ITU-T",
        url="https://www.itu.int/rec/t-rec-o.41",
        role="Telephone-channel noise measurement context and frequency-weighting requirements; AeroCom does not claim calibrated psophometric levels.",
    ),
    ResearchReference(
        "itu_p56",
        "Recommendation P.56: Objective Measurement of Active Speech Level",
        "ITU-T",
        2011,
        "ITU-T",
        url="https://www.itu.int/rec/T-REC-P.56-201112-I/en",
        role="Active-speech normalization reference. AeroCom uses an adaptive-energy VAD approximation and does not claim a calibrated P.56 meter.",
    ),
    ResearchReference(
        "itu_bs468",
        "Recommendation BS.468-4: Measurement of Audio-Frequency Noise Voltage Level in Sound Broadcasting",
        "ITU-R",
        1986,
        "ITU-R",
        url="https://www.itu.int/rec/R-REC-BS.468",
        role="Audio-frequency noise weighting and measurement context; raw digital hum levels remain explicitly labelled dBFS.",
    ),
    ResearchReference(
        "kim2008",
        "Robust Signal-to-Noise Ratio Estimation Based on Waveform Amplitude Distribution Analysis",
        "C. Kim and R. M. Stern",
        2008,
        "INTERSPEECH",
        "10.21437/Interspeech.2008-644",
        role="WADA-SNR single-ended SNR estimate.",
    ),
    ResearchReference(
        "mittag2021",
        "NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech Quality Prediction with Crowdsourced Datasets",
        "G. Mittag, B. Naderi, A. Chehadi, and S. Moller",
        2021,
        "INTERSPEECH",
        "10.21437/Interspeech.2021-299",
        role="Non-intrusive MOS, noisiness, discontinuity, coloration and loudness.",
    ),
    ResearchReference(
        "reddy2022",
        "DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors",
        "C. K. A. Reddy, V. Gopal, and R. Cutler",
        2022,
        "ICASSP",
        "10.1109/ICASSP43922.2022.9746108",
        role="Non-intrusive SIG, BAK and OVRL predictions.",
    ),
    ResearchReference(
        "schroter2023",
        "DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement",
        "H. Schroter, A. N. Escalante-B., T. Rosenkranz, and A. Maier",
        2023,
        "INTERSPEECH",
        url="https://www.isca-archive.org/interspeech_2023/schroter23b_interspeech.html",
        role="Efficient full-band neural speech-enhancement candidate used behind AeroCom's perceptual acceptance controller.",
    ),
    ResearchReference(
        "clearvoice2025",
        "ClearerVoice-Studio: Open-Source Speech Processing Toolkit",
        "Alibaba Speech Lab",
        2025,
        "Open-source software",
        url="https://github.com/modelscope/ClearerVoice-Studio",
        role="MossFormerGAN 16 kHz speech-enhancement backend used after the deterministic DSP stages.",
    ),
    ResearchReference(
        "harvilla2015",
        "Robust Parameter Estimation for Audio Declipping in Noise",
        "M. J. Harvilla and R. M. Stern",
        2015,
        "INTERSPEECH",
        "10.21437/Interspeech.2015-531",
        role="Clipping threshold estimation in noisy speech.",
    ),
    ResearchReference(
        "xia2018",
        "Speaker Recognition with Nonlinear Distortion: Clipping Analysis and Impact",
        "W. Xia and J. H. L. Hansen",
        2018,
        "INTERSPEECH",
        role="Waveform clipping analysis.",
    ),
    ResearchReference(
        "stark2008",
        "Speech Analysis Using Instantaneous Frequency Deviation",
        "A. P. Stark and K. K. Paliwal",
        2008,
        "INTERSPEECH",
        role="Frequency-deviation analysis context.",
    ),
    ResearchReference(
        "mauch2014",
        "pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions",
        "M. Mauch and S. Dixon",
        2014,
        "IEEE ICASSP, 659-663",
        "10.1109/ICASSP.2014.6853678",
        role="Probabilistic F0 tracking used only for the conditional speech-only frequency-analysis fallback.",
    ),
    ResearchReference(
        "itu_p563",
        "Recommendation P.563: Single-ended Method for Objective Speech Quality Assessment in Narrow-Band Telephony Applications",
        "ITU-T",
        2004,
        "ITU-T",
        role="Single-ended interruptions/mutes/time-clipping diagnostic context.",
    ),
    ResearchReference(
        "itu_p863",
        "Recommendation P.863: Perceptual Objective Listening Quality Prediction",
        "ITU-T",
        2018,
        "ITU-T",
        role="Frequency alignment/sample-rate-ratio context for intrusive quality evaluation.",
    ),
    ResearchReference(
        "itu_p8632",
        "Recommendation P.863.2: Multidimensional Assessment of Degradations in Telephony Speech Signals up to Fullband",
        "ITU-T",
        2024,
        "ITU-T",
        role="Colouration, noisiness, discontinuity and loudness diagnostic dimensions.",
    ),
    ResearchReference(
        "itu_p835",
        "Recommendation P.835: Subjective Test Methodology for Speech Communication Systems that Include Noise Suppression",
        "ITU-T",
        2003,
        "ITU-T",
        role="Human listening evaluation of speech/background/overall quality.",
    ),
)
REFERENCE_BY_KEY = {r.key: r for r in REFERENCES}

METHODS: dict[str, dict[str, object]] = {
    "noise_metrics": {
        "name": "Noise evidence",
        "references": ["welch1967", "martin2001", "cohen2002", "kim2008"],
        "claim": "Noise PSD, noise floor, bandwise power and single-ended SNR estimates provide interpretable evidence from one recording.",
    },
    "omlsa": {
        "name": "OM-LSA + MCRA/IMCRA-inspired enhancement",
        "references": ["cohen2001", "cohen2002", "cohen2003"],
        "claim": "Default classical enhancer uses a decision-directed LSA gain and speech-presence-aware tracked noise PSD. The implementation is research-inspired, not a verbatim reference implementation.",
    },
    "neural_enhancement": {
        "name": "Quality-gated DSP-to-AI cascade",
        "references": ["clearvoice2025", "schroter2023", "mittag2021", "reddy2022"],
        "claim": "MossFormerGAN receives the hum- and noise-reduced DSP waveform; DeepFilterNet is the fallback. Full and attenuation-limited neural outputs are evaluated per recording and are retained only when speech-quality guardrails permit it.",
    },
    "spectral_subtraction": {
        "name": "Spectral subtraction",
        "references": ["boll1979", "majid2023"],
        "claim": "Retained as the client-paper/classical baseline with oversubtraction and a spectral floor.",
    },
    "hum": {
        "name": "Adaptive harmonic interference cancellation",
        "references": ["tashev2007", "welch1967", "karantaidis2021", "itu_p56", "itu_o41", "itu_bs468"],
        "claim": "Detected 50/60/400 Hz tone families are measured with local-floor-subtracted Welch integration, block-wise occupancy, and active-speech-normalized level. The active-speech estimate is P.56-inspired but is not represented as a calibrated P.56 meter. Supported tones are cancelled by adaptive sinusoidal modeling instead of blind fixed notches.",
    },
    "quality": {
        "name": "Non-reference perceptual evaluation",
        "references": ["mittag2021", "reddy2022", "wu2024"],
        "claim": "NISQA and DNSMOS are used on real ATC recordings where clean references are unavailable.",
    },
    "clipping": {
        "name": "Clipping evidence",
        "references": ["harvilla2015", "xia2018"],
        "claim": "Estimated saturation thresholds, clipped sample/frame ratios and plateau-run statistics independently characterize clipping evidence.",
    },
    "bandwidth": {
        "name": "Bandwidth restriction evidence",
        "references": ["itu_p8632"],
        "claim": "Cutoff/effective bandwidth, upper-band energy and spectral roll-off quantify bandwidth restriction; coloration is treated as perceptual support rather than physical proof.",
    },
    "fading": {
        "name": "Amplitude fading/dropout evidence",
        "references": ["itu_p563", "itu_p8632"],
        "claim": "Active-speech envelope/gain variation and dropout events support a fading symptom but do not prove RF propagation as the root cause.",
    },
    "frequency_drift": {
        "name": "Conditional frequency-drift evidence",
        "references": ["stark2008", "mauch2014", "itu_p863"],
        "claim": "A numeric physical-drift trajectory is produced only when a persistent spectral anchor is present. When no anchor exists, pYIN F0 and speech spectral trajectories are reported only as conditional supporting evidence and are not treated as channel drift.",
    },
    "fault_confidence": {
        "name": "Transparent multi-metric fault scoring",
        "references": [
            "martin2001",
            "kim2008",
            "tashev2007",
            "harvilla2015",
            "mittag2021",
            "reddy2022",
            "itu_p563",
            "itu_p8632",
        ],
        "claim": "Independent 0-100 fault-evidence scores fuse research-grounded physical and perceptual indicators with explicit weights. Scores are not labelled as calibrated probabilities; metric coverage, agreement and method trust are reported separately as calculation reliability.",
    },
    "atc_neural_direction": {
        "name": "ATC phase-aware neural research direction",
        "references": ["wu2024", "liang2025"],
        "claim": "The enhancement path combines deterministic ATC evidence processing with a general pretrained ClearVoice speech enhancer and a DeepFilterNet fallback; ATC-specific phase-aware training remains a separate future research direction.",
    },
    "human_mos": {
        "name": "Blinded human MOS collection",
        "references": ["itu_p835", "majid2023"],
        "claim": "Human ratings are kept separate from model-predicted MOS values.",
    },
}


def method_reference_objects(method_key: str) -> list[ResearchReference]:
    references = METHODS[method_key].get("references", [])
    if not isinstance(references, list):
        return []
    return [REFERENCE_BY_KEY[str(key)] for key in references]


def as_manifest() -> dict[str, object]:
    return {"methods": METHODS, "references": [asdict(r) for r in REFERENCES]}


def render_research_text(method_keys: Iterable[str] | None = None) -> str:
    keys = list(method_keys) if method_keys is not None else list(METHODS)
    out: list[str] = []
    for key in keys:
        method = METHODS[key]
        out.append(f"{method['name']}\n{method['claim']}")
        for ref in method_reference_objects(key):
            out.append(f"  • {ref.citation()}")
        out.append("")
    return "\n".join(out).strip()


def _cli() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Inspect AeroCom research methods and references."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the complete machine-readable manifest.",
    )
    args = parser.parse_args()
    if args.json:
        print(json.dumps(as_manifest(), indent=2))
    else:
        print(render_research_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
