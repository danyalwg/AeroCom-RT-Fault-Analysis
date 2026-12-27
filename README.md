# AeroCom RT Fault Analysis

[Install](#install-and-run) · [Analyze a WAV](#command-line-analysis) · [Interpret results](#understanding-the-results) · [Troubleshoot](#troubleshooting) · [Train models](https://github.com/danyalwg/AeroCom-Fault-Training)

## Which AeroCom project do I need?

| Goal | Start here |
|---|---|
| Listen to a recording and locate possible faults | This repository. Use the included deployment bundle. |
| Compare original and enhanced audio | Open Enhance Studio and compare equal sections at matched playback levels. Keep the source recording. |
| Generate training examples or fit new classifiers | Use the [training studio](https://github.com/danyalwg/AeroCom-Fault-Training). Keep each model and its feature definitions together. |

For a first check, use a short WAV you have permission to analyze. Start with the default sensitivity, inspect the waveform and listen before changing thresholds. A high score means a pattern resembles the trained examples. It cannot identify the physical cause by itself. No radio traffic, private recordings, bundled interpreter or third-party transcription weights are included.

AeroCom RT Analysis is a local Windows desktop application for aeronautical radio-telephony audio. It combines trained audio classifiers, independent DSP measurements, controlled fault generation, speech enhancement, local Whisper transcription, synchronized playback, and reproducible run artifacts in one PySide6 interface.

This repository is the runtime and analysis application. Dataset preparation and model training belong to the separate AeroCom Dataset and AI Model Studio.

## Display Preferences

Open **System > Display Preferences** to choose which analysis values, main-page
panels and detailed plots are displayed. Search locates individual items; group
checkboxes and Show all / Hide all operate on the matching items. Restore defaults
shows all items again, subject to result availability and the existing compact layout.
Additional result-specific measurements appear in the list when their evidence is loaded.

The list is grouped by page, fault family, and content type. The persistent
**Interface > Help > Metric information buttons** option hides or restores all
metric `i` buttons without changing any calculation.

Selections save automatically in Windows user settings (`AeroCom/DisplayPreferences.ini`),
outside the source and run folders. The same selections apply to single results and
comparisons. Detailed measurement panels show every enabled value directly in their
existing scrollable lists. Calculations, enhancement,
model decisions and saved reports are not changed by hiding a display item.

## Install and Run

### Supported environment

- Windows 10 or Windows 11, 64-bit
- Python 3.10, 64-bit
- NVIDIA GPU recommended; CPU fallback is available
- Current model bundle included under `data/models/latest`
- Internet access is needed only for installation and any first-time model downloads

### 1. Obtain the application

If you do not already have the application folder:

```bat
cd /d "%USERPROFILE%\Desktop"
git clone https://github.com/danyalwg/AeroCom-RT-Fault-Analysis.git
cd AeroCom-RT-Fault-Analysis
```

### 2. Install dependencies

Install 64-bit Python 3.10 with its Windows launcher, FFmpeg and the Microsoft Visual C++ x64 runtime. Use Command Prompt from the extracted repository root. These commands use the global interpreter.

```bat
py -3.10 --version
ffmpeg -version
py -3.10 -m pip install -r requirements.txt
py -3.10 -m pip check
py -3.10 main.py --help
```

For a GPU installation select a matching torch, torchvision and torchaudio combination from [PyTorch](https://pytorch.org/get-started/locally/). Check `py -3.10 -c "import torch; print(torch.cuda.is_available())"`. False means the current interpreter cannot use CUDA. The original classifier stack used NumPy 2.2.6 and scikit-learn 1.7.2. Serialized models may require those versions. Only load models from trusted sources.

Optional neural backends such as ClearVoice and DeepFilterNet require their own compatible packages and weights. Start with standard analysis before enabling them. No automatic Windows installer is included.

### 3. Start the application

```bat
Run_AeroCom.bat
```

`Run_AeroCom.bat` uses the globally installed Python 3.10 environment.
The application still works without CUDA, but inference,
enhancement, and transcription are slower.

The first NISQA, DNSMOS, Faster Whisper, OpenAI Whisper, or neural-enhancement operation may download its required local weights. Subsequent runs use the local cache.

## Command-Line Analysis

The GUI is the default. The same deployed detector can also analyze one file or a folder:

```bat
py -3.10 main.py --infer "C:\audio\sample.wav"
py -3.10 main.py --batch-infer "C:\audio\folder"
py -3.10 main.py --infer "C:\audio\sample.wav" --sensitivity 65
py -3.10 main.py --infer "C:\audio\sample.wav" --checkpoint "data\models\latest\ensemble_manifest.json"
```

Options:

| Option | Purpose |
|---|---|
| `--infer FILE` | Analyze one audio file and print the structured result |
| `--batch-infer FOLDER` | Analyze every supported file in a folder |
| `--checkpoint FILE` | Use a specific checkpoint or ensemble manifest |
| `--sensitivity 0-100` | Select the fault-reporting operating point; 50 is neutral |

CLI runs print their JSON result and numbered run folder. GUI runs keep technical output in the in-app log and run log instead of filling the terminal.

## What the Application Does

The application has six functional pages:

1. **Analysis** - the high-level result, fault evidence, recording composition, usable speech, and A/B comparison.
2. **Detailed Analysis** - source-level AI/DSP measurements and interactive diagnostic plots.
3. **Fault Studio** - controlled single- and multi-fault generation.
4. **Enhance Studio** - DSP and optional neural noise/hum reduction with candidate safety checks.
5. **Transcription** - local language detection, timestamped native transcription, and English translation.
6. **System** - runtime status, model selection, ensemble weights, run folder access, and formatted logs.

A shared audio session and player connect these pages. Source, affected-input,
and reduced-output variants retain their lineage and can be selected without
manually browsing for the same file again. Display labels describe the known
signal state directly, such as **Noisy Input**, **Hum-Affected Input**, or
**Noise + Hum-Reduced Output**; internal lineage keys remain stable.

## End-to-End Workflow

```mermaid
flowchart LR
    A[Select arbitrary audio] --> B[Decode and inspect]
    B --> C[Original session variant]
    C --> D[Analysis]
    C --> E[Fault Studio]
    C --> F[Enhance Studio]
    C --> G[Transcription]
    E --> H[Faulted variant]
    F --> I[Enhanced variant]
    H --> D
    I --> D
    D --> J[AI ensemble]
    D --> K[Six binary fault classifiers]
    D --> L[DSP evidence]
    J --> M[Reliability-aware fusion]
    K --> M
    L --> M
    M --> N[High-level result]
    M --> O[Detailed measurements and plots]
    N --> P[A/B comparison]
    O --> P
```

Typical project demonstration:

1. Select an original recording and run **Analyze Audio**.
2. Open **Fault Studio**, choose one or more faults and an intensity, then generate a Faulted variant.
3. Analyze the Faulted variant and inspect whether independent evidence supports the controlled change.
4. Open **Enhance Studio**, process the Original or Faulted source, and inspect the acceptance decision.
5. Analyze the accepted Enhanced variant.
6. Select **Compare A / B** in Analysis or Detailed Analysis to compare Original, Faulted, and Enhanced results.
7. Use the shared player to audition corresponding versions at the same timeline position.

## Supported Fault Classes

| Internal label | Display label | What it represents |
|---|---|---|
| `healthy` | Healthy | No reportable trained fault dominates the analyzed evidence |
| `noise` | Noise | Broadband or elevated background noise that reduces speech clarity |
| `clipping` | Clipping | Saturation, flattened peaks, or overload-like waveform distortion |
| `frequency_drift` | Frequency Drift | Time-varying spectral/frequency displacement |
| `fading` | Fading | Level variation, attenuation, or dropout-like speech interruptions |
| `band_limited` | Band Limited | Restricted passband or missing spectral regions |
| `hum_interference` | Hum Interference | Coherent 50/60 Hz electrical tone families and supported harmonics |

The trained multiclass members produce one probability distribution per analysis window. The six binary classifiers independently evaluate each fault against healthy audio. DSP evidence measures physically interpretable cues and is explicitly not described as a calibrated model probability.

## Audio Preparation

The source file is preserved. Separate derived views are created for different tasks:

| View | Standard | Used by |
|---|---|---|
| Model view | Mono, 8 kHz, standardized 3-second windows | STFT CNN, Mel CNN, feature model, binary classifiers |
| DSP master | Mono, 16 kHz where source bandwidth permits | Noise, hum, clipping, bandwidth, fading, drift, speech-quality measurements |
| Original playback | Decoded source lineage | Shared player and listening comparison |
| Speech-only playback | Activity intervals with gaps omitted | Focused listening without destroying the source |

Long recordings are processed as multiple windows. The UI reports the number of standardized windows and keeps high-level support separate from time occupancy. Empty or inactive regions can be excluded from model windows while remaining part of full-recording DSP context.

Supported dataset extensions in the runtime configuration are `.wav`, `.flac`, `.mp3`, `.aiff`, and `.aif`. FFmpeg and the bundled decoding stack provide broader practical compatibility where available.

## Detection Stack

### STFT CNN

The STFT branch converts each standardized window into a short-time Fourier transform representation. It emphasizes local frequency texture, narrow spectral events, clipping transients, drift, and time-frequency structure.

### Mel CNN

The Mel branch maps energy to perceptually spaced frequency bands. It emphasizes broad spectral shape and speech-relevant frequency content while remaining less sensitive to small linear-frequency shifts than the STFT view.

### Enhanced Audio Feature Classifier

The feature branch uses engineered numerical measurements instead of an image. Features include level statistics, spectral ratios, clipping cues, bandwidth descriptors, modulation behavior, hum-related values, and drift indicators.

### Binary Fault Classifier Bank

Six one-vs-rest classifiers independently answer whether each fault is present. They are useful for multi-fault evidence because a multiclass model can select only one top class for a window.

Current packaged held-out metrics:

| Fault classifier | Selected learner | Test F1 | ROC AUC | Decision threshold |
|---|---|---:|---:|---:|
| Noise | HistGradientBoosting | 97.22% | 99.94% | 0.446 |
| Frequency Drift | HistGradientBoosting | 97.11% | 99.92% | 0.405 |
| Band Limited | HistGradientBoosting | 98.26% | 99.97% | 0.919 |
| Hum Interference | HistGradientBoosting | 99.96% | 100.00% | 0.648 |
| Clipping | HistGradientBoosting | 98.47% | 99.99% | 0.915 |
| Fading | HistGradientBoosting | 95.79% | 99.88% | 0.359 |

These metrics come from the classifier manifest shipped with this repository. They describe its recorded held-out synthetic/processed test split, not guaranteed performance on every real radio channel.

### DSP Evidence

The DSP backend independently measures physical signal evidence. It covers:

- minimum-statistics/MCRA-style noise estimation;
- estimated noise PSD, noise floor, bandwise noise power, and single-ended SNR evidence;
- 50 Hz, 60 Hz, and supported harmonic-family measurements;
- hum prominence above a local PSD floor, occupancy, stability, and hum-to-active-speech ratio;
- clipping ratios, peak runs, and plateau evidence;
- active-speech bandwidth and spectral roll-off behavior;
- envelope fading, dropout occupancy, and modulation behavior;
- frequency-drift and spectral-motion cues;
- active speech, silence/idle, and usable-speech coverage; and
- optional NISQA and DNSMOS quality predictions.

Unavailable DSP measurements are excluded from fusion. They are not silently replaced with zero.

## Fusion Logic

The three correlated model branches first form one AI-group opinion using the active normalized branch weights. The current manifest defaults are:

| AI branch | Within-AI weight |
|---|---:|
| STFT CNN | 58% |
| Mel CNN | 34% |
| Enhanced feature classifier | 8% |

The runtime then combines three evidence groups:

| Evidence group | Base contribution |
|---|---:|
| AI ensemble | 45% |
| Binary fault classifiers | 25% |
| DSP evidence | 30% |

For class `c`, the runtime applies scope and reliability rather than using a blind average:

```text
effective_weight(source, c)
    = base_weight(source)
    * scope_applicability(source, c)
    * reliability_factor(source, c)

support(c)
    = sum(effective_weight(source, c) * source_support(source, c))
    / sum(effective_weight(source, c))
```

Important consequences:

- AI and classifier scope is reduced when only a small fraction of a long recording contains active speech.
- Binary classifier authority is tied to held-out F1/AUC and its saved validation threshold.
- DSP authority depends on method coverage and reliability.
- Missing evidence contributes no vote.
- Multiple fault support values are independent and do not need to sum to 100%.
- Recording composition is calculated separately from support confidence.
- The sensitivity slider changes reporting gates/operating point; it does not rewrite the raw saved branch probabilities.

### Canonical multiclass evaluation

The canonical run-028 source-grouped evaluation records:

| Metric | Value |
|---|---:|
| STFT test accuracy / macro F1 | 94.34% / 94.33% |
| Mel test accuracy / macro F1 | 93.21% / 93.20% |
| Feature test accuracy / macro F1 | 92.92% / 92.93% |
| Fixed weighted test accuracy / macro F1 | 94.43% / 94.43% |

The fixed weighted result applies the manifest's 58% STFT, 34% Mel, and 8% feature weights to aligned run-028 test probabilities. The surviving run-028 folder does not contain its model binaries, so these figures describe the canonical experiment and must not be used to relabel an unmatched checkpoint file. The runtime does not apply a separate healthy-versus-clipping correction gate.

### Current deployed checkpoint identity

The checkpoint files shipped with this clean application are a separate deployment bundle. Their own stored metadata reports:

| Checkpoint | Stored validation accuracy | Stored validation macro F1 |
|---|---:|---:|
| STFT | 83.96% | 84.39% |
| Mel | 82.26% | 82.12% |

The feature checkpoint identifies its source as run 021, while the packaged ensemble summary records 84.43% weighted validation accuracy and 84.82% weighted validation macro F1. These deployment figures and the canonical run-028 held-out test figures use different artifacts and evaluation records; neither is substituted for the other.

## Understanding the Results

Several percentages answer different questions. They must not be interpreted as interchangeable.

| Result | Question answered | Must total 100%? |
|---|---|---:|
| Fault support/confidence | How strongly does the available fused evidence support this class? | No |
| Recording composition | What share of analyzed time was assigned to each resolved dominant state? | Yes |
| Fault occupancy | During what share of the relevant domain did a fault cross its threshold? | No; faults may overlap |
| Model agreement | How consistently did evidence sources or windows agree? | No |
| Decision margin | How far is the leading decision from its competitor/gate? | No |
| Usable speech | What share contains active, usable speech rather than silence/idle? | Active + idle totals 100% |
| Severity score | How serious is the complete reported fault state on a 0-100 engineering index? | It is an index, not a probability |

An audio file can therefore be predominantly Healthy in composition while retaining nonzero clipping or fading support. That means the evidence exists below the reporting threshold or only in a limited portion of the recording; it does not mean 100% Healthy and 20% Clipping occupy the same normalized timeline.

## Analysis Page

Analysis is the high-level engineering view. It is intended to answer four questions without requiring the reviewer to understand every backend value:

1. Which audio version is active?
2. Is a fault report justified?
3. Which fault families have measurable evidence?
4. How much of the analyzed recording was assigned to each state?

### Source and result controls

- **Result view** selects Single result, Compare A/B, or the available journey view.
- **Audio version** selects Original, Faulted, Enhanced, or another registered lineage variant.
- **Select Audio** starts a new session root.
- **Play Source** loads the selected version into the shared player.
- **Analyze Audio** runs the complete AI, classifier, DSP, fusion, composition, plot, and report pipeline.
- **More actions** contains secondary file operations without crowding the primary workflow.
- **Reporting sensitivity** adjusts the reporting operating point from 0 to 100; 50 is neutral.

When analysis completes, the new result is registered, selected in the correct dropdown, and displayed automatically. The user does not need to reopen the report manually.

### Analysis Finding

This panel separates the user-facing finding from the underlying 0-100 fault-evidence score. It reports one of the meaningful operating states: no fault, residual evidence, review recommended, a single detected fault, multiple detected faults, a severe condition, or an unavailable result when there is not enough analyzable audio. The common scale is labeled Low, Moderate, High, and Very high.

Comparison mode uses paired before/after markers and explicitly distinguishes faults cleared, severity reduced, no meaningful change, severity increased, and mixed changes. Reported fault names are shown for both versions. Internal confidence, source agreement, and decision margin remain available to the detailed evidence pipeline but are intentionally omitted from this high-level panel.

### Fault Evidence

Each fault family has a marker on a common low-to-high evidence scale. A value can remain visible without becoming a reported detection. Comparison mode overlays baseline and comparison markers and colors the direction of change.

### Recording Composition

Single-result mode uses a donut and legend to show the resolved full-recording composition. The displayed shares total 100%. Comparison mode shows paired A/B composition and per-class change, also normalized independently to 100% for each selected version.

Controlled Fault Studio lineage can be shown as context, but measured evidence still determines detection state. Composition colors remain tied to class identity so the same fault keeps the same color in every result and comparison.

### Usable Speech

This panel reports active speech, silence/idle, standardized window count, and an intuitive speech-coverage grade. It prevents a long silent recording from being interpreted as strong model evidence.

### Comparison modes

- **Single result** shows one selected analyzed version.
- **Compare A/B** compares two existing results from the same audio lineage.
- **Journey** summarizes the available Original to Faulted to Enhanced path when all required results exist.
- **Swap** reverses A and B without rebuilding the result.

Comparisons are paired by source lineage and analysis windows where possible. The UI identifies reused originals, rejected enhancements, and unmatched windows rather than implying a valid paired comparison.

## Detailed Analysis Page

Detailed Analysis is the evidence workbench. It uses the same selected session and comparison state as Analysis but separates information into focused tabs:

| Tab | Contents |
|---|---|
| Summary | Core measurements, availability, and high-level deltas |
| AI + Fusion | STFT, Mel, feature, binary-classifier, DSP, and fused evidence details |
| Fault Evidence | Fault-family-specific measurement table and plots |
| Audio Quality | Speech coverage, noise-quality, and perceptual quality evidence |
| Plots | All saved and interactive diagnostic views |

### Detailed comparison controls

- Single result, Compare versions, or Compare runs
- Baseline A and comparison B selectors
- Play A, Play B, and Swap
- Plot view: Compare A/B, Baseline only, or Comparison only
- Fault-family selector for Noise, Hum, Clipping, Bandwidth, Fading/Dropouts, and Frequency Drift
- Smoothing controls for raw, 2 s, 5 s, 10 s, and 20 s views where meaningful

### Interactive plots

Plots use embedded Matplotlib canvases with pan, zoom, navigation, subplot adjustment, and save controls. **Open Full Plot** opens a larger interactive window. Comparison mode overlays A and B using consistent colors and labels instead of showing unrelated standalone images.

Available plot families include waveform, frequency spectrum, STFT spectrogram, Mel spectrogram, class support, source/branch confidence, segment timeline, noise floor/PSD, SNR tracks, hum PSD, hum-family prominence, hum occupancy, clipping evidence, bandwidth evidence, fading/dropout evidence, drift tracks, and speech-quality comparisons when the required values exist.

## Fault Studio

Fault Studio creates controlled validation audio while preserving the source lineage.

### Available faults

- Noise
- Clipping
- Frequency Drift
- Fading
- Band Limited
- Hum Interference

Any combination can be selected. Intensity is explicit:

| Intensity | Intended effect |
|---|---|
| Low | Subtle |
| Medium | Clearly audible |
| High | Strong and obvious |

The selected intensity changes the actual injection parameters; it is not only a filename label. The exported report preserves source path, generated path, applied fault list, intensity, audio properties, and lineage.

The generated result becomes the active Faulted variant across the app. From Fault Studio the user can:

- preview the Faulted audio;
- analyze it with the full pipeline;
- regenerate the recipe;
- inspect file details; and
- continue to Enhance Studio without selecting the file again.

## Enhance Studio

Enhance Studio performs speech-preserving noise and hum reduction. It is not a generic audio beautifier and does not claim to repair clipping, fading, bandwidth loss, or frequency drift.

### Modes and controls

| Control | Choices |
|---|---|
| Mode | Automatic or Manual |
| Noise reduction | Automatic DSP + neural search, neural best-available, DeepFilterNet 3, ClearVoice, OM-LSA, Wiener, spectral subtraction, or Off |
| Hum handling | Automatic, 50 Hz family, 60 Hz family, or Off |
| Noise strength | Continuous 0-100 control |
| Spectral floor | Manual suppression floor in dB |
| Quality predictors | Optional NISQA and DNSMOS |

Automatic mode searches multiple safe candidates. The processing chain can use
adaptive DSP hum cancellation, broadband-noise DSP, and optional neural speech
enhancement. Manual mode can request the best available neural backend,
DeepFilterNet 3, or ClearVoice explicitly. Manual neural processing still runs
after DSP and every generated attenuation-limited candidate is evaluated by the
same quality and physical speech-preservation controller; choosing a backend
does not force an unsafe candidate to be retained.

For controlled Fault Studio lineages with a verified clean source, Detailed
Analysis also exposes clean/affected/reduced spectrograms, the spectral
difference from the clean reference, a shared Welch PSD overlay, and the
noise-only residual PSD. These plots are not shown when no valid clean reference
exists.

### Candidate decision

Every candidate is checked for speech loss, active-speech preservation, level change, clipping, bandwidth regression, fading, physical frequency drift, estimated SNR change, and available NISQA/DNSMOS evidence. Automatic mode first prefers accepted candidates that introduce no independently supported physical fault, then ranks that safe set by enhancement benefit. This preserves aggressive noise/hum reduction when it is safe instead of globally reducing enhancement strength.

Post-enhancement inference retains every raw model and classifier output in the audit trail, but reconciles newly appearing non-target faults against synchronized baseline windows and independent DSP evidence. A frequency peak exposed by denoising is not treated as new channel drift when its trajectory matches the original speech-frequency track. Likewise, quieter pauses are not treated as new fading when the original-referenced active-speech envelope remains preserved. Independently supported genuine drift or fading is retained and reported normally.

| Status | Meaning |
|---|---|
| ACCEPT | Candidate passed the configured safety checks and is registered as Enhanced |
| WARN | Candidate is usable but contains recorded cautions |
| REVERT | Candidate failed a preservation rule; no misleading processed output is activated |
| BYPASS | Processing was unnecessary or the original was the safest result |

Only an accepted/warned file becomes the active Enhanced variant. A reverted result retains the original instead of silently presenting it as newly enhanced.

### Validation metrics

NISQA and DNSMOS are non-intrusive model predictions; they are not human MOS. PESQ, STOI, SI-SDR, and true reference SNR require an independent clean reference. They are calculated only when the audio lineage contains a valid reference, such as Original versus a controlled Faulted/Enhanced derivative. Operational one-input analysis reports only the measurements available for that input.

For a controlled Fault Studio lineage, enhancement now evaluates every candidate against the same pre-injection reference. Candidates that materially reduce reference SNR or SI-SDR are excluded before automatic ranking. PESQ and STOI are calculated on the final delivered output when their optional native dependencies are compatible; an unavailable metric is saved with its exact reason rather than replaced by an estimate.

Each eligible enhancement run writes a reproducible reference bundle under its DSP run:

- `reports/reference_evaluation.json` contains metrics, alignment, versions, settings, candidate audit, filenames, and SHA-256 hashes;
- `reports/reference_evaluation.csv` contains a compact before/after/change table;
- `reports/reference_evaluation.md` is the human-readable summary;
- `plots/reference_evaluation/clean_noisy_enhanced_stft.png` uses identical time, frequency, and color scales;
- `plots/reference_evaluation/stft_difference_from_clean.png` shows reference-relative spectral differences;
- `plots/reference_evaluation/clean_noisy_enhanced_psd.png` overlays all Welch PSD curves on shared axes; and
- `plots/reference_evaluation/reference_residual_psd.png` shows error PSD and reference-relative PSD change.

These metrics are complementary. A higher score is evidence of improvement against that reference, but no single PESQ, STOI, SI-SDR, or SNR value is treated as a complete quality judgment. The command-line enhancement path accepts the same controlled input through `--clean-reference <path>`.

The result panel mirrors Fault Studio: preview or analyze the Enhanced variant, run the enhancement again, or inspect file details. Source-to-Enhanced comparison remains available in Analysis and Detailed Analysis, where the complete result context is shown.

## Transcription Page

Transcription is local and independent of fault detection. It supports:

- automatic language detection;
- timestamped native-language transcription;
- timestamped English translation;
- Faster Whisper or OpenAI Whisper;
- automatic or explicit model selection;
- CUDA execution when the selected backend and GPU support it;
- Side by Side, Transcript Only, and Translation Only views; and
- local JSON and Markdown reports.

The selected audio session is reused automatically. The first model load can take longer because weights may need to be downloaded and initialized. Later transcriptions reuse the process/cache where possible.

Low-energy or heavily distorted radio audio can trigger a no-speech result. That state is reported explicitly instead of displaying repeated hallucinated transcript segments.

## System Page

System consolidates operational controls that do not belong in the analysis workflow.

### Overview

- active model status;
- binary classifier availability;
- DSP backend status;
- GPU/CPU device;
- audio playback backend;
- Whisper availability; and
- **Open Run Folder**.

### Models

- select the active ensemble manifest or supported individual checkpoint;
- inspect the deployed bundle description;
- change STFT, Mel, and feature-model contributions for the next run; and
- reset weights to the manifest defaults of 58%, 34%, and 8%.

Weights are normalized automatically. Changing them affects later analysis and does not rewrite historical reports.

### Logs

The in-app log presents background progress, stage completion, warnings, saved artifacts, and readable failures. Full Python tracebacks are saved under the current run `logs` directory. Native decoder/FFmpeg stderr is redirected to a file during GUI operation.

## Shared Audio Player

The persistent player supports:

- Original, Faulted, Enhanced, and registered lineage variants;
- full-audio or speech-only playback;
- shared seek position when switching comparable variants;
- 10-second backward/forward controls;
- play/pause and stop;
- playback speed selection;
- optional level matching for fair A/B listening; and
- volume control.

PCM playback uses a PortAudio callback stream when available so switching variants does not require restarting playback. Qt Multimedia is the fallback while PCM is loading or when PortAudio cannot open a usable device.

## Run Folders and Artifacts

Every startup creates a collision-safe numbered run such as:

```text
runs/001_2026-08-23_14-30-00_run/
```

Only `logs` and `metadata` are created at startup because they immediately contain runtime files. Other directories are created lazily immediately before an artifact is saved. Output paths are validated to remain inside the numbered run root.

Possible artifacts:

```text
runs/<run>/
|-- logs/
|   |-- run.log
|   |-- native_stderr.log
|   `-- gui_error_<timestamp>.txt
|-- metadata/
|   |-- config.json
|   `-- audio_lineage.json
|-- audio/
|   `-- inference_segments/<source_timestamp>/
|-- exports/
|   `-- fault_studio/
|-- plots/
|   `-- inference_<source_timestamp>/
|-- reports/
|   |-- inference_<source_timestamp>.json
|   |-- inference_<source_timestamp>.csv
|   |-- batch_inference_report.json
|   |-- batch_inference_report.csv
|   |-- fault_studio_<source_timestamp>.json
|   |-- transcription_<source_timestamp>.json
|   |-- transcription_<source_timestamp>.md
|   |-- paired_enhancement_<source_timestamp>.json
`-- dsp/
    `-- <operation>/
        |-- audio/
        |-- plots/
        `-- reports/
```

The exact tree varies by workflow. Empty `audio`, `exports`, `plots`, `reports`, or `dsp` directories are not created merely because the application started.

## Model Bundle

The portable runtime model contract is:

```text
data/models/latest/
|-- ensemble_manifest.json
|-- model_summary.json
|-- README.txt
|-- stft/best.pt
|-- mel/best.pt
|-- audio_features/best.joblib
`-- hybrid_classifiers/
    |-- hybrid_classifier_manifest.json
    |-- noise/best.joblib
    |-- clipping/best.joblib
    |-- frequency_drift/best.joblib
    |-- fading/best.joblib
    |-- band_limited/best.joblib
    `-- hum_interference/best.joblib
```

To replace the deployed bundle, preserve the manifest-relative paths, class order, feature contract, and required preprocessing. A checkpoint copied without its manifest, labels, or feature schema is not a complete deployable model.

## Repository Structure

```text
AeroCom_RT_Analysis_Clean/
|-- main.py
|-- Run_AeroCom.bat
|-- README.md
|-- requirements.txt
|-- data/
|   `-- models/latest/
|-- src/
|   |-- gui.py
|   |-- inference.py
|   |-- fusion.py
|   |-- result_presentation.py
|   |-- audio_session.py
|   |-- pcm_player.py
|   |-- fault_studio.py
|   |-- fault_injection.py
|   |-- transcription.py
|   |-- evidence_compare.py
|   |-- hybrid_classifier_runtime.py
|   |-- dsp_service.py
|   |-- dsp_engine/
|   `-- assets/


```

The `runs` directory is generated at runtime and is intentionally not part of
the clean source tree. Each application start recreates it when needed.

### Module responsibilities

| Module | Responsibility |
|---|---|
| `main.py` | Startup, CLI, background-task controller, workflow coordination |
| `src/gui.py` | PySide6 layouts, controls, presentation, and user events |
| `src/inference.py` | Audio windowing, branch execution, reports, and inference plots |
| `src/fusion.py` | Reliability/scope-aware AI, classifier, and DSP fusion |
| `src/result_presentation.py` | Converts structured results into UI-ready summaries |
| `src/audio_session.py` | Original/Faulted/Enhanced lineage and active variant state |
| `src/pcm_player.py` | Low-latency synchronized PCM playback |
| `src/fault_studio.py` | Fault export workflow and report generation |
| `src/fault_injection.py` | Signal-level controlled fault transformations |
| `src/hybrid_classifier_runtime.py` | Six one-vs-rest classifier inference and reliability mapping |
| `src/dsp_service.py` | Runtime bridge into the DSP analysis/enhancement engine |
| `src/evidence_compare.py` | Single and A/B evidence sections, values, and plot descriptors |
| `src/transcription.py` | Faster Whisper/OpenAI Whisper transcription and translation |
| `src/dsp_engine/signal_analysis.py` | Core signal, activity, noise, and hum measurements |
| `src/dsp_engine/fault_evidence.py` | Physical fault evidence generation |
| `src/dsp_engine/fault_confidence.py` | DSP evidence scoring and documented thresholds |
| `src/dsp_engine/noise_reduction.py` | OM-LSA, Wiener, and spectral-subtraction processing |
| `src/dsp_engine/hum_processing.py` | Hum-family detection and adaptive cancellation |
| `src/dsp_engine/neural_enhancement.py` | Optional neural speech enhancement stage |
| `src/dsp_engine/quality_metrics.py` | NISQA, DNSMOS, WADA-SNR, PESQ, STOI, and SI-SDR support |
| `src/dsp_engine/acceptance.py` | Candidate safety, regression, accept/revert/bypass decisions |
| `src/dsp_engine/plotting.py` | Static and comparison diagnostic figures |
| `src/run_manager.py` | Collision-safe numbered runs, lazy outputs, path containment |

GUI code controls presentation and dispatch. Signal processing, inference, fusion, validation, persistence, and playback behavior remain in their respective modules.

## Verification

From the project root, check the CLI and the six binary classifiers. The second command loads serialized models. Only run it on a trusted checkout.

```bat
py -3.10 main.py --help
py -3.10 -c "from pathlib import Path; from src.hybrid_classifier_runtime import load_hybrid_classifier_suite; print(load_hybrid_classifier_suite(Path.cwd()))"
```

Use a short local speech sample for the first inference. Check the output for the source filename and classification results. A successful launch does not validate accuracy or transcription. No standalone regression suite is bundled here.

## Troubleshooting

### `CUDA: False`

1. Run `nvidia-smi`.
2. Update the NVIDIA driver.
3. Confirm the CUDA PyTorch build:

```bat
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### MP3 decoder messages or failure

Confirm FFmpeg is visible:

```bat
ffmpeg -version
where ffmpeg
```

Malformed MP3 metadata can produce decoder warnings without invalidating the audio. GUI mode redirects native decoder messages to the current run log. If decoding fails, convert the file to PCM WAV:

```bat
ffmpeg -i input.mp3 -ac 1 -ar 16000 output.wav
```

### Whisper is slow on the first run

The selected model may be downloading or initializing. Confirm CUDA status in **System > Overview**, use Faster Whisper, and choose the recommended automatic model before increasing model size.

### NISQA or DNSMOS is unavailable

These predictors may need a first-time weight download. The enhancement pipeline continues with available physical and preservation evidence and records the unavailable reason.

### PESQ, STOI, SI-SDR, or true SNR is missing

These are reference-based metrics. Select a comparison whose lineage contains a valid independent clean baseline. The application deliberately does not invent reference metrics for an unrelated one-input recording.

### Enhancement is rejected

Open Enhance Studio details and the current run report. Rejection normally means active speech loss, spectral regression, clipping, excessive level change, or another preservation gate failed. Reusing the original is safer than presenting a damaging candidate as enhanced.

### GUI task failure

Open **System > Logs**. The complete traceback is also saved as `runs/<run>/logs/gui_error_<timestamp>.txt`.

## Known Limitations

- The deployed multiclass package records about 85% validation accuracy/macro F1, not 90%.
- Very long recordings take proportionally longer because all windows and DSP blocks are analyzed.
- Binary-classifier test metrics were measured on the saved processed split and may overstate generalization to unseen real channels.
- DSP evidence is interpretable physical support, not calibrated class probability.
- Recording composition is an estimated resolved timeline, not ground-truth annotation.
- Overlapping simultaneous faults can share time even though the composition view must resolve to one 100% display.
- Enhancement directly targets noise and hum; it cannot restore information destroyed by clipping or a missing passband.
- NISQA and DNSMOS are predictive models, not listener-panel scores.
- True PESQ/STOI/SI-SDR comparisons require a valid aligned clean reference.
- Whisper accuracy depends on speech clarity, language, radio channel quality, and selected model size.

## Design Rationale

The application keeps high-level decisions and low-level evidence separate. A first-time reviewer can use Analysis, while an evaluator can audit every source and plot in Detailed Analysis. The three multiclass branches provide complementary learned representations, binary classifiers add independent multi-fault support, and DSP contributes physical measurements that make otherwise opaque predictions inspectable.

Audio lineage prevents accidental comparison of unrelated files. Lazy run directories avoid empty artifact trees. Background workers keep the PySide6 event loop responsive during inference, enhancement, transcription, and report generation. Every decision remains reproducible through saved configuration, reports, plots, logs, and source paths.

## Summary

AeroCom RT Analysis is a portable, local research console that can:

- analyze arbitrary-length radio audio with trained AI and DSP evidence;
- report multiple supported fault families without filename-driven inference;
- separate support confidence, severity, time composition, and usable speech;
- generate controlled single- and multi-fault test variants;
- reduce broadband noise and coherent hum with safety-checked DSP/neural enhancement;
- compare Original, Faulted, and Enhanced results in synchronized views;
- transcribe and translate audio locally with Whisper;
- expose interactive engineering measurements and plots; and
- preserve every operation in a numbered, auditable run folder.

## Reuse

[Source-available terms](LICENSE.md) permit reuse with attribution and restrict AI training on the original material. Third-party terms remain in effect.
