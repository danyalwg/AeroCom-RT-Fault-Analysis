from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import signal

from src.audio_labels import result_comparison_labels
from src.config import (
    PSD_DISPLAY_MAX_HZ,
    REFERENCE_OUT_OF_BAND_START_HZ,
    REFERENCE_SPEECH_BAND_MAX_HZ,
    REFERENCE_VALIDATION_MAX_HZ,
)
from src.dsp_engine.audio_processing import align_pair, load_audio, resample_audio
from src.dsp_engine.evaluation import summarize_reference_improvements
from src.dsp_engine.quality_metrics import evaluate_reference_metrics
from src.dsp_engine.run_manager import RunContext, artifact_reference

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-20
COLORS = {"reference": "#dbe5f1", "before": "#ffad32", "after": "#31dcc9"}


def _mark_controlled_validation_band(
    ax: plt.Axes, *, vertical: bool, display_max_hz: float
) -> None:
    """Mark only frequency regions captured by every compared recording."""
    display_max_hz = float(display_max_hz)
    if vertical:
        if display_max_hz > REFERENCE_OUT_OF_BAND_START_HZ:
            ax.axhspan(
                REFERENCE_OUT_OF_BAND_START_HZ,
                display_max_hz,
                color="#8ba4c8",
                alpha=0.08,
                zorder=0,
            )
        if display_max_hz >= REFERENCE_SPEECH_BAND_MAX_HZ:
            ax.axhline(
                REFERENCE_SPEECH_BAND_MAX_HZ,
                color="#a8b8cb",
                linewidth=0.7,
                linestyle=":",
            )
        if display_max_hz > REFERENCE_OUT_OF_BAND_START_HZ:
            ax.axhline(
                REFERENCE_OUT_OF_BAND_START_HZ,
                color="#a8b8cb",
                linewidth=0.7,
                linestyle="--",
            )
        return

    if display_max_hz > REFERENCE_OUT_OF_BAND_START_HZ:
        ax.axvspan(
            REFERENCE_OUT_OF_BAND_START_HZ,
            display_max_hz,
            color="#8ba4c8",
            alpha=0.08,
            zorder=0,
        )
    if display_max_hz >= REFERENCE_SPEECH_BAND_MAX_HZ:
        ax.axvline(
            REFERENCE_SPEECH_BAND_MAX_HZ,
            color="#a8b8cb",
            linewidth=0.7,
            linestyle=":",
        )
    if display_max_hz > REFERENCE_OUT_OF_BAND_START_HZ:
        ax.axvline(
            REFERENCE_OUT_OF_BAND_START_HZ,
            color="#a8b8cb",
            linewidth=0.7,
            linestyle="--",
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _aligned_pair(
    reference: np.ndarray, reference_sr: int, audio: np.ndarray, audio_sr: int
) -> tuple[np.ndarray, np.ndarray, int]:
    ref = resample_audio(reference, reference_sr, 16000)
    test = resample_audio(audio, audio_sr, 16000)
    ref, test, lag = align_pair(ref, test, 16000)
    length = min(ref.size, test.size)
    return ref[:length], test[:length], int(lag)


def _bounded_stft(
    audio: np.ndarray, sample_rate: int, *, max_columns: int = 1200
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    n_fft = min(512, max(128, 2 ** int(np.floor(np.log2(max(128, wav.size))))))
    if wav.size < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.size))
    last = max(0, wav.size - n_fft)
    starts = np.linspace(0, last, min(max_columns, last + 1), dtype=np.int64)
    window = signal.windows.hann(n_fft, sym=False)
    frames = np.stack([wav[start : start + n_fft] * window for start in starts])
    magnitude = np.abs(np.fft.rfft(frames, axis=1)) / max(np.sum(window) / 2.0, EPS)
    db = 20.0 * np.log10(np.maximum(magnitude, EPS)).T
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    times = (starts + n_fft / 2.0) / sample_rate
    return frequencies, times, db


def _welch_db(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    nperseg = min(8192, max(256, wav.size))
    frequencies, density = signal.welch(
        wav, fs=sample_rate, window="hann", nperseg=nperseg, scaling="density"
    )
    return frequencies, 10.0 * np.log10(np.maximum(density, EPS))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0a0f17",
            "savefig.facecolor": "#0a0f17",
            "axes.facecolor": "#0d151f",
            "axes.edgecolor": "#3b4c62",
            "axes.labelcolor": "#b9c7d8",
            "axes.titlecolor": "#edf3fa",
            "text.color": "#dbe5f1",
            "xtick.color": "#95a7bd",
            "ytick.color": "#95a7bd",
            "grid.color": "#2a3a4d",
            "legend.facecolor": "#101a27",
            "legend.edgecolor": "#34475e",
            "legend.labelcolor": "#dbe5f1",
        }
    )


def _save_stft_triptych(
    reference: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    out: Path,
    *,
    before_label: str = "Affected input",
    after_label: str = "Enhanced output",
    display_max_hz: float = REFERENCE_VALIDATION_MAX_HZ,
    frequency_note: str = "",
    title: str | None = None,
) -> None:
    title = title or f"Clean Reference / {before_label} / {after_label} STFT"
    datasets = [_bounded_stft(x, 16000) for x in (reference, before, after)]
    values = np.concatenate([item[2].reshape(-1) for item in datasets])
    vmin, vmax = np.percentile(values, [3.0, 99.5])
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, sharey=True, constrained_layout=True)
    image = None
    for ax, label, (freq, times, db) in zip(
        axes, ("Clean Reference", before_label, after_label), datasets
    ):
        image = ax.imshow(
            db,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(times[0]), float(times[-1]), float(freq[0]), float(freq[-1])],
            vmin=float(vmin),
            vmax=float(vmax),
            cmap="magma",
        )
        ax.set_title(label)
        ax.set_ylabel("Frequency (Hz)")
        _mark_controlled_validation_band(
            ax, vertical=True, display_max_hz=display_max_hz
        )
        ax.set_ylim(0, display_max_hz)
    axes[-1].set_xlabel("Aligned time (s)")
    fig.colorbar(image, ax=axes, label="STFT magnitude (dBFS)", shrink=0.88)
    fig.suptitle(f"{title}\n{frequency_note}" if frequency_note else title)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _save_stft_delta(
    reference: np.ndarray, before: np.ndarray, after: np.ndarray, out: Path,
    *, before_label: str, after_label: str, display_max_hz: float,
    frequency_note: str = "",
) -> None:
    datasets = [_bounded_stft(x, 16000) for x in (reference, before, after)]
    freq, times, clean_db = datasets[0]
    before_db = datasets[1][2]
    after_db = datasets[2][2]
    rows = min(clean_db.shape[0], before_db.shape[0], after_db.shape[0])
    cols = min(clean_db.shape[1], before_db.shape[1], after_db.shape[1])
    deltas = (before_db[:rows, :cols] - clean_db[:rows, :cols], after_db[:rows, :cols] - clean_db[:rows, :cols])
    limit = float(np.percentile(np.abs(np.concatenate([x.reshape(-1) for x in deltas])), 98.0))
    limit = max(6.0, min(limit, 60.0))
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, sharey=True, constrained_layout=True)
    image = None
    for ax, label, delta in zip(
        axes,
        (f"{before_label} minus Clean Reference", f"{after_label} minus Clean Reference"),
        deltas,
    ):
        image = ax.imshow(
            delta,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(times[0]), float(times[min(cols - 1, len(times) - 1)]), float(freq[0]), float(freq[rows - 1])],
            vmin=-limit,
            vmax=limit,
            cmap="coolwarm",
        )
        ax.set_title(label)
        ax.set_ylabel("Frequency (Hz)")
        _mark_controlled_validation_band(
            ax, vertical=True, display_max_hz=display_max_hz
        )
        ax.set_ylim(0, display_max_hz)
    axes[-1].set_xlabel("Aligned time (s)")
    fig.colorbar(image, ax=axes, label="Magnitude difference (dB)", shrink=0.86)
    title = "Spectral Difference Relative to Clean Reference"
    fig.suptitle(f"{title}\n{frequency_note}" if frequency_note else title)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _save_psd_plots(
    reference: np.ndarray,
    before_ref: np.ndarray,
    before: np.ndarray,
    after_ref: np.ndarray,
    after: np.ndarray,
    overlay_out: Path,
    residual_out: Path,
    *,
    before_label: str,
    after_label: str,
    display_max_hz: float,
    frequency_note: str = "",
) -> None:
    display_max_hz = min(float(display_max_hz), PSD_DISPLAY_MAX_HZ)
    clean_f, clean_db = _welch_db(reference, 16000)
    before_f, before_db = _welch_db(before, 16000)
    after_f, after_db = _welch_db(after, 16000)
    fig, ax = plt.subplots(figsize=(13, 6.5), constrained_layout=True)
    for f, values, label, color, style in (
        (clean_f, clean_db, "Clean Reference", COLORS["reference"], "-"),
        (before_f, before_db, before_label, COLORS["before"], "--"),
        (after_f, after_db, after_label, COLORS["after"], "-"),
    ):
        ax.plot(f, values, label=label, color=color, linestyle=style, linewidth=0.9)
    _mark_controlled_validation_band(
        ax, vertical=False, display_max_hz=display_max_hz
    )
    title = f"Controlled Clean Reference / {before_label} / {after_label} PSD Comparison"
    ax.set(
        xlim=(0, display_max_hz),
        xlabel="Frequency (Hz)",
        ylabel="PSD (dBFS/Hz)",
        title=f"{title}\n{frequency_note}" if frequency_note else title,
    )
    ax.grid(alpha=0.28)
    ax.legend()
    fig.savefig(overlay_out, dpi=170, bbox_inches="tight")
    plt.close(fig)

    before_residual = before - before_ref
    after_residual = after - after_ref
    bf, bp = _welch_db(before_residual, 16000)
    af, ap = _welch_db(after_residual, 16000)
    clean_interp_before = np.interp(bf, clean_f, clean_db)
    clean_interp_after = np.interp(af, clean_f, clean_db)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    axes[0].plot(
        bf, bp, color=COLORS["before"],
        label=f"{before_label} - Clean Reference waveform",
    )
    axes[0].plot(
        af, ap, color=COLORS["after"],
        label=f"{after_label} - Clean Reference waveform",
    )
    axes[0].set_ylabel("Difference-signal PSD (dBFS/Hz)")
    axes[0].legend()
    axes[1].plot(bf, before_db[: len(bf)] - clean_interp_before, color=COLORS["before"], label=f"{before_label} - Clean Reference")
    axes[1].plot(af, after_db[: len(af)] - clean_interp_after, color=COLORS["after"], label=f"{after_label} - Clean Reference")
    axes[1].axhline(0.0, color=COLORS["reference"], linewidth=0.7, alpha=0.7)
    axes[1].set_ylabel("PSD difference (dB)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].legend()
    for ax in axes:
        _mark_controlled_validation_band(
            ax, vertical=False, display_max_hz=display_max_hz
        )
        ax.set_xlim(0, display_max_hz)
        ax.grid(alpha=0.28)
    title = "Controlled Reference-Difference PSD"
    fig.suptitle(f"{title}\n{frequency_note}" if frequency_note else title)
    fig.savefig(residual_out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _metric_rows(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = {"pesq_wb": "PESQ-WB", "stoi": "STOI", "si_sdr_db": "SI-SDR", "snr_db": "SNR"}
    for key, label in labels.items():
        b, a = before.get(key, {}), after.get(key, {})
        bv = b.get("value") if b.get("available") else None
        av = a.get("value") if a.get("available") else None
        rows.append(
            {
                "metric": label,
                "unit": "dB" if key in {"si_sdr_db", "snr_db"} else "score",
                "before": bv,
                "after": av,
                "change": (float(av) - float(bv)) if bv is not None and av is not None else None,
                "before_available": bool(b.get("available")),
                "after_available": bool(a.get("available")),
                "note": "; ".join(x for x in (str(b.get("note", "")), str(a.get("note", ""))) if x),
            }
        )
    return rows


def build_reference_evaluation(
    *,
    run: RunContext,
    clean_reference_path: Path,
    degraded_path: Path,
    enhanced_path: Path,
    trust: str,
    request: dict[str, Any],
    enhancement: dict[str, Any],
    method_candidates: dict[str, dict[str, Any]] | None = None,
    test_condition: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a controlled lineage against one independent baseline and persist it."""

    clean, clean_sr = load_audio(clean_reference_path)
    degraded, degraded_sr = load_audio(degraded_path)
    enhanced, enhanced_sr = load_audio(enhanced_path)
    display_max_hz = float(
        min(
            REFERENCE_VALIDATION_MAX_HZ,
            clean_sr / 2.0,
            degraded_sr / 2.0,
            enhanced_sr / 2.0,
        )
    )
    out_of_band_available = display_max_hz > REFERENCE_OUT_OF_BAND_START_HZ
    frequency_note = (
        f"Measured common bandwidth: 0-{display_max_hz / 1000.0:.1f} kHz; "
        f"out-of-band validation: {REFERENCE_OUT_OF_BAND_START_HZ / 1000.0:.1f}-"
        f"{display_max_hz / 1000.0:.1f} kHz"
        if out_of_band_available
        else (
            f"Measured common bandwidth ends at {display_max_hz / 1000.0:.1f} kHz "
            f"(source Nyquist); no measured band exists above "
            f"{REFERENCE_OUT_OF_BAND_START_HZ / 1000.0:.1f} kHz"
        )
    )
    psd_display_max_hz = min(display_max_hz, PSD_DISPLAY_MAX_HZ)
    psd_frequency_note = (
        f"PSD display: 0-{psd_display_max_hz / 1000.0:.1f} kHz; "
        f"common measured bandwidth: 0-{display_max_hz / 1000.0:.1f} kHz"
    )
    before_metrics = evaluate_reference_metrics(clean, clean_sr, degraded, degraded_sr)
    after_metrics = evaluate_reference_metrics(clean, clean_sr, enhanced, enhanced_sr)
    before_ref, aligned_before, before_lag = _aligned_pair(clean, clean_sr, degraded, degraded_sr)
    after_ref, aligned_after, after_lag = _aligned_pair(clean, clean_sr, enhanced, enhanced_sr)
    length = min(before_ref.size, aligned_before.size, after_ref.size, aligned_after.size)
    display_reference = before_ref[:length]
    aligned_before = aligned_before[:length]
    aligned_after = aligned_after[:length]
    after_ref = after_ref[:length]

    output_dir = run.plots_dir / "reference_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    stft_path = output_dir / "clean_noisy_enhanced_stft.png"
    stft_delta_path = output_dir / "stft_difference_from_clean.png"
    psd_path = output_dir / "clean_noisy_enhanced_psd.png"
    residual_path = output_dir / "reference_residual_psd.png"
    _style()
    before_label, after_label = result_comparison_labels(
        {"request": request, "enhancement": enhancement}
    )
    _save_stft_triptych(
        display_reference, aligned_before, aligned_after, stft_path,
        before_label=before_label, after_label=after_label,
        display_max_hz=display_max_hz,
        frequency_note=frequency_note,
    )
    _save_stft_delta(
        display_reference, aligned_before, aligned_after, stft_delta_path,
        before_label=before_label, after_label=after_label,
        display_max_hz=display_max_hz,
        frequency_note=frequency_note,
    )
    _save_psd_plots(
        display_reference,
        display_reference,
        aligned_before,
        after_ref,
        aligned_after,
        psd_path,
        residual_path,
        before_label=before_label,
        after_label=after_label,
        display_max_hz=psd_display_max_hz,
        frequency_note=psd_frequency_note,
    )

    method_results: list[dict[str, Any]] = []
    method_plot_dir = output_dir / "methods"
    for mode, candidate in (method_candidates or {}).items():
        audio = np.asarray(candidate.get("audio"), dtype=np.float32)
        if audio.size == 0:
            continue
        method_ref, method_audio, method_lag = _aligned_pair(clean, clean_sr, audio, 16000)
        method_length = min(method_ref.size, method_audio.size, aligned_before.size)
        safe_mode = re.sub(r"[^A-Za-z0-9._-]+", "_", str(mode)).strip("_") or "method"
        method_plot = method_plot_dir / f"{safe_mode}_stft.png"
        method_plot.parent.mkdir(parents=True, exist_ok=True)
        _save_stft_triptych(
            method_ref[:method_length],
            aligned_before[:method_length],
            method_audio[:method_length],
            method_plot,
            before_label=before_label,
            after_label=str(mode),
            display_max_hz=display_max_hz,
            frequency_note=frequency_note,
            title=f"Clean Reference / {before_label} / {mode} STFT",
        )
        metrics = evaluate_reference_metrics(clean, clean_sr, audio, 16000)
        method_results.append(
            {
                "mode": str(mode),
                "candidate": candidate.get("candidate"),
                "selection_utility": candidate.get("selection_utility"),
                "alignment_lag_samples_16k": method_lag,
                "metrics": metrics,
                "changes_from_before": summarize_reference_improvements(before_metrics, metrics),
                "stft_plot": artifact_reference(run, method_plot),
            }
        )

    rows = _metric_rows(before_metrics, after_metrics)
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eligible": True,
        "available": True,
        "reference_role": "verified independent lineage baseline",
        "trust": trust,
        "test_condition": test_condition or {},
        "reference_path": str(clean_reference_path.resolve()),
        "input_path": str(degraded_path.resolve()),
        "test_path": artifact_reference(run, enhanced_path),
        "method": "Before and after are independently delay-aligned to the same 16 kHz reference; no independent silence trimming is used.",
        "before": before_metrics,
        "after": after_metrics,
        "improvements": summarize_reference_improvements(before_metrics, after_metrics),
        "metrics": {"before": before_metrics, "after": after_metrics, "changes": summarize_reference_improvements(before_metrics, after_metrics)},
        "alignment": {"sample_rate_hz": 16000, "before_lag_samples": before_lag, "after_lag_samples": after_lag, "maximum_search_seconds": 0.25},
        "frequency_scope": {
            "clean_native_sample_rate_hz": int(clean_sr),
            "affected_native_sample_rate_hz": int(degraded_sr),
            "enhanced_native_sample_rate_hz": int(enhanced_sr),
            "common_display_max_hz": display_max_hz,
            "speech_band_max_hz": REFERENCE_SPEECH_BAND_MAX_HZ,
            "out_of_band_start_hz": REFERENCE_OUT_OF_BAND_START_HZ,
            "out_of_band_validation_available": out_of_band_available,
            "note": frequency_note,
        },
        "files": {
            "clean_reference": {"path": str(clean_reference_path.resolve()), "sha256": _sha256(clean_reference_path)},
            "before": {"path": str(degraded_path.resolve()), "sha256": _sha256(degraded_path)},
            "after": {"path": artifact_reference(run, enhanced_path), "sha256": _sha256(enhanced_path)},
        },
        "enhancement": {
            "request": request,
            "processing_order": enhancement.get("processing_order", []),
            "selected_candidate": enhancement.get("acceptance", {}).get("selection", {}).get("selected_candidate"),
            "candidate_comparison": enhancement.get("acceptance", {}).get("attempts", []),
            "method_comparison": method_results,
        },
        "software": {name: _version(name) for name in ("numpy", "scipy", "soundfile", "pesq", "pystoi", "matplotlib")},
        "plots": [artifact_reference(run, path) for path in (stft_path, stft_delta_path, psd_path, residual_path)],
        "interpretation": "Positive metric changes indicate improvement relative to the same baseline. PESQ, STOI, SI-SDR and SNR are complementary and no single metric is treated as conclusive. PESQ is retained for legacy comparability; ITU-T withdrew P.862 in 2024 and directs new work to P.863.",
    }

    json_path = run.reports_dir / "reference_evaluation.json"
    csv_path = run.reports_dir / "reference_evaluation.csv"
    methods_csv_path = run.reports_dir / "reference_method_comparison.csv"
    md_path = run.reports_dir / "reference_evaluation.md"
    method_rows: list[dict[str, Any]] = []
    for method in method_results:
        for row in _metric_rows(before_metrics, method["metrics"]):
            method_rows.append(
                {"mode": method["mode"], "candidate": method["candidate"], **row}
            )
    report["artifacts"] = {
        "json": artifact_reference(run, json_path),
        "csv": artifact_reference(run, csv_path),
        "markdown": artifact_reference(run, md_path),
    }
    if method_rows:
        report["artifacts"]["method_comparison_csv"] = artifact_reference(
            run, methods_csv_path
        )
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if method_rows:
        with methods_csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(method_rows[0]))
            writer.writeheader()
            writer.writerows(method_rows)
    lines = [
        "# Clean-Reference Enhancement Evaluation",
        "",
        f"Reference: `{clean_reference_path.name}` ({trust})",
        f"Before: `{degraded_path.name}`",
        f"After: `{enhanced_path.name}`",
        "",
        "| Metric | Before | After | Change | Unit |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        fmt = lambda value: "Unavailable" if value is None else f"{float(value):.4f}"
        lines.append(f"| {row['metric']} | {fmt(row['before'])} | {fmt(row['after'])} | {fmt(row['change'])} | {row['unit']} |")
    if method_results:
        lines.extend(
            [
                "",
                "## Enhancement method comparison",
                "",
                "| Processing mode | Candidate | SNR change | SI-SDR change | STOI change | PESQ-WB change |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for method in method_results:
            changes = method["changes_from_before"]
            lines.append(
                "| {mode} | {candidate} | {snr} | {sisdr} | {stoi} | {pesq} |".format(
                    mode=method["mode"],
                    candidate=method["candidate"],
                    snr=fmt(changes.get("snr_db_delta")),
                    sisdr=fmt(changes.get("si_sdr_db_delta")),
                    stoi=fmt(changes.get("stoi_delta")),
                    pesq=fmt(changes.get("pesq_wb_delta")),
                )
            )
    lines.extend(["", report["method"], "", report["interpretation"], ""])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report
