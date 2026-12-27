from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import signal

from src.audio_labels import result_comparison_labels
from src.config import PSD_DISPLAY_MAX_HZ
from src.dsp_engine.evidence_schema import plot_definitions as _schema_plot_definitions

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
        "grid.alpha": 0.32,
        "legend.facecolor": "#101a27",
        "legend.edgecolor": "#34475e",
        "legend.labelcolor": "#dbe5f1",
        "lines.linewidth": 0.85,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "image.cmap": "magma",
    }
)

EPS = 1e-20
PLOTS = _schema_plot_definitions()


def plot_definitions() -> dict[str, dict[str, str]]:
    return _schema_plot_definitions()


def _diag(result: dict[str, Any]) -> dict[str, np.ndarray]:
    path = Path(str(result.get("diagnostics_path", "")))
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def _finish(fig: plt.Figure) -> plt.Figure:
    fig.patch.set_facecolor("#0a0f17")
    try:
        if not fig.get_constrained_layout():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                top = 0.90 if fig._suptitle is not None else 0.98
                fig.tight_layout(pad=1.25, rect=(0.025, 0.035, 0.985, top))
    except Exception:
        pass
    return fig


def _figure_rgba(fig: plt.Figure) -> np.ndarray:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def _figure_has_visual_data(fig: plt.Figure) -> bool:
    return any(
        ax.lines
        or ax.images
        or ax.collections
        or ax.patches
        or ax.containers
        for ax in fig.axes
    )


def _paired_figure_or_message(
    left: plt.Figure,
    right: plt.Figure,
    *,
    title: str,
    baseline_name: str,
    comparison_name: str,
) -> plt.Figure:
    """Present asymmetric evidence without shrinking placeholder figures."""

    figures = (left, right)
    names = (baseline_name, comparison_name)
    available = tuple(_figure_has_visual_data(fig) for fig in figures)
    if not any(available):
        fig, ax = plt.subplots(figsize=(12, 5.6))
        ax.text(
            0.5,
            0.54,
            "No supported evidence is present in either selected audio version.",
            ha="center",
            va="center",
            fontsize=12,
            color="#a8b8cb",
            transform=ax.transAxes,
        )
        ax.set_title(f"{title} | A/B comparison")
        ax.set_axis_off()
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for ax, source, name, has_data in zip(axes, figures, names, available):
        ax.set_title(name, fontsize=12, pad=10)
        if has_data:
            ax.imshow(_figure_rgba(source), aspect="auto")
        else:
            ax.text(
                0.5,
                0.53,
                "No supported evidence\nfor this audio version",
                ha="center",
                va="center",
                fontsize=11,
                linespacing=1.5,
                color="#93a4ba",
                transform=ax.transAxes,
            )
        ax.set_axis_off()
    fig.suptitle(f"{title} | A/B comparison", fontsize=14)
    return fig


def _single_result_hum_psd(
    result: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    diagnostics = _diag(result)
    if all(
        key in diagnostics
        for key in ("plot_hum_psd_f_hz", "plot_hum_psd_original_db")
    ):
        frequencies = np.asarray(diagnostics["plot_hum_psd_f_hz"], dtype=float)
        levels = np.asarray(diagnostics["plot_hum_psd_original_db"], dtype=float)
    else:
        audio = diagnostics.get("original_audio")
        if audio is None:
            audio = _audio_from_result(result, "original")
        if audio is None or not len(audio):
            return None
        sr = int(result.get("audio", {}).get("original", {}).get("sample_rate", 16000))
        nperseg = min(len(audio), max(2048, sr * 4))
        frequencies, power = signal.welch(audio, fs=sr, nperseg=nperseg)
        levels = 10.0 * np.log10(np.maximum(power, EPS))
    count = min(frequencies.size, levels.size)
    if count < 2:
        return None
    frequencies = frequencies[:count]
    levels = levels[:count]
    finite = np.isfinite(frequencies) & np.isfinite(levels)
    if np.count_nonzero(finite) < 2:
        return None
    return frequencies[finite], levels[finite]


def _hum_reference_harmonics(
    baseline: dict[str, Any], comparison: dict[str, Any]
) -> list[dict[str, float]]:
    candidates: list[dict[str, float]] = []
    for result in (baseline, comparison):
        hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
        for item in hum.get("detected_harmonics", []) or []:
            if not isinstance(item, dict):
                continue
            frequency = item.get("frequency_hz")
            if not isinstance(frequency, (int, float)) or not np.isfinite(frequency):
                continue
            candidates.append(
                {
                    "harmonic_index": float(item.get("harmonic_index", 0) or 0),
                    "frequency_hz": float(frequency),
                }
            )
    references: list[dict[str, float]] = []
    for candidate in sorted(candidates, key=lambda item: item["frequency_hz"]):
        if any(
            abs(candidate["frequency_hz"] - existing["frequency_hz"]) < 1.0
            for existing in references
        ):
            continue
        references.append(candidate)
    return references[:6]


def _psd_peak_at(
    frequencies: np.ndarray, levels_db: np.ndarray, center_hz: float
) -> float:
    resolution = float(np.median(np.diff(frequencies))) if frequencies.size > 2 else 1.0
    radius = max(0.8, 2.0 * abs(resolution))
    mask = np.abs(frequencies - center_hz) <= radius
    values = levels_db[mask & np.isfinite(levels_db)]
    return float(np.max(values)) if values.size else float("nan")


def _hum_comparison_plot(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    key: str,
    *,
    baseline_name: str,
    comparison_name: str,
) -> plt.Figure:
    baseline_psd = _single_result_hum_psd(baseline)
    comparison_psd = _single_result_hum_psd(comparison)
    title = PLOTS[key]["title"]
    if baseline_psd is None or comparison_psd is None:
        return _empty(
            f"{title} | A/B comparison",
            "Comparable low-frequency PSD diagnostics are unavailable.",
            None,
        )

    fb, pb = baseline_psd
    fc, pc = comparison_psd
    references = _hum_reference_harmonics(baseline, comparison)
    if key == "hum_region_psd":
        if not references:
            fig, ax = plt.subplots(figsize=(12, 6))
            upper = min(PSD_DISPLAY_MAX_HZ, 500.0, float(fb[-1]), float(fc[-1]))
            ax.plot(fb, pb, color="#31dcc9", linewidth=1.25, label=baseline_name)
            ax.plot(fc, pc, color="#ff9f1c", linestyle="--", linewidth=1.25, label=comparison_name)
            ax.set_xlim(0.0, upper)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("PSD (dB/Hz)")
            ax.set_title(f"{title} | no coherent hum family in either version")
            ax.grid(alpha=0.25)
            ax.legend()
            return fig

        fig, axes = plt.subplots(
            1,
            len(references),
            figsize=(max(12.0, 3.15 * len(references)), 6),
            sharey=True,
            constrained_layout=True,
        )
        axes = np.atleast_1d(axes)
        local_values: list[np.ndarray] = []
        for reference in references:
            center = reference["frequency_hz"]
            width = 8.0 if center < 150.0 else 12.0
            for frequencies, levels in ((fb, pb), (fc, pc)):
                mask = np.abs(frequencies - center) <= width
                if np.any(mask):
                    local_values.append(levels[mask & np.isfinite(levels)])
        finite_values = np.concatenate([v for v in local_values if v.size])
        low, high = np.percentile(finite_values, [1.0, 99.5])
        padding = max(2.0, 0.12 * max(high - low, 1.0))
        for ax, reference in zip(axes, references):
            center = reference["frequency_hz"]
            width = 8.0 if center < 150.0 else 12.0
            ax.plot(fb, pb, color="#31dcc9", linewidth=1.25, label=baseline_name)
            ax.plot(fc, pc, color="#ff9f1c", linestyle="--", linewidth=1.25, label=comparison_name)
            ax.axvline(center, color="#dbe5f1", linestyle=":", linewidth=0.9)
            ax.set_xlim(
                max(0.0, center - width),
                min(PSD_DISPLAY_MAX_HZ, center + width),
            )
            ax.set_ylim(low - padding, high + padding)
            index = int(reference["harmonic_index"])
            label = f"H{index}" if index > 0 else "Tone"
            ax.set_title(f"{label} | {center:.2f} Hz")
            ax.set_xlabel("Frequency (Hz)")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("PSD (dB/Hz)")
        axes[0].legend(loc="best")
        fig.suptitle(f"{title} | synchronized A/B windows")
        return fig

    if not references:
        return _empty(
            f"{title} | A/B comparison",
            "No coherent 50/60 Hz harmonic family was detected in either version.",
            None,
        )

    labels = []
    baseline_levels = []
    comparison_levels = []
    for reference in references:
        index = int(reference["harmonic_index"])
        frequency = reference["frequency_hz"]
        labels.append(f"H{index if index > 0 else '?'}\n{frequency:.1f} Hz")
        baseline_levels.append(_psd_peak_at(fb, pb, frequency))
        comparison_levels.append(_psd_peak_at(fc, pc, frequency))
    x = np.arange(len(labels))
    if key == "hum_harmonic_power":
        fig, ax = plt.subplots(figsize=(11.5, 6))
        for position, before, after in zip(x, baseline_levels, comparison_levels):
            ax.plot([position, position], [before, after], color="#52677f", linewidth=1.5)
        ax.scatter(x, baseline_levels, s=65, color="#31dcc9", label=baseline_name, zorder=3)
        ax.scatter(x, comparison_levels, s=65, marker="D", color="#ff9f1c", label=comparison_name, zorder=3)
        ax.set_ylabel("Peak narrow-band PSD (dB/Hz)")
        ax.set_title(f"{title} | same frequencies in both versions")
        ax.legend()
    else:
        reduction = np.asarray(baseline_levels) - np.asarray(comparison_levels)
        fig, ax = plt.subplots(figsize=(11.5, 6))
        colors = ["#35d07f" if value >= 0.0 else "#ff5d73" for value in reduction]
        bars = ax.bar(x, reduction, color=colors, width=0.62)
        ax.axhline(0.0, color="#dbe5f1", linewidth=0.9)
        for bar, value in zip(bars, reduction):
            ax.annotate(
                f"{value:+.1f} dB",
                (bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 5 if value >= 0 else -14),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8,
            )
        ax.set_ylabel("Reduction (dB; positive is improvement)")
        ax.set_title(f"{title} | {baseline_name} to {comparison_name}")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    return fig


def _low_frequency_spectrogram_comparison(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    *,
    baseline_name: str,
    comparison_name: str,
) -> plt.Figure:
    datasets: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    for result, name in ((baseline, baseline_name), (comparison, comparison_name)):
        diagnostics = _diag(result)
        if all(
            key in diagnostics
            for key in ("plot_spec_f_hz", "plot_spec_original_t_s", "plot_spec_original_db")
        ):
            frequencies = np.asarray(diagnostics["plot_spec_f_hz"], dtype=float)
            times = np.asarray(diagnostics["plot_spec_original_t_s"], dtype=float)
            values = np.asarray(diagnostics["plot_spec_original_db"], dtype=float)
        else:
            audio = diagnostics.get("original_audio")
            if audio is None:
                audio = _audio_from_result(result, "original")
            if audio is None:
                return _empty(
                    "Low-Frequency Spectrogram A/B",
                    "Comparable spectrogram diagnostics are unavailable.",
                    None,
                )
            sr = int(result.get("audio", {}).get("original", {}).get("sample_rate", 16000))
            frequencies, times, values = _spectrogram_data(audio, sr)
        mask = frequencies <= min(500.0, float(frequencies[-1]))
        datasets.append((frequencies[mask], times, values[mask], name))

    low = min(float(np.nanpercentile(values, 5.0)) for _, _, values, _ in datasets)
    high = max(float(np.nanpercentile(values, 99.0)) for _, _, values, _ in datasets)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), sharey=True, constrained_layout=True)
    image = None
    for ax, (frequencies, times, values, name) in zip(axes, datasets):
        image = ax.imshow(
            values,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(times[0]), float(times[-1]), float(frequencies[0]), float(frequencies[-1])],
            vmin=low,
            vmax=high,
            cmap="magma",
        )
        ax.set_title(name)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    if image is not None:
        fig.colorbar(image, ax=list(axes), label="Magnitude (dB)", shrink=0.88)
    fig.suptitle("Low-Frequency Spectrogram | shared A/B scale")
    return fig


def _spectrogram_comparison_plot(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    key: str,
    *,
    baseline_name: str,
    comparison_name: str,
) -> plt.Figure:
    datasets: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any], dict[str, np.ndarray]]] = []
    for result, name in ((baseline, baseline_name), (comparison, comparison_name)):
        diagnostics = _diag(result)
        if all(
            item in diagnostics
            for item in ("plot_spec_f_hz", "plot_spec_original_t_s", "plot_spec_original_db")
        ):
            frequencies = np.asarray(diagnostics["plot_spec_f_hz"], dtype=float)
            times = np.asarray(diagnostics["plot_spec_original_t_s"], dtype=float)
            values = np.asarray(diagnostics["plot_spec_original_db"], dtype=float)
        else:
            audio = diagnostics.get("original_audio")
            if audio is None:
                audio = _audio_from_result(result, "original")
            if audio is None:
                return _empty(
                    f"{PLOTS[key]['title']} | A/B comparison",
                    "Comparable spectrogram diagnostics are unavailable.",
                    None,
                )
            sr = int(result.get("audio", {}).get("original", {}).get("sample_rate", 16000))
            frequencies, times, values = _spectrogram_data(audio, sr)
        datasets.append((frequencies, times, values, name, result, diagnostics))

    upper = min(7000.0, *(float(item[0][-1]) for item in datasets))
    masks = [item[0] <= upper for item in datasets]
    low = min(
        float(np.nanpercentile(item[2][mask], 5.0))
        for item, mask in zip(datasets, masks)
    )
    high = max(
        float(np.nanpercentile(item[2][mask], 99.0))
        for item, mask in zip(datasets, masks)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), sharey=True, constrained_layout=True)
    image = None
    for ax, dataset, mask in zip(axes, datasets, masks):
        frequencies, times, values, name, result, diagnostics = dataset
        image = ax.imshow(
            values[mask],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(times[0]), float(times[-1]), float(frequencies[mask][0]), float(frequencies[mask][-1])],
            vmin=low,
            vmax=high,
            cmap="magma",
        )
        if key == "bandwidth_spectrogram":
            info = result.get("fault_evidence", {}).get("before", {}).get("band_limited", {}) or {}
            for field, label, style in (
                ("estimated_lower_cutoff_hz", "Lower cutoff", "--"),
                ("estimated_upper_cutoff_hz", "Upper cutoff", ":"),
            ):
                value = info.get(field)
                if isinstance(value, (int, float)):
                    ax.axhline(float(value), linestyle=style, linewidth=1.0, label=label)
            if ax.lines:
                ax.legend(loc="upper right")
        elif key == "drift_spectrogram_ridge":
            track_t = diagnostics.get("fault_before_drift_time_s")
            track_f = diagnostics.get("fault_before_drift_frequency_hz")
            if track_t is not None and track_f is not None:
                count = min(len(track_t), len(track_f))
                ax.plot(track_t[:count], track_f[:count], linewidth=1.1, label="Tracked ridge")
                ax.legend(loc="upper right")
        ax.set_title(name)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    if image is not None:
        fig.colorbar(image, ax=list(axes), label="Magnitude (dB)", shrink=0.88)
    fig.suptitle(f"{PLOTS[key]['title']} | shared A/B scale")
    return fig


def _quality_comparison_plot(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    key: str,
    *,
    baseline_name: str,
    comparison_name: str,
) -> plt.Figure:
    group = "nisqa" if key == "nisqa_compare" else "dnsmos"
    baseline_values, _ = _quality_group(baseline, group)
    comparison_values, _ = _quality_group(comparison, group)
    labels = list(dict.fromkeys((*baseline_values.keys(), *comparison_values.keys())))
    if not labels:
        baseline_error = _quality_unavailable_message(baseline, group)
        comparison_error = _quality_unavailable_message(comparison, group)
        return _empty(
            f"{PLOTS[key]['title']} | A/B comparison",
            (
                f"{baseline_name}: {baseline_error}\n"
                f"{comparison_name}: {comparison_error}"
            ),
            None,
        )
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 6))
    baseline_data = np.asarray([baseline_values.get(label, np.nan) for label in labels], dtype=float)
    comparison_data = np.asarray([comparison_values.get(label, np.nan) for label in labels], dtype=float)
    if np.any(np.isfinite(baseline_data)):
        ax.bar(x - width / 2, baseline_data, width, color="#31dcc9", label=baseline_name)
    if np.any(np.isfinite(comparison_data)):
        ax.bar(x + width / 2, comparison_data, width, color="#ff9f1c", label=comparison_name)
    unavailable = []
    if not np.any(np.isfinite(baseline_data)):
        unavailable.append(f"{baseline_name}: unavailable")
    if not np.any(np.isfinite(comparison_data)):
        unavailable.append(f"{comparison_name}: unavailable")
    if unavailable:
        ax.text(0.99, 0.97, " | ".join(unavailable), transform=ax.transAxes, ha="right", va="top", color="#ffbf69")
    ax.set_xticks(x, [label.replace("mos_", "").replace("_", " ").title() for label in labels])
    ax.set_ylim(0.0, max(5.0, float(np.nanmax(np.concatenate((baseline_data, comparison_data)))) * 1.18))
    ax.set_ylabel("Predicted score")
    ax.set_title(f"{PLOTS[key]['title']} | A/B comparison")
    ax.grid(axis="y", alpha=0.25)
    if ax.containers:
        ax.legend()
    return fig


def _fading_event_comparison_plot(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    key: str,
    *,
    baseline_name: str,
    comparison_name: str,
) -> plt.Figure:
    rows = []
    for result, name, color in (
        (baseline, baseline_name, "#31dcc9"),
        (comparison, comparison_name, "#ff9f1c"),
    ):
        diagnostics = _diag(result)
        starts = np.asarray(diagnostics.get("fault_before_fading_dropout_start_s", []), dtype=float)
        ends = np.asarray(diagnostics.get("fault_before_fading_dropout_end_s", []), dtype=float)
        durations = np.asarray(diagnostics.get("fault_before_fading_dropout_durations_s", []), dtype=float)
        depths = np.asarray(diagnostics.get("fault_before_fading_dropout_depths_db", []), dtype=float)
        duration = float(result.get("audio", {}).get("original", {}).get("duration_seconds", 0.0) or 0.0)
        rows.append((name, color, starts, ends, durations, depths, duration))

    if key == "fading_dropout_timeline":
        fig, ax = plt.subplots(figsize=(12, 5.6))
        maximum = max([row[6] for row in rows] + [float(np.max(row[3])) for row in rows if row[3].size] + [1.0])
        for y, (name, color, starts, ends, _durations, _depths, _duration) in zip((1.0, 0.0), rows):
            count = min(starts.size, ends.size)
            if count:
                for start, end in zip(starts[:count], ends[:count]):
                    ax.broken_barh([(float(start), max(1e-4, float(end - start)))], (y - 0.23, 0.46), facecolors=color, alpha=0.78)
            else:
                ax.text(maximum * 0.01, y, "No supported events", va="center", color="#93a4ba")
        ax.set_xlim(0.0, maximum)
        ax.set_ylim(-0.55, 1.55)
        ax.set_yticks([0.0, 1.0], [comparison_name, baseline_name])
        ax.set_xlabel("Time (s)")
        ax.set_title("Dropout Timeline | aligned A/B lanes")
        ax.grid(axis="x", alpha=0.25)
        return fig

    fig, ax = plt.subplots(figsize=(10.8, 6))
    any_events = False
    summaries = []
    for name, color, _starts, _ends, durations, depths, _duration in rows:
        count = min(durations.size, depths.size)
        if count:
            ax.scatter(1000.0 * durations[:count], depths[:count], s=34, alpha=0.82, color=color, label=name)
            any_events = True
        summaries.append(f"{name}: {count} events")
    if not any_events:
        plt.close(fig)
        return _empty(
            "Dropout depth vs duration | A/B comparison",
            "No supported dropout events are present in either selected version.",
            None,
        )
    ax.text(0.99, 0.97, " | ".join(summaries), transform=ax.transAxes, ha="right", va="top", color="#a8b8cb")
    ax.set_xlabel("Dropout duration (ms)")
    ax.set_ylabel("Dropout depth (dB)")
    ax.set_title("Dropout Depth vs Duration | combined A/B evidence")
    ax.grid(alpha=0.25)
    ax.legend()
    return fig


def generate_comparison_plot(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    key: str,
    *,
    smoothing_seconds: float = 10.0,
    baseline_name: str = "Baseline",
    comparison_name: str = "Comparison",
) -> plt.Figure:
    """Build a true A/B view from two DSP results.

    One-axis line plots are overlaid using their underlying plotted samples.
    Image and multi-axis evidence uses matched side-by-side panels because
    alpha-blending spectrogram pixels would hide rather than explain changes.
    """
    if key in {"hum_region_psd", "hum_harmonic_power", "hum_attenuation"}:
        return _finish(
            _hum_comparison_plot(
                baseline,
                comparison,
                key,
                baseline_name=baseline_name,
                comparison_name=comparison_name,
            )
        )
    if key == "hum_low_frequency_spectrogram":
        return _finish(
            _low_frequency_spectrogram_comparison(
                baseline,
                comparison,
                baseline_name=baseline_name,
                comparison_name=comparison_name,
            )
        )
    if key in {"spectrogram_compare", "bandwidth_spectrogram", "drift_spectrogram_ridge"}:
        return _finish(
            _spectrogram_comparison_plot(
                baseline,
                comparison,
                key,
                baseline_name=baseline_name,
                comparison_name=comparison_name,
            )
        )
    if key in {"nisqa_compare", "dnsmos_compare"}:
        return _finish(
            _quality_comparison_plot(
                baseline,
                comparison,
                key,
                baseline_name=baseline_name,
                comparison_name=comparison_name,
            )
        )
    if key in {"fading_dropout_timeline", "fading_dropouts"}:
        return _finish(
            _fading_event_comparison_plot(
                baseline,
                comparison,
                key,
                baseline_name=baseline_name,
                comparison_name=comparison_name,
            )
        )

    left = generate_plot(baseline, key, None, smoothing_seconds=smoothing_seconds)
    right = generate_plot(comparison, key, None, smoothing_seconds=smoothing_seconds)
    left_axes = list(left.axes)
    right_axes = list(right.axes)
    side_by_side_keys = {
        "spectrogram_compare",
        "bandwidth_spectrogram",
        "drift_spectrogram_ridge",
        "clipping_waveform",
        "clipping_threshold_overlay",
        "clipping_run_hist",
        "hum_region_psd",
        "hum_low_frequency_spectrogram",
    }
    line_overlay = (
        key not in side_by_side_keys
        and
        len(left_axes) == 1
        and len(right_axes) == 1
        and bool(left_axes[0].lines)
        and bool(right_axes[0].lines)
        and not left_axes[0].images
        and not right_axes[0].images
    )
    if line_overlay:
        source_left, source_right = left_axes[0], right_axes[0]
        fig, ax = plt.subplots(figsize=(12, 6))

        def representative_lines(source: plt.Axes) -> list[Any]:
            labelled = [line for line in source.lines if str(line.get_label()) and not str(line.get_label()).startswith("_")]
            return labelled or list(source.lines[-1:])

        for source, name, color, style in (
            (source_left, baseline_name, "#31dcc9", "-"),
            (source_right, comparison_name, "#ff9f1c", "--"),
        ):
            lines = representative_lines(source)
            for index, line in enumerate(lines):
                suffix = str(line.get_label())
                label = name if len(lines) == 1 else f"{name}: {suffix}"
                ax.plot(
                    np.asarray(line.get_xdata()),
                    np.asarray(line.get_ydata()),
                    color=color,
                    linestyle=style,
                    linewidth=1.45,
                    alpha=0.94,
                    label=label,
                )
        ax.set_xlabel(source_left.get_xlabel())
        ax.set_ylabel(source_left.get_ylabel())
        ax.set_title(f"{PLOTS[key]['title']} | A/B overlay")
        ax.grid(alpha=0.24)
        ax.legend()
        _smoothing_note(ax, smoothing_seconds)
    else:
        fig = _paired_figure_or_message(
            left,
            right,
            title=PLOTS[key]["title"],
            baseline_name=baseline_name,
            comparison_name=comparison_name,
        )
    plt.close(left)
    plt.close(right)
    return _finish(fig)


def _save(fig: plt.Figure, out: Path | None) -> Path | plt.Figure:
    _finish(fig)
    if out is None:
        return fig
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def _empty(title: str, message: str, out: Path | None) -> Path | plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        wrap=True,
        color="#93a4ba",
    )
    ax.set_axis_off()
    return _save(fig, out)


def _downsample(x: np.ndarray, max_points: int = 100_000) -> tuple[np.ndarray, int]:
    x = np.asarray(x).reshape(-1)
    stride = max(1, int(np.ceil(x.size / max_points)))
    return x[::stride], stride


def _centered_average(
    time_s: np.ndarray, values: np.ndarray, smoothing_seconds: float
) -> np.ndarray:
    """Return a display-only centered moving average on an approximately regular grid."""
    t = np.asarray(time_s, dtype=np.float64).reshape(-1)
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    n = min(t.size, y.size)
    y = y[:n]
    t = t[:n]
    if n < 3 or smoothing_seconds <= 0:
        return y
    deltas = np.diff(t)
    deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    if not deltas.size:
        return y
    window = int(round(float(smoothing_seconds) / float(np.median(deltas))))
    window = max(1, min(window, n if n % 2 else n - 1))
    if window < 3:
        return y
    if window % 2 == 0:
        window += 1
    finite = np.isfinite(y)
    if not np.any(finite):
        return y
    filled = y.copy()
    if not np.all(finite):
        positions = np.arange(n)
        filled[~finite] = np.interp(positions[~finite], positions[finite], y[finite])
    pad = window // 2
    padded = np.pad(filled, (pad, pad), mode="edge")
    cumulative = np.concatenate(([0.0], np.cumsum(padded, dtype=np.float64)))
    return (cumulative[window:] - cumulative[:-window]) / float(window)


def _plot_trend(
    ax: plt.Axes,
    time_s: np.ndarray,
    values: np.ndarray,
    label: str,
    smoothing_seconds: float,
    *,
    color: str | None = None,
    linestyle: str = "-",
) -> None:
    """Draw a readable trend while retaining a faint view of the raw evidence."""
    t = np.asarray(time_s).reshape(-1)
    y = np.asarray(values).reshape(-1)
    n = min(t.size, y.size)
    t, y = t[:n], y[:n]
    if smoothing_seconds > 0 and n >= 3:
        ax.plot(t, y, color=color, alpha=0.13, linewidth=0.42, linestyle=linestyle)
        ax.plot(
            t,
            _centered_average(t, y, smoothing_seconds),
            color=color,
            label=label,
            alpha=0.98,
            linewidth=1.45,
            linestyle=linestyle,
        )
    else:
        ax.plot(
            t,
            y,
            color=color,
            label=label,
            alpha=0.9,
            linewidth=0.72,
            linestyle=linestyle,
        )


def _smoothing_note(ax: plt.Axes, smoothing_seconds: float) -> None:
    if smoothing_seconds <= 0:
        return
    ax.text(
        0.99,
        0.985,
        f"Display smoothing: {smoothing_seconds:g} s",
        transform=ax.transAxes,
        fontsize=7.0,
        color="#899bb1",
        ha="right",
        va="top",
    )


def _spectrogram_data(
    x: np.ndarray, sr: int, max_columns: int = 1400
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounded-memory spectrogram sampling for interactive visualization.

    At most ``max_columns`` STFT frames are evaluated, spread uniformly through
    the recording. This preserves the complete time span without allocating a
    potentially enormous full-duration STFT for long ATC recordings.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size < 8:
        return np.asarray([0.0]), np.asarray([0.0]), np.zeros((1, 1), dtype=np.float64)
    nperseg = int(min(512, x.size))
    if nperseg < 64:
        nperseg = int(x.size)
    default_hop = max(1, nperseg // 4)
    natural_frames = max(1, 1 + max(0, x.size - nperseg) // default_hop)
    n_frames = int(min(max_columns, natural_frames))
    if n_frames <= 1:
        starts = np.asarray([0], dtype=np.int64)
    else:
        starts = np.linspace(0, max(0, x.size - nperseg), n_frames, dtype=np.int64)
    window = np.hanning(nperseg).astype(np.float64)
    frames = np.empty((len(starts), nperseg), dtype=np.float64)
    for i, start in enumerate(starts):
        frames[i] = x[int(start) : int(start) + nperseg]
    z = np.fft.rfft(frames * window[None, :], axis=1).T
    f = np.fft.rfftfreq(nperseg, d=1.0 / float(sr))
    t = (starts.astype(np.float64) + nperseg / 2.0) / float(sr)
    db = 20.0 * np.log10(np.maximum(np.abs(z), 1e-8))
    return f, t, db


def _quality_group(
    result: dict[str, Any], name: str
) -> tuple[dict[str, float], dict[str, float]]:
    q = result.get("quality", {})
    b = q.get("before", {}).get(name, {})
    acceptance = result.get("enhancement", {}).get("acceptance", {})
    if acceptance.get("reverted"):
        a = acceptance.get("candidate_quality", {}).get(name, {})
    else:
        a = q.get("after", {}).get(name, {})
    bv = b.get("values", {}) if b.get("available") else {}
    av = a.get("values", {}) if a.get("available") else {}
    return (
        {k: float(v) for k, v in bv.items() if isinstance(v, (int, float))},
        {k: float(v) for k, v in av.items() if isinstance(v, (int, float))},
    )


def _quality_unavailable_message(result: dict[str, Any], name: str) -> str:
    quality = result.get("quality", {}) if isinstance(result, dict) else {}
    records: list[dict[str, Any]] = []
    before = quality.get("before", {}).get(name, {}) if isinstance(quality, dict) else {}
    if isinstance(before, dict):
        records.append(before)
    if not _analysis_only(result):
        after = quality.get("after", {}).get(name, {}) if isinstance(quality, dict) else {}
        if isinstance(after, dict):
            records.append(after)
    notes = [
        str(record.get("note", "")).strip()
        for record in records
        if not record.get("available") and str(record.get("note", "")).strip()
    ]
    unique_notes = list(dict.fromkeys(notes))
    return " | ".join(unique_notes) or f"{name.upper()} produced no values for this run."


def _reverted(result: dict[str, Any]) -> bool:
    return bool(result.get("enhancement", {}).get("acceptance", {}).get("reverted"))


def _analysis_only(result: dict[str, Any]) -> bool:
    return str(result.get("operational_mode", "")).strip().lower() == "analysis_only"


def _comparison_label(result: dict[str, Any], *, candidate: bool) -> str:
    if _reverted(result):
        return "Rejected Enhancement Candidate" if candidate else "Source Retained"
    return result_comparison_labels(result)[1]


def _source_label(result: dict[str, Any]) -> str:
    return result_comparison_labels(result)[0]


def _audio_from_result(result: dict[str, Any], kind: str) -> np.ndarray | None:
    value = result.get("audio", {}).get(kind, {}).get("path")
    path = Path(str(value)) if value else None
    if path is None or not path.is_file():
        return None
    try:
        import soundfile as sf

        data, _ = sf.read(path, dtype="float32", always_2d=True)
        return np.mean(data, axis=1, dtype=np.float32)
    except (OSError, RuntimeError, ValueError):
        return None


def _candidate_audio(result: dict[str, Any]) -> np.ndarray | None:
    return _audio_from_result(result, "candidate") if _reverted(result) else None


def _revert_plot_note(ax: plt.Axes, result: dict[str, Any], *, candidate: bool) -> None:
    if not _reverted(result):
        return
    text = (
        "Rejected candidate shown; the delivered final output was reverted to the original."
        if candidate
        else "Delivered final output shown; it is identical to the original after candidate rejection."
    )
    ax.text(
        0.01,
        0.015,
        text,
        transform=ax.transAxes,
        fontsize=7.5,
        color="#ff9ea9",
        va="bottom",
    )


def _native_or_analysis_sr(
    d: dict[str, np.ndarray], result: dict[str, Any], prefix: str = "fault_before"
) -> int:
    if prefix.startswith("native") and "native_sample_rate" in d:
        return int(np.asarray(d["native_sample_rate"]).reshape(-1)[0])
    return int(result.get("audio", {}).get("original", {}).get("sample_rate", 16000))


def generate_plot(
    result: dict[str, Any],
    key: str,
    plots_dir: Path | None = None,
    *,
    diagnostics: dict[str, np.ndarray] | None = None,
    smoothing_seconds: float = 10.0,
) -> Path | plt.Figure:
    if key not in PLOTS:
        raise KeyError(key)
    d = diagnostics if diagnostics is not None else _diag(result)
    out = (plots_dir / f"{key}.png") if plots_dir is not None else None
    title = PLOTS[key]["title"]
    sr = int(result.get("audio", {}).get("original", {}).get("sample_rate", 16000))
    source_sr = float(np.asarray(d.get("native_sample_rate", [sr])).reshape(-1)[0])
    psd_upper = min(PSD_DISPLAY_MAX_HZ, sr / 2.0, source_sr / 2.0)
    for prefix in ("before", "after", "candidate"):
        limit = d.get(f"{prefix}_noise_measurement_upper_hz")
        if limit is not None:
            psd_upper = min(psd_upper, float(np.asarray(limit).reshape(-1)[0]))

    if key == "spectrogram_compare":
        b = d.get("original_audio")
        candidate_audio = _candidate_audio(result)
        if candidate_audio is not None and b is None:
            b = _audio_from_result(result, "original")
        a = (
            candidate_audio
            if candidate_audio is not None
            else d.get("enhanced_measurement_audio", d.get("enhanced_audio"))
        )
        if candidate_audio is None and all(
            k in d
            for k in (
                "plot_spec_f_hz",
                "plot_spec_original_t_s",
                "plot_spec_original_db",
                "plot_spec_enhanced_t_s",
                "plot_spec_enhanced_db",
            )
        ):
            fb = fa = d["plot_spec_f_hz"]
            tb = d["plot_spec_original_t_s"]
            sb = d["plot_spec_original_db"]
            ta = d["plot_spec_enhanced_t_s"]
            sa = d["plot_spec_enhanced_db"]
        else:
            if b is None or a is None:
                return _empty(title, "Audio diagnostics unavailable.", out)
            fb, tb, sb = _spectrogram_data(b, sr)
            fa, ta, sa = _spectrogram_data(a, sr)
        if _analysis_only(result) and candidate_audio is None:
            vmin = float(np.percentile(sb, 5))
            vmax = float(np.percentile(sb, 99))
            fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
            im = ax.imshow(
                sb,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                extent=[float(tb[0]), float(tb[-1]), float(fb[0]), float(fb[-1])],
                vmin=vmin,
                vmax=vmax,
                cmap="magma",
            )
            ax.set_ylim(0, min(7000, sr / 2))
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")
            ax.set_title("Active-Audio Spectrogram")
            fig.colorbar(im, ax=ax, label="Magnitude (dB)", shrink=0.86)
            return _save(fig, out)

        vmin = float(min(np.percentile(sb, 5), np.percentile(sa, 5)))
        vmax = float(max(np.percentile(sb, 99), np.percentile(sa, 99)))
        fig, axes = plt.subplots(
            2, 1, figsize=(12, 8), sharey=True, constrained_layout=True
        )
        im = axes[0].imshow(
            sb,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(tb[0]), float(tb[-1]), float(fb[0]), float(fb[-1])],
            vmin=vmin,
            vmax=vmax,
            cmap="magma",
        )
        axes[1].imshow(
            sa,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(ta[0]), float(ta[-1]), float(fa[0]), float(fa[-1])],
            vmin=vmin,
            vmax=vmax,
            cmap="magma",
        )
        axes[0].set_title(_source_label(result))
        axes[1].set_title(
            _comparison_label(result, candidate=candidate_audio is not None)
        )
        for ax in axes:
            ax.set_ylim(0, min(7000, sr / 2))
            ax.set_ylabel("Frequency (Hz)")
        axes[1].set_xlabel("Time (s)")
        fig.colorbar(im, ax=axes, label="Magnitude (dB)", shrink=0.86)
        fig.suptitle(title)
        _revert_plot_note(axes[1], result, candidate=candidate_audio is not None)
        return _save(fig, out)

    if key == "overall_psd":
        b = d.get("original_audio")
        candidate_audio = _candidate_audio(result)
        if candidate_audio is not None and b is None:
            b = _audio_from_result(result, "original")
        a = (
            candidate_audio
            if candidate_audio is not None
            else d.get("enhanced_measurement_audio", d.get("enhanced_audio"))
        )
        if candidate_audio is None and all(
            k in d
            for k in (
                "plot_overall_psd_f_hz",
                "plot_overall_psd_original_db",
                "plot_overall_psd_enhanced_db",
            )
        ):
            fb = fa = d["plot_overall_psd_f_hz"]
            pb_db = d["plot_overall_psd_original_db"]
            pa_db = d["plot_overall_psd_enhanced_db"]
        else:
            if b is None or a is None:
                return _empty(title, "Audio diagnostics unavailable.", out)
            n = min(8192, len(b), len(a))
            fb, pb = signal.welch(b, fs=sr, nperseg=max(256, n))
            fa, pa = signal.welch(a, fs=sr, nperseg=max(256, n))
            pb_db = 10 * np.log10(np.maximum(pb, EPS))
            pa_db = 10 * np.log10(np.maximum(pa, EPS))
        fig, ax = plt.subplots(figsize=(12, 6))
        if _analysis_only(result) and candidate_audio is None:
            ax.plot(fb, pb_db, color="#31dcc9", alpha=0.96, linewidth=0.9)
            ax.set_xlim(0, psd_upper)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("PSD (dB/Hz)")
            ax.set_title("Active-Audio Power Spectral Density")
            ax.grid(alpha=0.25)
            return _save(fig, out)
        ax.plot(fb, pb_db, label=_source_label(result), alpha=0.72, linewidth=0.75, linestyle="--")
        ax.plot(
            fa,
            pa_db,
            label=_comparison_label(result, candidate=candidate_audio is not None),
            alpha=0.96,
            linewidth=0.9,
        )
        ax.set_xlim(0, psd_upper)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB/Hz)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        _revert_plot_note(ax, result, candidate=candidate_audio is not None)
        return _save(fig, out)

    if key == "noise_psd":
        density_version = int(np.asarray(d.get("before_noise_measurement_version", [1])).reshape(-1)[0])
        noise_units = "Estimated noise PSD (dBFS/Hz)" if density_version >= 2 else "Legacy noise spectrum (dB/bin; reanalyse for PSD)"
        candidate_available = _reverted(result) and all(
            f"candidate_{name}" in d
            for name in ("noise_frequency_hz", "noise_profile_psd")
        )
        after_prefix = "candidate" if candidate_available else "after"
        fb = d.get("before_noise_frequency_hz")
        pb = d.get("before_noise_profile_psd")
        if _analysis_only(result):
            if fb is None or pb is None:
                return _empty(title, "Noise-PSD diagnostics unavailable.", out)
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(
                fb,
                10 * np.log10(np.maximum(pb, EPS)),
                color="#31dcc9",
                linewidth=0.85,
            )
            ax.set_xlim(0, psd_upper)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel(noise_units)
            ax.set_title("Active-Audio Noise Profile")
            ax.grid(alpha=0.25)
            return _save(fig, out)
        fa = d.get(f"{after_prefix}_noise_frequency_hz")
        pa = d.get(f"{after_prefix}_noise_profile_psd")
        after_version = int(np.asarray(d.get(f"{after_prefix}_noise_measurement_version", [1])).reshape(-1)[0])
        if after_version != density_version:
            return _empty(title, "Reanalyse both versions: legacy spectrum and corrected PSD are not comparable.", out)
        if any(v is None for v in (fb, pb, fa, pa)):
            return _empty(title, "Noise-PSD diagnostics unavailable.", out)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(
            fb,
            10 * np.log10(np.maximum(pb, EPS)),
            label=f"{_source_label(result)} estimate",
            alpha=0.68,
            linewidth=0.72,
            linestyle="--",
        )
        ax.plot(
            fa,
            10 * np.log10(np.maximum(pa, EPS)),
            label=f"{_comparison_label(result, candidate=candidate_available)} estimate",
            alpha=0.95,
            linewidth=0.85,
        )
        ax.set_xlim(0, psd_upper)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(noise_units)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        _revert_plot_note(ax, result, candidate=candidate_available)
        return _save(fig, out)

    if key in {"noise_floor_time", "snr_time"}:
        time_key = "noise_time_s"
        value_key = (
            "noise_floor_db" if key == "noise_floor_time" else "estimated_snr_frame_db"
        )
        tb = d.get(f"before_{time_key}")
        vb = d.get(f"before_{value_key}")
        if _analysis_only(result):
            if tb is None or vb is None:
                return _empty(title, "Time-varying noise evidence unavailable.", out)
            n_b = min(len(tb), len(vb))
            stride_b = max(1, int(np.ceil(n_b / 2600)))
            tbp = np.asarray(tb[:n_b])[::stride_b]
            vbp = np.asarray(vb[:n_b])[::stride_b]
            fig, ax = plt.subplots(figsize=(12, 6))
            _plot_trend(
                ax,
                tbp,
                vbp,
                "Active audio",
                smoothing_seconds,
                color="#31dcc9",
            )
            finite = vbp[np.isfinite(vbp)]
            if finite.size > 20:
                lo, hi = np.percentile(finite, [0.5, 99.5])
                pad = max(0.8, 0.12 * max(hi - lo, 1.0))
                ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel(
                "Estimated noise floor (dB)"
                if key == "noise_floor_time"
                else "Estimated SNR (dB)"
            )
            ax.set_title(title)
            ax.grid(alpha=0.22)
            _smoothing_note(ax, smoothing_seconds)
            return _save(fig, out)
        candidate_available = _reverted(result) and all(
            f"candidate_{name}" in d for name in (time_key, value_key)
        )
        after_prefix = "candidate" if candidate_available else "after"
        ta = d.get(f"{after_prefix}_{time_key}")
        va = d.get(f"{after_prefix}_{value_key}")
        if any(v is None for v in (tb, vb, ta, va)):
            return _empty(title, "Time-varying noise evidence unavailable.", out)
        n_b = min(len(tb), len(vb))
        n_a = min(len(ta), len(va))
        stride_b = max(1, int(np.ceil(n_b / 2600)))
        stride_a = max(1, int(np.ceil(n_a / 2600)))
        tbp = np.asarray(tb[:n_b])[::stride_b]
        vbp = np.asarray(vb[:n_b])[::stride_b]
        tap = np.asarray(ta[:n_a])[::stride_a]
        vap = np.asarray(va[:n_a])[::stride_a]
        fig, ax = plt.subplots(figsize=(12, 6))
        _plot_trend(
            ax,
            tbp,
            vbp,
            _source_label(result),
            smoothing_seconds,
            color="#2b83ba",
            linestyle="--",
        )
        _plot_trend(
            ax,
            tap,
            vap,
            _comparison_label(result, candidate=candidate_available),
            smoothing_seconds,
            color="#ff8500",
        )
        finite = (
            np.concatenate([vbp[np.isfinite(vbp)], vap[np.isfinite(vap)]])
            if (np.any(np.isfinite(vbp)) or np.any(np.isfinite(vap)))
            else np.array([])
        )
        if finite.size > 20:
            lo, hi = np.percentile(finite, [0.5, 99.5])
            pad = max(0.8, 0.12 * max(hi - lo, 1.0))
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(
            "Estimated noise floor (dB)"
            if key == "noise_floor_time"
            else "Estimated SNR (dB)"
        )
        ax.set_title(title)
        ax.grid(alpha=0.22)
        ax.legend()
        _smoothing_note(ax, smoothing_seconds)
        _revert_plot_note(ax, result, candidate=candidate_available)
        return _save(fig, out)

    if key == "band_noise_power":
        acceptance = result.get("enhancement", {}).get("acceptance", {})
        candidate_bands = (
            acceptance.get("candidate_comparison", {})
            .get("noise", {})
            .get("bandwise_noise_power", {})
        )
        candidate_available = bool(_reverted(result) and candidate_bands)
        if candidate_available:
            b = {k: v.get("before") for k, v in candidate_bands.items()}
            a = {k: v.get("after") for k, v in candidate_bands.items()}
        else:
            b = (
                result.get("analysis", {})
                .get("before", {})
                .get("bandwise_noise_power", {})
            )
            a = (
                result.get("analysis", {})
                .get("after", {})
                .get("bandwise_noise_power", {})
            )
        labels = [k for k in b if k != "300_3400" and (_analysis_only(result) or k in a)]
        if not labels:
            return _empty(title, "Bandwise noise estimates unavailable.", out)
        bv = [10 * np.log10(max(float(b[k]), EPS)) for k in labels]
        av = [10 * np.log10(max(float(a.get(k, 0)), EPS)) for k in labels]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(11, 6))
        if _analysis_only(result):
            ax.plot(
                x,
                bv,
                marker="o",
                markersize=4.2,
                color="#31dcc9",
                linewidth=1.15,
                label="Active audio",
            )
            ax.set_xticks(x, labels, rotation=18, ha="right")
            ax.set_ylabel("Estimated noise power (dB)")
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            ax.legend()
            return _save(fig, out)
        ax.plot(
            x,
            bv,
            marker="o",
            markersize=4.2,
            label=_source_label(result),
            linestyle="--",
            alpha=0.78,
        )
        ax.plot(
            x,
            av,
            marker="o",
            markersize=4.2,
            label=_comparison_label(result, candidate=candidate_available),
            alpha=0.98,
        )
        ax.set_xticks(x, labels, rotation=18, ha="right")
        ax.set_ylabel("Estimated noise power (dB)")
        if bv or av:
            lo = min(bv + av)
            hi = max(bv + av)
            pad = max(2.0, (hi - lo) * 0.18)
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        _revert_plot_note(ax, result, candidate=candidate_available)
        return _save(fig, out)

    if key == "hum_region_psd":
        b = d.get("original_audio")
        a = d.get("enhanced_measurement_audio", d.get("enhanced_audio"))
        if all(
            k in d
            for k in (
                "plot_hum_psd_f_hz",
                "plot_hum_psd_original_db",
                "plot_hum_psd_enhanced_db",
            )
        ):
            fb = fa = d["plot_hum_psd_f_hz"]
            pb_db = d["plot_hum_psd_original_db"]
            pa_db = d["plot_hum_psd_enhanced_db"]
        else:
            if b is None:
                return _empty(title, "Audio diagnostics unavailable.", out)
            a = b if a is None else a
            n = min(max(sr * 4, 8192), len(b), len(a))
            fb, pb = signal.welch(b, fs=sr, nperseg=max(512, n))
            fa, pa = signal.welch(a, fs=sr, nperseg=max(512, n))
            pb_db = 10 * np.log10(np.maximum(pb, EPS))
            pa_db = 10 * np.log10(np.maximum(pa, EPS))
        before_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
        harmonics = [
            item for item in before_hum.get("detected_harmonics", [])
            if isinstance(item, dict) and isinstance(item.get("frequency_hz"), (int, float))
        ][:4]
        if not harmonics:
            fig, ax = plt.subplots(figsize=(12, 6))
            limit = min(PSD_DISPLAY_MAX_HZ, 500.0, sr / 2.0)
            ax.plot(fb, pb_db, color="#31dcc9", label="Active audio", linewidth=1.15)
            ax.set_xlim(0, limit)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("PSD (dB/Hz)")
            ax.set_title(f"{title} · no coherent hum family detected")
            ax.grid(alpha=0.25)
            ax.legend()
            return _save(fig, out)
        fig, axes = plt.subplots(1, len(harmonics), figsize=(12, 6), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, harmonic in zip(axes, harmonics):
            center = float(harmonic["frequency_hz"])
            width = 8.0 if center < 150.0 else 12.0
            ax.plot(fb, pb_db, color="#31dcc9", label=_source_label(result), linewidth=1.15)
            if not _analysis_only(result):
                ax.plot(fa, pa_db, color="#ff9f1c", linestyle="--", label=_comparison_label(result, candidate=False), linewidth=1.15)
            ax.axvline(center, color="#dbe5f1", linestyle=":", linewidth=0.9)
            ax.set_xlim(
                max(0.0, center - width),
                min(PSD_DISPLAY_MAX_HZ, sr / 2.0, center + width),
            )
            ax.set_title(f"H{int(harmonic.get('harmonic_index', 1))} · {center:.2f} Hz")
            ax.set_xlabel("Frequency (Hz)")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("PSD (dB/Hz)")
        axes[0].legend(loc="best")
        fig.suptitle(title)
        return _save(fig, out)

    if key in {"hum_harmonic_power", "hum_attenuation"}:
        hs = result.get("comparison", {}).get("hum", {}).get("harmonics", [])
        if not hs and key == "hum_harmonic_power":
            before_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
            after_hum = result.get("analysis", {}).get("after", {}).get("hum", {}) or {}
            after_by_index = {
                int(item.get("harmonic_index", 0)): item
                for item in after_hum.get("detected_harmonics", [])
                if isinstance(item, dict)
            }
            hs = [
                {
                    "harmonic_index": item.get("harmonic_index"),
                    "frequency_hz": item.get("frequency_hz"),
                    "before_power_db": item.get("tone_power_dbfs", item.get("power_db")),
                    "after_power_db": after_by_index.get(
                        int(item.get("harmonic_index", 0)), {}
                    ).get("tone_power_dbfs"),
                }
                for item in before_hum.get("detected_harmonics", [])
                if isinstance(item, dict)
            ]
        if not hs:
            return _empty(
                title, "No supported hum harmonics were removed in this run.", out
            )
        labels = [
            f"H{h.get('harmonic_index')}\n{float(h.get('frequency_hz', 0)):.1f} Hz"
            for h in hs
        ]
        x = np.arange(len(hs))
        fig, ax = plt.subplots(figsize=(11.5, 6))
        if key == "hum_harmonic_power":
            w = 0.38
            ax.bar(
                x - w / 2,
                [float(h.get("before_power_db", 0)) for h in hs],
                w,
                label=_source_label(result),
                color="#31dcc9",
            )
            after_values = [h.get("after_power_db") for h in hs]
            if any(isinstance(value, (int, float)) for value in after_values):
                ax.bar(
                    x + w / 2,
                    [float(value) if isinstance(value, (int, float)) else np.nan for value in after_values],
                    w,
                    label=_comparison_label(result, candidate=False),
                    color="#ff9f1c",
                )
            ax.set_ylabel("Integrated tonal level (dBFS)")
            ax.legend()
        else:
            changes = [float(h.get("attenuation_db", 0)) for h in hs]
            ax.bar(x, changes, color=["#35d07f" if value >= 0 else "#ff5d73" for value in changes])
            ax.axhline(0.0, color="#dbe5f1", linewidth=0.8)
            ax.set_ylabel("Reduction (dB; positive is improvement)")
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        return _save(fig, out)

    if key == "hum_frequency_time":
        before_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
        after_hum = result.get("analysis", {}).get("after", {}).get("hum", {}) or {}
        fig, ax = plt.subplots(figsize=(12, 6))
        plotted = False
        for hum_data, name, color, style in (
            (before_hum, _source_label(result), "#31dcc9", "-"),
            (after_hum, _comparison_label(result, candidate=False), "#ff9f1c", "--"),
        ):
            if hum_data is after_hum and _analysis_only(result):
                continue
            track = hum_data.get("stationarity", {}) or {}
            t = np.asarray(track.get("time_s", []), dtype=float)
            relative = np.asarray(track.get("hum_to_active_speech_ratio_db", []), dtype=float)
            ylabel = "Hum / active speech (dB)"
            if not relative.size or not np.any(np.isfinite(relative)):
                relative = np.asarray(track.get("tone_level_dbfs", []), dtype=float)
                ylabel = "Tracked harmonic level (dBFS)"
            count = min(t.size, relative.size)
            if count:
                ax.plot(t[:count], relative[:count], color=color, linestyle=style, linewidth=1.3, label=name)
                plotted = True
        if not plotted:
            plt.close(fig)
            return _empty(title, "No blockwise hum-level track is available.", out)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        return _save(fig, out)

    if key == "_legacy_hum_frequency_time":
        t = d.get("hum_track_time_s")
        analysis_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
        stationarity = analysis_hum.get("stationarity", {}) or {}
        if t is None and stationarity.get("time_s"):
            t = np.asarray(stationarity.get("time_s"), dtype=float)
            tracked = np.asarray(stationarity.get("frequency_hz"), dtype=float)
            present = np.asarray(stationarity.get("present", []), dtype=bool)
            nominal = float(analysis_hum.get("family_hz") or 0.0)
            fig, ax = plt.subplots(figsize=(12, 6))
            if tracked.size:
                ax.plot(t[: tracked.size], tracked, color="#31dcc9", linewidth=1.15, label="Tracked fundamental")
                if present.size == tracked.size and np.any(~present):
                    ax.scatter(t[~present], tracked[~present], s=16, color="#ff9f1c", label="Below prominence criterion")
            if nominal:
                ax.axhline(nominal, color="#aab8ca", linestyle="--", linewidth=1.0, label=f"Nominal {nominal:.0f} Hz")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")
            ax.set_title(title)
            ax.grid(alpha=0.25)
            ax.legend()
            return _save(fig, out)
        if t is None:
            return _empty(title, "No supported hum-family frequency track is available.", out)
        keys = sorted(
            [k for k in d if k.startswith("hum_h") and k.endswith("_frequency_hz")]
        )
        if not keys:
            return _empty(title, "No tracked harmonic frequencies are available.", out)
        fig, ax = plt.subplots(figsize=(12, 6))
        for k in keys:
            _plot_trend(
                ax,
                t[: len(d[k])],
                d[k],
                k.replace("hum_", "").replace("_frequency_hz", ""),
                smoothing_seconds,
            )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Tracked frequency (Hz)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(ncol=3)
        _smoothing_note(ax, smoothing_seconds)
        return _save(fig, out)

    if key == "hum_stationarity":
        before_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
        after_hum = result.get("analysis", {}).get("after", {}).get("hum", {}) or {}
        fig, ax = plt.subplots(figsize=(12, 6))
        plotted = False
        for hum_data, name, color, offset in (
            (before_hum, _source_label(result), "#31dcc9", 0.03),
            (after_hum, _comparison_label(result, candidate=False), "#ff9f1c", -0.03),
        ):
            if hum_data is after_hum and _analysis_only(result):
                continue
            track = hum_data.get("stationarity", {}) or {}
            t = np.asarray(track.get("time_s", []), dtype=float)
            present = np.asarray(track.get("present", []), dtype=bool)
            count = min(t.size, present.size)
            if count:
                occupancy = 100.0 * float(np.mean(present[:count]))
                ax.step(t[:count], present[:count].astype(float) + offset, where="mid", color=color, linewidth=1.5, label=f"{name} · {occupancy:.1f}%")
                plotted = True
        if not plotted:
            plt.close(fig)
            return _empty(title, "No blockwise hum-occupancy track is available.", out)
        ax.set_ylim(-0.12, 1.15)
        ax.set_yticks([0, 1], ["Not detected", "Detected"])
        ax.set_xlabel("Time (s)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.legend()
        return _save(fig, out)

    if key == "_legacy_hum_stationarity":
        before_hum = result.get("analysis", {}).get("before", {}).get("hum", {}) or {}
        after_hum = result.get("analysis", {}).get("after", {}).get("hum", {}) or {}
        before_track = before_hum.get("stationarity", {}) or {}
        after_track = after_hum.get("stationarity", {}) or {}
        if not before_track.get("time_s"):
            return _empty(title, "No block-wise hum stationarity measurements are available.", out)
        fig, ax = plt.subplots(figsize=(12, 6))
        for track, name, color, style in (
            (before_track, _source_label(result), "#31dcc9", "-"),
            (after_track, _comparison_label(result, candidate=False), "#ff9f1c", "--"),
        ):
            if track is after_track and _analysis_only(result):
                continue
            t = np.asarray(track.get("time_s", []), dtype=float)
            prominence = np.asarray(track.get("prominence_db", []), dtype=float)
            if t.size and prominence.size:
                count = min(t.size, prominence.size)
                ax.plot(t[:count], prominence[:count], color=color, linestyle=style, linewidth=1.15, label=f"{name} prominence")
        threshold = float(before_hum.get("prominence_threshold_db", 8.0) or 8.0)
        ax.axhline(threshold, color="#aab8ca", linestyle=":", linewidth=1.0, label=f"Detection criterion {threshold:.1f} dB")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Fundamental prominence above local PSD floor (dB)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        return _save(fig, out)

    if key == "hum_low_frequency_spectrogram":
        if all(
            name in d
            for name in (
                "plot_spec_f_hz",
                "plot_spec_original_t_s",
                "plot_spec_original_db",
            )
        ):
            frequencies = np.asarray(d["plot_spec_f_hz"], dtype=float)
            original_t = np.asarray(d["plot_spec_original_t_s"], dtype=float)
            original_db = np.asarray(d["plot_spec_original_db"], dtype=float)
            processed_t = np.asarray(d.get("plot_spec_enhanced_t_s", original_t), dtype=float)
            processed_db = np.asarray(d.get("plot_spec_enhanced_db", original_db), dtype=float)
        else:
            original = d.get("original_audio")
            processed = d.get("enhanced_measurement_audio", d.get("enhanced_audio"))
            if original is None:
                return _empty(title, "Audio diagnostics unavailable.", out)
            frequencies, original_t, original_db = _spectrogram_data(original, sr)
            _, processed_t, processed_db = _spectrogram_data(
                original if processed is None else processed, sr
            )
        mask = frequencies <= min(500.0, sr / 2.0)
        if np.count_nonzero(mask) < 2:
            return _empty(title, "The recording has insufficient low-frequency bins.", out)
        panels = 1 if _analysis_only(result) else 2
        fig, axes = plt.subplots(1, panels, figsize=(12, 6), sharey=True, constrained_layout=True)
        axes = np.atleast_1d(axes)
        datasets = [(original_t, original_db, _source_label(result))]
        if panels == 2:
            datasets.append((processed_t, processed_db, _comparison_label(result, candidate=False)))
        low = min(float(np.nanpercentile(values[mask], 5.0)) for _, values, _ in datasets)
        high = max(float(np.nanpercentile(values[mask], 99.0)) for _, values, _ in datasets)
        image = None
        for ax, (times, values, name) in zip(axes, datasets):
            image = ax.imshow(
                values[mask], origin="lower", aspect="auto", interpolation="nearest",
                extent=[float(times[0]), float(times[-1]), float(frequencies[mask][0]), float(frequencies[mask][-1])],
                vmin=low, vmax=high, cmap="magma",
            )
            ax.set_title(name)
            ax.set_xlabel("Time (s)")
        axes[0].set_ylabel("Frequency (Hz)")
        if image is not None:
            fig.colorbar(image, ax=list(axes), label="Magnitude (dB)")
        fig.suptitle(title)
        return _save(fig, out)

    if key in {"nisqa_compare", "dnsmos_compare"}:
        group = "nisqa" if key == "nisqa_compare" else "dnsmos"
        b, a = _quality_group(result, group)
        if not b or (not a and not _analysis_only(result)):
            return _empty(
                title,
                _quality_unavailable_message(result, group),
                out,
            )
        if _analysis_only(result):
            labels = list(b)
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(11, 6))
            ax.bar(x, [b[k] for k in labels], color="#31dcc9", width=0.62)
            ax.set_xticks(
                x,
                [k.replace("mos_", "").replace("_", " ").title() for k in labels],
                rotation=18,
                ha="right",
            )
            ax.set_ylabel("Predicted score")
            ax.set_title(f"Active-Audio {group.upper()} Scores")
            ax.grid(axis="y", alpha=0.25)
            return _save(fig, out)

        labels = [k for k in b if k in a]
        x = np.arange(len(labels))
        w = 0.38
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.bar(x - w / 2, [b[k] for k in labels], w, label=_source_label(result))
        ax.bar(
            x + w / 2,
            [a[k] for k in labels],
            w,
            label=_comparison_label(result, candidate=_reverted(result)),
        )
        ax.set_xticks(
            x,
            [k.replace("mos_", "").replace("_", " ").title() for k in labels],
            rotation=18,
            ha="right",
        )
        ax.set_ylabel("Predicted score")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        _revert_plot_note(ax, result, candidate=_reverted(result))
        return _save(fig, out)

    if key == "clipping_waveform":
        x = d.get("fault_before_clipping_waveform")
        m = d.get("fault_before_clipping_mask")
        if x is None or m is None:
            return _empty(title, "Clipping diagnostics unavailable.", out)
        clip = result.get("fault_evidence", {}).get("before", {}).get("clipping", {})
        clip_sr = int(clip.get("sample_rate") or sr)
        xx, stride = _downsample(x, 80000)
        mm = np.asarray(m)[::stride]
        stored_time = d.get("fault_before_clipping_time_s")
        t = (
            np.asarray(stored_time)[::stride][: len(xx)]
            if stored_time is not None
            else np.arange(xx.size) * stride / clip_sr
        )
        # Diagnostics can be compacted from independently sized waveform and
        # mask tracks. A visualization must never abort a completed analysis.
        common = min(len(xx), len(mm), len(t))
        if common <= 0:
            return _empty(title, "Clipping diagnostics unavailable.", out)
        xx = np.asarray(xx)[:common]
        mm = np.asarray(mm)[:common]
        t = np.asarray(t)[:common]
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(t, xx, linewidth=0.7, label="Waveform")
        idx = np.where(mm > 0.5)[0]
        if idx.size:
            ax.scatter(
                t[idx], xx[idx], s=5, label="Detected clipped samples", alpha=0.72
            )
        pt = clip.get("positive_threshold")
        nt = clip.get("negative_threshold")
        if isinstance(pt, (int, float)):
            ax.axhline(pt, linestyle="--", alpha=0.6, label="Positive threshold")
        if isinstance(nt, (int, float)):
            ax.axhline(nt, linestyle="--", alpha=0.6, label="Negative threshold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend()
        return _save(fig, out)

    if key == "clipping_threshold_overlay":
        x = d.get("fault_before_clipping_waveform")
        m = d.get("fault_before_clipping_mask")
        clip = result.get("fault_evidence", {}).get("before", {}).get("clipping", {})
        clip_sr = int(clip.get("sample_rate") or sr)
        if x is None or m is None:
            return _empty(title, "Clipping diagnostics unavailable.", out)
        waveform = np.asarray(x)
        mask = np.asarray(m) > 0.5
        stored_time = d.get("fault_before_clipping_time_s")
        time_values = (
            np.asarray(stored_time)
            if stored_time is not None
            else np.arange(waveform.size) / clip_sr
        )
        common = min(waveform.size, mask.size, time_values.size)
        if common <= 0:
            return _empty(title, "Clipping diagnostics unavailable.", out)
        waveform = waveform[:common]
        mask = mask[:common]
        time_values = time_values[:common]
        idx = np.where(mask)[0]
        if idx.size:
            center = int(idx[len(idx) // 2])
            radius = max(int(0.075 * clip_sr), 512)
            a = max(0, center - radius)
            b = min(common, center + radius)
        else:
            a = 0
            b = min(common, max(int(0.3 * clip_sr), 2048))
        xx = waveform[a:b]
        tt = time_values[a:b]
        fig, ax = plt.subplots(figsize=(12, 5.8))
        ax.plot(tt, xx, linewidth=0.65, label="Waveform", alpha=0.85)
        pt = clip.get("positive_threshold")
        nt = clip.get("negative_threshold")
        if isinstance(pt, (int, float)):
            ax.axhline(
                float(pt), linestyle="--", label=f"Positive threshold {float(pt):.4f}"
            )
        if isinstance(nt, (int, float)):
            ax.axhline(
                float(nt), linestyle="--", label=f"Negative threshold {float(nt):.4f}"
            )
        local = mask[a:b]
        if np.any(local):
            ax.scatter(
                tt[local], xx[local], s=8, label="Detected plateau samples", alpha=0.75
            )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        return _save(fig, out)

    if key == "clipping_ratio_time":
        t = d.get("fault_before_clipping_frame_time_s")
        v = d.get("fault_before_clipping_frame_ratio")
        if t is None or v is None:
            return _empty(title, "Clipping frame diagnostics unavailable.", out)
        fig, ax = plt.subplots(figsize=(12, 5.8))
        _plot_trend(
            ax, t[: len(v)], 100 * np.asarray(v), "Clipping ratio", smoothing_seconds
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Clipped samples per frame (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        _smoothing_note(ax, smoothing_seconds)
        return _save(fig, out)

    if key == "clipping_run_hist":
        v = d.get("fault_before_clipping_run_ms")
        if v is None or not len(v):
            return _empty(
                title, "No accepted clipping plateau events were detected.", out
            )
        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        ax.hist(v, bins=min(30, max(5, int(np.sqrt(len(v))))))
        ax.set_xlabel("Event duration (ms)")
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        return _save(fig, out)

    if key == "bandwidth_psd":
        f = d.get("fault_before_bandwidth_frequency_hz")
        p = d.get("fault_before_bandwidth_psd_smooth_db")
        info = (
            result.get("fault_evidence", {}).get("before", {}).get("band_limited", {})
        )
        if f is None or p is None:
            return _empty(title, "Bandwidth diagnostics unavailable.", out)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(f[: len(p)], p, label="Smoothed PSD", linewidth=0.78)
        for name, label in (
            ("estimated_lower_cutoff_hz", "Lower cutoff"),
            ("estimated_upper_cutoff_hz", "Upper cutoff"),
        ):
            val = info.get(name)
            if isinstance(val, (int, float)):
                ax.axvline(val, linestyle="--", label=f"{label}: {val:.0f} Hz")
        ax.set_xlim(0, min(PSD_DISPLAY_MAX_HZ, float(f[-1])))
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB/Hz)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        return _save(fig, out)

    if key == "band_energy":
        info = (
            result.get("fault_evidence", {}).get("before", {}).get("band_limited", {})
        )
        labels = ["Low <300", "Speech 300–3400", "High >3400"]
        vals = [
            100 * float(info.get("low_frequency_energy_ratio", 0)),
            100 * float(info.get("speech_band_energy_ratio", 0)),
            100 * float(info.get("high_frequency_energy_ratio", 0)),
        ]
        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        ax.bar(labels, vals)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of 80–7000 Hz energy (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        return _save(fig, out)

    if key == "bandwidth_rolloff":
        f = d.get("fault_before_bandwidth_frequency_hz")
        p = d.get("fault_before_bandwidth_psd_smooth_db")
        info = (
            result.get("fault_evidence", {}).get("before", {}).get("band_limited", {})
        )
        upper = info.get("estimated_upper_cutoff_hz")
        if f is None or p is None or not isinstance(upper, (int, float)):
            return _empty(title, "A supported upper band edge was not available.", out)
        hi = min(PSD_DISPLAY_MAX_HZ, float(f[-1]), float(upper) + 1000.0)
        lo = max(0.0, float(upper) - 800.0)
        if lo >= hi:
            lo = max(0.0, hi - 1800.0)
        m = (f >= lo) & (f <= hi)
        fig, ax = plt.subplots(figsize=(11.5, 6))
        ax.plot(f[m], p[m], label="Smoothed PSD", linewidth=0.78)
        ax.axvline(
            float(upper), linestyle="--", label=f"Upper cutoff {float(upper):.0f} Hz"
        )
        att = info.get("band_edge_attenuation_db")
        slope = info.get("upper_rolloff_db_per_khz")
        text = []
        if isinstance(att, (int, float)):
            text.append(f"Edge attenuation: {float(att):.1f} dB")
        if isinstance(slope, (int, float)):
            text.append(f"Local slope: {float(slope):.1f} dB/kHz")
        if text:
            ax.text(0.02, 0.04, "\n".join(text), transform=ax.transAxes, va="bottom")
        ax.set_xlim(lo, hi)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB/Hz)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        return _save(fig, out)

    if key == "bandwidth_spectrogram":
        x = d.get("original_audio")
        info = (
            result.get("fault_evidence", {}).get("before", {}).get("band_limited", {})
        )
        if all(
            k in d
            for k in (
                "plot_spec_f_hz",
                "plot_spec_original_t_s",
                "plot_spec_original_db",
            )
        ):
            f = d["plot_spec_f_hz"]
            t = d["plot_spec_original_t_s"]
            s = d["plot_spec_original_db"]
        else:
            if x is None:
                return _empty(title, "Audio diagnostics unavailable.", out)
            f, t, s = _spectrogram_data(x, sr)
        fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
        im = ax.imshow(
            s,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(t[0]), float(t[-1]), float(f[0]), float(f[-1])],
            cmap="magma",
        )
        ax.set_ylim(0, min(7000, sr / 2))
        lower = info.get("estimated_lower_cutoff_hz")
        upper = info.get("estimated_upper_cutoff_hz")
        if isinstance(lower, (int, float)):
            ax.axhline(float(lower), linestyle="--", label="Lower cutoff")
        if isinstance(upper, (int, float)):
            ax.axhline(float(upper), linestyle="--", label="Upper cutoff")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Magnitude (dB)")
        ax.legend()
        return _save(fig, out)

    if key in {"fading_envelope", "fading_gain"}:
        t = d.get("fault_before_fading_time_s")
        if t is None:
            return _empty(title, "Fading diagnostics unavailable.", out)
        fig, ax = plt.subplots(figsize=(12, 6))
        if key == "fading_envelope":
            r = d.get("fault_before_fading_rms_dbfs")
            b = d.get("fault_before_fading_baseline_dbfs")
            n = min(len(t), len(r), len(b))
            stride = max(1, int(np.ceil(n / 2600)))
            tp = np.asarray(t[:n])[::stride]
            rp = np.asarray(r[:n])[::stride]
            bp = np.asarray(b[:n])[::stride]
            _plot_trend(ax, tp, rp, "Frame RMS", smoothing_seconds)
            _plot_trend(ax, tp, bp, "Local baseline", smoothing_seconds)
            mask = d.get("fault_before_fading_dropout_mask")
            if mask is not None and len(mask):
                mp = np.asarray(mask[:n])[::stride] > 0.5
                ax.fill_between(
                    tp,
                    np.nanmin(rp) - 3,
                    np.nanmax(rp) + 3,
                    where=mp,
                    alpha=0.12,
                    label="Dropout",
                )
            ax.set_ylabel("Level (dBFS)")
            ax.legend()
        else:
            g = d.get("fault_before_fading_gain_deviation_db")
            n = min(len(t), len(g))
            stride = max(1, int(np.ceil(n / 2600)))
            tp = np.asarray(t[:n])[::stride]
            gp = np.asarray(g[:n])[::stride]
            _plot_trend(ax, tp, gp, "Gain deviation", smoothing_seconds)
            threshold = float(
                result.get("fault_evidence", {})
                .get("before", {})
                .get("fading", {})
                .get("dropout_threshold_db", -10.0)
            )
            ax.axhline(threshold, linestyle="--", alpha=0.65, label="Dropout threshold")
            ax.set_ylabel("Gain deviation (dB)")
            ax.legend()
        ax.set_xlabel("Time (s)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        _smoothing_note(ax, smoothing_seconds)
        return _save(fig, out)

    if key == "fading_dropout_timeline":
        starts = d.get("fault_before_fading_dropout_start_s")
        ends = d.get("fault_before_fading_dropout_end_s")
        depths = d.get("fault_before_fading_dropout_depths_db")
        if starts is None or ends is None or not len(starts):
            return _empty(title, "No supported dropout events were detected.", out)
        fig, ax = plt.subplots(figsize=(12, 4.8))
        n = min(
            len(starts), len(ends), len(depths) if depths is not None else len(starts)
        )
        for i in range(n):
            depth = float(depths[i]) if depths is not None else 1.0
            ax.broken_barh(
                [(float(starts[i]), max(1e-4, float(ends[i] - starts[i])))],
                (0.25, 0.5),
                alpha=min(0.9, 0.35 + depth / 30.0),
            )
        duration = float(
            result.get("audio", {})
            .get("original", {})
            .get("duration_seconds", float(np.max(ends)))
        )
        ax.set_xlim(0, max(duration, float(np.max(ends))))
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("Time (s)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        return _save(fig, out)

    if key == "fading_dropouts":
        dur = d.get("fault_before_fading_dropout_durations_s")
        dep = d.get("fault_before_fading_dropout_depths_db")
        if dur is None or dep is None or not len(dur):
            return _empty(
                title, "No dropout events exceeded the evidence threshold.", out
            )
        n = min(len(dur), len(dep))
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(1000 * np.asarray(dur[:n]), dep[:n])
        ax.set_xlabel("Dropout duration (ms)")
        ax.set_ylabel("Dropout depth (dB)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        return _save(fig, out)

    if key in {"drift_frequency", "drift_deviation", "drift_rate"}:
        info = (
            result.get("fault_evidence", {})
            .get("before", {})
            .get("frequency_drift", {})
        )
        t = d.get("fault_before_drift_time_s")
        var = {
            "drift_frequency": "fault_before_drift_frequency_hz",
            "drift_deviation": "fault_before_drift_deviation_hz",
            "drift_rate": "fault_before_drift_rate_hz_per_s_track",
        }[key]
        v = d.get(var)
        if t is None or v is None or not info.get("available"):
            return _empty(
                title, str(info.get("reason", "No frequency track is available.")), out
            )
        mode = str(info.get("mode", "stable_anchor"))
        fig, ax = plt.subplots(figsize=(12, 6))
        _plot_trend(
            ax,
            t[: len(v)],
            v,
            "Tracked evidence",
            smoothing_seconds,
        )
        if key == "drift_frequency":
            ylabel = "Frequency (Hz)"
            suffix = (
                " (speech-only F0 fallback)" if mode == "speech_only_fallback" else ""
            )
        elif key == "drift_deviation":
            ylabel = "Deviation (Hz)"
            suffix = ""
        else:
            ylabel = "Rate (Hz/s)"
            suffix = ""
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title + suffix)
        ax.grid(alpha=0.25)
        ax.legend()
        _smoothing_note(ax, smoothing_seconds)
        if mode == "speech_only_fallback":
            ax.text(
                0.01,
                0.02,
                "Conditional speech-only evidence. Natural pitch/formant movement can dominate this track.",
                transform=ax.transAxes,
                fontsize=9,
            )
        return _save(fig, out)

    if key == "drift_spectrogram_ridge":
        x = d.get("original_audio")
        ttrack = d.get("fault_before_drift_time_s")
        ftrack = d.get("fault_before_drift_frequency_hz")
        info = (
            result.get("fault_evidence", {})
            .get("before", {})
            .get("frequency_drift", {})
        )
        if ttrack is None or ftrack is None or not info.get("available"):
            return _empty(
                title,
                str(
                    info.get(
                        "reason", "No supported frequency trajectory is available."
                    )
                ),
                out,
            )
        if all(
            k in d
            for k in (
                "plot_spec_f_hz",
                "plot_spec_original_t_s",
                "plot_spec_original_db",
            )
        ):
            f = d["plot_spec_f_hz"]
            t = d["plot_spec_original_t_s"]
            s = d["plot_spec_original_db"]
        else:
            if x is None:
                return _empty(title, "Audio diagnostics unavailable.", out)
            f, t, s = _spectrogram_data(x, sr)
        fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
        im = ax.imshow(
            s,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[float(t[0]), float(t[-1]), float(f[0]), float(f[-1])],
            cmap="magma",
        )
        ax.plot(
            ttrack[: len(ftrack)],
            ftrack,
            linewidth=0.9,
            label="Tracked ridge",
            alpha=0.95,
        )
        mode = str(info.get("mode", "stable_anchor"))
        ylim = 500 if mode == "speech_only_fallback" else min(4000, sr / 2)
        ax.set_ylim(0, ylim)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(
            title
            + (" (speech-only F0 fallback)" if mode == "speech_only_fallback" else "")
        )
        ax.legend()
        fig.colorbar(im, ax=ax, label="Magnitude (dB)")
        return _save(fig, out)

    raise RuntimeError(f"Plot registered but not implemented: {key}")


def prepare_plot_diagnostics(
    diagnostics: dict[str, np.ndarray], sample_rate: int
) -> None:
    """Precompute expensive plot-only transforms during analysis.

    This keeps plot selection in the GUI limited to creating lightweight Matplotlib
    artists from already-computed arrays. No DSP or enhancement is repeated when a
    user opens a plot.
    """
    sr = int(sample_rate)
    original = diagnostics.get("original_audio")
    enhanced = diagnostics.get(
        "enhanced_measurement_audio", diagnostics.get("enhanced_audio")
    )
    if original is None or enhanced is None:
        return
    f, to, so = _spectrogram_data(original, sr, max_columns=900)
    _, te, se = _spectrogram_data(enhanced, sr, max_columns=900)
    diagnostics["plot_spec_f_hz"] = np.asarray(f, dtype=np.float32)
    diagnostics["plot_spec_original_t_s"] = np.asarray(to, dtype=np.float32)
    diagnostics["plot_spec_original_db"] = np.asarray(so, dtype=np.float32)
    diagnostics["plot_spec_enhanced_t_s"] = np.asarray(te, dtype=np.float32)
    diagnostics["plot_spec_enhanced_db"] = np.asarray(se, dtype=np.float32)

    n = min(8192, len(original), len(enhanced))
    fo, po = signal.welch(original, fs=sr, nperseg=max(256, n))
    _, pe = signal.welch(enhanced, fs=sr, nperseg=max(256, n))
    diagnostics["plot_overall_psd_f_hz"] = np.asarray(fo, dtype=np.float32)
    diagnostics["plot_overall_psd_original_db"] = np.asarray(
        10 * np.log10(np.maximum(po, EPS)), dtype=np.float32
    )
    diagnostics["plot_overall_psd_enhanced_db"] = np.asarray(
        10 * np.log10(np.maximum(pe, EPS)), dtype=np.float32
    )

    hn = min(max(sr * 4, 8192), len(original), len(enhanced))
    hf, hpo = signal.welch(original, fs=sr, nperseg=max(512, hn))
    _, hpe = signal.welch(enhanced, fs=sr, nperseg=max(512, hn))
    diagnostics["plot_hum_psd_f_hz"] = np.asarray(hf, dtype=np.float32)
    diagnostics["plot_hum_psd_original_db"] = np.asarray(
        10 * np.log10(np.maximum(hpo, EPS)), dtype=np.float32
    )
    diagnostics["plot_hum_psd_enhanced_db"] = np.asarray(
        10 * np.log10(np.maximum(hpe, EPS)), dtype=np.float32
    )


def build_figure(
    result: dict[str, Any],
    key: str,
    diagnostics: dict[str, np.ndarray] | None = None,
    smoothing_seconds: float = 10.0,
) -> plt.Figure:
    """Return a live Matplotlib Figure for embedding in the Qt GUI."""
    figure = generate_plot(
        result,
        key,
        None,
        diagnostics=diagnostics,
        smoothing_seconds=smoothing_seconds,
    )
    if not isinstance(figure, plt.Figure):
        raise RuntimeError(f"Interactive plot did not produce a Figure: {key}")
    return figure


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Generate an AeroCom evidence plot from a saved result JSON."
    )
    parser.add_argument("result_json", type=Path)
    parser.add_argument("plot_key", choices=sorted(PLOTS))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--smoothing-seconds",
        type=float,
        default=10.0,
        help="Display-only averaging window for time-series plots (default: 10).",
    )
    args = parser.parse_args()
    result = json.loads(args.result_json.read_text(encoding="utf-8"))
    out_dir = args.out_dir or args.result_json.parent.parent / "plots"
    path = generate_plot(
        result, args.plot_key, out_dir, smoothing_seconds=args.smoothing_seconds
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

