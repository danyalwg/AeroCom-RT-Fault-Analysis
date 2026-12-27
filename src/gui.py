from __future__ import annotations

import importlib.util
import math
import os
import re
import time
from io import BytesIO
from collections import defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QFontDatabase,
    QPalette,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QLayout,
    QListWidget,
    QMainWindow,
    QMenu,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
except ImportError:  # pragma: no cover - depends on local Qt multimedia availability.
    QAudioOutput = None
    QMediaPlayer = None


def _ui_font_family() -> str:
    """Return a readable UI font, including under Qt's Windows offscreen plugin."""

    preferred = ("Segoe UI", "Tahoma", "Arial")
    available = set(QFontDatabase.families())
    for family in preferred:
        if family in available:
            return family
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in ("segoeui.ttf", "tahoma.ttf", "arial.ttf"):
        font_path = fonts_dir / filename
        if not font_path.is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id < 0:
            continue
        loaded = QFontDatabase.applicationFontFamilies(font_id)
        if loaded:
            return loaded[0]
    return QFont().defaultFamily()

from src import result_presentation as presentation
from src.config import CLASS_LABELS, load_config
from src.fault_studio import available_faults
from src.evidence_compare import (
    SECTIONS,
    EvidenceSection,
    build_evidence_sections,
    compare_evidence_sections,
    list_saved_evidence_runs,
    load_saved_evidence_run,
)
from src.pcm_player import PCMComparisonPlayer
from src.audio_session import enhancement_output_is_usable
from src.audio_labels import result_comparison_labels, variant_display_label
from src.display_preferences import DisplayPreferences, DisplayPreferencesPage, metric_key
from src.metric_catalog import MetricInfo, metric_info


def analysis_finding_state(
    burden: float,
    detected_faults: list[str],
    strongest_class: str,
    has_evidence: bool,
) -> tuple[str, str, str]:
    """Return the high-level finding copy and semantic color state."""

    if not has_evidence:
        return (
            "Result unavailable",
            "The recording did not contain enough analyzable active audio to calculate fault severity.",
            "neutral",
        )
    if detected_faults and burden >= 0.85:
        headline = (
            f"Severe {detected_faults[0]} detected"
            if len(detected_faults) == 1
            else "Severe faults detected"
        )
        return headline, "Strong fault evidence affects a substantial share of the analyzed recording.", "fault"
    if len(detected_faults) == 1:
        return f"{detected_faults[0]} detected", "One fault class passed the reporting rules.", "fault"
    if detected_faults:
        return (
            f"{len(detected_faults)} faults detected",
            "Several independent fault classes passed their reporting rules.",
            "fault",
        )
    if burden >= 0.45:
        evidence_name = strongest_class if strongest_class.lower() != "healthy" else "Fault evidence"
        return (
            "Review recommended",
            f"{evidence_name} is close to the reporting threshold and should be reviewed.",
            "watch",
        )
    if burden >= 0.25:
        return (
            "No fault reported",
            "Some fault-like evidence is present, but none passes the reporting rules.",
            "watch",
        )
    return "No fault reported", "Fault evidence is minimal across the analyzed recording.", "good"


def analysis_comparison_state(
    burden_a: float,
    burden_b: float,
    detected_a: list[str],
    detected_b: list[str],
) -> tuple[str, str, str]:
    """Return the high-level A/B finding copy and semantic color state."""

    delta = burden_b - burden_a
    removed_faults = set(detected_a) - set(detected_b)
    added_faults = set(detected_b) - set(detected_a)
    if removed_faults and added_faults:
        return (
            "Mixed changes",
            "Some reported faults cleared while different faults appeared in the comparison.",
            "watch",
        )
    if detected_a and not detected_b:
        return (
            "Faults cleared",
            "The comparison moved below the reporting rules for every previously reported fault.",
            "good",
        )
    if delta < -0.02:
        return "Fault severity reduced", f"Overall fault evidence decreased by {abs(delta) * 100:.1f} points.", "good"
    if delta > 0.02:
        return "Fault severity increased", f"Overall fault evidence increased by {delta * 100:.1f} points.", "fault"
    return (
        "Condition unchanged",
        "The measured difference is too small to indicate a meaningful overall change.",
        "watch",
    )


class ClickableFrame(QFrame):
    clicked = Signal()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def _formula_pixmap(formula: str) -> QPixmap:
    """Render compact offline mathematical notation for metric help."""

    try:
        from matplotlib import rc_context
        from matplotlib.mathtext import math_to_image

        target = BytesIO()
        with rc_context({"figure.facecolor": "#07101a", "savefig.facecolor": "#07101a"}):
            math_to_image(f"${formula}$", target, format="png", dpi=180, color="#f4f8ff")
        pixmap = QPixmap()
        pixmap.loadFromData(target.getvalue(), "PNG")
        return pixmap
    except Exception:
        return QPixmap()


_DISPLAY_NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_DISPLAY_UNITS = (
    "dB re FS^2/Hz",
    "dB re FS²/Hz",
    "dBFS/Hz",
    "dBFS",
    "dB/Hz",
    "dB/s",
    "dB",
    "Hz/s",
    "mHz",
    "kHz",
    "Hz",
    "ms",
    "MOS",
    "pp",
    "%",
    "s",
)


def _display_value_math(value: str) -> tuple[str, float | None, str]:
    """Convert a displayed metric value into compact MathText and numeric parts."""

    text = str(value or "").strip().replace("−", "-")
    match = _DISPLAY_NUMBER.search(text)
    if match is None:
        safe = re.sub(r"[^A-Za-z0-9 .+\-/]", "", text).strip() or "unavailable"
        safe_math = safe.replace(" ", r"\,")
        return rf"\mathrm{{{safe_math}}}", None, ""
    number_text = match.group(0).replace(",", "")
    try:
        number = float(number_text)
    except ValueError:
        number = None
    suffix = text[match.end():].strip()
    unit = next(
        (
            candidate
            for candidate in _DISPLAY_UNITS
            if suffix.lower().startswith(candidate.lower())
            and (
                len(suffix) == len(candidate)
                or not suffix[len(candidate):len(candidate) + 1].isalnum()
            )
        ),
        "",
    )
    unit_math = unit
    unit_math = unit_math.replace("²", "^2").replace("%", r"\%").replace("µ", r"\mu ")
    unit_math = unit_math.replace("^2", "^{2}")
    unit_math = re.sub(r"\s+", r"\\,", unit_math)
    unit_math = re.sub(r"[^A-Za-z0-9{}_^/\\.%\-]", "", unit_math)
    rendered = number_text
    if unit_math:
        rendered += rf"\;\mathrm{{{unit_math}}}"
    return rendered, number, unit


class MetricInfoPopup(QDialog):
    def __init__(
        self,
        metric_name: str,
        info: MetricInfo,
        row: dict[str, Any],
        parent: QWidget,
        baseline_name: str = "Current result",
        comparison_name: str = "Comparison",
    ) -> None:
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("MetricInfoPopup")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setMinimumWidth(500)
        self.setMaximumWidth(560)

        shell = QVBoxLayout(self)
        shell.setContentsMargins(1, 1, 1, 1)
        card = QFrame()
        card.setObjectName("MetricInfoCard")
        body = QVBoxLayout(card)
        body.setContentsMargins(20, 17, 20, 18)
        body.setSpacing(11)

        heading = QHBoxLayout()
        title = QLabel(metric_name)
        title.setObjectName("MetricInfoTitle")
        title.setWordWrap(True)
        heading.addWidget(title, 1)
        close_button = QToolButton()
        close_button.setObjectName("MetricInfoClose")
        close_button.setText("×")
        close_button.setToolTip("Close")
        close_button.clicked.connect(self.close)
        heading.addWidget(close_button, 0, Qt.AlignTop)
        body.addLayout(heading)

        group = QLabel(f"{info.group}  ·  {info.group_description}")
        group.setObjectName("MetricInfoGroup")
        group.setWordWrap(True)
        body.addWidget(group)

        summary = QLabel(info.description)
        summary.setObjectName("MetricInfoBody")
        summary.setWordWrap(True)
        body.addWidget(summary)

        formula_band = QFrame()
        formula_band.setObjectName("MetricFormulaBand")
        formula_layout = QVBoxLayout(formula_band)
        formula_layout.setContentsMargins(14, 10, 14, 10)
        formula_layout.setSpacing(5)
        formula_caption = QLabel("CALCULATION")
        formula_caption.setObjectName("MetricInfoEyebrow")
        formula_layout.addWidget(formula_caption)
        formula_label = QLabel()
        formula_label.setObjectName("MetricFormula")
        formula_label.setAlignment(Qt.AlignCenter)
        formula = _formula_pixmap(info.formula)
        if formula.isNull():
            formula_label.setText(info.formula)
        else:
            if formula.width() > 420:
                formula = formula.scaledToWidth(420, Qt.SmoothTransformation)
            formula_label.setPixmap(formula)
        formula_layout.addWidget(formula_label)
        body.addWidget(formula_band)

        if info.symbols:
            symbols_caption = QLabel("SYMBOLS")
            symbols_caption.setObjectName("MetricInfoEyebrow")
            body.addWidget(symbols_caption)
            for symbol, explanation in info.symbols:
                symbol_row = QHBoxLayout()
                symbol_row.setSpacing(9)
                symbol_label = QLabel()
                symbol_label.setObjectName("MetricSymbol")
                symbol_label.setMinimumWidth(62)
                symbol_label.setAlignment(Qt.AlignCenter)
                symbol_pixmap = _formula_pixmap(symbol)
                if symbol_pixmap.isNull():
                    symbol_label.setText(symbol)
                else:
                    if symbol_pixmap.width() > 54:
                        symbol_pixmap = symbol_pixmap.scaledToWidth(54, Qt.SmoothTransformation)
                    symbol_label.setPixmap(symbol_pixmap)
                symbol_text = QLabel(explanation)
                symbol_text.setObjectName("MetricInfoSymbols")
                symbol_text.setWordWrap(True)
                symbol_row.addWidget(symbol_label, 0)
                symbol_row.addWidget(symbol_text, 1)
                body.addLayout(symbol_row)

        before_text = str(row.get("before", "")).strip()
        after_text = str(row.get("after", "")).strip()
        change_text = str(row.get("change", "")).strip()
        if before_text or after_text or change_text:
            metric_symbol = info.formula.split("=", 1)[0].strip() or r"\mathcal{M}"
            if len(metric_symbol) > 28:
                metric_symbol = r"\mathcal{M}"
            evaluation_band = QFrame()
            evaluation_band.setObjectName("MetricFormulaBand")
            evaluation_layout = QVBoxLayout(evaluation_band)
            evaluation_layout.setContentsMargins(14, 10, 14, 10)
            evaluation_layout.setSpacing(5)
            evaluation_caption = QLabel("CURRENT EVALUATION")
            evaluation_caption.setObjectName("MetricInfoEyebrow")
            evaluation_layout.addWidget(evaluation_caption)

            values: list[tuple[str, str]] = []
            expressions: list[str] = []
            before_math, before_number, before_unit = _display_value_math(before_text)
            after_math, after_number, after_unit = _display_value_math(after_text)
            change_math, change_number, _change_unit = _display_value_math(change_text)
            if before_text:
                label = baseline_name if after_text else "Current result"
                values.append((label, before_text))
                expressions.append(rf"{metric_symbol}(x_A)={before_math}" if after_text else rf"{metric_symbol}(x)={before_math}")
            if after_text:
                values.append((comparison_name, after_text))
                expressions.append(rf"{metric_symbol}(x_B)={after_math}")
            if before_number is not None and after_number is not None:
                delta = after_number - before_number
                decimals = max(
                    len(before_text.split(".", 1)[1].split()[0]) if "." in before_text else 0,
                    len(after_text.split(".", 1)[1].split()[0]) if "." in after_text else 0,
                )
                decimals = min(4, decimals)
                delta_text = f"{delta:+.{decimals}f}"
                delta_unit = after_unit or before_unit
                if change_number is not None:
                    change_match = _DISPLAY_NUMBER.search(change_text.replace("−", "-"))
                    if change_match is not None:
                        delta_text = change_match.group(0).replace(",", "")
                    if "pp" in change_text.lower():
                        delta_unit = "pp"
                delta_math, _unused, _unit = _display_value_math(
                    f"{delta_text} {delta_unit}".strip()
                )
                expressions.append(
                    rf"\Delta {metric_symbol}={metric_symbol}(x_B)-{metric_symbol}(x_A)"
                )
                expressions.append(
                    rf"={after_number:g}-({before_number:g})={delta_math}"
                )
            elif change_text:
                expressions.append(rf"\Delta {metric_symbol}={change_math}")

            for expression in expressions:
                expression_label = QLabel()
                expression_label.setObjectName("MetricFormula")
                expression_label.setAlignment(Qt.AlignCenter)
                expression_pixmap = _formula_pixmap(expression)
                if expression_pixmap.isNull():
                    expression_label.setText(expression)
                else:
                    if expression_pixmap.width() > 420:
                        expression_pixmap = expression_pixmap.scaledToWidth(420, Qt.SmoothTransformation)
                    expression_label.setPixmap(expression_pixmap)
                evaluation_layout.addWidget(expression_label)
            current = QFrame()
            current.setObjectName("MetricCurrentValues")
            current_layout = QVBoxLayout(current)
            current_layout.setContentsMargins(11, 8, 11, 8)
            current_layout.setSpacing(3)
            for value_name, value_text in values:
                value_label = QLabel(
                    f"<b>{escape(value_name)}</b>&nbsp;&nbsp;{escape(value_text)}"
                )
                value_label.setObjectName("MetricCurrentValueLine")
                value_label.setTextFormat(Qt.RichText)
                value_label.setWordWrap(True)
                value_label.setMinimumHeight(18)
                current_layout.addWidget(value_label)
            evaluation_layout.addWidget(current)
            body.addWidget(evaluation_band)

        detail_html = (
            f"<b>Interpretation</b><br>{escape(info.interpretation)}<br><br>"
            f"<b>Analysis scope</b><br>{escape(info.scope)}"
        )
        details = QLabel(detail_html)
        details.setObjectName("MetricInfoBody")
        details.setTextFormat(Qt.RichText)
        details.setWordWrap(True)
        body.addWidget(details)

        source = QLabel(
            f"<b>Calculated in</b><br>"
            f"<span style='color:#72e8da'>{escape(info.source_file)}</span>"
            f"<br><span style='color:#9db2cc'>{escape(info.source_function)}()</span>"
        )
        source.setObjectName("MetricInfoSource")
        source.setTextFormat(Qt.RichText)
        source.setWordWrap(True)
        body.addWidget(source)

        shell.addWidget(card)
        self.adjustSize()

    def show_for(self, anchor: QWidget) -> None:
        self.adjustSize()
        position = anchor.mapToGlobal(anchor.rect().bottomLeft())
        screen = anchor.screen().availableGeometry() if anchor.screen() else QApplication.primaryScreen().availableGeometry()
        x = min(position.x(), screen.right() - self.width() - 8)
        y = position.y() + 6
        if y + self.height() > screen.bottom() - 8:
            y = anchor.mapToGlobal(anchor.rect().topLeft()).y() - self.height() - 6
        self.move(max(screen.left() + 8, x), max(screen.top() + 8, y))
        self.show()


class CompositionPie(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.items: list[tuple[str, float, str]] = []
        self.center_text = "100%\nTotal"
        self.setMinimumSize(148, 148)
        self.setMaximumSize(210, 210)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def set_items(
        self,
        items: list[tuple[str, float, str]],
        center_text: str | None = None,
    ) -> None:
        self.items = items
        if center_text is not None:
            self.center_text = center_text
        self.update()

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        side = min(self.width(), self.height()) - 18
        x = (self.width() - side) // 2
        y = (self.height() - side) // 2
        rect = QRectF(x, y, side, side)

        painter.setPen(QPen(QColor("#2a3b54"), 2))
        painter.setBrush(QColor("#07101a"))
        painter.drawEllipse(rect)

        start_angle = 90 * 16
        total = sum(max(0.0, value) for _label, value, _color in self.items)
        if total <= 0:
            painter.setPen(QColor("#9fb1c8"))
            painter.drawText(rect, Qt.AlignCenter, "No\nresult")
            painter.end()
            return

        slices: list[tuple[float, float, float]] = []
        for _label, value, color in self.items:
            if value <= 0:
                continue
            span = int(round(-(value / total) * 360 * 16))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            painter.drawPie(rect, start_angle, span)
            slices.append((start_angle / 16.0, span / 16.0, value / total))
            start_angle += span

        inner = rect.adjusted(side * 0.18, side * 0.18, -side * 0.18, -side * 0.18)
        painter.setBrush(QColor("#0d1622"))
        painter.setPen(QPen(QColor("#20324a"), 2))
        painter.drawEllipse(inner)
        painter.setPen(QColor("#ffffff"))
        center_lines: list[str] = []
        for line in self.center_text.splitlines():
            words = line.split()
            center_lines.extend(words if len(words) > 1 else [line])
        fitted_center_text = "\n".join(center_lines)
        center_bounds = inner.adjusted(6, 6, -6, -6)
        center_font = painter.font()
        center_font.setBold(True)
        for point_size in range(10, 5, -1):
            center_font.setPointSize(point_size)
            painter.setFont(center_font)
            text_bounds = painter.boundingRect(
                center_bounds,
                Qt.AlignCenter | Qt.TextWordWrap,
                fitted_center_text,
            )
            if (
                text_bounds.width() <= center_bounds.width()
                and text_bounds.height() <= center_bounds.height()
            ):
                break
        painter.drawText(
            center_bounds,
            Qt.AlignCenter | Qt.TextWordWrap,
            fitted_center_text,
        )

        percent_font = painter.font()
        percent_font.setPointSize(9)
        percent_font.setBold(True)
        painter.setFont(percent_font)
        for start_degrees, span_degrees, share in slices:
            if share < 0.055:
                continue
            angle = math.radians(start_degrees + span_degrees / 2.0)
            radius = side * 0.36
            cx = rect.center().x() + math.cos(angle) * radius
            cy = rect.center().y() - math.sin(angle) * radius
            text_rect = QRectF(cx - 24, cy - 11, 48, 22)
            painter.setPen(QPen(QColor("#061014"), 3))
            painter.drawText(text_rect, Qt.AlignCenter, f"{share * 100:.0f}%")
            painter.setPen(QColor("#ffffff"))
            painter.drawText(text_rect, Qt.AlignCenter, f"{share * 100:.0f}%")
        painter.end()


class EvidenceScale(QWidget):
    """Evidence track with one current marker or paired A/B markers."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.before: float | None = None
        self.after = 0.0
        self.status = "neutral"
        self.setMinimumHeight(16)
        self.setMaximumHeight(18)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_single(self, value: float, status: str = "neutral") -> None:
        self.before = None
        self.after = max(0.0, min(1.0, float(value)))
        self.status = status
        self.update()

    def set_value(self, value: float, **_kwargs: Any) -> None:
        self.set_single(value)

    def set_compare(self, before: float, after: float) -> None:
        self.before = max(0.0, min(1.0, float(before)))
        self.after = max(0.0, min(1.0, float(after)))
        self.status = "compare"
        self.update()

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        margin = 6
        track = QRectF(margin, self.height() / 2.0 - 4, max(1, self.width() - margin * 2), 8)
        third = track.width() / 3.0
        track_path = QPainterPath()
        track_path.addRoundedRect(track, 4, 4)
        painter.save()
        painter.setClipPath(track_path)
        for index, color in enumerate(("#113c31", "#4b3b12", "#4b1722")):
            part = QRectF(track.x() + third * index, track.y(), third + 1, track.height())
            painter.fillRect(part, QColor(color))
        painter.restore()
        painter.setPen(QPen(QColor("#293b51"), 1))
        painter.drawRoundedRect(track, 4, 4)

        def marker(value: float, color: QColor, y_offset: float = 0.0) -> None:
            x = track.x() + track.width() * value
            painter.setPen(QPen(QColor("#07101a"), 5, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(int(x), int(track.y() - 3 + y_offset), int(x), int(track.bottom() + 3 + y_offset))
            painter.setPen(QPen(color, 3, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(int(x), int(track.y() - 3 + y_offset), int(x), int(track.bottom() + 3 + y_offset))

        if self.before is None:
            marker_color = {
                "detected": QColor("#ff6678"),
                "review": QColor("#ffad32"),
            }.get(self.status, QColor("#f4f8ff"))
            marker(self.after, marker_color)
        else:
            marker(self.before, QColor("#ffad32"), -2)
            marker(self.after, QColor("#35d3c7"), 2)
        painter.end()


class SemanticScale(QWidget):
    """Compact four-zone scale with one marker or a paired A/B comparison."""

    def __init__(
        self,
        labels: tuple[str, str, str, str] = ("Low", "Moderate", "High", "Very high"),
        colors: tuple[str, str, str, str] = ("#123c32", "#514218", "#552b22", "#521a28"),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.labels = labels
        self.colors = colors
        self.before: float | None = None
        self.after = 0.0
        self.setMinimumHeight(48)
        self.setMaximumHeight(54)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_single(self, value: float) -> None:
        self.before = None
        self.after = max(0.0, min(1.0, float(value)))
        self.update()

    def set_compare(self, before: float, after: float) -> None:
        self.before = max(0.0, min(1.0, float(before)))
        self.after = max(0.0, min(1.0, float(after)))
        self.update()

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        track = QRectF(8, 7, max(1, self.width() - 16), 16)
        part_width = track.width() / 4.0
        track_path = QPainterPath()
        track_path.addRoundedRect(track, 8, 8)
        painter.save()
        painter.setClipPath(track_path)
        for index, color in enumerate(self.colors):
            part = QRectF(track.x() + part_width * index, track.y(), part_width + 1, track.height())
            painter.fillRect(part, QColor(color))
        painter.restore()
        painter.setPen(QPen(QColor("#30445f"), 1))
        painter.drawRoundedRect(track, 8, 8)

        label_font = painter.font()
        label_font.setPointSize(8)
        painter.setFont(label_font)
        painter.setPen(QColor("#91a7c3"))
        for index, label in enumerate(self.labels):
            label_rect = QRectF(track.x() + part_width * index, 27, part_width, 18)
            painter.drawText(label_rect, Qt.AlignCenter, label)

        def marker(value: float, color: str, offset: int = 0) -> None:
            x = int(track.x() + track.width() * value)
            painter.setPen(QPen(QColor("#07101a"), 7, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(x, int(track.y() - 3 + offset), x, int(track.bottom() + 3 + offset))
            painter.setPen(QPen(QColor(color), 4, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(x, int(track.y() - 3 + offset), x, int(track.bottom() + 3 + offset))

        if self.before is None:
            marker(self.after, "#f4f8ff")
        else:
            marker(self.before, "#ffad32", -2)
            marker(self.after, "#35d3c7", 2)
        painter.end()


class PlotViewerDialog(QDialog):
    def __init__(self, title: str, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path = path
        self.pixmap = QPixmap(str(path))
        self.zoom = 1.0
        self.setWindowTitle(title)
        self.resize(1240, 820)

        body = QVBoxLayout(self)
        body.setContentsMargins(14, 14, 14, 14)
        body.setSpacing(10)

        toolbar = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("PanelTitle")
        toolbar.addWidget(title_label, 1)
        open_button = QPushButton("Open PNG")
        open_button.setObjectName("SecondaryButton")
        open_button.clicked.connect(self.open_external)
        toolbar.addWidget(open_button)
        body.addLayout(toolbar)

        if self._build_matplotlib_viewer(body, title, path):
            return

        fallback_toolbar = QHBoxLayout()
        for text, handler in (("Fit", self.fit_to_window), ("100%", self.reset_zoom), ("+", self.zoom_in), ("-", self.zoom_out)):
            button = QPushButton(text)
            button.setObjectName("SecondaryButton")
            button.clicked.connect(handler)
            fallback_toolbar.addWidget(button)
        fallback_toolbar.addStretch(1)
        body.addLayout(fallback_toolbar)

        self.image_label = QLabel()
        self.image_label.setObjectName("PlotViewerImage")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setBackgroundRole(self.backgroundRole())
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("PlotViewerScroll")
        self.scroll_area.setWidget(self.image_label)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        body.addWidget(self.scroll_area, 1)

        if self.pixmap.isNull():
            self.image_label.setText(f"Could not render {path.name}")
        else:
            self.reset_zoom()

    def _build_matplotlib_viewer(self, body: QVBoxLayout, title: str, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            import matplotlib.image as mpimg
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
            from matplotlib.figure import Figure
        except Exception:
            return False
        try:
            figure = Figure(figsize=(10, 6), dpi=100)
            canvas = FigureCanvas(figure)
            nav = NavigationToolbar(canvas, self)
            InteractiveEvidencePlot._configure_toolbar(nav)
            axes = figure.add_subplot(111)
            image = mpimg.imread(str(path))
            axes.imshow(image)
            axes.set_title(title)
            axes.axis("off")
            figure.tight_layout()
            body.addWidget(nav)
            body.addWidget(canvas, 1)
            self.figure = figure
            self.canvas = canvas
            return True
        except Exception:
            return False

    def _render_zoom(self) -> None:
        if self.pixmap.isNull():
            return
        width = max(1, int(self.pixmap.width() * self.zoom))
        height = max(1, int(self.pixmap.height() * self.zoom))
        scaled = self.pixmap.scaled(width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)
        self.image_label.resize(scaled.size())

    def fit_to_window(self) -> None:
        if self.pixmap.isNull():
            return
        viewport = self.scroll_area.viewport().size()
        self.zoom = max(
            0.05,
            min(
                viewport.width() / max(1, self.pixmap.width()),
                viewport.height() / max(1, self.pixmap.height()),
            ),
        )
        self._render_zoom()

    def reset_zoom(self) -> None:
        self.zoom = 1.0
        self._render_zoom()

    def zoom_in(self) -> None:
        self.zoom = min(6.0, self.zoom * 1.25)
        self._render_zoom()

    def zoom_out(self) -> None:
        self.zoom = max(0.08, self.zoom / 1.25)
        self._render_zoom()

    def open_external(self) -> None:
        if self.path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))


class InteractiveEvidencePlot(QWidget):
    """Embedded Matplotlib evidence viewer with the standard navigation toolbar."""

    fullscreen_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.result: dict[str, Any] | None = None
        self.comparison_result: dict[str, Any] | None = None
        self.comparison_mode = "baseline"
        self.plot_items: list[dict[str, Any]] = []
        self.figure: Any | None = None
        self.canvas: Any | None = None
        self.toolbar: Any | None = None
        self.baseline_name = "Baseline"
        self.comparison_name = "Comparison"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        controls = QHBoxLayout()
        self.plot_combo = QComboBox()
        self.plot_combo.setObjectName("CompactCombo")
        self.plot_combo.currentIndexChanged.connect(self.render_current)
        self.smoothing_combo = QComboBox()
        self.smoothing_combo.setObjectName("CompactCombo")
        for label, value in (("Raw", 0), ("2 s", 2), ("5 s", 5), ("10 s", 10), ("20 s", 20)):
            self.smoothing_combo.addItem(label, value)
        self.smoothing_combo.setCurrentIndex(self.smoothing_combo.findData(10))
        self.smoothing_combo.currentIndexChanged.connect(self.render_current)
        full = QPushButton("Open Full Plot")
        full.setObjectName("SecondaryButton")
        full.clicked.connect(self._request_fullscreen)
        controls.addWidget(self.plot_combo, 1)
        controls.addWidget(self.smoothing_combo)
        controls.addWidget(full)
        layout.addLayout(controls)
        self.canvas_host = QVBoxLayout()
        self.canvas_host.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QLabel("Run DSP analysis to populate interactive evidence plots.")
        self.placeholder.setObjectName("EvidencePlaceholder")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.canvas_host.addWidget(self.placeholder, 1)
        layout.addLayout(self.canvas_host, 1)

    def set_content(
        self,
        result: dict[str, Any] | None,
        plots: list[dict[str, Any]],
        comparison_result: dict[str, Any] | None = None,
        comparison_mode: str = "baseline",
        baseline_name: str = "Baseline",
        comparison_name: str = "Comparison",
    ) -> None:
        self.result = dict(result) if isinstance(result, dict) else None
        self.comparison_result = dict(comparison_result) if isinstance(comparison_result, dict) else None
        self.comparison_mode = str(comparison_mode or "baseline")
        self.baseline_name = str(baseline_name or "Baseline")
        self.comparison_name = str(comparison_name or "Comparison")
        self.plot_items = [dict(item) for item in plots if isinstance(item, dict)]
        self.plot_combo.blockSignals(True)
        self.plot_combo.clear()
        for item in self.plot_items:
            title = str(item.get("title", item.get("key", "Evidence Plot")))
            self.plot_combo.addItem(title, str(item.get("key", "")))
        self.plot_combo.blockSignals(False)
        # Data binding and figure construction are kept separate so a selector
        # cascade cannot repeatedly destroy and recreate Matplotlib canvases.
        self._clear_canvas()
        placeholder = QLabel("Open this section to render its interactive plot.")
        placeholder.setObjectName("EvidencePlaceholder")
        placeholder.setAlignment(Qt.AlignCenter)
        self.canvas_host.addWidget(placeholder, 1)

    def _clear_canvas(self) -> None:
        while self.canvas_host.count():
            item = self.canvas_host.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        if self.figure is not None:
            try:
                import matplotlib.pyplot as plt
                plt.close(self.figure)
            except Exception:
                pass
        self.figure = self.canvas = self.toolbar = None

    def render_current(self, _index: int = 0) -> None:
        self._clear_canvas()
        key = str(self.plot_combo.currentData() or "")
        if not self.result or not key:
            placeholder = QLabel("No plot is available for this workspace yet.")
            placeholder.setObjectName("EvidencePlaceholder")
            placeholder.setAlignment(Qt.AlignCenter)
            self.canvas_host.addWidget(placeholder, 1)
            return
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
            self.figure = self._build_figure(key)
            self.canvas = FigureCanvas(self.figure)
            # The detailed workspace stacks metrics above the plot on compact
            # displays. A large canvas minimum made Matplotlib extend below
            # its panel and visually crop the axes instead of scaling them.
            self.canvas.setMinimumHeight(72)
            self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.toolbar = NavigationToolbar(self.canvas, self)
            self._configure_toolbar(self.toolbar)
            self.toolbar.setVisible(self.height() >= 250)
            self.canvas_host.addWidget(self.toolbar)
            self.canvas_host.addWidget(self.canvas, 1)
            self.canvas.draw_idle()
        except Exception as exc:
            error = QLabel(f"Plot unavailable\n{type(exc).__name__}: {exc}")
            error.setObjectName("EvidencePlaceholder")
            error.setAlignment(Qt.AlignCenter)
            error.setWordWrap(True)
            self.canvas_host.addWidget(error, 1)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self.toolbar is not None:
            self.toolbar.setVisible(event.size().height() >= 250)

    def _build_figure(self, key: str) -> Any:
        selected = self.plot_items[self.plot_combo.currentIndex()] if 0 <= self.plot_combo.currentIndex() < len(self.plot_items) else {}
        plot_path = Path(str(selected.get("path", "")))
        comparison_path = Path(str(selected.get("comparison_path", "")))
        if key.startswith("inference:") and plot_path.is_file():
            import matplotlib.image as mpimg
            from matplotlib.figure import Figure

            if self.comparison_mode == "comparison" and comparison_path.is_file():
                plot_path = comparison_path
            compare_images = (
                self.comparison_mode == "overlay" and comparison_path.is_file()
            )
            figure = Figure(figsize=(11.5, 5.8), dpi=100, facecolor="#08111c")
            if compare_images:
                axes_list = figure.subplots(1, 2)
                for axes, image_path, title in (
                    (axes_list[0], plot_path, self.baseline_name),
                    (axes_list[1], comparison_path, self.comparison_name),
                ):
                    axes.imshow(mpimg.imread(str(image_path)))
                    axes.axis("off")
                    axes.set_title(title, color="#eaf2ff", fontsize=11, pad=7)
                figure.suptitle(
                    f"{selected.get('title', 'Inference plot')} · A/B comparison",
                    color="#ffffff",
                    fontsize=13,
                    fontweight="bold",
                )
                figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.90, wspace=0.025)
            else:
                axes = figure.add_subplot(111)
                axes.imshow(mpimg.imread(str(plot_path)))
                axes.axis("off")
                axes.set_title(
                    self.comparison_name if self.comparison_mode == "comparison" else self.baseline_name,
                    color="#eaf2ff",
                    fontsize=11,
                    pad=5,
                )
                figure.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93)
            return figure

        from src.dsp_engine.plotting import generate_comparison_plot, generate_plot

        smoothing_value = self.smoothing_combo.currentData()
        smoothing = float(10.0 if smoothing_value is None else smoothing_value)
        if self.comparison_mode == "overlay" and self.comparison_result:
            figure = generate_comparison_plot(
                self.result,
                self.comparison_result,
                key,
                smoothing_seconds=smoothing,
                baseline_name=self.baseline_name,
                comparison_name=self.comparison_name,
            )
        elif self.comparison_mode == "comparison" and self.comparison_result:
            figure = generate_plot(self.comparison_result, key, None, smoothing_seconds=smoothing)
        else:
            figure = generate_plot(self.result, key, None, smoothing_seconds=smoothing)
        # generate_plot() has already run tight_layout/constrained_layout. A
        # second fixed-margin pass here clipped long axis labels on scaled
        # Windows displays and undid Matplotlib's measured layout.
        return figure

    def _request_fullscreen(self) -> None:
        key = str(self.plot_combo.currentData() or "")
        if not key or not self.result:
            return
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

            figure = self._build_figure(key)
            dialog = QDialog(self)
            dialog.setWindowTitle(str(self.plot_combo.currentText() or "Interactive Plot"))
            dialog.resize(1320, 860)
            body = QVBoxLayout(dialog)
            canvas = FigureCanvas(figure)
            toolbar = NavigationToolbar(canvas, dialog)
            self._configure_toolbar(toolbar)
            body.addWidget(toolbar)
            body.addWidget(canvas, 1)
            dialog.setStyleSheet(self.window().styleSheet())
            dialog.exec()
        except Exception:
            self.fullscreen_requested.emit(key)

    @staticmethod
    def _configure_toolbar(toolbar: QWidget) -> None:
        """Keep Matplotlib controls visually consistent with the dark workspace."""

        toolbar.setObjectName("PlotNavigationToolbar")
        palette = toolbar.palette()
        palette.setColor(QPalette.Window, QColor("#0a111b"))
        palette.setColor(QPalette.Button, QColor("#0a111b"))
        palette.setColor(QPalette.WindowText, QColor("#dce8f7"))
        palette.setColor(QPalette.ButtonText, QColor("#dce8f7"))
        toolbar.setPalette(palette)
        # NavigationToolbar creates its icons before application stylesheets are
        # resolved. Rebuild them after applying the dark palette so Matplotlib
        # supplies its light icon variants instead of black-on-dark controls.
        toolbar_actions = getattr(toolbar, "_actions", {})
        for _text, _tooltip, image_name, callback in getattr(toolbar, "toolitems", ()):
            action = toolbar_actions.get(callback)
            if action is not None and image_name:
                action.setIcon(toolbar._icon(f"{image_name}.png"))
        toolbar.setFixedHeight(42)
        toolbar.setStyleSheet(
            "QToolBar#PlotNavigationToolbar { background: #0a111b; border: 1px solid #263b52; "
            "border-radius: 9px; padding: 3px 6px; spacing: 3px; } "
            "QToolBar#PlotNavigationToolbar::separator { background: #30445e; width: 1px; "
            "margin: 5px 4px; } "
            "QToolBar#PlotNavigationToolbar QToolButton { background: transparent; border: 0; "
            "border-radius: 6px; padding: 4px; color: #dce8f7; } "
            "QToolBar#PlotNavigationToolbar QToolButton:hover { background: #1a2a3d; } "
            "QToolBar#PlotNavigationToolbar QToolButton:pressed { background: #223750; } "
            "QToolBar#PlotNavigationToolbar QToolButton:disabled { background: transparent; "
            "color: #52647a; } "
            "QToolBar#PlotNavigationToolbar QLabel { background: transparent; border: 0; "
            "color: #a9bdd5; padding: 0 4px; font-size: 10px; }"
        )
        toolbar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for label in toolbar.findChildren(QLabel):
            label.setWordWrap(False)
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            label.setMinimumWidth(180)
            label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)


class AeroComMainWindow(QMainWindow):
    PAGE_ANALYSIS = 0
    PAGE_DETAILS = 1
    PAGE_FAULT_STUDIO = 2
    PAGE_ENHANCE_STUDIO = 3
    PAGE_TRANSCRIPTION = 4
    PAGE_SYSTEM = 5

    audio_selected = Signal(str)
    analyze_audio_requested = Signal(str)
    play_audio_requested = Signal(str)
    open_run_folder_requested = Signal()
    model_selected = Signal(str)
    ensemble_contributions_changed = Signal(object)
    ensemble_contributions_reset_requested = Signal()
    fault_source_selected = Signal(str)
    export_fault_audio_requested = Signal(object)
    transcription_source_selected = Signal(str)
    transcription_requested = Signal(object)
    sensitivity_changed = Signal(int)
    enhancement_requested = Signal(object)
    analyze_variant_requested = Signal(str)
    audio_variant_activated = Signal(str)

    def __init__(self, app_mode: str = "analysis") -> None:
        super().__init__()
        self.config = load_config()
        self.display_preferences = DisplayPreferences()
        self.display_widgets: dict[str, list[QWidget]] = {}
        self._seed_display_catalog()
        self.display_preferences.changed.connect(self._display_preferences_changed)
        QTimer.singleShot(0, self._apply_display_preferences)
        self.app_mode = app_mode
        self.buttons: dict[str, QPushButton] = {}
        self.model_combos: list[QComboBox] = []
        self.enhancement_impact_rows: dict[str, QWidget] = {}
        self.enhancement_before_bars: dict[str, QProgressBar] = {}
        self.enhancement_after_bars: dict[str, QProgressBar] = {}
        self.enhancement_impact_labels: dict[str, QLabel] = {}
        self.composition_value_labels: dict[str, QLabel] = {}
        self.composition_rows: dict[str, QWidget] = {}
        self.composition_status_labels: dict[str, QLabel] = {}
        self.composition_name_labels: dict[str, QLabel] = {}
        self.composition_swatches: dict[str, QLabel] = {}
        self.analysis_evidence_scales: dict[str, EvidenceScale] = {}
        self.analysis_evidence_values: dict[str, QLabel] = {}
        self.analysis_evidence_rows: dict[str, QWidget] = {}
        self.analysis_evidence_name_labels: dict[str, QLabel] = {}
        self.contribution_spinboxes: dict[str, QDoubleSpinBox] = {}
        self.system_status_labels: dict[str, QLabel] = {}
        self.system_status_frames: dict[str, QFrame] = {}
        self.inference_plot_labels: list[QLabel] = []
        self.fault_checks: dict[str, QCheckBox] = {}
        self.faulted_audio_contexts: dict[str, str] = {}
        self.selected_audio_path: Path | None = None
        self.fault_source_path: Path | None = None
        self.faulted_audio_path: Path | None = None
        self.transcription_source_path: Path | None = None
        self.latest_transcription_result: dict[str, Any] | None = None
        self.latest_prediction_result: dict[str, Any] | None = None
        self.latest_dsp_result: dict[str, Any] | None = None
        self.latest_enhancement_result: dict[str, Any] | None = None
        self.audio_variants: dict[str, dict[str, Any]] = {}
        self.active_audio_variant = ""
        self.audio_session_root_key = ""
        self.audio_journey_triplet: tuple[str, str, str] | None = None
        self.activity_intervals: list[tuple[float, float]] = []
        self.current_player_path: Path | None = None
        self._pending_player_position_ms = 0
        self._pending_player_autoplay = False
        self._player_seeking = False
        # Keep window construction free of torch/CUDA initialization. Exact GPU
        # inspection occurs inside the background transcription worker.
        faster_available = importlib.util.find_spec("faster_whisper") is not None
        openai_available = importlib.util.find_spec("whisper") is not None
        self.transcription_runtime = {
            "device": "auto",
            "recommended_model": "small" if faster_available else "base",
            "recommended_backend": (
                "faster-whisper" if faster_available else "openai-whisper" if openai_available else "none"
            ),
            "recommended_compute_type": "auto",
            "faster_whisper_available": faster_available,
            "faster_whisper_model_cached": False,
            "openai_whisper_available": openai_available,
            "reason": "Compute device is detected in the background when transcription starts.",
        }
        self.transcription_backend_available = (
            str(self.transcription_runtime.get("recommended_backend", "none")) != "none"
        )
        self.audio_player: QMediaPlayer | None = None
        self.audio_output: QAudioOutput | None = None
        self.pcm_player = PCMComparisonPlayer(sample_rate=16_000)
        self._player_backend = "qt"
        self._pcm_poll_timer = QTimer(self)
        self._pcm_poll_timer.setInterval(50)
        self._pcm_poll_timer.timeout.connect(self._poll_pcm_player)
        self.player_duration_ms = 0
        self._button_state_before_busy: dict[str, bool] = {}
        self._updating_contributions = False
        self._updating_audio_session = False
        self.current_contribution_path = ""
        self.log_messages: list[str] = []
        self._audio_metadata_cache: dict[str, str] = {}
        self._evidence_workspace_dirty = False
        self._evidence_refresh_queued = False
        self._comparison_syncing = False
        self._detail_plot_render_token = 0
        self._metric_info_popup: MetricInfoPopup | None = None
        self._last_analysis_context_mode = "latest"
        self._rendering_analysis_context = False
        self._analysis_compact_density: bool | None = None
        self.analysis_compare_composition_widgets: list[QWidget] = []
        self._inference_plots_dirty = False
        self._pending_inference_plot_result: dict[str, Any] | None = None
        self._busy_started_at = 0.0
        self._busy_status_message = ""
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(500)
        self._busy_timer.timeout.connect(self._update_busy_status)
        self.evidence_metric_layouts: dict[str, QVBoxLayout] = {}
        self.evidence_column_headers: dict[str, tuple[QLabel, QLabel, QLabel, QLabel]] = {}
        self.evidence_column_header_layouts: dict[str, QGridLayout] = {}
        self.evidence_metric_titles: dict[str, QLabel] = {}
        self.evidence_section_rows: dict[str, list[dict[str, Any]]] = {}
        self.evidence_plot_widgets: dict[str, InteractiveEvidencePlot] = {}
        self.evidence_workspace_layouts: dict[str, QBoxLayout] = {}
        self.evidence_metric_panels: dict[str, QWidget] = {}
        self.evidence_plot_panels: dict[str, QWidget] = {}
        self._evidence_compact_layout: bool | None = None
        self._evidence_toolbar_compact: bool | None = None
        self._system_tab_index = 0
        self._last_page_index = -1

        self.setWindowTitle("AeroCom Fault Detector - RT Analysis Console")
        self.resize(1360, 840)
        self.setMinimumSize(1180, 760)
        self._build_ui()
        self._init_audio_player()
        self._apply_style()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        self.sidebar = QListWidget()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setMinimumWidth(184)
        self.sidebar.setMaximumWidth(236)
        self.sidebar.setSpacing(4)
        self.sidebar.setUniformItemSizes(True)
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sidebar.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for label in (
            "Analysis",
            "Detailed Analysis",
            "Fault Studio",
            "Enhance Studio",
            "Transcription",
            "System",
        ):
            self.sidebar.addItem(label)
        shell.addWidget(self.sidebar)

        content = QWidget()
        content.setObjectName("Content")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(20, 18, 20, 14)
        content_layout.setSpacing(14)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("StatusGood")
        self.global_progress = QProgressBar()
        self.global_progress.setObjectName("HeaderProgress")
        self.global_progress.setRange(0, 100)
        self.global_progress.setValue(100)
        self.global_progress.setVisible(False)
        self.global_progress.setTextVisible(False)
        self.global_progress.setFixedSize(320, 18)
        self.global_progress_value = QLabel("100%")
        self.global_progress_value.setObjectName("ProgressValue")
        self.global_progress_value.setVisible(False)
        status_row = QHBoxLayout()
        status_row.addStretch(1)
        status_row.addWidget(self.status_label)
        status_row.addWidget(self.global_progress)
        status_row.addWidget(self.global_progress_value)
        content_layout.addLayout(status_row)

        self.stack = QStackedWidget()
        self.stack.setObjectName("MainStack")
        self.stack.addWidget(self._inference_tab())
        self.stack.addWidget(self._evidence_compare_tab())
        self.stack.addWidget(self._fault_studio_tab())
        self.stack.addWidget(self._enhance_studio_tab())
        self.stack.addWidget(self._transcription_tab())
        self.stack.addWidget(self._system_tab())
        self.tabs = self.stack
        content_layout.addWidget(self.stack, 1)
        self.global_audio_player = self._build_audio_player()
        content_layout.addWidget(self.global_audio_player)
        # Combo boxes normally claim the width of their longest item.  Audio
        # paths and technical option names can be very long, which previously
        # pushed three-column studios beyond a 1280 px window.  Their popup
        # retains the full text while the closed control is allowed to shrink.
        for combo in root.findChildren(QComboBox):
            if combo.minimumWidth() <= 0 and combo.maximumWidth() >= 16_000_000:
                combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(5)
                combo.setSizePolicy(QSizePolicy.Ignored, combo.sizePolicy().verticalPolicy())
        shell.addWidget(content, 1)
        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.stack.currentChanged.connect(self._page_changed)
        self.sidebar.setCurrentRow(self.PAGE_ANALYSIS)
        self.setCentralWidget(root)

    def _build_audio_player(self) -> QWidget:
        frame, body = self._panel(None, object_name="AudioPlayer")
        body.setContentsMargins(12, 7, 12, 7)
        body.setSpacing(0)
        row = QHBoxLayout()
        row.setSpacing(7)

        title = QLabel("Audio Player")
        title.setObjectName("MiniTitle")
        self.player_status_label = QLabel("No audio loaded")
        self.player_status_label.setObjectName("PlayerStatus")
        self.player_status_label.setWordWrap(False)
        self.player_status_label.setVisible(False)
        self.player_variant_combo = QComboBox()
        self.player_variant_combo.setObjectName("PlayerCombo")
        self.player_variant_combo.setFixedWidth(122)
        self.player_variant_combo.setToolTip(
            "A/B listen to original, faulted, and enhanced versions at the same playback time"
        )
        self.player_variant_combo.currentIndexChanged.connect(self._player_variant_changed)
        self.player_compare_a_button = self._button("A", "player_compare_a")
        self.player_compare_a_button.setFixedSize(34, 34)
        self.player_compare_a_button.setToolTip(
            "Switch to comparison baseline A without changing playback time or play/pause state"
        )
        self.player_compare_a_button.clicked.connect(
            lambda: self._activate_comparison_player("a")
        )
        self.player_compare_b_button = self._button("B", "player_compare_b")
        self.player_compare_b_button.setFixedSize(34, 34)
        self.player_compare_b_button.setToolTip(
            "Switch to comparison version B without changing playback time or play/pause state"
        )
        self.player_compare_b_button.clicked.connect(
            lambda: self._activate_comparison_player("b")
        )
        self.player_compare_a_button.setVisible(False)
        self.player_compare_b_button.setVisible(False)
        self.player_view_combo = QComboBox()
        self.player_view_combo.setObjectName("PlayerCombo")
        self.player_view_combo.addItem("Full audio", "full")
        self.player_view_combo.addItem("Speech only", "speech")
        self.player_view_combo.setFixedWidth(104)
        self.player_view_combo.setToolTip(
            "Skip inactive intervals without changing the original recording timeline"
        )
        self.player_view_combo.currentIndexChanged.connect(self._player_view_changed)
        self.player_progress = QSlider(Qt.Horizontal)
        self.player_progress.setObjectName("PlayerProgress")
        self.player_progress.setRange(0, 1000)
        self.player_progress.setValue(0)
        self.player_progress.setEnabled(False)
        self.player_progress.sliderPressed.connect(self._player_seek_started)
        self.player_progress.sliderReleased.connect(self._player_seek_finished)
        self.player_progress.sliderMoved.connect(self._player_seek_preview)
        self.player_time_label = QLabel("00:00 / 00:00")
        self.player_time_label.setObjectName("PlayerTime")
        self.player_time_label.setFixedWidth(92)
        self.player_back_button = self._button("-10", "player_back", enabled=False)
        self.player_back_button.setObjectName("PlayerButton")
        self.player_back_button.setFixedSize(42, 36)
        self.player_back_button.clicked.connect(lambda: self._skip_audio(-10000))
        self.player_forward_button = self._button("+10", "player_forward", enabled=False)
        self.player_forward_button.setObjectName("PlayerButton")
        self.player_forward_button.setFixedSize(42, 36)
        self.player_forward_button.clicked.connect(lambda: self._skip_audio(10000))
        self.player_toggle_button = self._button("Play", "player_toggle", enabled=False)
        self.player_toggle_button.setObjectName("PlayerButton")
        self.player_toggle_button.setFixedWidth(58)
        self.player_toggle_button.clicked.connect(self._toggle_audio_playback)
        self.player_stop_button = self._button("Stop", "player_stop", enabled=False)
        self.player_stop_button.setObjectName("PlayerButton")
        self.player_stop_button.setFixedWidth(54)
        self.player_stop_button.clicked.connect(self._stop_audio)
        self.player_rate_combo = QComboBox()
        self.player_rate_combo.setObjectName("PlayerCombo")
        for text, value in (("0.75x", 0.75), ("1.0x", 1.0), ("1.25x", 1.25), ("1.5x", 1.5)):
            self.player_rate_combo.addItem(text, value)
        self.player_rate_combo.setCurrentIndex(1)
        self.player_rate_combo.setFixedWidth(70)
        self.player_rate_combo.currentIndexChanged.connect(self._set_playback_rate)
        self.player_level_match = QCheckBox("Level match")
        self.player_level_match.setObjectName("CompactCheck")
        self.player_level_match.setChecked(False)
        self.player_level_match.setToolTip(
            "Playback-only active-level matching for A/B listening. Off by default; analysis files and metrics are unchanged."
        )
        self.player_level_match.toggled.connect(self._player_level_match_changed)
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setObjectName("VolumeSlider")
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(85)
        self.volume_slider.setFixedWidth(82)
        self.volume_slider.valueChanged.connect(self._set_volume)

        row.addWidget(title)
        row.addWidget(self.player_variant_combo)
        row.addWidget(self.player_compare_a_button)
        row.addWidget(self.player_compare_b_button)
        row.addWidget(self.player_view_combo)
        row.addWidget(self.player_back_button)
        row.addWidget(self.player_progress, 1)
        row.addWidget(self.player_time_label)
        row.addWidget(self.player_forward_button)
        row.addWidget(self.player_toggle_button)
        row.addWidget(self.player_stop_button)
        row.addWidget(self.player_rate_combo)
        row.addWidget(self.player_level_match)
        volume_label = QLabel("Vol")
        volume_label.setObjectName("PlayerLabel")
        row.addWidget(volume_label)
        row.addWidget(self.volume_slider)
        body.addLayout(row)
        frame.setFixedHeight(62)
        return frame

    def _fault_studio_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        source_panel, source_layout = self._panel(None, object_name="WorkflowSourceStrip")
        source_layout.setContentsMargins(14, 10, 14, 10)
        source_row = QHBoxLayout()
        source_row.setSpacing(10)
        source_title = QLabel("SOURCE")
        source_title.setObjectName("SectionEyebrow")
        self.fault_variant_combo = QComboBox()
        self.fault_variant_combo.setObjectName("CompactCombo")
        self.fault_variant_combo.setMinimumWidth(220)
        self.fault_variant_combo.setToolTip("Choose any version in the current audio lineage as the fault source")
        self.fault_variant_combo.currentIndexChanged.connect(self._fault_variant_changed)
        self.fault_source_label = self._path_label("No source audio selected")
        self.fault_source_label.setObjectName("WorkflowSourceName")
        self.fault_source_meta_label = QLabel("Select a file to inspect basic audio properties.")
        self.fault_source_meta_label.setObjectName("InfoText")
        self.fault_source_meta_label.setWordWrap(False)
        select_button = self._button("Change Source", "select_fault_source", primary=True)
        select_button.clicked.connect(self._select_fault_source)
        play_button = self._button("Play Source", "play_fault_source", enabled=False)
        play_button.clicked.connect(self._play_fault_source)
        source_row.addWidget(source_title)
        source_row.addWidget(self.fault_variant_combo)
        source_row.addWidget(self.fault_source_label, 1)
        source_row.addWidget(self.fault_source_meta_label)
        source_row.addWidget(play_button)
        source_row.addWidget(select_button)
        source_layout.addLayout(source_row)
        layout.addWidget(source_panel)

        body = QHBoxLayout()
        body.setSpacing(12)
        mixer_panel, mixer_layout = self._panel("Fault Recipe", "Select faults and choose how strongly they are applied.")
        fault_grid = QGridLayout()
        fault_grid.setHorizontalSpacing(10)
        fault_grid.setVerticalSpacing(8)
        for index, (key, label) in enumerate(available_faults().items()):
            check = QCheckBox(label)
            check.setObjectName("FaultCheck")
            check.toggled.connect(self._update_fault_recipe_summary)
            self.fault_checks[key] = check
            fault_grid.addWidget(check, index // 3, index % 3)
        intensity_label = QLabel("INTENSITY")
        intensity_label.setObjectName("InfoTitle")
        self.fault_intensity_combo = QComboBox()
        self.fault_intensity_combo.setVisible(False)
        for label, value in (
            ("Low: subtle", "low"),
            ("Medium: clearly audible", "medium"),
            ("High: strong and obvious", "high"),
        ):
            self.fault_intensity_combo.addItem(label, value)
        self.fault_intensity_combo.setCurrentIndex(1)
        intensity_row = QHBoxLayout()
        intensity_row.setSpacing(6)
        self.fault_intensity_buttons: dict[str, QPushButton] = {}
        for label, value in (("Low", "low"), ("Medium", "medium"), ("High", "high")):
            button = QPushButton(label)
            button.setObjectName("SegmentButton")
            button.setCheckable(True)
            button.setChecked(value == "medium")
            button.clicked.connect(lambda _checked=False, item=value: self._set_fault_intensity(item))
            self.fault_intensity_buttons[value] = button
            intensity_row.addWidget(button, 1)
        self.fault_recipe_summary = QLabel("Choose one or more faults · Medium intensity")
        self.fault_recipe_summary.setObjectName("RecipeSummary")
        self.fault_recipe_summary.setWordWrap(True)
        export_button = self._button("Generate Faulted Audio", "export_fault_audio", primary=True, enabled=False)
        export_button.clicked.connect(self._export_fault_audio)
        mixer_layout.addLayout(fault_grid)
        mixer_layout.addWidget(intensity_label)
        mixer_layout.addLayout(intensity_row)
        mixer_layout.addWidget(self.fault_recipe_summary)
        mixer_layout.addWidget(export_button)
        mixer_layout.addStretch(1)
        body.addWidget(mixer_panel, 3)

        output_panel, output_layout = self._panel(
            "Generated Result",
            "The new variant becomes available across the application.",
        )
        self.fault_output_label = self._path_label("No exported file yet")
        self.fault_output_label.setVisible(False)
        self.fault_playback_context_label = QLabel("No faulted audio exported yet")
        self.fault_playback_context_label.setObjectName("EmptyStateLabel")
        self.fault_playback_context_label.setWordWrap(True)
        self.fault_result_meta = QLabel("Generate a variant to inspect applied faults and audio properties.")
        self.fault_result_meta.setObjectName("InfoText")
        self.fault_result_meta.setWordWrap(True)
        play_faulted = self._button("Preview Affected Input", "play_faulted_audio", enabled=False)
        play_faulted.clicked.connect(self._play_faulted_audio)
        analyze_faulted = self._button(
            "Analyze Affected Input",
            "analyze_faulted_audio",
            primary=True,
            enabled=False,
        )
        # Keep the workflow action present before export; only its enabled
        # state changes when an exported file becomes available.
        analyze_faulted.setVisible(True)
        analyze_faulted.clicked.connect(self._analyze_faulted_audio)
        regenerate = self._button("Regenerate", "regenerate_faulted_audio", enabled=False)
        regenerate.clicked.connect(self._export_fault_audio)
        details = self._button("File Details", "fault_file_details", enabled=False)
        details.clicked.connect(self._show_fault_file_details)
        self.fault_summary_text = QTextEdit()
        self.fault_summary_text.setVisible(False)
        self.fault_summary_text.setReadOnly(True)
        output_layout.addWidget(self.fault_output_label)
        output_layout.addWidget(self.fault_playback_context_label)
        output_layout.addWidget(self.fault_result_meta)
        output_layout.addLayout(self._button_row(play_faulted, analyze_faulted))
        output_layout.addLayout(self._button_row(regenerate, details))
        output_layout.addStretch(1)
        body.addWidget(output_panel, 2)
        layout.addLayout(body, 1)
        return page

    def _set_fault_intensity(self, value: str) -> None:
        index = self.fault_intensity_combo.findData(value)
        if index >= 0:
            self.fault_intensity_combo.setCurrentIndex(index)
        for key, button in self.fault_intensity_buttons.items():
            button.setChecked(key == value)
        self._update_fault_recipe_summary()

    def _update_fault_recipe_summary(self, _checked: bool = False) -> None:
        if not hasattr(self, "fault_recipe_summary"):
            return
        selected = [check.text() for check in self.fault_checks.values() if check.isChecked()]
        intensity = str(self.fault_intensity_combo.currentData() or "medium").title()
        recipe = " + ".join(selected) if selected else "Choose one or more faults"
        self.fault_recipe_summary.setText(f"{recipe} · {intensity} intensity")

    def _show_fault_file_details(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Faulted Audio Details")
        dialog.resize(720, 520)
        layout = QVBoxLayout(dialog)
        report = QTextEdit()
        report.setObjectName("MarkdownBox")
        report.setReadOnly(True)
        report.setHtml(self.fault_summary_text.toHtml())
        layout.addWidget(report, 1)
        dialog.exec()

    def _enhance_studio_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.enhance_page = page
        studio_body = QHBoxLayout()
        studio_body.setSpacing(12)

        source_panel, source_layout = self._panel(
            None,
            object_name="WorkflowSourceStrip",
        )
        source_layout.setContentsMargins(14, 10, 14, 10)
        source_row = QHBoxLayout()
        source_row.setSpacing(10)
        source_title = QLabel("SOURCE")
        source_title.setObjectName("SectionEyebrow")
        self.enhance_variant_combo = QComboBox()
        self.enhance_variant_combo.setObjectName("CompactCombo")
        self.enhance_variant_combo.setMinimumWidth(220)
        self.enhance_variant_combo.currentIndexChanged.connect(self._enhance_variant_changed)
        self.enhance_source_label = self._path_label("Select audio in Analyze or Fault Studio first")
        self.enhance_source_label.setObjectName("WorkflowSourceName")
        self.enhance_source_meta = QLabel("No source selected")
        self.enhance_source_meta.setObjectName("InfoText")
        self.enhance_source_meta.setWordWrap(False)
        play = self._button("Play Source", "play_enhance_source", enabled=False)
        play.clicked.connect(self._play_enhance_source)
        source_row.addWidget(source_title)
        source_row.addWidget(self.enhance_variant_combo)
        source_row.addWidget(self.enhance_source_label, 1)
        source_row.addWidget(self.enhance_source_meta)
        source_row.addWidget(play)
        source_layout.addLayout(source_row)
        layout.addWidget(source_panel)
        self.enhance_source_panel = source_panel

        controls_panel, controls_layout = self._panel(
            "Enhancement Settings",
            "Choose automatic processing or tune noise and hum reduction manually.",
        )
        self.enhance_mode_combo = QComboBox()
        self.enhance_mode_combo.setObjectName("InputBox")
        self.enhance_mode_combo.addItem("Automatic", "auto")
        self.enhance_mode_combo.addItem("Manual", "manual")
        self.enhance_mode_combo.setToolTip(
            "Automatic searches safe processing candidates. Manual uses the controls shown below."
        )
        self.enhance_mode_combo.currentIndexChanged.connect(self._enhance_mode_changed)
        self.enhance_noise_enabled = QCheckBox("Reduce noise")
        self.enhance_noise_enabled.setObjectName("FaultCheck")
        self.enhance_noise_enabled.setChecked(True)
        self.enhance_noise_enabled.setToolTip("Enable broadband noise reduction")
        self.enhance_hum_enabled = QCheckBox("Remove hum")
        self.enhance_hum_enabled.setObjectName("FaultCheck")
        self.enhance_hum_enabled.setChecked(True)
        self.enhance_hum_enabled.setToolTip("Enable electrical hum suppression")
        enabled_row = QHBoxLayout()
        enabled_row.addWidget(self.enhance_noise_enabled)
        enabled_row.addWidget(self.enhance_hum_enabled)
        controls_layout.addWidget(self.enhance_mode_combo)
        controls_layout.addLayout(enabled_row)
        strength_label = QLabel("Noise strength")
        strength_label.setObjectName("InfoTitle")
        self.enhance_strength_slider = QSlider(Qt.Horizontal)
        self.enhance_strength_slider.setRange(0, 100)
        self.enhance_strength_slider.setValue(70)
        self.enhance_strength_value = QLabel("70%")
        self.enhance_strength_value.setObjectName("SensitivityValue")
        self.enhance_strength_slider.valueChanged.connect(lambda value: self.enhance_strength_value.setText(f"{value}%"))
        strength_row = QHBoxLayout()
        strength_row.setSpacing(10)
        strength_row.addWidget(strength_label)
        strength_row.addWidget(self.enhance_strength_slider, 1)
        strength_row.addWidget(self.enhance_strength_value)
        controls_layout.addLayout(strength_row)

        controls_grid = QGridLayout()
        noise_label = QLabel("Noise method")
        noise_label.setObjectName("InfoTitle")
        self.enhance_noise_combo = QComboBox()
        self.enhance_noise_combo.setObjectName("InputBox")
        for label, value in (
            ("Automatic (DSP + neural search)", "auto"),
            ("Neural - best available", "neural_auto"),
            ("Neural - DeepFilterNet 3", "neural_deepfilter"),
            ("Neural - ClearVoice", "neural_clearvoice"),
            ("OM-LSA", "omlsa"),
            ("Wiener", "wiener"),
            ("Spectral subtraction", "spectral_subtraction"),
            ("Off", "off"),
        ):
            self.enhance_noise_combo.addItem(label, value)
        hum_label = QLabel("Hum handling")
        hum_label.setObjectName("InfoTitle")
        self.enhance_hum_combo = QComboBox()
        self.enhance_hum_combo.setObjectName("InputBox")
        for label, value in (("Automatic", "auto"), ("50 Hz family", "50"), ("60 Hz family", "60"), ("Off", "off")):
            self.enhance_hum_combo.addItem(label, value)
        floor_label = QLabel("Spectral floor")
        floor_label.setObjectName("InfoTitle")
        self.enhance_floor_spin = QDoubleSpinBox()
        self.enhance_floor_spin.setObjectName("ContributionSpin")
        self.enhance_floor_spin.setRange(-45.0, -8.0)
        self.enhance_floor_spin.setSingleStep(1.0)
        self.enhance_floor_spin.setSuffix(" dB")
        self.enhance_floor_spin.setValue(-18.0)
        self.enhance_floor_spin.setMinimumWidth(138)
        self.enhance_nisqa_check = QCheckBox("NISQA")
        self.enhance_nisqa_check.setObjectName("OptionCheck")
        self.enhance_nisqa_check.setChecked(True)
        self.enhance_nisqa_check.setToolTip(
            "Non-Intrusive Speech Quality Assessment: estimates perceived speech quality without a clean reference."
        )
        self.enhance_dnsmos_check = QCheckBox("DNSMOS")
        self.enhance_dnsmos_check.setObjectName("OptionCheck")
        self.enhance_dnsmos_check.setChecked(True)
        self.enhance_dnsmos_check.setToolTip(
            "Deep Noise Suppression Mean Opinion Score: estimates speech, background and overall quality."
        )
        self.enhance_noise_combo.currentIndexChanged.connect(self._enhance_control_edited)
        self.enhance_hum_combo.currentIndexChanged.connect(self._enhance_control_edited)
        self.enhance_strength_slider.sliderMoved.connect(self._enhance_control_edited)
        self.enhance_floor_spin.editingFinished.connect(self._enhance_control_edited)
        controls_grid.addWidget(noise_label, 0, 0)
        controls_grid.addWidget(self.enhance_noise_combo, 1, 0)
        controls_grid.addWidget(hum_label, 0, 1)
        controls_grid.addWidget(self.enhance_hum_combo, 1, 1)
        controls_grid.addWidget(floor_label, 2, 0)
        controls_grid.addWidget(self.enhance_floor_spin, 2, 1)
        quality_row = QHBoxLayout()
        quality_row.addWidget(self.enhance_nisqa_check)
        quality_row.addWidget(self.enhance_dnsmos_check)
        controls_grid.addLayout(quality_row, 3, 0, 1, 3)
        self.enhance_advanced_button = QPushButton("Advanced Settings")
        self.enhance_advanced_button.setObjectName("DisclosureButton")
        self.enhance_advanced_button.setCheckable(True)
        self.enhance_advanced_host = QFrame()
        self.enhance_advanced_host.setObjectName("AdvancedSettings")
        self.enhance_advanced_host.setLayout(controls_grid)
        self.enhance_advanced_host.setVisible(False)
        self.enhance_advanced_button.toggled.connect(self.enhance_advanced_host.setVisible)
        enhance = self._button("Enhance Audio", "enhance_audio", primary=True, enabled=False)
        enhance.clicked.connect(self._request_enhancement)
        controls_layout.addWidget(self.enhance_advanced_button)
        controls_layout.addWidget(self.enhance_advanced_host)
        controls_layout.addWidget(enhance)
        controls_layout.addStretch(1)
        studio_body.addWidget(controls_panel, 3)
        self.enhance_controls_panel = controls_panel

        result_panel, result_layout = self._panel(
            "Enhanced Result",
            "The enhanced variant becomes available across the application.",
        )
        self.enhancement_status_label = QLabel("No enhanced version yet")
        self.enhancement_status_label.setObjectName("EmptyStateLabel")
        self.enhancement_status_label.setAlignment(Qt.AlignCenter)
        self.enhancement_reason_label = QLabel("Choose a source and create an enhanced version.")
        self.enhancement_reason_label.setObjectName("InfoText")
        self.enhancement_reason_label.setWordWrap(True)
        self.enhancement_output_label = self._path_label("No output available")
        self.enhancement_output_label.setVisible(False)
        play_enhanced = self._button("Preview Enhanced Output", "play_session_enhanced", enabled=False)
        play_enhanced.clicked.connect(self._play_latest_enhanced)
        analyze_enhanced = self._button(
            "Analyze Enhanced Output",
            "analyze_session_enhanced",
            primary=True,
            enabled=False,
        )
        analyze_enhanced.clicked.connect(self._analyze_latest_enhanced)
        enhance_again = self._button("Enhance Again", "regenerate_enhanced_audio", enabled=False)
        enhance_again.clicked.connect(self._request_enhancement)
        file_details = self._button("File Details", "enhancement_file_details", enabled=False)
        file_details.clicked.connect(self._show_enhancement_file_details)
        self.enhance_result_layout = result_layout
        result_layout.addWidget(self.enhancement_status_label)
        result_layout.addWidget(self.enhancement_reason_label)
        result_layout.addWidget(self.enhancement_output_label)
        result_layout.addLayout(self._button_row(play_enhanced, analyze_enhanced))
        result_layout.addLayout(self._button_row(enhance_again, file_details))
        result_layout.addStretch(1)
        studio_body.addWidget(result_panel, 2)
        self.enhance_result_panel = result_panel
        layout.addLayout(studio_body, 1)
        self._enhance_mode_changed(0)
        return page

    def _transcription_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QGridLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(16)
        layout.setVerticalSpacing(14)
        layout.setColumnStretch(0, 5)
        layout.setColumnStretch(1, 4)
        layout.setRowStretch(0, 0)
        layout.setRowStretch(1, 1)

        source_panel, source_layout = self._panel(
            "Audio Source",
            "Choose one recording, then play or transcribe it.",
        )
        source_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        source_panel.setMinimumHeight(198)
        source_panel.setMaximumHeight(214)
        source_layout.setContentsMargins(16, 10, 16, 10)
        source_layout.setSpacing(5)
        self.transcription_source_label = self._path_label("No transcription audio selected")
        self.transcription_source_meta_label = QLabel("Select an audio file for timestamped transcription.")
        self.transcription_source_meta_label.setObjectName("InfoText")
        self.transcription_source_meta_label.setWordWrap(True)
        self.transcription_source_meta_label.setMaximumHeight(34)
        select_button = self._button("Select", "select_transcription_source", primary=True)
        select_button.setToolTip("Select audio for transcription")
        select_button.clicked.connect(self._select_transcription_source)
        play_button = self._button("Play", "play_transcription_source", enabled=False)
        play_button.setToolTip("Play the selected transcription source")
        play_button.clicked.connect(self._play_transcription_source)
        copy_path_button = self._button("Copy", "copy_transcription_path", enabled=False)
        copy_path_button.setToolTip("Copy the selected audio path")
        copy_path_button.clicked.connect(self._copy_transcription_source_path)
        open_source_button = self._button("Open", "open_transcription_source_folder", enabled=False)
        open_source_button.setToolTip("Open the selected audio folder")
        open_source_button.clicked.connect(self._open_transcription_source_folder)
        source_layout.addWidget(self.transcription_source_label)
        source_layout.addWidget(self.transcription_source_meta_label)
        source_actions = QGridLayout()
        source_actions.setHorizontalSpacing(10)
        source_actions.setVerticalSpacing(8)
        for button in (select_button, play_button, copy_path_button, open_source_button):
            button.setFixedHeight(34)
        source_actions.addWidget(select_button, 0, 0)
        source_actions.addWidget(play_button, 0, 1)
        source_actions.addWidget(copy_path_button, 0, 2)
        source_actions.addWidget(open_source_button, 0, 3)
        source_layout.addLayout(source_actions)
        layout.addWidget(source_panel, 0, 0)

        model_panel, model_layout = self._panel(
            "Transcription Setup",
            "Choose the local Whisper engine used for this run.",
        )
        model_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        model_panel.setMinimumHeight(198)
        model_panel.setMaximumHeight(214)
        model_layout.setContentsMargins(16, 10, 16, 10)
        model_layout.setSpacing(5)
        self.transcription_runtime_label = QLabel()
        self.transcription_runtime_label.setObjectName("TranscriptionRuntime")
        self.transcription_runtime_label.setWordWrap(False)
        self.transcription_runtime_label.setFixedHeight(30)
        self.transcription_runtime_label.setToolTip(str(self.transcription_runtime.get("reason", "")))
        model_layout.addWidget(self.transcription_runtime_label)

        self.whisper_model_combo = QComboBox()
        self.whisper_model_combo.setObjectName("TranscriptionCombo")
        recommended_model = str(self.transcription_runtime.get("recommended_model", "base"))
        for label, value in (
            (f"Auto ({recommended_model.title()} recommended)", "auto"),
            ("Tiny - fastest, lowest detail", "tiny"),
            ("Base - lightweight", "base"),
            ("Small - balanced quality and speed", "small"),
            ("Medium - higher quality, slower", "medium"),
        ):
            self.whisper_model_combo.addItem(label, value)
        self.whisper_backend_combo = QComboBox()
        self.whisper_backend_combo.setObjectName("TranscriptionCombo")
        recommended_backend = str(self.transcription_runtime.get("recommended_backend", "none"))
        auto_backend_text = {
            "faster-whisper": "Faster Whisper",
            "openai-whisper": "OpenAI Whisper",
            "none": "No backend available",
        }.get(recommended_backend, recommended_backend)
        for label, value in (
            (f"Auto ({auto_backend_text})", "auto"),
            ("Faster Whisper", "faster-whisper"),
            ("OpenAI Whisper", "openai-whisper"),
        ):
            self.whisper_backend_combo.addItem(label, value)
        backend_model = self.whisper_backend_combo.model()
        backend_availability = {
            "faster-whisper": bool(self.transcription_runtime.get("faster_whisper_available")),
            "openai-whisper": bool(self.transcription_runtime.get("openai_whisper_available")),
        }
        for index in range(self.whisper_backend_combo.count()):
            value = str(self.whisper_backend_combo.itemData(index))
            item = backend_model.item(index) if hasattr(backend_model, "item") else None
            if item is not None and value in backend_availability:
                item.setEnabled(backend_availability[value])

        settings_grid = QGridLayout()
        settings_grid.setHorizontalSpacing(12)
        settings_grid.setVerticalSpacing(6)
        model_label = QLabel("Model")
        model_label.setObjectName("InfoTitle")
        backend_label = QLabel("Backend")
        backend_label.setObjectName("InfoTitle")
        settings_grid.addWidget(model_label, 0, 0)
        settings_grid.addWidget(backend_label, 0, 1)
        settings_grid.addWidget(self.whisper_model_combo, 1, 0)
        settings_grid.addWidget(self.whisper_backend_combo, 1, 1)
        model_layout.addLayout(settings_grid)

        transcribe_button = self._button("Transcribe and Translate", "transcribe_audio", primary=True, enabled=False)
        transcribe_button.setFixedHeight(34)
        transcribe_button.clicked.connect(self._transcribe_audio)
        self.transcription_progress = QProgressBar()
        self.transcription_progress.setObjectName("TranscriptionProgress")
        self.transcription_progress.setRange(0, 100)
        self.transcription_progress.setValue(0)
        self.transcription_progress.setVisible(False)
        self.transcription_status_label = QLabel("Ready when an audio file is selected.")
        self.transcription_status_label.setObjectName("InfoText")
        self.transcription_status_label.setWordWrap(False)
        self.transcription_status_label.setMaximumHeight(18)
        transcription_action_row = QHBoxLayout()
        transcription_action_row.setContentsMargins(0, 0, 0, 0)
        transcription_action_row.setSpacing(10)
        transcription_action_row.addWidget(transcribe_button, 2)
        transcription_action_status = QVBoxLayout()
        transcription_action_status.setContentsMargins(0, 0, 0, 0)
        transcription_action_status.setSpacing(2)
        transcription_action_status.addWidget(self.transcription_status_label)
        transcription_action_status.addWidget(self.transcription_progress)
        transcription_action_row.addLayout(transcription_action_status, 1)
        model_layout.addLayout(transcription_action_row)
        layout.addWidget(model_panel, 0, 1)

        output_panel, output_layout = self._panel("Timestamped Transcript")

        transcript_toolbar = QHBoxLayout()
        transcript_toolbar.setSpacing(8)
        self.transcription_view_combo = QComboBox()
        self.transcription_view_combo.setObjectName("CompactCombo")
        self.transcription_view_combo.addItem("Side by Side", "both")
        self.transcription_view_combo.addItem("Transcript Only", "native")
        self.transcription_view_combo.addItem("Translation Only", "english")
        self.transcription_search = QLineEdit()
        self.transcription_search.setObjectName("CompactInput")
        self.transcription_search.setPlaceholderText("Search transcript")
        search_next = self._button("Find Next", "transcription_find_next")
        search_next.clicked.connect(self._find_next_transcript_match)
        copy_all = self._button("Copy All", "copy_all_transcript", enabled=False)
        copy_all.clicked.connect(self._copy_all_transcripts)
        transcript_toolbar.addWidget(self.transcription_view_combo)
        transcript_toolbar.addWidget(self.transcription_search, 1)
        transcript_toolbar.addWidget(search_next)
        transcript_toolbar.addWidget(copy_all)
        output_layout.addLayout(transcript_toolbar)

        transcript_row = QHBoxLayout()
        transcript_row.setSpacing(14)
        self.native_transcript_widget = QWidget()
        native_column = QVBoxLayout()
        self.native_transcript_widget.setLayout(native_column)
        native_column.setContentsMargins(0, 0, 0, 0)
        native_column.setSpacing(6)
        native_header = QHBoxLayout()
        self.native_transcript_heading = QLabel("Native Language")
        self.native_transcript_heading.setObjectName("TranscriptHeading")
        copy_native = self._button("Copy", "copy_native_transcript", enabled=False)
        copy_native.setToolTip("Copy the timestamped native-language transcript")
        copy_native.setMaximumWidth(100)
        copy_native.clicked.connect(lambda: self._copy_transcript("native"))
        native_header.addWidget(self.native_transcript_heading)
        native_header.addStretch(1)
        native_header.addWidget(copy_native)
        self.native_transcript_text = QTextEdit()
        self.native_transcript_text.setObjectName("TranscriptionText")
        self.native_transcript_text.setReadOnly(True)
        self.native_transcript_text.setLineWrapMode(QTextEdit.WidgetWidth)
        self.native_transcript_text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.native_transcript_text.setPlaceholderText("Native-language segments appear here.")
        native_column.addLayout(native_header)
        native_column.addWidget(self.native_transcript_text, 1)
        self.english_transcript_widget = QWidget()
        english_column = QVBoxLayout()
        self.english_transcript_widget.setLayout(english_column)
        english_column.setContentsMargins(0, 0, 0, 0)
        english_column.setSpacing(6)
        english_header = QHBoxLayout()
        self.english_transcript_heading = QLabel("English Translation")
        self.english_transcript_heading.setObjectName("TranscriptHeading")
        copy_english = self._button("Copy", "copy_english_transcript", enabled=False)
        copy_english.setToolTip("Copy the timestamped English translation")
        copy_english.setMaximumWidth(100)
        copy_english.clicked.connect(lambda: self._copy_transcript("english"))
        english_header.addWidget(self.english_transcript_heading)
        english_header.addStretch(1)
        english_header.addWidget(copy_english)
        self.english_transcript_text = QTextEdit()
        self.english_transcript_text.setObjectName("TranscriptionText")
        self.english_transcript_text.setReadOnly(True)
        self.english_transcript_text.setLineWrapMode(QTextEdit.WidgetWidth)
        self.english_transcript_text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.english_transcript_text.setPlaceholderText("Timestamped English translation appears here.")
        english_column.addLayout(english_header)
        english_column.addWidget(self.english_transcript_text, 1)
        transcript_row.addWidget(self.native_transcript_widget, 1)
        transcript_row.addWidget(self.english_transcript_widget, 1)
        output_layout.addLayout(transcript_row, 1)
        layout.addWidget(output_panel, 1, 0, 1, 2)

        self.whisper_model_combo.currentIndexChanged.connect(self._update_transcription_selection_summary)
        self.whisper_backend_combo.currentIndexChanged.connect(self._update_transcription_selection_summary)
        self.transcription_view_combo.currentIndexChanged.connect(self._update_transcription_view)
        self._update_transcription_selection_summary()
        return page

    def _update_transcription_view(self, _index: int = 0) -> None:
        mode = str(self.transcription_view_combo.currentData() or "both")
        self.native_transcript_widget.setVisible(mode in {"both", "native"})
        self.english_transcript_widget.setVisible(mode in {"both", "english"})

    def _find_next_transcript_match(self) -> None:
        query = self.transcription_search.text().strip()
        if not query:
            return
        mode = str(self.transcription_view_combo.currentData() or "both")
        editors = []
        if mode in {"both", "native"}:
            editors.append(self.native_transcript_text)
        if mode in {"both", "english"}:
            editors.append(self.english_transcript_text)
        for editor in editors:
            if editor.find(query):
                editor.setFocus()
                return
        for editor in editors:
            cursor = editor.textCursor()
            cursor.movePosition(cursor.Start)
            editor.setTextCursor(cursor)
            if editor.find(query):
                editor.setFocus()
                return

    def _copy_all_transcripts(self) -> None:
        native = self.native_transcript_text.toPlainText().strip()
        english = self.english_transcript_text.toPlainText().strip()
        parts = []
        if native:
            parts.append(f"NATIVE TRANSCRIPT\n{native}")
        if english:
            parts.append(f"ENGLISH TRANSLATION\n{english}")
        QApplication.clipboard().setText("\n\n".join(parts))

    def _analysis_context_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("AnalysisContextBar")
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        panel.setMinimumHeight(30)
        panel.setMaximumHeight(32)
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.analysis_mode_combo = QComboBox()
        self.analysis_mode_combo.setObjectName("CompactCombo")
        self.analysis_mode_combo.addItem("Single result", "latest")
        self.analysis_mode_combo.addItem("Compare A / B", "versions")
        self.analysis_mode_combo.setMinimumWidth(154)
        self.analysis_a_combo = QComboBox()
        self.analysis_a_combo.setObjectName("CompactCombo")
        self.analysis_a_combo.setMinimumWidth(180)
        self.analysis_b_combo = QComboBox()
        self.analysis_b_combo.setObjectName("CompactCombo")
        self.analysis_b_combo.setMinimumWidth(180)
        self.analysis_swap_button = self._button("Swap", "analysis_swap")
        self.analysis_swap_button.setFixedHeight(30)
        self.analysis_swap_button.setMinimumWidth(76)
        self.analysis_compare_banner = QLabel("Active audio result")
        self.analysis_compare_banner.setObjectName("SmallCaption")
        self.analysis_compare_banner.setWordWrap(False)
        self.analysis_compare_banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.analysis_compare_banner.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.analysis_mode_title = QLabel("Result view")
        self.analysis_mode_title.setObjectName("FieldLabel")
        self.analysis_version_title = QLabel("Audio version")
        self.analysis_version_title.setObjectName("FieldLabel")
        row.addWidget(self.analysis_mode_title)
        row.addWidget(self.analysis_mode_combo)
        row.addSpacing(4)
        row.addWidget(self.analysis_version_title)
        row.addWidget(self.analysis_a_combo, 2)
        row.addWidget(self.analysis_b_combo, 2)
        row.addWidget(self.analysis_swap_button)
        row.addWidget(self.analysis_compare_banner, 2)
        self.analysis_mode_combo.currentIndexChanged.connect(self._analysis_context_changed)
        self.analysis_a_combo.currentIndexChanged.connect(self._analysis_context_changed)
        self.analysis_b_combo.currentIndexChanged.connect(self._analysis_context_changed)
        self.analysis_swap_button.clicked.connect(self._swap_analysis_sources)
        return panel

    def _inference_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        source_panel, source_layout = self._panel(None, object_name="AnalysisSourcePanel")
        source_panel.setMinimumHeight(122)
        source_panel.setMaximumHeight(134)
        source_layout.setContentsMargins(18, 8, 18, 7)
        source_layout.setSpacing(4)
        source_row = QHBoxLayout()
        source_row.setContentsMargins(0, 0, 0, 0)
        source_row.setSpacing(20)
        self.analysis_source_row = source_row

        source_details = QVBoxLayout()
        source_details.setContentsMargins(0, 0, 0, 0)
        source_details.setSpacing(2)
        source_title = QLabel("SOURCE AUDIO")
        source_title.setObjectName("SectionEyebrow")
        self.selected_audio_label = self._path_label("No audio selected")
        self.selected_audio_label.setObjectName("AnalysisSourcePath")
        self.selected_audio_label.setTextFormat(Qt.PlainText)
        self.selected_audio_label.setWordWrap(False)
        self.selected_audio_label.setFixedHeight(22)
        self.selected_audio_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.selected_audio_meta_label = QLabel("Select a supported audio file to begin.")
        self.selected_audio_meta_label.setObjectName("InfoText")
        self.selected_audio_meta_label.setWordWrap(False)
        self.selected_audio_meta_label.setFixedHeight(17)
        self.selected_audio_meta_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        source_details.addWidget(source_title)
        source_details.addWidget(self.selected_audio_label)
        source_details.addWidget(self.selected_audio_meta_label)
        source_details.addStretch(1)
        self.analysis_source_details_widget = QWidget()
        self.analysis_source_details_widget.setObjectName("AnalysisSourceDetails")
        self.analysis_source_details_widget.setLayout(source_details)
        self.analysis_source_details_widget.setMinimumWidth(320)
        self.analysis_source_details_widget.setMinimumHeight(54)
        source_row.addWidget(self.analysis_source_details_widget, 3)

        actions = QGridLayout()
        actions.setHorizontalSpacing(8)
        actions.setVerticalSpacing(7)
        actions.setRowMinimumHeight(0, 32)
        actions.setRowMinimumHeight(1, 22)
        select_button = self._button("Select Audio", "select_audio")
        select_button.clicked.connect(self._select_inference_audio)
        play_button = self._button("Play Source", "play_audio", enabled=False)
        play_button.clicked.connect(self._play_selected_audio)
        analyze_button = self._button("Analyze Audio", "analyze_audio", primary=True, enabled=False)
        analyze_button.clicked.connect(self._analyze_selected_audio)
        copy_button = self._button("Copy Path", "copy_audio_path", enabled=False)
        copy_button.clicked.connect(self._copy_selected_audio_path)
        folder_button = self._button("Open Folder", "open_audio_folder", enabled=False)
        folder_button.clicked.connect(self._open_selected_audio_folder)
        for button in (select_button, play_button, analyze_button):
            button.setFixedHeight(32)
        more_actions = QPushButton("More actions")
        more_actions.setObjectName("AnalysisMoreActionsButton")
        more_actions.setFixedHeight(22)
        self.analysis_more_actions_button = more_actions
        more_menu = QMenu(more_actions)
        copy_action = more_menu.addAction("Copy audio path")
        folder_action = more_menu.addAction("Open containing folder")
        copy_action.triggered.connect(self._copy_selected_audio_path)
        folder_action.triggered.connect(self._open_selected_audio_folder)
        more_menu.aboutToShow.connect(
            lambda: (
                copy_action.setEnabled(bool(self.selected_audio_path and self.selected_audio_path.exists())),
                folder_action.setEnabled(bool(self.selected_audio_path and self.selected_audio_path.parent.exists())),
            )
        )
        more_actions.setMenu(more_menu)
        copy_button.setVisible(False)
        folder_button.setVisible(False)
        actions.addWidget(select_button, 0, 0)
        actions.addWidget(play_button, 0, 1)
        actions.addWidget(analyze_button, 0, 2)
        actions.addWidget(more_actions, 1, 0, 1, 2)
        self.analysis_progress_caption = QLabel("Waiting for analysis")
        self.analysis_progress_caption.setObjectName("AnalysisProgressCaption")
        self.analysis_progress_caption.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        actions.addWidget(self.analysis_progress_caption, 1, 2)
        for column in range(3):
            actions.setColumnStretch(column, 1)
        self.analysis_actions_widget = QWidget()
        self.analysis_actions_widget.setObjectName("AnalysisSourceActions")
        self.analysis_actions_widget.setLayout(actions)
        self.analysis_actions_widget.setMinimumWidth(450)
        self.analysis_actions_widget.setMinimumHeight(61)
        source_row.addWidget(self.analysis_actions_widget, 2)
        source_layout.addLayout(source_row)

        self.analysis_context_widget = self._analysis_context_panel()

        sensitivity_row = QHBoxLayout()
        sensitivity_row.setContentsMargins(0, 0, 0, 0)
        sensitivity_row.setSpacing(8)
        self.sensitivity_title_label = QLabel("Reporting sensitivity")
        self.sensitivity_title_label.setObjectName("FieldLabel")
        self.sensitivity_slider = QSlider(Qt.Horizontal)
        self.sensitivity_slider.setObjectName("SensitivitySlider")
        self.sensitivity_slider.setRange(0, 100)
        self.sensitivity_slider.setValue(50)
        self.sensitivity_slider.setSingleStep(1)
        self.sensitivity_slider.setPageStep(5)
        self.sensitivity_slider.setToolTip(
            "Changes fault reporting thresholds only. It never changes model, classifier, DSP, or fusion scores."
        )
        self.sensitivity_value_label = QLabel("Neutral · 50%")
        self.sensitivity_value_label.setObjectName("SensitivityValue")
        self.sensitivity_slider.valueChanged.connect(self._sensitivity_slider_changed)
        sensitivity_row.addWidget(self.sensitivity_title_label)
        sensitivity_row.addWidget(self.sensitivity_slider, 2)
        sensitivity_row.addWidget(self.sensitivity_value_label)
        self.analysis_sensitivity_widget = QWidget()
        self.analysis_sensitivity_widget.setLayout(sensitivity_row)
        context_row = QHBoxLayout()
        context_row.setContentsMargins(0, 0, 0, 0)
        context_row.setSpacing(18)
        context_row.addWidget(self.analysis_context_widget, 3)
        context_row.addWidget(self.analysis_sensitivity_widget, 2)
        source_layout.addLayout(context_row)
        outer.addWidget(source_panel)

        canvas = QWidget()
        layout = QGridLayout(canvas)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        layout.setRowStretch(0, 1)
        layout.setRowStretch(1, 1)
        self.analysis_grid_layout = layout

        self.input_audio_panel = source_panel

        self.prediction_badge = QLabel("No prediction")
        self.confidence_label = self._value_label("--")
        self.segment_label = self._value_label("--")
        self.margin_label = self._value_label("--")
        self.agreement_label = self._value_label("--")
        self.multi_fault_badge = QLabel("Multi-fault evidence: --")

        votes_panel, votes_layout = self._panel(
            "Analysis Finding",
            None,
        )
        votes_layout.setContentsMargins(14, 9, 14, 9)
        votes_layout.setSpacing(5)
        self.evidence_votes_panel = votes_panel
        self.analysis_summary_title = votes_panel.findChild(QLabel, "PanelTitle")
        self.analysis_summary_container = QWidget()
        self.analysis_summary_layout = QVBoxLayout(self.analysis_summary_container)
        self.analysis_summary_layout.setContentsMargins(0, 0, 0, 0)
        self.analysis_summary_layout.setSpacing(6)

        severity_body = QHBoxLayout()
        severity_body.setContentsMargins(0, 2, 0, 0)
        severity_body.setSpacing(14)

        finding_widget = QWidget()
        finding_widget.setObjectName("AnalysisFindingColumn")
        finding_details = QVBoxLayout(finding_widget)
        finding_details.setContentsMargins(0, 0, 0, 0)
        finding_details.setSpacing(6)
        self.analysis_result_eyebrow = QLabel("CURRENT CONDITION")
        self.analysis_result_eyebrow.setObjectName("SectionEyebrow")
        self.analysis_result_headline = QLabel("Awaiting analysis")
        self.analysis_result_headline.setObjectName("AnalysisHeadline")
        self.analysis_result_headline.setWordWrap(True)
        self.analysis_result_explanation = QLabel("Select an audio source and run analysis.")
        self.analysis_result_explanation.setObjectName("InfoText")
        self.analysis_result_explanation.setWordWrap(True)
        self.analysis_detected_faults = QLabel("Reported faults   --")
        self.analysis_detected_faults.setObjectName("DetectedFaultStrip")
        self.analysis_detected_faults.setWordWrap(True)
        finding_details.addWidget(self.analysis_result_eyebrow)
        finding_details.addWidget(self.analysis_result_headline)
        finding_details.addWidget(self.analysis_result_explanation)
        finding_details.addWidget(self.analysis_detected_faults)
        finding_details.addStretch(1)

        finding_divider = QFrame()
        finding_divider.setObjectName("AnalysisFindingDivider")
        finding_divider.setFrameShape(QFrame.VLine)
        finding_divider.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

        score_widget = QWidget()
        score_widget.setObjectName("AnalysisScoreColumn")
        score_details = QVBoxLayout(score_widget)
        score_details.setContentsMargins(0, 0, 0, 0)
        score_details.setSpacing(6)
        self.analysis_score_eyebrow = QLabel("FAULT EVIDENCE")
        self.analysis_score_eyebrow.setObjectName("SectionEyebrow")
        self.analysis_severity_caption = QLabel("--")
        self.analysis_severity_caption.setObjectName("SeverityScore")
        self.analysis_severity_ring = SemanticScale()
        self.analysis_severity_ring.set_single(0.0)
        score_details.addWidget(self.analysis_score_eyebrow)
        score_details.addWidget(self.analysis_severity_caption)
        score_details.addWidget(self.analysis_severity_ring)
        score_details.addStretch(1)

        severity_body.addWidget(finding_widget, 6)
        severity_body.addWidget(finding_divider)
        severity_body.addWidget(score_widget, 5)
        self._display_bind("main/condition", "Main Analysis", "Condition and reported faults", finding_widget, finding_divider)
        self._display_bind("main/severity", "Main Analysis", "Severity score and scale", score_widget)
        for key, label, widget in (
            ("headline", "Condition headline", self.analysis_result_headline),
            ("explanation", "Condition explanation", self.analysis_result_explanation),
            ("detected", "Reported fault names", self.analysis_detected_faults),
            ("score", "Severity number", self.analysis_severity_caption),
            ("scale", "Severity scale", self.analysis_severity_ring),
        ):
            self._display_bind("main/summary/" + key, "Main Analysis - Summary", label, widget)
        self.analysis_summary_layout.addLayout(severity_body, 1)
        votes_layout.addWidget(self.analysis_summary_container, 1)
        layout.addWidget(votes_panel, 0, 0)

        evidence_panel, evidence_layout = self._panel(
            "Fault Evidence",
            None,
        )
        evidence_layout.setContentsMargins(12, 8, 12, 8)
        evidence_layout.setSpacing(2)
        self.analysis_evidence_summary = QLabel(
            '<span style="color:#ffad42">●</span> A&nbsp;&nbsp;&nbsp;'
            '<span style="color:#35d4ca">●</span> B&nbsp;&nbsp;&nbsp;'
            '<span style="color:#ff6678">▲</span> Worse&nbsp;&nbsp;&nbsp;'
            '<span style="color:#32d38f">▼</span> Improved'
        )
        self.analysis_evidence_summary.setObjectName("EvidenceSummaryStrip")
        self.analysis_evidence_summary.setTextFormat(Qt.RichText)
        self.analysis_evidence_summary.setWordWrap(False)
        evidence_layout.addWidget(self.analysis_evidence_summary)
        evidence_scale_legend = QHBoxLayout()
        lower = QLabel("Less fault evidence")
        lower.setObjectName("ScaleCaption")
        higher = QLabel("More fault evidence = worse")
        higher.setObjectName("ScaleCaption")
        higher.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        evidence_scale_legend.addWidget(lower)
        evidence_scale_legend.addStretch(1)
        evidence_scale_legend.addWidget(higher)
        evidence_layout.addLayout(evidence_scale_legend)
        fixed_faults = (
            "noise", "hum_interference", "clipping", "band_limited", "frequency_drift", "fading"
        )
        for fault in fixed_faults:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            name = QLabel(self._title_label(fault))
            name.setObjectName("EvidenceFaultName")
            name.setMinimumWidth(118)
            scale = EvidenceScale()
            value = QLabel("--")
            value.setObjectName("EvidenceFaultValue")
            value.setMinimumWidth(72)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row_layout.addWidget(name)
            row_layout.addWidget(scale, 1)
            row_layout.addWidget(value)
            self.analysis_evidence_rows[fault] = row
            self.analysis_evidence_name_labels[fault] = name
            self.analysis_evidence_scales[fault] = scale
            self.analysis_evidence_values[fault] = value
            evidence_layout.addWidget(row)
        evidence_layout.addStretch(1)
        layout.addWidget(evidence_panel, 0, 1)
        self._display_bind("main/fault_evidence", "Main Analysis", "Fault evidence panel", evidence_panel)
        for fault, row in self.analysis_evidence_rows.items():
            self._display_bind(f"main/fault/{fault}", "Main Analysis - Faults", self._title_label(fault), row)

        composition_panel, composition_layout = self._panel(
            "Estimated Recording Composition",
            "Threshold-calibrated class allocation across analyzed windows; Healthy plus all six faults total 100%.",
        )
        composition_layout.setContentsMargins(14, 9, 14, 9)
        composition_layout.setSpacing(6)
        self.confidence_composition_panel = composition_panel
        self.analysis_composition_title = composition_panel.findChild(QLabel, "PanelTitle")
        self.analysis_composition_note = composition_panel.findChild(QLabel, "PanelSubtitle")

        self.analysis_composition_single_widget = QWidget()
        single_body = QHBoxLayout(self.analysis_composition_single_widget)
        single_body.setContentsMargins(0, 0, 0, 0)
        single_body.setSpacing(14)
        self.analysis_composition_pie = CompositionPie()
        self.analysis_composition_pie.setMinimumSize(156, 156)
        self.analysis_composition_pie.setMaximumSize(196, 196)
        single_body.addWidget(self.analysis_composition_pie, 0, Qt.AlignCenter)
        self.composition_list_layout = QVBoxLayout()
        self.composition_list_layout.setSpacing(2)
        for label in CLASS_LABELS:
            self.composition_list_layout.addWidget(self._composition_row(label))
        self.composition_list_layout.addStretch(1)
        single_body.addLayout(self.composition_list_layout, 1)
        composition_layout.addWidget(self.analysis_composition_single_widget, 1)

        self.analysis_composition_compare_widget = QWidget()
        compare_body = QHBoxLayout(self.analysis_composition_compare_widget)
        compare_body.setContentsMargins(0, 0, 0, 0)
        compare_body.setSpacing(8)
        for side in ("a", "b"):
            column_widget = QWidget()
            column = QVBoxLayout(column_widget)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(2)
            heading = QLabel("A" if side == "a" else "B")
            heading.setObjectName("ComparisonPieTitle")
            heading.setAlignment(Qt.AlignCenter)
            pie = CompositionPie()
            pie.setMinimumSize(104, 104)
            pie.setMaximumSize(112, 112)
            column.addWidget(heading)
            column.addWidget(pie, 1, Qt.AlignCenter)
            setattr(self, f"analysis_composition_compare_{side}_label", heading)
            setattr(self, f"analysis_composition_pie_{side}", pie)
            compare_body.addWidget(column_widget, 0)
        legend_frame = QFrame()
        legend_frame.setObjectName("CompositionCompareLegend")
        self.analysis_composition_compare_legend = QVBoxLayout(legend_frame)
        self.analysis_composition_compare_legend.setContentsMargins(8, 4, 8, 4)
        self.analysis_composition_compare_legend.setSpacing(3)
        compare_body.addWidget(legend_frame, 1)
        self.analysis_composition_compare_widget.setVisible(False)
        composition_layout.addWidget(self.analysis_composition_compare_widget, 1)
        layout.addWidget(composition_panel, 1, 0)
        self._display_bind("main/composition", "Main Analysis", "Recording composition", composition_panel)

        confidence_pie_panel, confidence_pie_layout = self._panel(
            "Usable Speech",
            None,
        )
        confidence_pie_layout.setContentsMargins(14, 9, 14, 9)
        confidence_pie_layout.setSpacing(6)
        self.normalized_confidence_panel = confidence_pie_panel
        self.analysis_secondary_title = confidence_pie_panel.findChild(QLabel, "PanelTitle")
        self.analysis_secondary_note = confidence_pie_panel.findChild(QLabel, "PanelSubtitle")
        coverage_body = QVBoxLayout()
        coverage_body.setSpacing(7)
        coverage_details = QVBoxLayout()
        coverage_details.setSpacing(5)
        self.analysis_coverage_caption = QLabel("Awaiting analysis")
        self.analysis_coverage_caption.setObjectName("AnalysisHeadline")
        coverage_details.addWidget(self.analysis_coverage_caption)
        self.analysis_coverage_ring = SemanticScale(
            labels=("Very Low", "Limited", "Adequate", "Strong"),
            colors=("#4b1722", "#514218", "#123c32", "#0d4a3a"),
        )
        coverage_details.addWidget(self.analysis_coverage_ring)
        self.analysis_active_speech_bar, self.analysis_active_speech_value = self._analysis_coverage_row(
            "Active speech", coverage_details, "CoverageActiveBar"
        )
        self.analysis_silence_bar, self.analysis_silence_value = self._analysis_coverage_row(
            "Silence / idle", coverage_details, "CoverageSilenceBar"
        )
        self.analysis_window_summary = QLabel("Analysis windows unavailable")
        self.analysis_window_summary.setObjectName("AnalysisWindowSummary")
        self.analysis_window_summary.setWordWrap(True)
        coverage_details.addWidget(self.analysis_window_summary)
        self._display_bind("main/windows", "Main Analysis - Speech", "Analysis window count", self.analysis_window_summary)
        self._display_bind("main/speech_scale", "Main Analysis - Speech", "Speech condition and scale", self.analysis_coverage_caption, self.analysis_coverage_ring)
        coverage_details.addStretch(1)
        coverage_body.addLayout(coverage_details)
        confidence_pie_layout.addLayout(coverage_body, 1)
        layout.addWidget(confidence_pie_panel, 1, 1)
        self._display_bind("main/speech", "Main Analysis", "Usable speech panel", confidence_pie_panel)
        outer.addWidget(canvas, 1)
        # The context renderer reads the result-panel widgets above, so defer
        # its first pass until the complete Analysis page exists.
        self._analysis_context_changed()
        return page

    def _seed_display_catalog(self) -> None:
        from src.dsp_engine.evidence_schema import EVIDENCE_GROUPS, PLOT_DEFINITIONS
        for group in EVIDENCE_GROUPS:
            section = "speech_quality" if group["key"] == "speech_preservation" else group["key"]
            for metric in group.get("metrics", []):
                label = metric["label"]
                self.display_preferences.register(metric_key(section, label), f"Detailed - {section.replace('_', ' ').title()} - Values", label)
        for key, plot in PLOT_DEFINITIONS.items():
            self.display_preferences.register("plot/" + key, f"Detailed - {plot.get('group', 'Other').replace('_', ' ').title()} - Plots", plot["title"])
        self.display_preferences.register("detail/model_votes", "Detailed - AI + Fusion - Values", "Model source votes table")
        self.display_preferences.register(
            "interface/metric_info_buttons",
            "Interface - Help",
            "Metric information buttons",
        )
        self._register_display_sections(build_evidence_sections(None, None))

    def _register_display_sections(self, sections) -> None:
        for section in sections:
            for row in section.metric_rows:
                label = str(row.get("metric", ""))
                self.display_preferences.register(metric_key(section.key, label), f"Detailed - {section.title} - Values", label)
            for plot in section.plots:
                key = str(plot.get("key", ""))
                if key:
                    self.display_preferences.register("plot/" + key, f"Detailed - {section.title} - Plots", str(plot.get("title", key)))

    def _display_bind(self, key, group, label, *widgets) -> None:
        self.display_preferences.register(key, group, label)
        self.display_widgets[key] = list(widgets)

    def _apply_display_preferences(self) -> None:
        for key, widgets in self.display_widgets.items():
            enabled = self.display_preferences.visible(key)
            for widget in widgets:
                widget.setVisible(enabled)
        if hasattr(self, "analysis_window_summary"):
            compact = bool(self._analysis_compact_density)
            comparing = str(self.analysis_mode_combo.currentData() or "latest") == "versions"
            self.analysis_window_summary.setVisible(self.display_preferences.visible("main/windows") and not compact)
            self.analysis_result_explanation.setVisible(self.display_preferences.visible("main/summary/explanation") and not (compact and comparing))
        if hasattr(self, "detail_model_votes_container"):
            self.detail_model_votes_container.setVisible(self.display_preferences.visible("detail/model_votes"))
        show_metric_info = self.display_preferences.visible("interface/metric_info_buttons")
        for button in self.findChildren(QToolButton, "MetricInfoButton"):
            button.setVisible(show_metric_info)
        if hasattr(self, "normalized_confidence_panel"):
            panels = [self.evidence_votes_panel, self.display_widgets["main/fault_evidence"][0],
                      self.confidence_composition_panel, self.normalized_confidence_panel]
            self.evidence_votes_panel.setVisible(self.display_preferences.visible("main/condition") or self.display_preferences.visible("main/severity"))
            for panel in panels:
                self.analysis_grid_layout.removeWidget(panel)
            visible = [panel for panel in panels if not panel.isHidden()]
            for i, panel in enumerate(visible):
                self.analysis_grid_layout.addWidget(panel, i // 2, i % 2, 1, 2 if len(visible) % 2 and i == len(visible) - 1 else 1)
            self.analysis_grid_layout.setRowStretch(0, 1 if visible else 0)
            self.analysis_grid_layout.setRowStretch(1, 1 if len(visible) > 2 else 0)

    def _display_preferences_changed(self) -> None:
        self._apply_display_preferences()
        if hasattr(self, "evidence_tabs"):
            self._queue_evidence_refresh()

    def _analysis_context_changed(self, _index: int = 0) -> None:
        if self._comparison_syncing or not hasattr(self, "analysis_mode_combo"):
            return
        mode = str(self.analysis_mode_combo.currentData() or "latest")
        self._last_analysis_context_mode = mode
        comparing = mode == "versions"
        self._update_analysis_source_compact_state()
        for widget in (self.analysis_b_combo, self.analysis_swap_button):
            widget.setVisible(comparing)
        self.analysis_a_combo.setVisible(mode != "journey")
        a_key = str(
            self.analysis_a_combo.currentData()
            or self.active_audio_variant
            or self.audio_session_root_key
        )
        b_key = str(self.analysis_b_combo.currentData() or "") if comparing else ""
        if not comparing:
            self.analysis_b_combo.blockSignals(True)
            self.analysis_b_combo.setCurrentIndex(0)
            self.analysis_b_combo.blockSignals(False)
        if comparing and a_key == b_key:
            root_key = self.audio_session_root_key
            root_index = self.analysis_a_combo.findData(root_key)
            if root_key and root_key != b_key and root_index >= 0:
                self.analysis_a_combo.blockSignals(True)
                self.analysis_a_combo.setCurrentIndex(root_index)
                self.analysis_a_combo.blockSignals(False)
                a_key = root_key
        self._comparison_syncing = True
        try:
            if hasattr(self, "evidence_mode_combo"):
                mode_index = self.evidence_mode_combo.findData("versions" if comparing else "latest")
                if mode_index >= 0:
                    self.evidence_mode_combo.setCurrentIndex(mode_index)
                for source, key in ((self.evidence_a_combo, a_key), (self.evidence_b_combo, b_key)):
                    index = source.findData(key)
                    if index >= 0:
                        source.setCurrentIndex(index)
        finally:
            self._comparison_syncing = False
        if mode == "journey":
            self._render_analysis_journey()
        else:
            self._update_analysis_comparison_banner(a_key, b_key)
            self._render_analysis_context(a_key, b_key)
            if not comparing:
                self._sync_player_to_result(a_key)
        self._update_player_comparison_controls()
        self._evidence_workspace_dirty = True

    def _sync_player_to_result(self, key: str) -> None:
        """Keep single-result playback aligned with the result being inspected."""

        if not key or not hasattr(self, "player_variant_combo"):
            return
        index = self.player_variant_combo.findData(key)
        if index >= 0 and index != self.player_variant_combo.currentIndex():
            self.player_variant_combo.setCurrentIndex(index)

    def _render_analysis_journey(self) -> None:
        triplet = self.audio_journey_triplet
        if not triplet:
            self.analysis_compare_banner.setText(
                "Journey requires a stored source, affected input, and enhanced output."
            )
            return
        keys = tuple(triplet)
        original = self._variant_analysis_result(keys[0])
        enhanced = self._variant_analysis_result(keys[2])
        labels = [
            variant_display_label(self.audio_variants.get(key, {}), self.audio_variants)
            for key in keys
        ]
        self.analysis_compare_banner.setText("Journey overview · " + " → ".join(labels))
        if original is not None and enhanced is not None:
            self._render_analysis_comparison(keys[0], original, keys[2], enhanced)

    def _swap_analysis_sources(self) -> None:
        a_key = str(self.analysis_a_combo.currentData() or "")
        b_key = str(self.analysis_b_combo.currentData() or "")
        if not a_key or not b_key:
            return
        self._comparison_syncing = True
        try:
            a_index = self.analysis_a_combo.findData(b_key)
            b_index = self.analysis_b_combo.findData(a_key)
            if a_index >= 0:
                self.analysis_a_combo.setCurrentIndex(a_index)
            if b_index >= 0:
                self.analysis_b_combo.setCurrentIndex(b_index)
        finally:
            self._comparison_syncing = False
        self._analysis_context_changed()

    def _update_analysis_comparison_banner(self, a_key: str, b_key: str) -> None:
        if not hasattr(self, "analysis_compare_banner"):
            return
        if not b_key:
            item = self.audio_variants.get(a_key, {})
            self.analysis_compare_banner.setText(
                f"Active result: {variant_display_label(item, self.audio_variants)}"
            )
            return
        a_item = self.audio_variants.get(a_key, {})
        b_item = self.audio_variants.get(b_key, {})
        a_result = a_item.get("metadata", {}).get("analysis_result", {}) if isinstance(a_item, dict) else {}
        b_result = b_item.get("metadata", {}).get("analysis_result", {}) if isinstance(b_item, dict) else {}
        a_fusion = a_result.get("fusion", {}) if isinstance(a_result, dict) else {}
        b_fusion = b_result.get("fusion", {}) if isinstance(b_result, dict) else {}
        if not a_fusion or not b_fusion:
            self.analysis_compare_banner.setText(
                f"{variant_display_label(a_item, self.audio_variants)} vs "
                f"{variant_display_label(b_item, self.audio_variants)} · analyze both versions to compare results"
            )
            return
        a_burden = float(a_fusion.get("fault_burden_index", a_fusion.get("fault_burden", 0.0)))
        b_burden = float(b_fusion.get("fault_burden_index", b_fusion.get("fault_burden", 0.0)))
        self.analysis_compare_banner.setText(
            f"{variant_display_label(a_item, self.audio_variants)} → "
            f"{variant_display_label(b_item, self.audio_variants)}  ·  "
            f"Fault Burden Index {a_burden * 100:.1f}% → {b_burden * 100:.1f}% "
            f"({(b_burden - a_burden) * 100:+.1f} pp)"
        )

    def _variant_analysis_result(self, key: str) -> dict[str, Any] | None:
        item = self.audio_variants.get(key, {})
        metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
        result = metadata.get("analysis_result") if isinstance(metadata, dict) else None
        return result if isinstance(result, dict) else None

    def _clear_analysis_compare_composition(self) -> None:
        for widget in self.analysis_compare_composition_widgets:
            widget.setParent(None)
            widget.deleteLater()
        self.analysis_compare_composition_widgets.clear()
        if hasattr(self, "analysis_composition_compare_widget"):
            self.analysis_composition_compare_widget.setVisible(False)
        if hasattr(self, "analysis_composition_single_widget"):
            self.analysis_composition_single_widget.setVisible(True)

    def _render_analysis_context(self, a_key: str, b_key: str) -> None:
        if self._rendering_analysis_context:
            return
        result_a = self._variant_analysis_result(a_key)
        result_b = self._variant_analysis_result(b_key) if b_key else None
        if result_b is None:
            self._clear_analysis_compare_composition()
            if self.analysis_summary_title is not None:
                self.analysis_summary_title.setText("Analysis Finding")
            if self.analysis_composition_title is not None:
                self.analysis_composition_title.setText("Estimated Recording Composition")
            if self.analysis_composition_note is not None:
                self.analysis_composition_note.setText(
                    "Threshold-calibrated class allocation across analyzed windows; Healthy plus all six faults total 100%."
                )
                self.analysis_composition_note.setVisible(not bool(self._analysis_compact_density))
            if self.analysis_secondary_title is not None:
                self.analysis_secondary_title.setText("Usable Speech")
            if self.analysis_secondary_note is not None:
                self.analysis_secondary_note.setVisible(False)
            if result_a is not None:
                self._rendering_analysis_context = True
                try:
                    self.set_prediction_result(result_a)
                finally:
                    self._rendering_analysis_context = False
            return
        if result_a is None:
            return
        self._render_analysis_comparison(a_key, result_a, b_key, result_b)

    def _render_analysis_comparison(
        self,
        a_key: str,
        result_a: dict[str, Any],
        b_key: str,
        result_b: dict[str, Any],
    ) -> None:
        QTimer.singleShot(0, self._apply_display_preferences)
        fusion_a = result_a.get("fusion", {}) if isinstance(result_a.get("fusion"), dict) else {}
        fusion_b = result_b.get("fusion", {}) if isinstance(result_b.get("fusion"), dict) else {}
        burden_a = float(fusion_a.get("fault_burden_index", fusion_a.get("fault_burden", 0.0)))
        burden_b = float(fusion_b.get("fault_burden_index", fusion_b.get("fault_burden", 0.0)))
        label_a = variant_display_label(
            self.audio_variants.get(a_key, {}), self.audio_variants
        )
        label_b = variant_display_label(
            self.audio_variants.get(b_key, {}), self.audio_variants
        )

        if self.analysis_summary_title is not None:
            self.analysis_summary_title.setText("Analysis Finding · Comparison")
        self.analysis_severity_ring.set_compare(burden_a, burden_b)
        self.analysis_severity_caption.setText(
            f"{burden_a * 100:.1f} → {burden_b * 100:.1f} / 100"
        )
        detected_a = list(fusion_a.get("detected_faults", []) or [])
        detected_b = list(fusion_b.get("detected_faults", []) or [])
        faults_a = ", ".join(self._title_label(item) for item in detected_a) or "None"
        faults_b = ", ".join(self._title_label(item) for item in detected_b) or "None"
        headline, explanation, state = analysis_comparison_state(
            burden_a,
            burden_b,
            detected_a,
            detected_b,
        )
        severity_color = {
            "good": "#32d38f",
            "fault": "#ff6678",
            "watch": "#ffad32",
        }[state]
        self.analysis_result_eyebrow.setText("COMPARISON RESULT")
        self.analysis_score_eyebrow.setText("FAULT EVIDENCE · BEFORE → AFTER")
        self.analysis_result_headline.setText(headline)
        self.analysis_result_headline.setStyleSheet(f"color: {severity_color};")
        self.analysis_severity_caption.setStyleSheet(f"color: {severity_color};")
        self.analysis_result_explanation.setText(explanation)
        self.analysis_detected_faults.setText(
            f"Reported faults   {label_a}: {faults_a}   →   {label_b}: {faults_b}"
        )
        self._render_analysis_evidence_comparison(result_a, result_b, label_a, label_b)

        if self.analysis_composition_title is not None:
            self.analysis_composition_title.setText("Estimated Recording Composition · Comparison")
        if self.analysis_composition_note is not None:
            self.analysis_composition_note.setText(
                "Paired threshold-calibrated composition estimates; each selected version totals 100%."
            )
            self.analysis_composition_note.setVisible(not bool(self._analysis_compact_density))
        self._clear_analysis_compare_composition()
        self.analysis_composition_single_widget.setVisible(False)
        self.analysis_composition_compare_widget.setVisible(True)
        composition_a = {
            label: share
            for label, _score, share, _decision in self._normalized_composition_items(result_a)
        }
        composition_b = {
            label: share
            for label, _score, share, _decision in self._normalized_composition_items(result_b)
        }
        labels = sorted(
            set(composition_a) | set(composition_b),
            key=lambda label: max(float(composition_a.get(label, 0.0)), float(composition_b.get(label, 0.0))),
            reverse=True,
        )
        pie_a_items = [
            (label, float(composition_a.get(label, 0.0)), self._class_color(label))
            for label in labels
            if float(composition_a.get(label, 0.0)) > 0.0
        ]
        pie_b_items = [
            (label, float(composition_b.get(label, 0.0)), self._class_color(label))
            for label in labels
            if float(composition_b.get(label, 0.0)) > 0.0
        ]
        self.analysis_composition_pie_a.set_items(pie_a_items, "A\n100%")
        self.analysis_composition_pie_b.set_items(pie_b_items, "B\n100%")
        self.analysis_composition_compare_a_label.setText(f"A · {label_a}")
        self.analysis_composition_compare_b_label.setText(f"B · {label_b}")

        header = QWidget()
        header_layout = QGridLayout(header)
        header_layout.setContentsMargins(8, 0, 8, 2)
        header_layout.setHorizontalSpacing(8)
        for column, title in enumerate(("Class", "A", "B", "Change")):
            heading = QLabel(title)
            heading.setObjectName("SmallCaption")
            heading.setAlignment(Qt.AlignRight | Qt.AlignVCenter if column else Qt.AlignLeft | Qt.AlignVCenter)
            header_layout.addWidget(heading, 0, column)
        header_layout.setColumnStretch(0, 1)
        self.analysis_composition_compare_legend.addWidget(header)
        self.analysis_compare_composition_widgets.append(header)

        for label in labels:
            compact_density = bool(self._analysis_compact_density)
            frame = QFrame()
            frame.setObjectName("CompositionRow")
            grid = QGridLayout(frame)
            grid.setContentsMargins(6 if compact_density else 8, 1 if compact_density else 3, 6 if compact_density else 8, 1 if compact_density else 3)
            grid.setHorizontalSpacing(6 if compact_density else 8)
            grid.setVerticalSpacing(0)
            name_widget = QWidget()
            name_row = QHBoxLayout(name_widget)
            name_row.setContentsMargins(0, 0, 0, 0)
            name_row.setSpacing(6)
            swatch = QLabel()
            swatch.setFixedSize(10, 10)
            swatch.setStyleSheet(
                f"background: {self._class_color(label)}; border-radius: 5px;"
            )
            name = QLabel(self._title_label(label))
            name.setObjectName("ProbabilityName")
            name_row.addWidget(swatch)
            name_row.addWidget(name)
            grid.addWidget(name_widget, 0, 0)
            value_a = float(composition_a.get(label, 0.0))
            value_b = float(composition_b.get(label, 0.0))
            for column, value in ((1, value_a), (2, value_b)):
                number = QLabel(f"{value * 100:.1f}%")
                number.setObjectName("ProbabilityValue")
                number.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                number.setFixedWidth(46)
                grid.addWidget(number, 0, column)
            delta_share = value_b - value_a
            improvement = delta_share >= 0 if label == "healthy" else delta_share <= 0
            if abs(delta_share) < 0.0005:
                delta_color, delta_background = "#9fb1c8", "#132033"
            elif improvement:
                delta_color, delta_background = "#32d38f", "#103328"
            else:
                delta_color, delta_background = "#ff6678", "#3b1720"
            delta_label = QLabel(f"{delta_share * 100:+.1f} pp")
            delta_label.setAlignment(Qt.AlignCenter)
            delta_label.setMinimumWidth(62)
            delta_label.setStyleSheet(
                f"color: {delta_color}; background: {delta_background}; "
                "border: 1px solid #2b405b; border-radius: 8px; padding: 2px 6px;"
            )
            grid.addWidget(delta_label, 0, 3)
            grid.setColumnStretch(0, 1)
            frame.setMinimumHeight(21 if compact_density else 28)
            frame.setMaximumHeight(24 if compact_density else 32)
            self.analysis_composition_compare_legend.addWidget(frame)
            self.analysis_compare_composition_widgets.append(frame)
        if self.analysis_secondary_title is not None:
            self.analysis_secondary_title.setText("Usable Speech · Comparison")
        if self.analysis_secondary_note is not None:
            self.analysis_secondary_note.setVisible(False)
        self._render_speech_coverage_comparison(result_a, result_b, label_a, label_b)
        if hasattr(self, "analysis_progress_caption"):
            self.analysis_progress_caption.setText(
                f"Compared · {int(result_a.get('segments_analyzed', 0) or 0)} / "
                f"{int(result_b.get('segments_analyzed', 0) or 0)} windows"
            )

    def _render_analysis_evidence_comparison(
        self,
        result_a: dict[str, Any],
        result_b: dict[str, Any],
        label_a: str,
        label_b: str,
    ) -> None:
        def value_map(result: dict[str, Any]) -> dict[str, float]:
            fusion = result.get("fusion", {}) if isinstance(result.get("fusion"), dict) else {}
            scores = fusion.get("scores", {}) if isinstance(fusion.get("scores"), dict) else {}
            values = {label: float(value) for label, value, _decision in self._fault_confidence_items(result)}
            for label, value in scores.items():
                values.setdefault(str(label), float(value))
            return values

        values_a = value_map(result_a)
        values_b = value_map(result_b)
        for fault, scale in self.analysis_evidence_scales.items():
            before = float(values_a.get(fault, 0.0))
            after = float(values_b.get(fault, 0.0))
            scale.set_compare(before, after)
            delta = after - before
            if abs(delta) <= 0.005:
                delta_text, color = "• 0.0", "#a9bad0"
            elif delta > 0:
                delta_text, color = f"▲ +{delta * 100:.1f}", "#ff6678"
            else:
                delta_text, color = f"▼ {delta * 100:.1f}", "#32d38f"
            value_label = self.analysis_evidence_values[fault]
            value_label.setText(
                f'<span style="color:#dce8f5">{before * 100:.1f} → {after * 100:.1f}</span>'
                f'&nbsp;&nbsp;<span style="color:{color}">{delta_text}</span>'
            )
            value_label.setTextFormat(Qt.RichText)
            value_label.setStyleSheet("")
            if fault in self.analysis_evidence_name_labels:
                self.analysis_evidence_name_labels[fault].setStyleSheet("")
        self.analysis_evidence_summary.setText(
            f'<span style="color:#ffad42">●</span> A / {escape(label_a)}&nbsp;&nbsp;&nbsp;'
            f'<span style="color:#35d4ca">●</span> B / {escape(label_b)}&nbsp;&nbsp;&nbsp;'
            '<span style="color:#ff6678">▲</span> Worse&nbsp;&nbsp;&nbsp;'
            '<span style="color:#32d38f">▼</span> Improved'
        )

    def _render_speech_coverage_comparison(
        self,
        result_a: dict[str, Any],
        result_b: dict[str, Any],
        label_a: str,
        label_b: str,
    ) -> None:
        coverage_a, _ = self._result_speech_coverage(result_a)
        coverage_b, _ = self._result_speech_coverage(result_b)
        if coverage_a is None or coverage_b is None:
            self._render_speech_coverage(result_b)
            self.analysis_window_summary.setText("Comparable speech coverage is unavailable for one version.")
            return
        idle_a = 1.0 - coverage_a
        idle_b = 1.0 - coverage_b
        self.analysis_coverage_ring.set_compare(coverage_a, coverage_b)
        coverage_delta = coverage_b - coverage_a
        self.analysis_coverage_caption.setText(
            f"{self._speech_coverage_status(coverage_b).upper()} SPEECH · "
            f"{coverage_a * 100:.1f}% → {coverage_b * 100:.1f}% · "
            f"{'▲' if coverage_delta > 0.005 else '▼' if coverage_delta < -0.005 else '•'} "
            f"{abs(coverage_delta) * 100:.1f} pp"
        )
        self.analysis_active_speech_bar.setValue(int(round(coverage_b * 1000)))
        self.analysis_silence_bar.setValue(int(round(idle_b * 1000)))
        self.analysis_active_speech_value.setText(f"{coverage_a * 100:.1f}% → {coverage_b * 100:.1f}%")
        self.analysis_silence_value.setText(f"{idle_a * 100:.1f}% → {idle_b * 100:.1f}%")
        segments_a = int(result_a.get("segments_analyzed", 0) or 0)
        segments_b = int(result_b.get("segments_analyzed", 0) or 0)
        self.analysis_window_summary.setText(
            f"{label_a}: {segments_a} windows   ·   {label_b}: {segments_b} windows"
        )

    def _sensitivity_slider_changed(self, value: int) -> None:
        direction = "Neutral" if value == 50 else "More sensitive" if value > 50 else "More conservative"
        self.sensitivity_value_label.setText(f"{direction} · {value}%")
        self.sensitivity_title_label.setText("Reporting sensitivity")
        self.sensitivity_changed.emit(int(value))

    def _page_changed(self, index: int) -> None:
        """Render expensive secondary workspaces only when they become visible."""

        if hasattr(self, "global_audio_player"):
            self.global_audio_player.setVisible(index != self.PAGE_SYSTEM)
        page_changed = index != self._last_page_index
        self._last_page_index = index
        if page_changed:
            preferred_key = ""
            if index == self.PAGE_FAULT_STUDIO and hasattr(self, "fault_variant_combo"):
                preferred_key = str(self.fault_variant_combo.currentData() or "")
            elif index == self.PAGE_ENHANCE_STUDIO and hasattr(self, "enhance_variant_combo"):
                preferred_key = str(self.enhance_variant_combo.currentData() or "")
            elif index in {self.PAGE_ANALYSIS, self.PAGE_DETAILS}:
                preferred_key = self.active_audio_variant
            if preferred_key and hasattr(self, "player_variant_combo"):
                preferred_index = self.player_variant_combo.findData(preferred_key)
                if preferred_index >= 0:
                    self.player_variant_combo.setCurrentIndex(preferred_index)
            elif index == self.PAGE_TRANSCRIPTION and self.transcription_source_path is not None:
                self._load_audio_file(self.transcription_source_path, autoplay=False)
        if index == self.PAGE_ENHANCE_STUDIO:
            self._update_enhance_layout()
        if index == self.PAGE_DETAILS and self._evidence_workspace_dirty:
            self._queue_evidence_refresh()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        width = int(event.size().width())
        self.sidebar.setFixedWidth(208 if width < 1680 else 224)
        self._update_analysis_source_compact_state(event.size().width())
        self._update_analysis_density_state(event.size().width(), event.size().height())
        self._update_evidence_compact_state(event.size().width(), event.size().height())
        if hasattr(self, "enhance_grid"):
            self._update_enhance_layout(event.size().width())

    def _update_evidence_compact_state(
        self,
        window_width: int | None = None,
        window_height: int | None = None,
    ) -> None:
        """Reflow detailed evidence instead of squeezing it at different aspect ratios."""

        if not hasattr(self, "evidence_toolbar_grid"):
            return
        width = int(window_width if window_width is not None else self.width())
        height = int(window_height if window_height is not None else self.height())
        content_width = width - self.sidebar.width() - 64
        compact_toolbar = content_width < 1180
        stacked_workspace = content_width < 1040 or (height > width and content_width < 1320)
        if self.evidence_toolbar_title is not None:
            self.evidence_toolbar_title.setVisible(False)
        if self.evidence_toolbar_subtitle is not None:
            self.evidence_toolbar_subtitle.setVisible(False)
        if self._evidence_toolbar_compact is not compact_toolbar:
            grid = self.evidence_toolbar_grid
            for widget in self.evidence_toolbar_widgets:
                grid.removeWidget(widget)
            (
                mode_label,
                mode_combo,
                a_label,
                a_combo,
                play_a,
                b_label,
                b_combo,
                play_b,
                swap_button,
                plot_label,
                plot_combo,
            ) = self.evidence_toolbar_widgets
            if compact_toolbar:
                grid.addWidget(mode_label, 0, 0)
                grid.addWidget(mode_combo, 0, 1)
                grid.addWidget(a_label, 0, 2)
                grid.addWidget(a_combo, 0, 3)
                grid.addWidget(play_a, 0, 4)
                grid.addWidget(b_label, 1, 0)
                grid.addWidget(b_combo, 1, 1, 1, 2)
                grid.addWidget(play_b, 1, 3)
                grid.addWidget(swap_button, 1, 4)
                grid.addWidget(plot_label, 1, 5)
                grid.addWidget(plot_combo, 1, 6)
                grid.setColumnStretch(1, 2)
                grid.setColumnStretch(3, 3)
                grid.setColumnStretch(6, 2)
            else:
                grid.addWidget(mode_label, 0, 0)
                grid.addWidget(mode_combo, 0, 1)
                grid.addWidget(a_label, 0, 2)
                grid.addWidget(a_combo, 0, 3)
                grid.addWidget(play_a, 0, 4)
                grid.addWidget(b_label, 0, 5)
                grid.addWidget(b_combo, 0, 6)
                grid.addWidget(play_b, 0, 7)
                grid.addWidget(swap_button, 0, 8)
                grid.addWidget(plot_label, 0, 9)
                grid.addWidget(plot_combo, 0, 10)
                grid.setColumnStretch(3, 3)
                grid.setColumnStretch(6, 3)
                grid.setColumnStretch(10, 1)
            self._evidence_toolbar_compact = compact_toolbar
            self._evidence_mode_changed(self.evidence_mode_combo.currentIndex())
        if self._evidence_compact_layout is not stacked_workspace:
            direction = QBoxLayout.TopToBottom if stacked_workspace else QBoxLayout.LeftToRight
            for key, workspace_layout in self.evidence_workspace_layouts.items():
                workspace_layout.setDirection(direction)
                workspace_layout.setSpacing(8 if stacked_workspace else 12)
                metric_panel = self.evidence_metric_panels.get(key)
                plot_panel = self.evidence_plot_panels.get(key)
                if metric_panel is not None:
                    metric_panel.setMinimumWidth(0)
                    metric_panel.setMinimumHeight(180 if stacked_workspace else 0)
                    workspace_layout.setStretchFactor(metric_panel, 44 if stacked_workspace else 42)
                if plot_panel is not None:
                    plot_panel.setMinimumWidth(0)
                    plot_panel.setMinimumHeight(220 if stacked_workspace else 0)
                    workspace_layout.setStretchFactor(plot_panel, 56 if stacked_workspace else 58)
            self._evidence_compact_layout = stacked_workspace
            current_index = self.evidence_tabs.currentIndex() if hasattr(self, "evidence_tabs") else -1
            if current_index >= 0:
                QTimer.singleShot(0, lambda index=current_index: self._detailed_section_changed(index))

    def _update_analysis_source_compact_state(self, window_width: int | None = None) -> None:
        if not hasattr(self, "analysis_source_details_widget"):
            return
        width = int(window_width if window_width is not None else self.width())
        comparing = (
            hasattr(self, "analysis_mode_combo")
            and str(self.analysis_mode_combo.currentData() or "latest") == "versions"
        )
        collapse_source = comparing and width < 1380
        compact_context = comparing and width < 1460
        self.analysis_source_details_widget.setVisible(not collapse_source)
        self.analysis_mode_title.setVisible(not compact_context)
        self.analysis_version_title.setVisible(not compact_context)
        self.analysis_compare_banner.setVisible(not compact_context)
        self.analysis_mode_combo.setMinimumWidth(126 if compact_context else 154)
        self.analysis_a_combo.setMinimumWidth(96 if compact_context else 180)
        self.analysis_b_combo.setMinimumWidth(96 if compact_context else 180)
        self.analysis_swap_button.setMinimumWidth(62 if compact_context else 76)
        if collapse_source:
            self.analysis_source_row.setStretch(0, 0)
            self.analysis_source_row.setStretch(1, 1)
        else:
            self.analysis_source_row.setStretch(0, 3)
            self.analysis_source_row.setStretch(1, 2)

    def _update_analysis_density_state(
        self,
        window_width: int | None = None,
        window_height: int | None = None,
    ) -> None:
        """Keep the complete two-row result canvas legible on shorter displays."""

        if not hasattr(self, "analysis_grid_layout"):
            return
        QTimer.singleShot(0, self._apply_display_preferences)
        width = int(window_width if window_width is not None else self.width())
        height = int(window_height if window_height is not None else self.height())
        compact = height < 840 or width < 1450
        comparing = (
            hasattr(self, "analysis_mode_combo")
            and str(self.analysis_mode_combo.currentData() or "latest") == "versions"
        )
        if self._analysis_compact_density is compact:
            self.analysis_result_explanation.setVisible(not (compact and comparing))
            return

        self._analysis_compact_density = compact
        self.analysis_grid_layout.setSpacing(8 if compact else 12)
        self.input_audio_panel.setMinimumHeight(122 if compact else 128)
        self.input_audio_panel.setMaximumHeight(134 if compact else 142)
        self.analysis_result_explanation.setVisible(not (compact and comparing))
        self.analysis_composition_note.setVisible(not compact)
        self.analysis_window_summary.setVisible(not compact)

        pie_size = 132 if compact else 156
        pie_max = 148 if compact else 196
        self.analysis_composition_pie.setMinimumSize(pie_size, pie_size)
        self.analysis_composition_pie.setMaximumSize(pie_max, pie_max)
        comparison_pie_min = 84 if compact else 104
        comparison_pie_max = 92 if compact else 112
        for pie in (self.analysis_composition_pie_a, self.analysis_composition_pie_b):
            pie.setMinimumSize(comparison_pie_min, comparison_pie_min)
            pie.setMaximumSize(comparison_pie_max, comparison_pie_max)

        for widget in self.analysis_compare_composition_widgets:
            if not isinstance(widget, QFrame) or widget.objectName() != "CompositionRow":
                continue
            row_layout = widget.layout()
            if row_layout is not None:
                row_layout.setContentsMargins(
                    6 if compact else 8,
                    1 if compact else 3,
                    6 if compact else 8,
                    1 if compact else 3,
                )
                row_layout.setHorizontalSpacing(6 if compact else 8)
            widget.setMinimumHeight(21 if compact else 28)
            widget.setMaximumHeight(24 if compact else 32)

    def _update_enhance_layout(self, window_width: int | None = None) -> None:
        """Reflow the studio before three columns can intrude into the sidebar."""

        if not hasattr(self, "enhance_grid"):
            return
        width = int(window_width if window_width is not None else self.width())
        compact = width < 1440
        if self._enhance_compact_layout is compact:
            return
        panels = (
            self.enhance_source_panel,
            self.enhance_controls_panel,
            self.enhance_result_panel,
        )
        for panel in panels:
            self.enhance_grid.removeWidget(panel)
            panel.setMinimumWidth(0)
            panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        if compact:
            self.enhance_grid.addWidget(self.enhance_controls_panel, 0, 0, 2, 1)
            self.enhance_grid.addWidget(self.enhance_source_panel, 0, 1)
            self.enhance_grid.addWidget(self.enhance_result_panel, 1, 1)
            self.enhance_result_layout.setSpacing(6)
            self.enhance_grid.setColumnStretch(0, 6)
            self.enhance_grid.setColumnStretch(1, 6)
            self.enhance_grid.setColumnStretch(2, 0)
            self.enhance_grid.setRowStretch(0, 1)
            self.enhance_grid.setRowStretch(1, 1)
        else:
            self.enhance_grid.addWidget(self.enhance_source_panel, 0, 0)
            self.enhance_grid.addWidget(self.enhance_controls_panel, 0, 1)
            self.enhance_grid.addWidget(self.enhance_result_panel, 0, 2)
            self.enhance_result_layout.setSpacing(10)
            self.enhance_grid.setColumnStretch(0, 4)
            self.enhance_grid.setColumnStretch(1, 5)
            self.enhance_grid.setColumnStretch(2, 5)
            self.enhance_grid.setRowStretch(0, 1)
            self.enhance_grid.setRowStretch(1, 0)
        self._enhance_compact_layout = compact

    def _model_details_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QGridLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        layout.setRowStretch(0, 1)

        active_panel, active_layout = self._panel("Active Model Selector", "Model used for inference")
        combo = QComboBox()
        combo.setObjectName("InputBox")
        combo.setFixedHeight(42)
        combo.setEditable(False)
        combo.currentIndexChanged.connect(
            lambda index, box=combo: self.model_selected.emit(str(box.itemData(index) or box.currentText()))
        )
        self.model_combos.append(combo)
        self.model_status_label = self._value_label("Not loaded")
        self.model_method_label = self._narrative_label("Select or load an ensemble manifest to view model structure.")
        active_layout.addWidget(combo)
        active_layout.addWidget(self.model_status_label)
        active_layout.addWidget(self.model_method_label)
        active_layout.addStretch(1)
        layout.addWidget(active_panel, 0, 0)

        contribution_panel, contribution_outer = self._panel(
            "Ensemble Weight Controls",
            "Branch contribution used by the next run",
        )
        self.contribution_layout = QVBoxLayout()
        self.contribution_layout.setSpacing(5)
        contribution_outer.addLayout(self.contribution_layout)
        contribution_total_row = QHBoxLayout()
        contribution_total_title = QLabel("Total contribution")
        contribution_total_title.setObjectName("InfoTitle")
        self.contribution_total_label = QLabel("100.0%")
        self.contribution_total_label.setObjectName("SensitivityValue")
        contribution_total_row.addWidget(contribution_total_title)
        contribution_total_row.addStretch(1)
        contribution_total_row.addWidget(self.contribution_total_label)
        contribution_outer.addLayout(contribution_total_row)
        self.contribution_total_bar = QProgressBar()
        self.contribution_total_bar.setObjectName("ContributionTotal")
        self.contribution_total_bar.setRange(0, 1000)
        self.contribution_total_bar.setValue(1000)
        self.contribution_total_bar.setTextVisible(False)
        contribution_outer.addWidget(self.contribution_total_bar)
        reset_button = self._button("Reset Weights", "reset_ensemble_weights")
        reset_button.setFixedHeight(38)
        reset_button.clicked.connect(self._reset_contribution_controls_clicked)
        contribution_outer.addWidget(reset_button)
        contribution_outer.addStretch(1)
        layout.addWidget(contribution_panel, 0, 1)
        self._refresh_runtime_status_cards()
        return page

    def _evidence_compare_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        toolbar_panel, toolbar = self._panel(None, object_name="EvidenceToolbar")
        self.evidence_toolbar_title = toolbar_panel.findChild(QLabel, "PanelTitle")
        self.evidence_toolbar_subtitle = toolbar_panel.findChild(QLabel, "PanelSubtitle")
        if self.evidence_toolbar_title is not None:
            self.evidence_toolbar_title.setVisible(False)
        if self.evidence_toolbar_subtitle is not None:
            self.evidence_toolbar_subtitle.setVisible(False)
        toolbar.setContentsMargins(14, 8, 14, 8)
        toolbar.setSpacing(5)
        toolbar_grid = QGridLayout()
        toolbar_grid.setHorizontalSpacing(7)
        toolbar_grid.setVerticalSpacing(5)
        self.evidence_mode_combo = QComboBox()
        self.evidence_mode_combo.setObjectName("CompactCombo")
        for title, value in (
            ("Single result", "latest"),
            ("Compare versions", "versions"),
            ("Compare runs", "runs"),
        ):
            self.evidence_mode_combo.addItem(title, value)
        self.evidence_a_combo = QComboBox()
        self.evidence_a_combo.setObjectName("CompactCombo")
        self.evidence_b_combo = QComboBox()
        self.evidence_b_combo.setObjectName("CompactCombo")
        self.evidence_b_combo.addItem("No comparison", "")
        self.evidence_swap_button = self._button("Swap A/B", "evidence_swap")
        self.evidence_swap_button.clicked.connect(self._swap_evidence_sources)
        self.evidence_play_a_button = self._button("Play", "evidence_play_a")
        self.evidence_play_a_button.clicked.connect(lambda: self._play_evidence_source(self.evidence_a_combo))
        self.evidence_play_b_button = self._button("Play", "evidence_play_b")
        self.evidence_play_b_button.clicked.connect(lambda: self._play_evidence_source(self.evidence_b_combo))
        self.evidence_difference_combo = QComboBox()
        self.evidence_difference_combo.setObjectName("CompactCombo")
        self.evidence_difference_combo.addItem("Compare A/B", "overlay")
        self.evidence_difference_combo.addItem("Baseline only", "baseline")
        self.evidence_difference_combo.addItem("Comparison only", "comparison")
        self.evidence_baseline_label = QLabel("A")
        self.evidence_baseline_label.setObjectName("InfoTitle")
        self.evidence_comparison_label = QLabel("B")
        self.evidence_comparison_label.setObjectName("InfoTitle")
        mode_label = QLabel("View")
        mode_label.setObjectName("InfoTitle")
        difference_label = QLabel("Plots")
        difference_label.setObjectName("InfoTitle")
        self.evidence_difference_label = difference_label
        self.evidence_mode_combo.currentIndexChanged.connect(self._evidence_mode_changed)
        self.evidence_a_combo.currentIndexChanged.connect(self._queue_evidence_refresh)
        self.evidence_b_combo.currentIndexChanged.connect(self._queue_evidence_refresh)
        self.evidence_difference_combo.currentIndexChanged.connect(self._queue_evidence_refresh)
        self.evidence_play_a_button.setFixedWidth(68)
        self.evidence_play_b_button.setFixedWidth(68)
        self.evidence_swap_button.setFixedWidth(88)
        for button in (
            self.evidence_play_a_button,
            self.evidence_play_b_button,
            self.evidence_swap_button,
        ):
            button.setFixedHeight(32)
        toolbar_grid.addWidget(mode_label, 0, 0)
        toolbar_grid.addWidget(self.evidence_mode_combo, 0, 1)
        toolbar_grid.addWidget(self.evidence_baseline_label, 0, 2)
        toolbar_grid.addWidget(self.evidence_a_combo, 0, 3)
        toolbar_grid.addWidget(self.evidence_play_a_button, 0, 4)
        toolbar_grid.addWidget(self.evidence_comparison_label, 0, 5)
        toolbar_grid.addWidget(self.evidence_b_combo, 0, 6)
        toolbar_grid.addWidget(self.evidence_play_b_button, 0, 7)
        toolbar_grid.addWidget(self.evidence_swap_button, 0, 8)
        toolbar_grid.addWidget(difference_label, 0, 9)
        toolbar_grid.addWidget(self.evidence_difference_combo, 0, 10)
        toolbar_grid.setColumnStretch(3, 3)
        toolbar_grid.setColumnStretch(6, 3)
        toolbar.addLayout(toolbar_grid)
        self.evidence_toolbar_grid = toolbar_grid
        self.evidence_toolbar_widgets = (
            mode_label,
            self.evidence_mode_combo,
            self.evidence_baseline_label,
            self.evidence_a_combo,
            self.evidence_play_a_button,
            self.evidence_comparison_label,
            self.evidence_b_combo,
            self.evidence_play_b_button,
            self.evidence_swap_button,
            difference_label,
            self.evidence_difference_combo,
        )
        self.evidence_context_notice = QLabel("")
        self.evidence_context_notice.setObjectName("EvidenceContextNotice")
        self.evidence_context_notice.setWordWrap(True)
        self.evidence_context_notice.setVisible(False)
        toolbar.addWidget(self.evidence_context_notice)
        layout.addWidget(toolbar_panel)

        self.evidence_tabs = QTabWidget()
        self.evidence_tabs.setObjectName("EvidenceTabs")
        self.evidence_tabs.setUsesScrollButtons(False)
        detail_sections = (
            ("summary", "Summary"),
            ("ai_hybrid", "AI + Fusion"),
            ("fault_evidence", "Fault Evidence"),
            ("speech_quality", "Audio Quality"),
            ("plots", "Plots"),
        )
        self.detail_fault_combo = QComboBox()
        self.detail_fault_combo.setObjectName("CompactCombo")
        for key, title in SECTIONS:
            if key not in {"overview", "ai_hybrid", "speech_quality"}:
                self.detail_fault_combo.addItem(title, key)
        self.detail_fault_combo.currentIndexChanged.connect(self._queue_evidence_refresh)
        for key, title in detail_sections:
            workspace = QWidget()
            workspace.setObjectName("EvidenceWorkspace")
            workspace_outer = QVBoxLayout(workspace)
            workspace_outer.setContentsMargins(8, 8, 8, 8)
            workspace_outer.setSpacing(8)
            if key == "fault_evidence":
                selector_row = QHBoxLayout()
                selector_label = QLabel("Fault family")
                selector_label.setObjectName("InfoTitle")
                selector_row.addWidget(selector_label)
                selector_row.addWidget(self.detail_fault_combo, 1)
                workspace_outer.addLayout(selector_row)
            workspace_layout = QHBoxLayout()
            workspace_layout.setSpacing(12)
            self.evidence_workspace_layouts[key] = workspace_layout

            metric_titles = {
                "summary": "Summary Measurements",
                "ai_hybrid": "Model and Fusion Evidence",
                "fault_evidence": "Fault Measurements",
                "speech_quality": "Speech Quality Measurements",
                "plots": "Plots",
            }
            metric_panel, metric_layout = self._panel(metric_titles[key], None, object_name="EvidencePanel")
            self.evidence_metric_panels[key] = metric_panel
            metric_title = metric_panel.findChild(QLabel, "PanelTitle")
            if metric_title is not None:
                self.evidence_metric_titles[key] = metric_title
            metric_header = QFrame()
            metric_header.setObjectName("EvidenceTableHeader")
            metric_header_layout = QGridLayout(metric_header)
            metric_header_layout.setContentsMargins(12, 0, 12, 0)
            metric_header_layout.setHorizontalSpacing(12)
            header_labels = tuple(QLabel(text) for text in ("Metric", "Value", "Comparison", "Difference"))
            for column, header_label in enumerate(header_labels):
                header_label.setObjectName("EvidenceColumnHeader")
                header_label.setAlignment(
                    Qt.AlignLeft | Qt.AlignVCenter
                    if column == 0
                    else Qt.AlignRight | Qt.AlignVCenter
                )
                metric_header_layout.addWidget(header_label, 0, column)
            metric_header_layout.setColumnStretch(0, 3)
            metric_header_layout.setColumnStretch(1, 2)
            metric_header_layout.setColumnStretch(2, 2)
            metric_header_layout.setColumnStretch(3, 2)
            for column in (1, 2, 3):
                metric_header_layout.setColumnMinimumWidth(column, 64)
            metric_header.setVisible(key != "ai_hybrid")
            self.evidence_column_headers[key] = header_labels
            self.evidence_column_header_layouts[key] = metric_header_layout
            metric_layout.addWidget(metric_header)
            if key == "ai_hybrid":
                self.detail_model_votes_container = QWidget()
                self.detail_model_votes_container.setMaximumHeight(292)
                self.detail_model_votes_container.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
                self.detail_model_votes_layout = QVBoxLayout(self.detail_model_votes_container)
                self.detail_model_votes_layout.setContentsMargins(0, 0, 0, 0)
                self.detail_model_votes_layout.setSpacing(4)
                self._set_model_votes_placeholder(self.detail_model_votes_layout)
                metric_layout.addWidget(self.detail_model_votes_container)
                # Compatibility aliases for report hooks that previously
                # targeted the vote panel on the high-level Analysis page.
                self.model_votes_container = self.detail_model_votes_container
                self.model_votes_layout = self.detail_model_votes_layout
            metric_scroll = QScrollArea()
            metric_scroll.setObjectName("MetricScroll")
            metric_scroll.setWidgetResizable(True)
            metric_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            metric_scroll.setVisible(True)
            metric_host = QWidget()
            rows_layout = QVBoxLayout(metric_host)
            rows_layout.setContentsMargins(0, 0, 0, 0)
            rows_layout.setSpacing(7)
            rows_layout.setAlignment(Qt.AlignTop)
            rows_layout.setSizeConstraint(QLayout.SetMinimumSize)
            self.evidence_metric_layouts[key] = rows_layout
            metric_scroll.setWidget(metric_host)
            metric_layout.addWidget(metric_scroll, 1)
            plot_panel, plot_layout = self._panel("Interactive Plot", None, object_name="EvidencePanel")
            self.evidence_plot_panels[key] = plot_panel
            plot_widget = InteractiveEvidencePlot()
            plot_widget.fullscreen_requested.connect(self._open_dsp_interactive_plot)
            self.evidence_plot_widgets[key] = plot_widget
            plot_layout.addWidget(plot_widget, 1)
            if key == "plots":
                metric_panel.setVisible(False)
                workspace_layout.addWidget(plot_panel, 1)
            else:
                workspace_layout.addWidget(metric_panel, 40)
                workspace_layout.addWidget(plot_panel, 60)
            workspace_outer.addLayout(workspace_layout, 1)
            self.evidence_tabs.addTab(workspace, title)
        self.evidence_tabs.currentChanged.connect(self._detailed_section_changed)
        layout.addWidget(self.evidence_tabs, 1)
        self._evidence_mode_changed(0)
        QTimer.singleShot(0, self._update_evidence_compact_state)
        return page

    def _detailed_section_changed(self, index: int) -> None:
        """Render only the visible Matplotlib workspace."""

        if not 0 <= index < self.evidence_tabs.count():
            return
        self._detail_plot_render_token += 1
        token = self._detail_plot_render_token
        QTimer.singleShot(0, lambda: self._render_detailed_plot(index, token))

    def _render_detailed_plot(self, index: int, token: int) -> None:
        if (
            token != self._detail_plot_render_token
            or self.stack.currentIndex() != self.PAGE_DETAILS
            or index != self.evidence_tabs.currentIndex()
        ):
            return
        key = ("summary", "ai_hybrid", "fault_evidence", "speech_quality", "plots")[index]
        widget = self.evidence_plot_widgets.get(key)
        if widget is not None:
            widget.render_current()

    def _metric_group_header(self, info: MetricInfo) -> QWidget:
        frame = QFrame()
        frame.setObjectName("MetricGroupHeader")
        frame.setFixedHeight(48)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(13, 7, 13, 7)
        layout.setSpacing(1)
        title = QLabel(info.group)
        title.setObjectName("MetricGroupTitle")
        subtitle = QLabel(info.group_description)
        subtitle.setObjectName("MetricGroupDescription")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        return frame

    def _show_metric_info(
        self,
        anchor: QWidget,
        section_key: str,
        row: dict[str, Any],
    ) -> None:
        metric_name = str(row.get("metric", "Metric"))
        info = metric_info(
            section_key,
            metric_name,
            str(row.get("direction", "")),
            str(row.get("note", "")),
        )
        existing = self._metric_info_popup
        if existing is not None:
            try:
                existing.close()
            except RuntimeError:
                pass
        mode = str(self.evidence_mode_combo.currentData() or "latest")
        baseline_name = str(self.evidence_a_combo.currentText() or "Current result").split(" · ", 1)[0]
        comparison_name = str(self.evidence_b_combo.currentText() or "Comparison").split(" · ", 1)[0]
        if mode == "latest":
            baseline_name = "Current result"
        popup = MetricInfoPopup(
            metric_name,
            info,
            row,
            self,
            baseline_name=baseline_name,
            comparison_name=comparison_name,
        )
        self._metric_info_popup = popup
        popup.destroyed.connect(lambda _object=None: self._clear_metric_popup_reference(popup))
        popup.show_for(anchor)

    def _clear_metric_popup_reference(self, popup: MetricInfoPopup) -> None:
        if self._metric_info_popup is popup:
            self._metric_info_popup = None

    def _evidence_metric_card(self, row: dict[str, Any], section_key: str) -> QWidget:
        frame = QFrame()
        frame.setObjectName("EvidenceMetricRow")
        frame.setMinimumHeight(46)
        frame.setMaximumHeight(68)
        frame.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        layout = QGridLayout(frame)
        layout.setContentsMargins(12, 5, 12, 5)
        layout.setHorizontalSpacing(12)
        name_host = QWidget()
        name_layout = QHBoxLayout(name_host)
        name_layout.setContentsMargins(0, 0, 0, 0)
        name_layout.setSpacing(7)
        title = QLabel(str(row.get("metric", "Metric")))
        title.setObjectName("EvidenceMetricName")
        title.setWordWrap(True)
        name_layout.addWidget(title, 1)
        info_button = QToolButton()
        info_button.setObjectName("MetricInfoButton")
        info_button.setText("i")
        info_button.setToolTip(f"About {title.text()}")
        info_button.setFixedSize(19, 19)
        info_button.clicked.connect(
            lambda _checked=False, button=info_button, key=section_key, data=dict(row):
            self._show_metric_info(button, key, data)
        )
        name_layout.addWidget(info_button, 0, Qt.AlignVCenter)
        info_button.setVisible(
            self.display_preferences.visible("interface/metric_info_buttons")
        )
        availability = str(row.get("availability", "Measured"))
        note = str(row.get("note", "")).strip()
        explanation = f"Status: {availability}"
        if note:
            explanation += f"\n{note}"
        frame.setToolTip(explanation)
        title.setToolTip(explanation)
        layout.addWidget(name_host, 0, 0)
        unavailable_tokens = {
            "", "n/a", "none", "not available", "not calculable", "not applicable",
            "not a correction target", "calculation failed", "runtime unavailable",
        }
        before_value = str(row.get("before", "")).strip()
        if before_value.lower() in unavailable_tokens:
            before_value = ""
        before = QLabel(before_value)
        before.setObjectName("EvidenceMetricValue")
        before.setWordWrap(True)
        before.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(before, 0, 1)
        after_value = str(row.get("after", "")).strip()
        change_value = str(row.get("change", "")).strip()
        if after_value.lower() in unavailable_tokens:
            after_value = ""
        if change_value.lower() in unavailable_tokens | {"not comparable"}:
            change_value = ""
        comparison_row = str(row.get("status", "")) == "comparison"
        delta_state = str(row.get("delta_state", "")).lower()
        status = str(row.get("status", "")).lower()
        if not delta_state:
            if "improv" in status:
                delta_state = "improved"
            elif any(token in status for token in ("regress", "wors", "check")):
                delta_state = "regressed"
        if after_value:
            after = QLabel(str(after_value))
            after.setObjectName(
                "EvidenceMetricAfterImproved"
                if delta_state == "improved"
                else "EvidenceMetricAfterRegressed"
                if delta_state == "regressed"
                else "EvidenceMetricAfter"
            )
            after.setWordWrap(True)
            after.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            layout.addWidget(after, 0, 2)
            if change_value:
                change = QLabel(str(change_value))
                change.setObjectName(
                    "EvidenceMetricDeltaImproved"
                    if delta_state == "improved"
                    else "EvidenceMetricDeltaRegressed"
                    if delta_state == "regressed"
                    else "EvidenceMetricDelta"
                )
                change.setWordWrap(True)
                change.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                layout.addWidget(change, 0, 3)
        if comparison_row:
            layout.setColumnStretch(0, 3)
            layout.setColumnStretch(1, 2)
            layout.setColumnStretch(2, 2)
            layout.setColumnStretch(3, 2)
        else:
            layout.setColumnStretch(0, 3)
            layout.setColumnStretch(1, 4)
        for column in (1, 2, 3):
            layout.setColumnMinimumWidth(column, 64)
        return frame

    def _queue_evidence_refresh(self, _index: int = 0) -> None:
        """Coalesce selector cascades into one detailed-workspace rebuild."""

        self._evidence_workspace_dirty = True
        if not hasattr(self, "stack") or self.stack.currentIndex() != self.PAGE_DETAILS:
            return
        if self._evidence_refresh_queued:
            return
        self._evidence_refresh_queued = True
        QTimer.singleShot(0, self._run_queued_evidence_refresh)

    def _run_queued_evidence_refresh(self) -> None:
        self._evidence_refresh_queued = False
        if self.stack.currentIndex() == self.PAGE_DETAILS and self._evidence_workspace_dirty:
            self._refresh_evidence_workspace()

    def _refresh_evidence_workspace(self, _index: int = 0) -> None:
        if not self.evidence_metric_layouts:
            return
        mode = str(self.evidence_mode_combo.currentData() or "latest")
        self._sync_analysis_context_from_evidence()
        if hasattr(self, "stack") and self.stack.currentIndex() != self.PAGE_DETAILS:
            self._evidence_workspace_dirty = True
            return
        prediction_a, dsp_a = self._evidence_payload_for_combo(self.evidence_a_combo)
        prediction_b, dsp_b = self._evidence_payload_for_combo(self.evidence_b_combo) if mode != "latest" else (None, None)
        baseline_name = str(self.evidence_a_combo.currentText() or "Baseline").split(" · ", 1)[0]
        comparison_name = str(self.evidence_b_combo.currentText() or "Comparison").split(" · ", 1)[0]
        self._update_evidence_context_notice(
            mode,
            prediction_a,
            prediction_b,
            dsp_a,
            dsp_b,
            baseline_name,
            comparison_name,
        )
        sections = build_evidence_sections(dsp_a, prediction_a)
        if dsp_b or prediction_b:
            sections = compare_evidence_sections(
                sections,
                build_evidence_sections(dsp_b, prediction_b),
            )
        self._register_display_sections(sections)
        sections = [EvidenceSection(section.key, section.title,
            [row for row in section.metric_rows if self.display_preferences.visible(metric_key(section.key, str(row.get("metric", ""))))],
            [plot for plot in section.plots if self.display_preferences.visible("plot/" + str(plot.get("key", "")))])
            for section in sections]
        by_key = {section.key: section for section in sections}
        fault_key = str(self.detail_fault_combo.currentData() or "noise")
        all_plots: list[dict[str, Any]] = []
        seen_plots: set[str] = set()
        for source_section in sections:
            for plot in source_section.plots:
                plot_key = str(plot.get("key", ""))
                if plot_key and plot_key not in seen_plots:
                    seen_plots.add(plot_key)
                    all_plots.append(dict(plot))
        workspace_sections = {
            "summary": by_key.get("overview", EvidenceSection("overview", "Summary", [], [])),
            "ai_hybrid": by_key.get("ai_hybrid", EvidenceSection("ai_hybrid", "AI & Fusion", [], [])),
            "fault_evidence": by_key.get(
                fault_key,
                EvidenceSection(fault_key, "Fault Evidence", [], []),
            ),
            "speech_quality": by_key.get(
                "speech_quality",
                EvidenceSection("speech_quality", "Audio Quality", [], []),
            ),
            "plots": EvidenceSection(
                "plots",
                "All Interactive Plots",
                [{"metric": "Available plots", "before": str(len(all_plots))}],
                all_plots,
            ),
        }
        if hasattr(self, "detail_model_votes_layout"):
            if isinstance(prediction_a, dict) and isinstance(prediction_b, dict):
                baseline_key = str(self.evidence_a_combo.currentData() or "")
                comparison_key = str(self.evidence_b_combo.currentData() or "")
                baseline_model_name = str(
                    self.audio_variants.get(baseline_key, {}).get("label", baseline_name)
                )
                comparison_model_name = str(
                    self.audio_variants.get(comparison_key, {}).get("label", comparison_name)
                )
                self._render_model_votes_ab_widget(
                    self.detail_model_votes_layout,
                    prediction_a,
                    prediction_b,
                    baseline_model_name,
                    comparison_model_name,
                )
            elif isinstance(prediction_a, dict):
                self._render_model_votes_widget(self.detail_model_votes_layout, prediction_a)
            else:
                self._clear_layout(self.detail_model_votes_layout)
                self._set_model_votes_placeholder(self.detail_model_votes_layout)
        for key, rows_layout in self.evidence_metric_layouts.items():
            section = workspace_sections.get(key, EvidenceSection(key, key.title(), [], []))
            # The all-plots workspace intentionally has no metric panel.  Its
            # temporary hidden panel is not parented and Qt may delete those
            # header wrappers; plot binding must never depend on them.
            if key != "plots":
                self.evidence_section_rows[key] = [dict(row) for row in section.metric_rows]
                metric_title = self.evidence_metric_titles.get(key)
                if metric_title is not None:
                    title_text = {
                        "summary": "Summary Measurements",
                        "ai_hybrid": "Model and Fusion Evidence",
                        "fault_evidence": f"{section.title} Measurements",
                        "speech_quality": "Speech Quality Measurements",
                    }.get(key, "Measurements")
                    metric_title.setText(title_text)
                headers = self.evidence_column_headers.get(key)
                if headers is not None:
                    headers[1].setText("Baseline" if mode != "latest" else "Value")
                    headers[2].setVisible(mode != "latest")
                    headers[3].setVisible(mode != "latest")
                header_layout = self.evidence_column_header_layouts.get(key)
                if header_layout is not None:
                    header_layout.setColumnStretch(0, 3)
                    header_layout.setColumnStretch(1, 2 if mode != "latest" else 4)
                    header_layout.setColumnStretch(2, 2 if mode != "latest" else 0)
                    header_layout.setColumnStretch(3, 2 if mode != "latest" else 0)
                self._clear_layout(rows_layout)
                visible_rows = sorted(
                    section.metric_rows,
                    key=lambda row: not bool(row.get("primary", True)),
                )
                grouped_rows: dict[str, tuple[MetricInfo, list[dict[str, Any]]]] = {}
                for row in visible_rows:
                    info = metric_info(
                        section.key,
                        str(row.get("metric", "")),
                        str(row.get("direction", "")),
                        str(row.get("note", "")),
                    )
                    grouped_rows.setdefault(info.group, (info, []))[1].append(row)
                for info, group_rows in grouped_rows.values():
                    group_header = self._metric_group_header(info)
                    rows_layout.addWidget(group_header)
                    for row in group_rows:
                        metric_card = self._evidence_metric_card(row, section.key)
                        rows_layout.addWidget(metric_card)
                rows_layout.addStretch(1)
            plot_widget = self.evidence_plot_widgets.get(key)
            self.evidence_plot_panels[key].setVisible(bool(section.plots))
            if key != "plots":
                self.evidence_metric_panels[key].setVisible(bool(section.metric_rows) or (key == "ai_hybrid" and self.display_preferences.visible("detail/model_votes")))
            if plot_widget is not None:
                if key == "ai_hybrid":
                    plot_result = prediction_a
                    comparison_result = prediction_b
                elif key == "plots":
                    plot_result = dsp_a or prediction_a
                    comparison_result = dsp_b or prediction_b
                else:
                    plot_result = dsp_a
                    comparison_result = dsp_b
                plot_widget.set_content(
                    plot_result,
                    section.plots,
                    comparison_result=comparison_result,
                    comparison_mode=str(self.evidence_difference_combo.currentData() or "baseline")
                    if mode != "latest"
                    else "baseline",
                    baseline_name=baseline_name,
                    comparison_name=comparison_name,
                )
        self._evidence_workspace_dirty = False
        self._apply_display_preferences()
        self._detailed_section_changed(self.evidence_tabs.currentIndex())

    def _update_evidence_context_notice(
        self,
        mode: str,
        prediction_a: dict[str, Any] | None,
        prediction_b: dict[str, Any] | None,
        dsp_a: dict[str, Any] | None,
        dsp_b: dict[str, Any] | None,
        baseline_name: str,
        comparison_name: str,
    ) -> None:
        self.evidence_context_notice.clear()
        self.evidence_context_notice.setVisible(False)

    def _sync_analysis_context_from_evidence(self) -> None:
        if self._comparison_syncing or not hasattr(self, "analysis_mode_combo"):
            return
        mode = str(self.evidence_mode_combo.currentData() or "latest")
        if mode == "runs":
            return
        self._comparison_syncing = True
        try:
            target_mode = self.analysis_mode_combo.findData("versions" if mode != "latest" else "latest")
            if target_mode >= 0:
                self.analysis_mode_combo.setCurrentIndex(target_mode)
            for target, source in (
                (self.analysis_a_combo, self.evidence_a_combo),
                (self.analysis_b_combo, self.evidence_b_combo),
            ):
                index = target.findData(str(source.currentData() or ""))
                if index >= 0:
                    target.setCurrentIndex(index)
        finally:
            self._comparison_syncing = False
        comparing = mode != "latest"
        self.analysis_b_combo.setVisible(comparing)
        self.analysis_swap_button.setVisible(comparing)
        self._update_analysis_comparison_banner(
            str(self.analysis_a_combo.currentData() or self.active_audio_variant),
            str(self.analysis_b_combo.currentData() or "") if comparing else "",
        )
        self._render_analysis_context(
            str(self.analysis_a_combo.currentData() or self.active_audio_variant),
            str(self.analysis_b_combo.currentData() or "") if comparing else "",
        )
        if not comparing:
            self._sync_player_to_result(str(self.analysis_a_combo.currentData() or self.active_audio_variant))
        self._update_player_comparison_controls()

    def _evidence_mode_changed(self, _index: int) -> None:
        mode = str(self.evidence_mode_combo.currentData() or "latest")
        comparing = mode != "latest"
        if mode == "runs":
            self._populate_evidence_run_sources()
        else:
            self._populate_evidence_variant_sources()
        if not comparing:
            self.evidence_b_combo.blockSignals(True)
            self.evidence_b_combo.setCurrentIndex(0)
            self.evidence_b_combo.blockSignals(False)
            baseline_index = self.evidence_difference_combo.findData("baseline")
            if baseline_index >= 0:
                self.evidence_difference_combo.blockSignals(True)
                self.evidence_difference_combo.setCurrentIndex(baseline_index)
                self.evidence_difference_combo.blockSignals(False)
        elif str(self.evidence_difference_combo.currentData() or "") == "baseline":
            overlay_index = self.evidence_difference_combo.findData("overlay")
            if overlay_index >= 0:
                self.evidence_difference_combo.blockSignals(True)
                self.evidence_difference_combo.setCurrentIndex(overlay_index)
                self.evidence_difference_combo.blockSignals(False)
        self.evidence_b_combo.setEnabled(comparing)
        self.evidence_difference_combo.setEnabled(comparing)
        for widget in (
            self.evidence_comparison_label,
            self.evidence_b_combo,
            self.evidence_play_b_button,
            self.evidence_swap_button,
            self.evidence_difference_label,
            self.evidence_difference_combo,
        ):
            widget.setVisible(comparing)
        self.evidence_baseline_label.setText("A" if comparing else "Result")
        self.evidence_play_a_button.setText("Play A" if comparing else "Play")
        self.evidence_play_b_button.setText("Play B")
        self._queue_evidence_refresh()

    def _populate_evidence_variant_sources(self) -> None:
        if not hasattr(self, "evidence_a_combo"):
            return
        current_a = str(self.evidence_a_combo.currentData() or self.active_audio_variant)
        current_b = str(self.evidence_b_combo.currentData() or "")
        for combo, include_none, current in (
            (self.evidence_a_combo, False, current_a),
            (self.evidence_b_combo, True, current_b),
        ):
            combo.blockSignals(True)
            combo.clear()
            if include_none:
                combo.addItem("No comparison", "")
            for key, item in self.audio_variants.items():
                if not isinstance(item, dict):
                    continue
                created = str(item.get("created_at", ""))[11:19]
                label = variant_display_label(item, self.audio_variants)
                combo.addItem(f"{label}{f' · {created}' if created else ''}", key)
            selected = combo.findData(current)
            if selected < 0 and not include_none:
                selected = combo.findData(self.active_audio_variant)
            combo.setCurrentIndex(max(0, selected))
            combo.blockSignals(False)

    def _populate_evidence_run_sources(self) -> None:
        rows = list_saved_evidence_runs(self.config.runs_path, limit=100)
        for combo, include_none in ((self.evidence_a_combo, False), (self.evidence_b_combo, True)):
            combo.blockSignals(True)
            combo.clear()
            if include_none:
                combo.addItem("No comparison", "")
            for row in rows:
                combo.addItem(
                    f"{row['run_id']} · {row['stage']} · {row['source_name']}",
                    f"run:{row['report_path']}",
                )
            combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def _evidence_result_for_combo(self, combo: QComboBox) -> dict[str, Any] | None:
        _prediction, dsp = self._evidence_payload_for_combo(combo)
        return dsp

    def _evidence_payload_for_combo(
        self,
        combo: QComboBox,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        value = str(combo.currentData() or "")
        # An empty active selector is valid during startup, report loading and
        # offscreen QA.  It must still expose the latest result.  The empty B
        # selector intentionally means "no comparison" and remains empty.
        if not value:
            if hasattr(self, "evidence_b_combo") and combo is self.evidence_b_combo:
                return None, None
            prediction = self.latest_prediction_result
            dsp = prediction.get("dsp_analysis") if isinstance(prediction, dict) else None
            if not isinstance(dsp, dict) or not dsp.get("fault_confidence"):
                dsp = self.latest_dsp_result
            return (
                prediction if isinstance(prediction, dict) else None,
                dsp if isinstance(dsp, dict) else None,
            )
        if value.startswith("run:"):
            return None, load_saved_evidence_run(value[4:])
        variant = self.audio_variants.get(value, {})
        metadata = variant.get("metadata", {}) if isinstance(variant, dict) else {}
        prediction = metadata.get("analysis_result") if isinstance(metadata, dict) else None
        stored_dsp = metadata.get("dsp_result") if isinstance(metadata, dict) else None
        if not isinstance(prediction, dict):
            prediction = self.latest_prediction_result if value == self.active_audio_variant else None
        dsp = prediction.get("dsp_analysis") if isinstance(prediction, dict) else None
        if not isinstance(dsp, dict) or not dsp.get("fault_confidence"):
            dsp = stored_dsp if isinstance(stored_dsp, dict) else None
        if not isinstance(dsp, dict) or not dsp.get("fault_confidence"):
            dsp = self.latest_dsp_result if value == self.active_audio_variant else None
        return prediction if isinstance(prediction, dict) else None, dsp if isinstance(dsp, dict) else None

    def _swap_evidence_sources(self) -> None:
        a = str(self.evidence_a_combo.currentData() or "")
        b = str(self.evidence_b_combo.currentData() or "")
        if not b:
            return
        a_index = self.evidence_a_combo.findData(b)
        b_index = self.evidence_b_combo.findData(a)
        self._comparison_syncing = True
        try:
            self.evidence_a_combo.blockSignals(True)
            self.evidence_b_combo.blockSignals(True)
            if a_index >= 0:
                self.evidence_a_combo.setCurrentIndex(a_index)
            if b_index >= 0:
                self.evidence_b_combo.setCurrentIndex(b_index)
        finally:
            self.evidence_a_combo.blockSignals(False)
            self.evidence_b_combo.blockSignals(False)
            self._comparison_syncing = False
        self._refresh_evidence_workspace()

    def _play_evidence_source(self, combo: QComboBox) -> None:
        key = str(combo.currentData() or "")
        if key in self.audio_variants:
            self._play_audio_variant(key)
            return
        if key.startswith("run:"):
            result = self._evidence_result_for_combo(combo) or {}
            audio = result.get("audio", {}) if isinstance(result, dict) else {}
            for name in ("enhanced", "source_active", "source_original", "source_native"):
                item = audio.get(name, {}) if isinstance(audio, dict) else {}
                path = Path(str(item.get("path", ""))) if isinstance(item, dict) else Path()
                if path.is_file():
                    self.play_audio_requested.emit(str(path))
                    return

    def _system_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.system_tabs = QTabWidget()
        self.system_tabs.setObjectName("SystemTabs")
        self.system_tabs.setUsesScrollButtons(False)
        self.system_tabs.addTab(self._system_overview_tab(), "Overview")
        self.system_tabs.addTab(self._model_details_tab(), "Models")
        self.system_tabs.addTab(self._system_logs_tab(), "Logs")
        self.display_preferences_page = DisplayPreferencesPage(self.display_preferences)
        self.system_tabs.addTab(self.display_preferences_page, "Display Preferences")
        self.system_tabs.setCurrentIndex(self._system_tab_index)
        self.system_tabs.currentChanged.connect(self._remember_system_tab)
        layout.addWidget(self.system_tabs, 1)
        return page

    def _remember_system_tab(self, index: int) -> None:
        self._system_tab_index = max(0, int(index))

    def _system_overview_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        status_panel, status_layout = self._panel(
            "Application Health",
            "Readiness of the active analysis, playback and transcription services.",
        )
        status_grid = QGridLayout()
        status_grid.setHorizontalSpacing(10)
        status_grid.setVerticalSpacing(8)
        for index, (key, title) in enumerate(
            (
                ("model", "Model"),
                ("classifiers", "Fault Classifiers"),
                ("dsp", "DSP"),
                ("device", "Compute Device"),
                ("audio", "Audio Playback"),
                ("whisper", "Transcription"),
            )
        ):
            value = self._value_label("--")
            self.system_status_labels[key] = value
            pill = self._status_pill(title, value)
            self.system_status_frames[key] = pill
            status_grid.addWidget(pill, index // 2, index % 2)
        status_layout.addLayout(status_grid)
        self.system_active_summary = QLabel("Active model configuration will appear after initialization.")
        self.system_active_summary.setObjectName("InfoText")
        self.system_active_summary.setWordWrap(True)
        status_layout.addWidget(self.system_active_summary)
        open_button = self._button("Open Run Folder", "open_run_folder")
        open_button.clicked.connect(self.open_run_folder_requested.emit)
        status_layout.addWidget(open_button)
        layout.addWidget(status_panel)
        layout.addStretch(1)
        self._refresh_runtime_status_cards()
        return page

    def _system_logs_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        log_panel, log_layout = self._panel("Runtime Logs", "Searchable event history for this application session.")
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.log_search = QLineEdit()
        self.log_search.setObjectName("CompactInput")
        self.log_search.setPlaceholderText("Search logs")
        self.log_level_filter = QComboBox()
        self.log_level_filter.setObjectName("CompactCombo")
        self.log_level_filter.addItems(("All levels", "INFO", "WARNING", "ERROR"))
        self.log_component_filter = QComboBox()
        self.log_component_filter.setObjectName("CompactCombo")
        self.log_component_filter.addItems(("All components", "GUI", "Inference", "DSP", "Audio", "Transcription"))
        self.log_autoscroll = QCheckBox("Auto-scroll")
        self.log_autoscroll.setChecked(True)
        clear_button = self._button("Clear", "clear_runtime_logs")
        copy_button = self._button("Copy", "copy_runtime_logs")
        clear_button.clicked.connect(self._clear_runtime_logs)
        copy_button.clicked.connect(self._copy_runtime_logs)
        self.log_search.textChanged.connect(self._filter_runtime_logs)
        self.log_level_filter.currentIndexChanged.connect(self._filter_runtime_logs)
        self.log_component_filter.currentIndexChanged.connect(self._filter_runtime_logs)
        toolbar.addWidget(self.log_search, 1)
        toolbar.addWidget(self.log_level_filter)
        toolbar.addWidget(self.log_component_filter)
        toolbar.addWidget(self.log_autoscroll)
        toolbar.addWidget(copy_button)
        toolbar.addWidget(clear_button)
        log_layout.addLayout(toolbar)
        self.log_output = QTextEdit()
        self.log_output.setObjectName("LogBox")
        self.log_output.setReadOnly(True)
        self.log_output.setLineWrapMode(QTextEdit.WidgetWidth)
        self.log_output.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.log_output.setPlaceholderText("Runtime logs appear here.")
        self.log_output.document().setMaximumBlockCount(1200)
        log_layout.addWidget(self.log_output, 1)
        layout.addWidget(log_panel, 1)
        return page

    def _clear_runtime_logs(self) -> None:
        self.log_messages.clear()
        if hasattr(self, "log_output"):
            self.log_output.clear()

    def _copy_runtime_logs(self) -> None:
        if hasattr(self, "log_output"):
            QApplication.clipboard().setText(self.log_output.toPlainText())

    def _filter_runtime_logs(self, _value: Any = None) -> None:
        if not hasattr(self, "log_output"):
            return
        needle = self.log_search.text().strip().lower() if hasattr(self, "log_search") else ""
        level = self.log_level_filter.currentText() if hasattr(self, "log_level_filter") else "All levels"
        component = self.log_component_filter.currentText() if hasattr(self, "log_component_filter") else "All components"
        filtered: list[str] = []
        for line in self.log_messages:
            lowered = line.lower()
            if needle and needle not in lowered:
                continue
            if level != "All levels" and level.lower() not in lowered:
                continue
            if component != "All components" and component.lower() not in lowered:
                continue
            filtered.append(line)
        self.log_output.setPlainText("\n".join(filtered))
        if hasattr(self, "log_autoscroll") and self.log_autoscroll.isChecked():
            self.log_output.verticalScrollBar().setValue(self.log_output.verticalScrollBar().maximum())

    def _panel(self, title: str | None, subtitle: str | None = None, object_name: str = "Panel") -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName(object_name)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        if title:
            label = QLabel(title)
            label.setObjectName("PanelTitle")
            layout.addWidget(label)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("PanelSubtitle")
            sub.setWordWrap(True)
            layout.addWidget(sub)
        return frame, layout

    def _analysis_coverage_row(
        self,
        title: str,
        parent: QVBoxLayout,
        object_name: str,
    ) -> tuple[QProgressBar, QLabel]:
        heading = QHBoxLayout()
        label = QLabel(title)
        label.setObjectName("CoverageLabel")
        value = QLabel("--")
        value.setObjectName("CoverageValue")
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        heading.addWidget(label)
        heading.addStretch(1)
        heading.addWidget(value)
        bar = QProgressBar()
        bar.setObjectName(object_name)
        bar.setRange(0, 1000)
        bar.setValue(0)
        bar.setTextVisible(False)
        parent.addLayout(heading)
        parent.addWidget(bar)
        self._display_bind("main/speech/" + object_name, "Main Analysis - Speech", title, label, value, bar)
        return bar, value

    def _metric_card(self, title: str, value_label: QLabel) -> QWidget:
        frame, layout = self._panel(None, object_name="MetricCard")
        title_label = QLabel(title)
        title_label.setObjectName("MetricTitle")
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        return frame

    def _status_pill(self, title: str, value_label: QLabel) -> QWidget:
        frame = QFrame()
        frame.setObjectName("StatusPill")
        frame.setFixedHeight(56)
        row = QVBoxLayout(frame)
        row.setContentsMargins(12, 5, 12, 5)
        row.setSpacing(1)
        title_label = QLabel(title)
        title_label.setObjectName("MetricTitle")
        title_label.setWordWrap(False)
        value_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        value_label.setWordWrap(False)
        value_label.setToolTip(value_label.text())
        row.addWidget(title_label)
        row.addWidget(value_label)
        return frame

    def _narrative_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("NarrativeText")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        return label

    def _contribution_row(self, key: str, title: str, value: float) -> QWidget:
        frame = QFrame()
        frame.setObjectName("ContributionRow")
        frame.setFixedHeight(42)
        row = QHBoxLayout(frame)
        row.setContentsMargins(12, 5, 10, 5)
        row.setSpacing(8)
        name_label = QLabel(title)
        name_label.setObjectName("ProbabilityName")
        name_label.setWordWrap(False)
        spin = QDoubleSpinBox()
        spin.setObjectName("ContributionSpin")
        spin.setRange(0.0, 100.0)
        spin.setDecimals(1)
        spin.setSingleStep(1.0)
        spin.setSuffix("%")
        spin.setValue(float(value))
        spin.setFixedWidth(112)
        spin.setFixedHeight(30)
        spin.valueChanged.connect(lambda _value, member_key=key: self._emit_contribution_changes())
        self.contribution_spinboxes[key] = spin
        row.addWidget(name_label, 1)
        row.addWidget(spin)
        return frame

    def _emit_contribution_changes(self) -> None:
        if self._updating_contributions:
            return
        weights = {key: spin.value() for key, spin in self.contribution_spinboxes.items()}
        total = sum(weights.values())
        if hasattr(self, "contribution_total_label"):
            self.contribution_total_label.setText(f"{total:.1f}%")
            self.contribution_total_bar.setValue(int(round(min(100.0, total) * 10)))
            self.contribution_total_label.setProperty("valid", abs(total - 100.0) <= 0.05)
            self.contribution_total_label.style().unpolish(self.contribution_total_label)
            self.contribution_total_label.style().polish(self.contribution_total_label)
        self.ensemble_contributions_changed.emit(weights)

    def _reset_contribution_controls_clicked(self) -> None:
        selected_path = self._current_model_path_text()
        self.current_contribution_path = ""
        self._set_model_contribution_controls(selected_path)
        self.ensemble_contributions_reset_requested.emit()

    def _current_model_path_text(self) -> str:
        for combo in self.model_combos:
            if combo.currentData():
                return str(combo.currentData())
            if combo.currentText():
                return str(combo.currentText())
        return ""

    def _sync_contribution_controls_from_result(self, result: dict[str, Any]) -> None:
        overrides = result.get("ensemble_weight_overrides")
        if not isinstance(overrides, dict) or not overrides or not self.contribution_spinboxes:
            return
        self._updating_contributions = True
        try:
            by_lower = {key.lower(): spin for key, spin in self.contribution_spinboxes.items()}
            for key, value in overrides.items():
                spin = self.contribution_spinboxes.get(str(key)) or by_lower.get(str(key).lower())
                if spin is None:
                    continue
                try:
                    spin.setValue(float(value))
                except (TypeError, ValueError):
                    continue
        finally:
            self._updating_contributions = False

    def _set_model_contribution_controls(self, path_text: str) -> None:
        if not hasattr(self, "contribution_layout"):
            return
        path_key = str(Path(path_text).resolve()) if path_text else ""
        if path_key and path_key == self.current_contribution_path and self.contribution_spinboxes:
            return
        self.current_contribution_path = path_key
        self._updating_contributions = True
        self.contribution_spinboxes.clear()
        self._clear_layout(self.contribution_layout)
        path = Path(path_text) if path_text else None
        reset_button = self._registered_button("reset_ensemble_weights")
        if reset_button is not None:
            reset_button.setEnabled(path is not None and path.exists() and path.suffix.lower() == ".json")
        if path is None or not path.exists() or path.suffix.lower() != ".json":
            note = QLabel("Contribution controls are available for ensemble manifests.")
            note.setObjectName("InfoText")
            note.setWordWrap(True)
            self.contribution_layout.addWidget(note)
            self._updating_contributions = False
            return
        rows, error = presentation.ensemble_contribution_rows(path_text)
        if error:
            note = QLabel(error)
            note.setObjectName("InfoText")
            note.setWordWrap(True)
            self.contribution_layout.addWidget(note)
            self._updating_contributions = False
            return
        for key, display_name, percent in rows:
            self.contribution_layout.addWidget(self._contribution_row(key, display_name, percent))
        self._updating_contributions = False
        total = sum(spin.value() for spin in self.contribution_spinboxes.values())
        if hasattr(self, "contribution_total_label"):
            self.contribution_total_label.setText(f"{total:.1f}%")
            self.contribution_total_bar.setValue(int(round(min(100.0, total) * 10)))

    def _refresh_runtime_status_cards(self) -> None:
        if not self.system_status_labels:
            return
        device_name = str(self.transcription_runtime.get("gpu_name", "")).strip()
        device_text = f"GPU: {device_name}" if device_name else "Auto-detect on task start"

        if self.pcm_player.available:
            audio_text = "PortAudio PCM + Qt fallback"
        elif QMediaPlayer is not None and QAudioOutput is not None:
            audio_text = "Qt Multimedia fallback"
        else:
            audio_text = "Limited"

        faster = importlib.util.find_spec("faster_whisper") is not None
        openai = importlib.util.find_spec("whisper") is not None
        whisper_parts = []
        if faster:
            whisper_parts.append("faster-whisper")
        if openai:
            whisper_parts.append("openai-whisper")
        whisper_text = " + ".join(part.replace("faster-whisper", "Faster").replace("openai-whisper", "OpenAI") for part in whisper_parts) if whisper_parts else "Not installed"
        if device_text.startswith("GPU") and whisper_parts:
            whisper_text += " GPU"

        classifiers_ready = (
            self.config.project_root / "data" / "models" / "latest" / "hybrid_classifiers"
        ).exists()
        dsp_ready = importlib.util.find_spec("src.dsp_engine.pipeline") is not None
        values = {
            "classifiers": (
                "6 classifiers ready" if classifiers_ready else "Bundle missing",
                "ready" if classifiers_ready else "warning",
            ),
            "dsp": ("DSP ready" if dsp_ready else "Unavailable", "ready" if dsp_ready else "error"),
            "device": (device_text, "ready" if device_text.startswith("GPU") else "neutral"),
            "audio": (audio_text, "warning" if audio_text == "Limited" else "ready"),
            "whisper": (whisper_text, "warning" if whisper_text == "Not installed" else "ready"),
        }
        for key, (text, state) in values.items():
            self._set_system_status(key, text, state)

    def _set_system_status(self, key: str, text: str, state: str = "neutral") -> None:
        label = self.system_status_labels.get(key)
        if label is not None:
            label.setText(text)
            label.setToolTip(text)
        frame = self.system_status_frames.get(key)
        if frame is not None:
            frame.setProperty("state", state)
            frame.style().unpolish(frame)
            frame.style().polish(frame)

    def _set_inference_plot_placeholders(self) -> None:
        if not hasattr(self, "inference_plots_grid"):
            return
        self._clear_layout(self.inference_plots_grid)
        self.inference_plot_labels = []
        placeholder = self._narrative_label(
            "Run inference to generate waveform, spectrum, spectrogram, confidence, timeline, and branch plots."
        )
        self.inference_plots_grid.addWidget(placeholder, 0, 0, 1, 4)

    def _set_inference_plots(self, result: dict[str, Any]) -> None:
        if not hasattr(self, "inference_plots_grid"):
            return
        self._pending_inference_plot_result = dict(result)
        plots = result.get("plot_paths", [])
        if not isinstance(plots, list) or not plots:
            self._set_inference_plot_placeholders()
            self._inference_plots_dirty = False
            return
        self._clear_layout(self.inference_plots_grid)
        self.inference_plot_labels = []
        columns = 4
        for index, item in enumerate(plots[:8]):
            if isinstance(item, dict):
                title = str(item.get("title", "Inference Plot"))
                path = Path(str(item.get("path", "")))
            else:
                title = "Inference Plot"
                path = Path(str(item))
            self.inference_plots_grid.addWidget(self._plot_card(title, path), index // columns, index % columns)
        for column in range(columns):
            self.inference_plots_grid.setColumnStretch(column, 1)
        self._inference_plots_dirty = False

    def _plot_card(self, title: str, path: Path) -> QWidget:
        frame = ClickableFrame()
        frame.setObjectName("PlotCard")
        frame.setCursor(Qt.PointingHandCursor)
        frame.setToolTip("Click to open a large zoomable plot window")
        frame.clicked.connect(lambda plot_title=title, plot_path=path: self._open_plot_viewer(plot_title, plot_path))
        layout = QVBoxLayout(frame)
        frame.setFixedHeight(166)
        layout.setContentsMargins(9, 7, 9, 8)
        layout.setSpacing(5)
        title_label = QLabel(title)
        title_label.setObjectName("InfoTitle")
        title_label.setWordWrap(False)
        image = QLabel()
        image.setObjectName("PlotThumb")
        image.setAlignment(Qt.AlignCenter)
        image.setFixedHeight(112)
        image.setWordWrap(True)
        if path.exists():
            pixmap = QPixmap(str(path))
            if not pixmap.isNull():
                image.setPixmap(pixmap.scaled(360, 106, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                image.setToolTip(str(path))
            else:
                image.setText(f"Could not render {path.name}")
        else:
            image.setText(f"Missing: {path.name}")
        layout.addWidget(title_label)
        layout.addWidget(image, 1)
        return frame

    def _open_plot_viewer(self, title: str, path: Path) -> None:
        dialog = PlotViewerDialog(title, path, self)
        dialog.setStyleSheet(self.styleSheet())
        dialog.exec()

    def _button(self, text: str, name: str | None = None, primary: bool = False, enabled: bool = True) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("PrimaryButton" if primary else "SecondaryButton")
        button.setMinimumWidth(0)
        button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button.setEnabled(enabled)
        if name:
            self.buttons[name] = button
        return button

    def _registered_button(self, name: str) -> QPushButton | None:
        """Return a live registered button and discard stale Qt wrappers."""

        button = self.buttons.get(name)
        if button is None:
            return None
        try:
            button.isEnabled()
        except RuntimeError:
            self.buttons.pop(name, None)
            self._button_state_before_busy.pop(name, None)
            return None
        return button

    def _live_button_items(self) -> list[tuple[str, QPushButton]]:
        live: list[tuple[str, QPushButton]] = []
        for name in tuple(self.buttons):
            button = self._registered_button(name)
            if button is not None:
                live.append((name, button))
        return live

    def _button_row(self, *widgets: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        for widget in widgets:
            row.addWidget(widget)
        return row

    def _value_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("ValueLabel")
        label.setWordWrap(True)
        return label

    def _path_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("PathLabel")
        label.setWordWrap(True)
        label.setTextFormat(Qt.RichText)
        label.setMinimumWidth(0)
        label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        return label

    def _composition_row(self, label: str) -> QWidget:
        frame = QFrame()
        frame.setObjectName("CompositionRow")
        row = QHBoxLayout(frame)
        row.setContentsMargins(10, 3, 10, 3)
        row.setSpacing(7)
        swatch = QLabel()
        swatch.setObjectName("CompositionSwatch")
        swatch.setFixedSize(12, 12)
        swatch.setStyleSheet(f"background: {self._class_color(label)}; border-radius: 6px;")
        name = QLabel(label.replace("_", " ").title())
        name.setObjectName("ProbabilityName")
        name.setMinimumWidth(112)
        status_label = QLabel("Estimated")
        status_label.setObjectName("CompositionStatus")
        status_label.setAlignment(Qt.AlignCenter)
        status_label.setVisible(False)
        value_label = QLabel("--")
        value_label.setObjectName("ProbabilityValue")
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value_label.setMinimumWidth(64)
        self.composition_value_labels[label] = value_label
        self.composition_status_labels[label] = status_label
        self.composition_name_labels[label] = name
        self.composition_swatches[label] = swatch
        self.composition_rows[label] = frame
        row.addWidget(swatch)
        row.addWidget(name, 1)
        row.addWidget(value_label)
        frame.setMinimumHeight(24)
        frame.setMaximumHeight(27)
        frame.setVisible(False)
        return frame

    def _set_composition_status(self, class_label: str, status: str) -> str:
        del status
        color = self._class_color(class_label)
        status_label = self.composition_status_labels.get(class_label)
        if status_label is not None:
            status_label.clear()
            status_label.setVisible(False)
        name = self.composition_name_labels.get(class_label)
        if name is not None:
            name.setStyleSheet("color: #e6edf7; font-weight: 800;")
        value = self.composition_value_labels.get(class_label)
        if value is not None:
            value.setStyleSheet("color: #f4f7fb; font-weight: 850;")
        swatch = self.composition_swatches.get(class_label)
        if swatch is not None:
            swatch.setStyleSheet(f"background: {color}; border-radius: 6px;")
        return color

    def _audio_filter(self) -> str:
        extensions = " ".join(f"*{ext}" for ext in self.config.dataset.audio_extensions)
        return f"Audio files ({extensions});;All files (*)"

    def _select_inference_audio(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(self, "Select audio for inference", "", self._audio_filter())
        if file_name:
            self._set_inference_audio_path(Path(file_name))
            self.audio_selected.emit(str(self.selected_audio_path))

    def _select_fault_source(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(self, "Select source audio", "", self._audio_filter())
        if file_name:
            self.fault_source_path = Path(file_name)
            self.fault_source_label.setText(self.fault_source_path.name)
            self.fault_source_label.setToolTip(str(self.fault_source_path))
            if hasattr(self, "fault_source_meta_label"):
                self.fault_source_meta_label.setText(self._audio_metadata_text(self.fault_source_path))
            self.fault_source_selected.emit(str(self.fault_source_path))

    def _latest_variant_key(self, kind: str) -> str:
        target = str(kind).lower()
        for key, item in reversed(list(self.audio_variants.items())):
            metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
            if str(metadata.get("kind", "")).lower() == target:
                return key
        return ""

    def _fault_variant_changed(self, _index: int) -> None:
        combo = getattr(self, "fault_variant_combo", None)
        key = str(combo.currentData() or "") if combo is not None else ""
        item = self.audio_variants.get(key, {})
        path = Path(str(item.get("path", "")))
        if path.exists():
            self.fault_source_path = path
            self.fault_source_label.setText(path.name)
            self.fault_source_label.setToolTip(str(path))
            self.fault_source_meta_label.setText(self._audio_metadata_text(path))
        self.set_button_enabled("play_fault_source", path.exists())
        self.set_button_enabled("export_fault_audio", path.exists())
        if key and not self._updating_audio_session:
            self.audio_variant_activated.emit(key)

    def _select_transcription_source(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(self, "Select audio to transcribe", "", self._audio_filter())
        if file_name:
            self.set_transcription_source(Path(file_name))
            self.transcription_source_selected.emit(str(self.transcription_source_path))

    def _play_selected_audio(self) -> None:
        if self.selected_audio_path:
            self.play_audio_file(self.selected_audio_path)

    def _play_fault_source(self) -> None:
        if self.fault_source_path:
            self.play_audio_file(self.fault_source_path)

    def _play_faulted_audio(self) -> None:
        if self.faulted_audio_path:
            self.play_audio_file(self.faulted_audio_path)

    def _play_transcription_source(self) -> None:
        if self.transcription_source_path:
            self.play_audio_file(self.transcription_source_path)

    def _enhance_variant_changed(self, _index: int) -> None:
        key = str(self.enhance_variant_combo.currentData() or "") if hasattr(self, "enhance_variant_combo") else ""
        item = self.audio_variants.get(key, {})
        path = Path(str(item.get("path", "")))
        if hasattr(self, "enhance_source_label"):
            self.enhance_source_label.setText(path.name if path.exists() else "No available audio variant")
            self.enhance_source_label.setToolTip(str(path) if path.exists() else "")
        if hasattr(self, "enhance_source_meta"):
            self.enhance_source_meta.setText(self._audio_metadata_text(path) if path.exists() else "No source selected")
        self.set_button_enabled("enhance_audio", path.exists())
        self.set_button_enabled("play_enhance_source", path.exists())
        if key and not self._updating_audio_session:
            self.audio_variant_activated.emit(key)

    def _enhance_mode_changed(self, _index: int) -> None:
        automatic = str(self.enhance_mode_combo.currentData() or "auto") == "auto"
        if automatic:
            for combo in (self.enhance_noise_combo, self.enhance_hum_combo):
                index = combo.findData("auto")
                if index >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(index)
                    combo.blockSignals(False)
        for widget in (
            self.enhance_noise_combo,
            self.enhance_hum_combo,
            self.enhance_strength_slider,
            self.enhance_floor_spin,
            self.enhance_nisqa_check,
            self.enhance_dnsmos_check,
        ):
            widget.setEnabled(True)

    def _enhance_control_edited(self, *_args: Any) -> None:
        """Editing an advanced control makes the request explicitly manual."""

        if str(self.enhance_mode_combo.currentData() or "auto") == "manual":
            return
        manual_index = self.enhance_mode_combo.findData("manual")
        if manual_index >= 0:
            self.enhance_mode_combo.setCurrentIndex(manual_index)

    def _play_enhance_source(self) -> None:
        key = str(self.enhance_variant_combo.currentData() or "")
        self._play_audio_variant(key)

    def _play_audio_variant(self, key: str) -> None:
        item = self.audio_variants.get(str(key), {})
        path = Path(str(item.get("path", "")))
        if path.exists():
            self.play_audio_file(path, preserve_position=True)

    def _analyze_audio_variant(self, key: str) -> None:
        item = self.audio_variants.get(str(key), {})
        path = Path(str(item.get("path", "")))
        if path.exists():
            self._set_inference_audio_path(path)
            self.sidebar.setCurrentRow(self.PAGE_ANALYSIS)
            self.analyze_audio_requested.emit(str(path))

    def _request_enhancement(self) -> None:
        key = str(self.enhance_variant_combo.currentData() or "")
        path = Path(str(self.audio_variants.get(key, {}).get("path", "")))
        if not path.exists():
            return
        report_path = ""
        if self.latest_dsp_result and Path(str(self.latest_dsp_result.get("source_audio_path", ""))) == path:
            report_path = str(self.latest_dsp_result.get("report_path", ""))
        self.enhancement_requested.emit(
            {
                "source_audio_path": str(path),
                "source_variant": key,
                "analysis_report_path": report_path,
                "mode": str(self.enhance_mode_combo.currentData() or "auto"),
                "noise_reduction": self.enhance_noise_enabled.isChecked(),
                "noise_method": str(self.enhance_noise_combo.currentData() or "auto"),
                "noise_strength": int(self.enhance_strength_slider.value()),
                "spectral_floor_db": float(self.enhance_floor_spin.value()),
                "hum_reduction": self.enhance_hum_enabled.isChecked(),
                "hum_mode": str(self.enhance_hum_combo.currentData() or "auto"),
                "enable_nisqa": self.enhance_nisqa_check.isChecked(),
                "enable_dnsmos": self.enhance_dnsmos_check.isChecked(),
            }
        )

    def _latest_enhanced_path(self) -> Path | None:
        key = self._latest_variant_key("enhanced")
        path = Path(str(self.audio_variants.get(key, {}).get("path", "")))
        return path if path.exists() else None

    def _play_latest_enhanced(self) -> None:
        path = self._latest_enhanced_path()
        if path:
            self.play_audio_file(path, preserve_position=True)

    def _analyze_latest_enhanced(self) -> None:
        key = self._latest_variant_key("enhanced")
        if key:
            self._analyze_audio_variant(key)

    def _copy_transcription_source_path(self) -> None:
        if not self.transcription_source_path:
            return
        QApplication.clipboard().setText(str(self.transcription_source_path))
        self.transcription_status_label.setText("Audio path copied to the clipboard.")

    def _open_transcription_source_folder(self) -> None:
        if self.transcription_source_path and self.transcription_source_path.parent.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.transcription_source_path.parent)))

    def _analyze_selected_audio(self) -> None:
        if self.selected_audio_path:
            self.analyze_audio_requested.emit(str(self.selected_audio_path))

    def _analyze_faulted_audio(self) -> None:
        if not self.faulted_audio_path:
            return
        self._set_inference_audio_path(self.faulted_audio_path)
        if hasattr(self, "sidebar"):
            self.sidebar.setCurrentRow(self.PAGE_ANALYSIS)
        self.tabs.setCurrentIndex(self.PAGE_ANALYSIS)
        self.analyze_audio_requested.emit(str(self.faulted_audio_path))

    def _export_fault_audio(self) -> None:
        selected_faults = [key for key, check in self.fault_checks.items() if check.isChecked()]
        intensity = str(self.fault_intensity_combo.currentData() or "medium")
        request = {
            "source_audio_path": str(self.fault_source_path) if self.fault_source_path else "",
            "source_variant": str(self.fault_variant_combo.currentData() or "") if hasattr(self, "fault_variant_combo") else "",
            "faults": selected_faults,
            "severity": intensity,
            "intensity": intensity,
        }
        self.export_fault_audio_requested.emit(request)

    def _transcribe_audio(self) -> None:
        if not self.transcription_source_path:
            self.transcription_status_label.setText("Select an audio file before transcription.")
            return
        if not self.transcription_backend_available:
            self.transcription_status_label.setText(
                "No Whisper backend is installed. Install requirements.txt, then restart the application."
            )
            return
        model = str(self.whisper_model_combo.currentData() or "auto")
        backend = str(self.whisper_backend_combo.currentData() or "auto")
        request = {
            "source_audio_path": str(self.transcription_source_path) if self.transcription_source_path else "",
            "model_name": model,
            "backend": backend,
        }
        self.transcription_requested.emit(request)

    def _update_transcription_selection_summary(self) -> None:
        if not hasattr(self, "transcription_runtime_label"):
            return
        runtime = self.transcription_runtime
        device = str(runtime.get("device", "unknown")).upper()
        gpu_name = (
            str(runtime.get("gpu_name", ""))
            .replace("NVIDIA GeForce", "")
            .replace("NVIDIA", "")
            .replace("with Max-Q Design", "Max-Q")
            .strip()
        )
        recommended_model = str(runtime.get("recommended_model", "base")).title()
        recommended_backend = str(runtime.get("recommended_backend", "none")).replace("-", " ").title()
        cached = bool(runtime.get("faster_whisper_model_cached"))
        device_text = f"{device}: {gpu_name}" if gpu_name else device
        cache_text = "cached" if cached else "download may be required"
        if not self.transcription_backend_available:
            self.transcription_runtime_label.setText(
                "Whisper unavailable | Install the transcription dependencies from requirements.txt."
            )
        else:
            self.transcription_runtime_label.setText(
                f"{device_text} | {recommended_backend} + {recommended_model} | {cache_text}"
            )
        selected_model = str(self.whisper_model_combo.currentData() or "auto")
        selected_backend = str(self.whisper_backend_combo.currentData() or "auto")
        model_text = recommended_model if selected_model == "auto" else selected_model.title()
        backend_text = recommended_backend if selected_backend == "auto" else selected_backend.replace("-", " ").title()
        selection_tooltip = (
            f"Next run: {backend_text} with {model_text}. "
            "Language is detected automatically and English translation is included."
        )
        self.whisper_model_combo.setToolTip(selection_tooltip)
        self.whisper_backend_combo.setToolTip(selection_tooltip)

    def _copy_transcript(self, language: str) -> None:
        if not self.latest_transcription_result:
            return
        key = "native_segments" if language == "native" else "english_segments"
        text = presentation.transcription_segments_text(self.latest_transcription_result.get(key, []))
        if not text:
            return
        QApplication.clipboard().setText(text)
        label = "Native transcript" if language == "native" else "English translation"
        self.transcription_status_label.setText(f"{label} copied to the clipboard.")

    def _clear_transcription_result(self) -> None:
        self.latest_transcription_result = None
        self.native_transcript_text.clear()
        self.english_transcript_text.clear()
        self.native_transcript_heading.setText("Native Language")
        self.english_transcript_heading.setText("English Translation")
        for name in ("copy_native_transcript", "copy_english_transcript"):
            self.set_button_enabled(name, False)
        self.transcription_progress.setVisible(False)
        self.transcription_status_label.setText(
            "Ready when an audio file is selected."
            if self.transcription_source_path
            else "Select an audio file to begin."
        )

    def _copy_selected_audio_path(self) -> None:
        if self.selected_audio_path:
            QApplication.clipboard().setText(str(self.selected_audio_path))
            self.player_status_label.setText("Copied selected audio path.")

    def _open_selected_audio_folder(self) -> None:
        if self.selected_audio_path and self.selected_audio_path.parent.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.selected_audio_path.parent)))

    def _set_inference_audio_path(self, path: Path | str) -> None:
        audio_path = Path(path)
        self.pcm_player.preload([audio_path])
        previous_path = self.selected_audio_path
        self.selected_audio_path = audio_path
        display_name = audio_path.name
        if len(display_name) > 52:
            display_name = f"{display_name[:25]}...{display_name[-24:]}"
        self.selected_audio_label.setText(display_name)
        self.selected_audio_label.setToolTip(str(audio_path))
        self.selected_audio_meta_label.setText(self._audio_metadata_text(audio_path))
        available = audio_path.is_file()
        for name in ("play_audio", "analyze_audio", "copy_audio_path", "open_audio_folder"):
            self.set_button_enabled(name, available)
        context = self.faulted_audio_contexts.get(str(audio_path.resolve()))
        if not context:
            context = presentation.faulted_audio_description_for_path(audio_path)
            if context:
                self.faulted_audio_contexts[str(audio_path.resolve())] = context
        if previous_path != audio_path:
            if audio_path.is_file() and hasattr(self, "player_status_label"):
                self._load_audio_file(audio_path, autoplay=False)

    def _format_path_for_label(self, path: Path | str) -> str:
        audio_path = Path(path)
        name = audio_path.name
        if len(name) > 78:
            name = f"{name[:35]}...{name[-36:]}"
        parent = str(audio_path.parent)
        if len(parent) > 68:
            parent = "..." + parent[-65:]
        return f"<b>{name}</b><br><span style='color:#9fb1c7'>{parent}</span>"

    def _audio_metadata_text(self, path: Path | str) -> str:
        audio_path = Path(path)
        try:
            key = str(audio_path.resolve())
        except OSError:
            key = str(audio_path)
        cached = self._audio_metadata_cache.get(key)
        if cached is not None:
            return cached
        text = presentation.audio_metadata_text(audio_path)
        self._audio_metadata_cache[key] = text
        return text

    def _model_summary_text(self, path_text: str) -> str:
        return presentation.model_summary_text(path_text)

    def _short_class_label(self, label: str) -> str:
        labels = {
            "healthy": "Healthy",
            "noise": "Noise",
            "clipping": "Clip",
            "frequency_drift": "Drift",
            "fading": "Fading",
            "band_limited": "Band",
            "hum_interference": "Hum",
        }
        return labels.get(str(label), self._title_label(label))

    def _clear_layout(self, layout: QVBoxLayout | QGridLayout | QHBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()
            if child_layout is not None:
                self._clear_layout(child_layout)
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _set_model_votes_placeholder(self, layout: QVBoxLayout) -> None:
        self._clear_layout(layout)
        frame, body = self._panel(None, object_name="VoteMatrix")
        title = QLabel("Analyze audio to view evidence-source votes")
        title.setObjectName("VoteModelName")
        text = QLabel(
            "STFT CNN, Mel CNN, Feature Model, fault-classifier bank, and DSP evidence "
            "will appear after analysis."
        )
        text.setObjectName("InfoText")
        text.setWordWrap(True)
        body.addWidget(title)
        body.addWidget(text)
        body.addStretch(1)
        layout.addWidget(frame, 1)

    def _render_model_votes_widget(self, layout: QVBoxLayout, result: dict[str, Any]) -> None:
        self._clear_layout(layout)
        paired = result.get("paired_model_comparison")
        if isinstance(paired, dict) and paired.get("rows"):
            self._render_paired_model_comparison(layout, paired)
            return
        votes = result.get("model_votes", [])
        if not votes:
            self._set_model_votes_placeholder(layout)
            return

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for vote in votes:
            grouped[str(vote.get("model", "unknown"))].append(vote)

        selected_labels = self._ordered_vote_labels(result)
        if not selected_labels:
            self._set_model_votes_placeholder(layout)
            return

        matrix = QFrame()
        matrix.setObjectName("VoteMatrix")
        grid = QGridLayout(matrix)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(5 if len(selected_labels) >= 5 else 8)
        grid.setVerticalSpacing(8)

        compact = len(selected_labels) >= 5
        headers = ["Evidence source", "Top class", "Weight", *[self._short_class_label(label) for label in selected_labels]]
        for column, header in enumerate(headers):
            label = QLabel(header)
            label.setObjectName("VoteHeader")
            label.setAlignment(Qt.AlignCenter if column >= 2 else Qt.AlignLeft | Qt.AlignVCenter)
            label.setWordWrap(False)
            grid.addWidget(label, 0, column)

        for row, (model_name, model_votes) in enumerate(list(grouped.items())[:6], start=1):
            display_name = self._vote_model_display_name(model_name)
            matrix_name = self._compact_model_label(display_name) if compact else display_name
            vote_label = self._model_display_vote_label(model_votes, selected_labels)
            summary = self._branch_vote_summary(model_name, model_votes, grouped)

            name_label = QLabel(matrix_name)
            name_label.setObjectName("VoteModelName")
            name_label.setToolTip(display_name)
            name_label.setWordWrap(False)
            if compact:
                name_label.setMinimumWidth(50)
            name_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            grid.addWidget(name_label, row, 0)

            prediction = QLabel(self._short_class_label(vote_label) if compact else self._title_label(vote_label))
            prediction.setObjectName("VotePrediction")
            prediction.setToolTip(self._title_label(vote_label))
            prediction.setWordWrap(False)
            prediction.setFixedHeight(30)
            if compact:
                prediction.setMinimumWidth(46)
            prediction.setAlignment(Qt.AlignCenter)
            grid.addWidget(prediction, row, 1)

            weight = QLabel(f"{summary['contribution'] * 100:.0f}%" if compact else f"{summary['contribution'] * 100:.1f}%")
            weight.setObjectName("VoteWeight")
            if compact:
                weight.setMinimumWidth(34)
            weight.setAlignment(Qt.AlignCenter)
            grid.addWidget(weight, row, 2)

            for offset, label in enumerate(selected_labels, start=3):
                stats = self._branch_label_stats(label, model_votes)
                value = stats["mean_probability"] if stats["has_probabilities"] else stats["mean_top_confidence"]
                cell = QLabel(f"{value * 100:.1f}%")
                if label == vote_label:
                    cell.setObjectName("VoteCellPrimary")
                elif value >= 0.50:
                    cell.setObjectName("VoteCellStrong")
                else:
                    cell.setObjectName("VoteCell")
                if compact:
                    cell.setMinimumWidth(38)
                cell.setFixedHeight(30)
                cell.setAlignment(Qt.AlignCenter)
                cell.setWordWrap(False)
                grid.addWidget(cell, row, offset)

        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 1)
        for column in range(3, 3 + len(selected_labels)):
            grid.setColumnStretch(column, 1)
        matrix.setMinimumHeight(198)
        layout.addWidget(matrix, 0, Qt.AlignTop)

    def _render_model_votes_ab_widget(
        self,
        layout: QVBoxLayout,
        baseline: dict[str, Any],
        comparison: dict[str, Any],
        baseline_name: str,
        comparison_name: str,
    ) -> None:
        """Render genuine branch-level A/B decisions from both selected results."""

        self._clear_layout(layout)
        grouped_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
        grouped_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for vote in baseline.get("model_votes", []):
            if isinstance(vote, dict):
                grouped_a[str(vote.get("model", "unknown"))].append(vote)
        for vote in comparison.get("model_votes", []):
            if isinstance(vote, dict):
                grouped_b[str(vote.get("model", "unknown"))].append(vote)
        model_names = list(dict.fromkeys((*grouped_a.keys(), *grouped_b.keys())))
        if not model_names:
            self._set_model_votes_placeholder(layout)
            return

        labels = list(
            dict.fromkeys(
                (*self._ordered_vote_labels(baseline), *self._ordered_vote_labels(comparison))
            )
        )
        matrix = QFrame()
        matrix.setObjectName("VoteMatrix")
        grid = QGridLayout(matrix)
        grid.setContentsMargins(10, 6, 10, 6)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        headers = ("Evidence source", baseline_name, comparison_name, "Decision support")
        for column, header in enumerate(headers):
            label = QLabel(header)
            label.setObjectName("VoteHeader")
            label.setToolTip(header)
            label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter if column == 0 else Qt.AlignCenter)
            label.setWordWrap(False)
            grid.addWidget(label, 0, column)

        for row_index, model_name in enumerate(model_names[:6], start=1):
            votes_a = grouped_a.get(model_name, [])
            votes_b = grouped_b.get(model_name, [])
            top_a = self._model_display_vote_label(votes_a, labels) if votes_a else "unavailable"
            top_b = self._model_display_vote_label(votes_b, labels) if votes_b else "unavailable"
            support_a = (
                self._branch_label_stats(top_a, votes_a)["mean_probability"]
                if votes_a and top_a != "unavailable"
                else 0.0
            )
            support_b = (
                self._branch_label_stats(top_b, votes_b)["mean_probability"]
                if votes_b and top_b != "unavailable"
                else 0.0
            )
            name = QLabel(self._compact_model_label(self._vote_model_display_name(model_name)))
            name.setObjectName("VoteModelName")
            name.setToolTip(self._vote_model_display_name(model_name))
            grid.addWidget(name, row_index, 0)
            for column, top in ((1, top_a), (2, top_b)):
                decision = QLabel(self._short_class_label(top))
                decision.setObjectName("VotePrediction")
                decision.setAlignment(Qt.AlignCenter)
                decision.setToolTip(self._title_label(top))
                decision.setFixedHeight(25)
                grid.addWidget(decision, row_index, column)
            if top_a == top_b:
                delta = support_b - support_a
                support_text = f"{support_a * 100:.1f}% → {support_b * 100:.1f}%  ({delta * 100:+.1f} pp)"
            else:
                support_text = f"{support_a * 100:.0f} → {support_b * 100:.0f}%  · changed"
            support = QLabel(support_text)
            support.setObjectName("VoteCell")
            support.setAlignment(Qt.AlignCenter)
            support.setToolTip(
                f"Baseline decision: {self._title_label(top_a)} at {support_a * 100:.2f}%.\n"
                f"Comparison decision: {self._title_label(top_b)} at {support_b * 100:.2f}%."
            )
            support.setFixedHeight(25)
            grid.addWidget(support, row_index, 3)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 2)
        grid.setColumnStretch(3, 3)
        matrix.setMinimumHeight(170)
        layout.addWidget(matrix, 0, Qt.AlignTop)

    def _render_paired_model_comparison(self, layout: QVBoxLayout, comparison: dict[str, Any]) -> None:
        matrix = QFrame()
        matrix.setObjectName("VoteMatrix")
        grid = QGridLayout(matrix)
        grid.setContentsMargins(12, 7, 12, 7)
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(4)

        headers = ["Evidence source", "Dominant class", "Noise residual", "Hum residual"]
        for column, header in enumerate(headers):
            label = QLabel(header)
            label.setObjectName("VoteHeader")
            label.setAlignment(Qt.AlignCenter if column else Qt.AlignLeft | Qt.AlignVCenter)
            label.setWordWrap(False)
            grid.addWidget(label, 0, column)

        rows = [
            row
            for row in comparison.get("rows", [])
            if isinstance(row, dict) and str(row.get("source", "")) != "Final Hybrid Fusion"
        ]
        for row_index, row in enumerate(rows[:5], start=1):
            source_name = str(row.get("source", "Evidence source"))
            name = QLabel(self._compact_model_label(source_name))
            name.setObjectName("VoteModelName")
            name.setToolTip(source_name)
            name.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            grid.addWidget(name, row_index, 0)

            before_class = str(row.get("before_top_class", "unavailable"))
            after_class = str(row.get("after_top_class", "unavailable"))
            transition = QLabel(
                f"{self._short_class_label(before_class)}  to  {self._short_class_label(after_class)}"
            )
            transition.setObjectName("VotePrediction")
            transition.setToolTip(
                f"Dominant class changed from {self._title_label(before_class)} "
                f"to {self._title_label(after_class)}"
            )
            transition.setAlignment(Qt.AlignCenter)
            transition.setMinimumHeight(28)
            grid.addWidget(transition, row_index, 1)

            for column, fault in ((2, "noise"), (3, "hum_interference")):
                before = float(row.get("before", {}).get(fault, 0.0) or 0.0)
                after = float(row.get("after", {}).get(fault, 0.0) or 0.0)
                delta = float(row.get("delta", {}).get(fault, after - before) or 0.0)
                if abs(delta) < 0.0005:
                    delta = 0.0
                delta_text = f"{delta * 100:+.1f}" if delta else "0.0"
                cell = QLabel(f"{before * 100:.1f} to {after * 100:.1f}  ({delta_text} pp)")
                cell.setObjectName(
                    "VoteCellImproved"
                    if delta < -0.0005
                    else "VoteCellRegressed"
                    if delta > 0.0005
                    else "VoteCell"
                )
                cell.setToolTip(
                    f"{self._title_label(fault)}: {before * 100:.2f}% before, "
                    f"{after * 100:.2f}% after, {delta * 100:+.2f} percentage points"
                )
                cell.setAlignment(Qt.AlignCenter)
                cell.setMinimumHeight(28)
                grid.addWidget(cell, row_index, column)

        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 3)
        grid.setColumnStretch(3, 3)
        matched = int(comparison.get("matched_window_count", 0) or 0)
        baseline_count = int(comparison.get("baseline_window_count", matched) or matched)
        omitted = int(comparison.get("omitted_edge_window_count", 0) or 0)
        audit_text = f"Compared {matched}/{baseline_count} identical windows."
        if omitted:
            audit_text += f" {omitted} unmatched edge window{'s were' if omitted != 1 else ' was'} excluded."
        calibration_note = str(comparison.get("calibration", {}).get("reason", ""))
        matrix.setToolTip(f"{audit_text} {calibration_note}".strip())
        matrix.setMinimumHeight(198)
        layout.addWidget(matrix, 0, Qt.AlignTop)

    def _compact_model_label(self, model_name: str) -> str:
        normalized = str(model_name).lower()
        if "feature" in normalized:
            return "Feature"
        if "stft" in normalized:
            return "STFT"
        if "mel" in normalized:
            return "Mel"
        if "classifier" in normalized:
            return "Classifiers"
        if "dsp" in normalized:
            return "DSP"
        if "fusion" in normalized:
            return "Fusion"
        return str(model_name)

    def _model_display_vote_label(self, model_votes: list[dict[str, Any]], selected_labels: list[str]) -> str:
        return presentation.model_display_vote_label(model_votes, selected_labels)

    def _vote_model_display_name(self, model_name: str) -> str:
        return presentation.vote_model_display_name(model_name)

    def _ordered_vote_labels(self, result: dict[str, Any]) -> list[str]:
        return presentation.ordered_vote_labels(result)

    def _branch_label_stats(self, label: str, votes: list[dict[str, Any]]) -> dict[str, Any]:
        return presentation.branch_label_stats(label, votes)

    def _branch_vote_summary(
        self,
        model_name: str,
        model_votes: list[dict[str, Any]],
        grouped: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        return presentation.branch_vote_summary(model_name, model_votes, grouped)

    def _fault_confidence_items(self, result: dict[str, Any]) -> list[tuple[str, float, str]]:
        return presentation.fault_confidence_items(result)

    def _normalized_composition_items(
        self,
        result: dict[str, Any],
        confidence_items: list[tuple[str, float, str]] | None = None,
    ) -> list[tuple[str, float, float, str]]:
        return presentation.normalized_composition_items(result, confidence_items)

    def _display_confidence_value(self, result: dict[str, Any]) -> float:
        return presentation.display_confidence_value(result)

    def _init_audio_player(self) -> None:
        if QMediaPlayer is None or QAudioOutput is None:
            self.player_status_label.setText("Audio playback is unavailable in this PySide6 build.")
            self.player_toggle_button.setEnabled(False)
            self.player_stop_button.setEnabled(False)
            return
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(self.volume_slider.value() / 100.0)
        self.audio_player = QMediaPlayer(self)
        self.audio_player.setAudioOutput(self.audio_output)
        self.audio_player.positionChanged.connect(self._on_player_position_changed)
        self.audio_player.durationChanged.connect(self._on_player_duration_changed)
        self.audio_player.playbackStateChanged.connect(self._on_player_state_changed)
        self.audio_player.mediaStatusChanged.connect(self._on_player_media_status_changed)
        self.audio_player.seekableChanged.connect(self._on_player_seekable_changed)
        if hasattr(self.audio_player, "errorOccurred"):
            self.audio_player.errorOccurred.connect(self._on_player_error)
        self._pcm_poll_timer.start()

    def play_audio_file(self, path: Path | str, preserve_position: bool = False) -> None:
        self._load_audio_file(path, preserve_position=preserve_position, autoplay=True)

    def _load_audio_file(
        self,
        path: Path | str,
        *,
        preserve_position: bool = False,
        autoplay: bool = False,
    ) -> None:
        audio_path = Path(path)
        if not audio_path.exists():
            self.player_status_label.setText(f"Audio file not found: {audio_path}")
            return
        if self.audio_player is None:
            self.player_status_label.setText("Audio playback is unavailable in this PySide6 build.")
            return
        resolved = audio_path.resolve()
        same_source = self.current_player_path == resolved
        old_position = (
            max(self._playback_position_ms(), int(self._pending_player_position_ms))
            if preserve_position
            else 0
        )
        context = self.faulted_audio_contexts.get(str(audio_path.resolve()))
        if not context:
            context = presentation.faulted_audio_description_for_path(audio_path)
        variant_context = ""
        for key, item in self.audio_variants.items():
            try:
                same_path = Path(str(item.get("path", ""))).resolve() == audio_path.resolve()
            except OSError:
                same_path = False
            if not same_path:
                continue
            metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
            parent_key = str(item.get("parent_key") or "")
            parent = self.audio_variants.get(parent_key, {})
            parent_label = (
                variant_display_label(parent, self.audio_variants)
                if parent_key else "Session root"
            )
            filename = audio_path.name
            if len(filename) > 54:
                filename = f"{filename[:26]}...{filename[-25:]}"
            variant_context = (
                f"{variant_display_label(item, self.audio_variants)}  ·  "
                f"Source: {parent_label}  ·  {filename}"
            )
            break
        fallback_name = audio_path.name
        if len(fallback_name) > 54:
            fallback_name = f"{fallback_name[:26]}...{fallback_name[-25:]}"
        player_text = context or variant_context or fallback_name
        self.player_status_label.setText(player_text)
        self.player_status_label.setToolTip(context or variant_context or str(audio_path))
        if self.audio_output is not None:
            gain = self.pcm_player.gain_for(resolved)
            self.audio_output.setVolume(
                float(np.clip(self.volume_slider.value() / 100.0 * gain, 0.0, 1.0))
            )

        if self.pcm_player.is_ready(resolved) and (preserve_position or autoplay):
            was_pcm = self._player_backend == "pcm"
            if self.audio_player.playbackState() == QMediaPlayer.PlayingState:
                self.audio_player.pause()
            if self.pcm_player.activate(resolved, old_position):
                self.current_player_path = resolved
                self._pending_player_position_ms = 0
                self._pending_player_autoplay = False
                self._player_backend = "pcm"
                self.player_duration_ms = self.pcm_player.duration_ms()
                self.player_progress.setEnabled(True)
                for button in (
                    self.player_toggle_button,
                    self.player_stop_button,
                    self.player_back_button,
                    self.player_forward_button,
                ):
                    button.setEnabled(True)
                self._update_player_progress(old_position)
                if autoplay and not self.pcm_player.play():
                    self._player_backend = "qt"
                else:
                    self.player_toggle_button.setText(
                        "Pause" if self.pcm_player.is_playing() else "Play"
                    )
                    return
            elif was_pcm:
                self._player_backend = "pcm"

        if same_source and self.audio_player.source().isValid():
            if preserve_position and old_position > 0:
                self.audio_player.setPosition(min(max(0, self.player_duration_ms), old_position))
            if autoplay:
                self.audio_player.play()
            return
        self.current_player_path = resolved
        self._player_backend = "qt"
        self._pending_player_position_ms = old_position
        self._pending_player_autoplay = bool(autoplay)
        self.player_duration_ms = 0
        self.player_progress.setEnabled(False)
        if not preserve_position:
            self.player_progress.setValue(0)
            self.player_time_label.setText("00:00 / 00:00")
        self.audio_player.setSource(QUrl.fromLocalFile(str(resolved)))
        self.player_toggle_button.setEnabled(True)
        self.player_stop_button.setEnabled(True)
        self.player_back_button.setEnabled(True)
        self.player_forward_button.setEnabled(True)

    def _player_variant_changed(self, _index: int) -> None:
        key = str(self.player_variant_combo.currentData() or "")
        item = self.audio_variants.get(key, {})
        path = Path(str(item.get("path", "")))
        if path.exists() and self.audio_player is not None:
            was_playing = self._playback_is_playing() or self._pending_player_autoplay
            self._load_audio_file(path, preserve_position=True, autoplay=was_playing)

    def _update_player_comparison_controls(self) -> None:
        if not hasattr(self, "player_compare_a_button"):
            return
        comparing = (
            hasattr(self, "analysis_mode_combo")
            and str(self.analysis_mode_combo.currentData() or "latest") == "versions"
            and bool(str(self.analysis_b_combo.currentData() or ""))
        )
        self.player_compare_a_button.setVisible(comparing)
        self.player_compare_b_button.setVisible(comparing)
        if not comparing:
            return
        a_key = str(self.analysis_a_combo.currentData() or "")
        b_key = str(self.analysis_b_combo.currentData() or "")
        a_label = str(self.audio_variants.get(a_key, {}).get("label", "A"))
        b_label = str(self.audio_variants.get(b_key, {}).get("label", "B"))
        self.player_compare_a_button.setToolTip(
            f"Play baseline A: {a_label}. Position and play/pause state are preserved."
        )
        self.player_compare_b_button.setToolTip(
            f"Play comparison B: {b_label}. Position and play/pause state are preserved."
        )

    def _activate_comparison_player(self, side: str) -> None:
        if not hasattr(self, "analysis_a_combo"):
            return
        source = self.analysis_a_combo if str(side).lower() == "a" else self.analysis_b_combo
        key = str(source.currentData() or "")
        index = self.player_variant_combo.findData(key)
        if index >= 0:
            self.player_variant_combo.setCurrentIndex(index)

    def _player_view_changed(self, _index: int) -> None:
        if self.audio_player is None:
            return
        self._player_seeking = False
        position_ms = self._playback_position_ms()
        if self._speech_view_active():
            snapped_ms = self._nearest_speech_position_ms(position_ms, direction=1)
            if snapped_ms != position_ms:
                self._set_playback_position_ms(snapped_ms)
                return
        self._update_player_progress(position_ms)

    def _set_playback_rate(self, _index: int) -> None:
        rate = float(self.player_rate_combo.currentData() or 1.0)
        self.pcm_player.set_rate(rate)
        if self.audio_player is not None:
            self.audio_player.setPlaybackRate(rate)

    def _player_level_match_changed(self, enabled: bool) -> None:
        reference_path: Path | None = None
        root = self.audio_variants.get(self.audio_session_root_key, {})
        root_path = Path(str(root.get("path", ""))) if isinstance(root, dict) else Path()
        if root_path.is_file():
            reference_path = root_path
        self.pcm_player.set_level_match(bool(enabled), reference_path)
        if self.audio_output is not None:
            gain = self.pcm_player.gain_for(self.current_player_path)
            self.audio_output.setVolume(
                float(np.clip(self.volume_slider.value() / 100.0 * gain, 0.0, 1.0))
            )
        self.player_level_match.setText("Level match on" if enabled else "Level match")

    def _skip_audio(self, delta_ms: int) -> None:
        current_ms = self._playback_position_ms()
        target_ms = max(0, min(self.player_duration_ms, current_ms + int(delta_ms)))
        if self._speech_view_active():
            target_ms = self._nearest_speech_position_ms(
                target_ms,
                direction=1 if delta_ms >= 0 else -1,
            )
        self._set_playback_position_ms(target_ms)

    def _player_seek_started(self) -> None:
        self._player_seeking = True

    def _player_seek_finished(self) -> None:
        if self.audio_player is None:
            return
        ratio = max(0.0, min(1.0, self.player_progress.value() / 1000.0))
        position = int(round(ratio * self.player_duration_ms))
        if self._speech_view_active():
            position = self._nearest_speech_position_ms(position)
        self._player_seeking = False
        self._set_playback_position_ms(position)

    def _player_seek_preview(self, value: int) -> None:
        if not self._player_seeking:
            return
        ratio = max(0.0, min(1.0, float(value) / 1000.0))
        duration_ms = self.player_duration_ms
        self.player_time_label.setText(
            f"{self._format_ms(int(duration_ms * ratio))} / {self._format_ms(duration_ms)}"
        )

    def _normalized_activity_intervals(self) -> list[tuple[float, float]]:
        """Return sorted, merged speech intervals bounded by the loaded media."""

        duration_seconds = self.player_duration_ms / 1000.0 if self.player_duration_ms > 0 else None
        cleaned: list[tuple[float, float]] = []
        for raw_start, raw_end in self.activity_intervals:
            start = float(raw_start)
            end = float(raw_end)
            if not math.isfinite(start) or not math.isfinite(end):
                continue
            start = max(0.0, start)
            end = max(0.0, end)
            if duration_seconds is not None:
                start = min(start, duration_seconds)
                end = min(end, duration_seconds)
            if end - start > 1e-6:
                cleaned.append((start, end))
        cleaned.sort(key=lambda item: item[0])
        merged: list[tuple[float, float]] = []
        for start, end in cleaned:
            if merged and start <= merged[-1][1] + 1e-6:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def _speech_view_active(self) -> bool:
        return bool(
            str(self.player_view_combo.currentData() or "full") == "speech"
            and self._normalized_activity_intervals()
        )

    def _nearest_speech_position_ms(self, source_position_ms: int, direction: int = 0) -> int:
        seconds = max(0.0, source_position_ms / 1000.0)
        intervals = self._normalized_activity_intervals()
        previous_end: float | None = None
        for start, end in intervals:
            if start <= seconds < end:
                return source_position_ms
            if seconds < start:
                if direction < 0 and previous_end is not None:
                    return int(round(previous_end * 1000.0))
                if direction == 0 and previous_end is not None:
                    previous_distance = seconds - previous_end
                    next_distance = start - seconds
                    boundary = previous_end if previous_distance <= next_distance else start
                    return int(round(boundary * 1000.0))
                return int(round(start * 1000.0))
            previous_end = end
        return int(round(intervals[-1][1] * 1000.0)) if intervals else source_position_ms

    def _next_activity_start(self, seconds: float) -> float | None:
        for start, end in self._normalized_activity_intervals():
            if start <= seconds < end:
                return None
            if start > seconds:
                return start
        return None

    def _set_volume(self, value: int) -> None:
        self.pcm_player.set_volume(value / 100.0)
        if self.audio_output is not None:
            gain = self.pcm_player.gain_for(self.current_player_path)
            self.audio_output.setVolume(float(np.clip(value / 100.0 * gain, 0.0, 1.0)))

    def _toggle_audio_playback(self) -> None:
        if self.audio_player is None:
            return
        if self._player_backend == "pcm":
            if self.pcm_player.is_playing():
                self.pcm_player.pause()
            else:
                self.pcm_player.play()
            self.player_toggle_button.setText("Pause" if self.pcm_player.is_playing() else "Play")
            return
        if self.audio_player.playbackState() == QMediaPlayer.PlayingState:
            self.audio_player.pause()
        else:
            current = self.current_player_path
            position = int(self.audio_player.position())
            if current is not None and self.pcm_player.activate(current, position) and self.pcm_player.play():
                self.audio_player.pause()
                self._player_backend = "pcm"
                self.player_duration_ms = self.pcm_player.duration_ms()
                self.player_progress.setEnabled(True)
                self.player_toggle_button.setText("Pause")
            else:
                self.audio_player.play()

    def _stop_audio(self) -> None:
        if self.audio_player is None:
            return
        self.pcm_player.stop()
        self.audio_player.stop()
        self.player_progress.setValue(0)
        self.player_toggle_button.setText("Play")

    def closeEvent(self, event: Any) -> None:
        """Release the Windows multimedia handle before the window is destroyed."""

        if self.audio_player is not None:
            self.audio_player.stop()
            self.audio_player.setSource(QUrl())
        self._pcm_poll_timer.stop()
        self.pcm_player.close()
        super().closeEvent(event)

    def _on_player_duration_changed(self, duration_ms: int) -> None:
        self.player_duration_ms = max(0, int(duration_ms))
        display_position_ms = self._playback_position_ms()
        if self.audio_player is not None and self._pending_player_position_ms > 0:
            display_position_ms = min(
                self.player_duration_ms,
                self._pending_player_position_ms,
            )
            self.audio_player.setPosition(display_position_ms)
        self._pending_player_position_ms = 0
        self._update_player_progress(display_position_ms)

    def _on_player_seekable_changed(self, seekable: bool) -> None:
        self.player_progress.setEnabled(bool(seekable))
        self.player_back_button.setEnabled(bool(seekable))
        self.player_forward_button.setEnabled(bool(seekable))

    def _on_player_media_status_changed(self, status: Any) -> None:
        if self.audio_player is None:
            return
        loaded_states = {
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        }
        if status in loaded_states:
            self.player_duration_ms = max(self.player_duration_ms, int(self.audio_player.duration()))
            self.player_progress.setEnabled(bool(self.audio_player.isSeekable()))
            if self._pending_player_position_ms > 0:
                self.audio_player.setPosition(
                    min(self.player_duration_ms, self._pending_player_position_ms)
                )
                self._pending_player_position_ms = 0
            if self._pending_player_autoplay:
                self._pending_player_autoplay = False
                self.audio_player.play()
            self._update_player_progress(int(self.audio_player.position()))
        elif status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._pending_player_autoplay = False
            self.player_progress.setEnabled(False)
            self._on_player_error(None, self.audio_player.errorString())

    def _on_player_error(self, _error: Any, message: str = "") -> None:
        detail = str(message or "The multimedia backend could not decode this file.")
        self.player_status_label.setText(f"Playback error: {detail}")
        self.player_toggle_button.setText("Play")

    def _on_player_position_changed(self, position_ms: int) -> None:
        if (
            str(self.player_view_combo.currentData() or "full") == "speech"
            and self.activity_intervals
            and self.audio_player is not None
            and self.audio_player.playbackState() == QMediaPlayer.PlayingState
        ):
            next_start = self._next_activity_start(position_ms / 1000.0)
            if next_start is not None:
                self._set_playback_position_ms(int(next_start * 1000.0))
                return
        self._update_player_progress(position_ms)

    def _on_player_state_changed(self, _state: Any) -> None:
        if self.audio_player is None or self._player_backend != "qt":
            return
        self.player_toggle_button.setText(
            "Pause" if self.audio_player.playbackState() == QMediaPlayer.PlayingState else "Play"
        )

    def _playback_position_ms(self) -> int:
        if self._player_backend == "pcm":
            return self.pcm_player.position_ms()
        return int(self.audio_player.position()) if self.audio_player is not None else 0

    def _playback_is_playing(self) -> bool:
        if self._player_backend == "pcm":
            return self.pcm_player.is_playing()
        return bool(
            self.audio_player is not None
            and self.audio_player.playbackState() == QMediaPlayer.PlayingState
        )

    def _set_playback_position_ms(self, value: int) -> None:
        bounded = max(0, min(self.player_duration_ms, int(value)))
        if self._player_backend == "pcm":
            self.pcm_player.set_position_ms(bounded)
        elif self.audio_player is not None:
            self.audio_player.setPosition(bounded)
        self._update_player_progress(bounded)

    def _poll_pcm_player(self) -> None:
        if self._player_backend != "pcm":
            return
        position = self.pcm_player.position_ms()
        if (
            str(self.player_view_combo.currentData() or "full") == "speech"
            and self.activity_intervals
            and self.pcm_player.is_playing()
        ):
            next_start = self._next_activity_start(position / 1000.0)
            if next_start is not None:
                self.pcm_player.set_position_ms(int(next_start * 1000.0))
                position = self.pcm_player.position_ms()
        self._update_player_progress(position)
        self.player_toggle_button.setText("Pause" if self.pcm_player.is_playing() else "Play")

    def _update_player_progress(self, position_ms: int) -> None:
        current_ms = position_ms
        duration_ms = self.player_duration_ms
        current_ms = max(0, min(current_ms, duration_ms))
        if not self._player_seeking:
            self.player_progress.setValue(int(min(1000, max(0, current_ms / max(1, duration_ms) * 1000))))
        self.player_time_label.setText(f"{self._format_ms(current_ms)} / {self._format_ms(duration_ms)}")

    def _format_ms(self, value: int) -> str:
        seconds = max(0, int(round(value / 1000)))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def set_model_status(self, text: str, ok: bool) -> None:
        if hasattr(self, "model_status_label"):
            self.model_status_label.setText(text)
            self.model_status_label.setProperty("ok", ok)
        if hasattr(self, "system_status_labels") and "model" in self.system_status_labels:
            self._set_system_status("model", "Ready" if ok else "Not loaded", "ready" if ok else "warning")
        if hasattr(self, "system_active_summary"):
            self.system_active_summary.setText(f"Active model · {text}")
            self._refresh_runtime_status_cards()

    def set_available_models(self, paths: list[str], selected: str = "") -> None:
        for combo in self.model_combos:
            combo.blockSignals(True)
            current = selected or str(combo.currentData() or combo.currentText())
            combo.clear()
            for path_text in paths:
                combo.addItem(Path(path_text).name, path_text)
            if current:
                index = combo.findData(current)
                if index < 0:
                    index = combo.findText(Path(current).name)
                if index >= 0:
                    combo.setCurrentIndex(index)
                    if combo.isEditable() and combo.lineEdit() is not None:
                        combo.lineEdit().setText(combo.itemText(index))
            combo.blockSignals(False)
        selected_path = selected or (paths[0] if paths else "")
        if hasattr(self, "model_choice_label"):
            self.model_choice_label.setText(Path(selected_path).name if selected_path else "No model selected")
        if hasattr(self, "model_method_label"):
            self.model_method_label.setText(self._model_summary_text(selected_path))
        self._set_model_contribution_controls(selected_path)

    def set_fault_source(self, path: Path | str) -> None:
        self.fault_source_path = Path(path)
        self.fault_source_label.setText(self.fault_source_path.name)
        self.fault_source_label.setToolTip(str(self.fault_source_path))
        if hasattr(self, "fault_source_meta_label"):
            self.fault_source_meta_label.setText(self._audio_metadata_text(self.fault_source_path))

    def set_audio_session(self, session: dict[str, Any]) -> None:
        self._updating_audio_session = True
        try:
            variants = session.get("variants", {}) if isinstance(session, dict) else {}
            self.audio_variants = dict(variants) if isinstance(variants, dict) else {}
            self.pcm_player.preload(
                Path(str(item.get("path", "")))
                for item in self.audio_variants.values()
                if isinstance(item, dict) and str(item.get("path", ""))
            )
            self.active_audio_variant = str(session.get("active_key", "")) if isinstance(session, dict) else ""
            self.audio_session_root_key = str(session.get("root_key", "")) if isinstance(session, dict) else ""
            journey = session.get("journey_triplet", []) if isinstance(session, dict) else []
            self.audio_journey_triplet = (
                tuple(str(value) for value in journey)
                if isinstance(journey, list) and len(journey) == 3
                else None
            )
            intervals = session.get("activity_intervals", []) if isinstance(session, dict) else []
            self.activity_intervals = [
                (float(item[0]), float(item[1]))
                for item in intervals
                if isinstance(item, (list, tuple)) and len(item) == 2 and float(item[1]) > float(item[0])
            ]
            root_item = self.audio_variants.get(self.audio_session_root_key, {})
            root_path = Path(str(root_item.get("path", ""))) if isinstance(root_item, dict) else Path()
            self.pcm_player.set_level_match(
                bool(self.player_level_match.isChecked()),
                root_path if root_path.is_file() else None,
            )
            for combo_name in (
                "fault_variant_combo",
                "enhance_variant_combo",
                "player_variant_combo",
            ):
                combo = getattr(self, combo_name, None)
                if combo is None:
                    continue
                previous = str(combo.currentData() or "")
                combo.blockSignals(True)
                combo.clear()
                for key, item in self.audio_variants.items():
                    if not isinstance(item, dict):
                        continue
                    kind = str(item.get("metadata", {}).get("kind", "variant")).replace("_", " ").title()
                    label = variant_display_label(item, self.audio_variants)
                    combo.addItem(label, key)
                selection_key = self.active_audio_variant or previous
                selected = combo.findData(selection_key)
                if selected >= 0:
                    combo.setCurrentIndex(selected)
                combo.blockSignals(False)
            if hasattr(self, "analysis_a_combo"):
                journey_index = self.analysis_mode_combo.findData("journey")
                if self.audio_journey_triplet and journey_index < 0:
                    self.analysis_mode_combo.addItem("Journey", "journey")
                elif not self.audio_journey_triplet and journey_index >= 0:
                    if self.analysis_mode_combo.currentData() == "journey":
                        self.analysis_mode_combo.setCurrentIndex(0)
                    self.analysis_mode_combo.removeItem(journey_index)
                root_key = str(session.get("root_key", "") or "")
                previous_a = str(self.analysis_a_combo.currentData() or root_key)
                previous_b = str(self.analysis_b_combo.currentData() or self.active_audio_variant)
                for combo, include_none, preferred in (
                    (self.analysis_a_combo, False, previous_a or root_key),
                    (self.analysis_b_combo, True, previous_b),
                ):
                    combo.blockSignals(True)
                    combo.clear()
                    if include_none:
                        combo.addItem("Select comparison", "")
                    for key, item in self.audio_variants.items():
                        if isinstance(item, dict):
                            combo.addItem(variant_display_label(item, self.audio_variants), key)
                    selected = combo.findData(preferred)
                    if selected < 0 and not include_none:
                        selected = combo.findData(root_key or self.active_audio_variant)
                    combo.setCurrentIndex(max(0, selected))
                    combo.blockSignals(False)
                if len(self.audio_variants) > 1 and not str(self.analysis_b_combo.currentData() or ""):
                    selected = self.analysis_b_combo.findData(self.active_audio_variant)
                    if selected >= 0:
                        self.analysis_b_combo.setCurrentIndex(selected)
            self._fault_variant_changed(0)
            self._enhance_variant_changed(0)
            active_item = self.audio_variants.get(self.active_audio_variant, {})
            active_path = Path(str(active_item.get("path", "")))
            if active_path.is_file():
                self._set_inference_audio_path(active_path)
                self.set_fault_source(active_path)
                self.set_transcription_source(active_path)
                self._load_audio_file(
                    active_path,
                    preserve_position=self.current_player_path == active_path.resolve(),
                    autoplay=False,
                )
            enhanced_key = self._latest_variant_key("enhanced")
            faulted_key = self._latest_variant_key("faulted")
            if faulted_key:
                faulted_label = variant_display_label(
                    self.audio_variants.get(faulted_key, {}), self.audio_variants
                )
                for name, verb in (
                    ("play_faulted_audio", "Preview"),
                    ("analyze_faulted_audio", "Analyze"),
                ):
                    button = self._registered_button(name)
                    if button is not None:
                        button.setText(f"{verb} {faulted_label}")
            if enhanced_key:
                enhanced_label = variant_display_label(
                    self.audio_variants.get(enhanced_key, {}), self.audio_variants
                )
                for name, verb in (
                    ("play_session_enhanced", "Preview"),
                    ("analyze_session_enhanced", "Analyze"),
                ):
                    button = self._registered_button(name)
                    if button is not None:
                        button.setText(f"{verb} {enhanced_label}")
            for button_name in (
                "play_session_enhanced",
                "analyze_session_enhanced",
                "enhancement_file_details",
            ):
                path = Path(str(self.audio_variants.get(enhanced_key, {}).get("path", "")))
                self.set_button_enabled(button_name, path.exists())
            enhanced_variant = self.audio_variants.get(enhanced_key, {})
            enhanced_metadata = (
                enhanced_variant.get("metadata", {}) if isinstance(enhanced_variant, dict) else {}
            )
            stored_enhancement = (
                enhanced_metadata.get("dsp_result") if isinstance(enhanced_metadata, dict) else None
            )
            if (
                isinstance(stored_enhancement, dict)
                and stored_enhancement.get("operational_mode") == "analysis_and_enhancement"
            ):
                resolved_enhancement = dict(stored_enhancement)
                resolved_enhancement["_resolved_enhanced_path"] = str(
                    enhanced_variant.get("path", "")
                )
                self.latest_enhancement_result = resolved_enhancement
                self._render_enhancement_studio_status(resolved_enhancement)
            elif enhanced_key and Path(str(enhanced_variant.get("path", ""))).is_file():
                enhanced_path = Path(str(enhanced_variant.get("path", "")))
                self.enhancement_status_label.setObjectName("EmptyStateLabel")
                self.enhancement_status_label.style().unpolish(self.enhancement_status_label)
                self.enhancement_status_label.style().polish(self.enhancement_status_label)
                self.enhancement_status_label.setText("Enhanced version available")
                self.enhancement_reason_label.setText(
                    self._audio_metadata_text(enhanced_path)
                )
                self.enhancement_output_label.setText(self._format_path_for_label(enhanced_path))
                self.set_button_enabled("regenerate_enhanced_audio", True)
            if hasattr(self, "evidence_mode_combo"):
                self._evidence_mode_changed(self.evidence_mode_combo.currentIndex())
            self._analysis_context_changed()
        finally:
            self._updating_audio_session = False

    def set_dsp_result(self, result: dict[str, Any]) -> None:
        self.latest_dsp_result = dict(result)
        if hasattr(self, "open_dsp_json_button"):
            self.open_dsp_json_button.setEnabled(Path(str(result.get("report_path", ""))).exists())
        self._set_dsp_plot_actions(result)
        self._refresh_evidence_workspace()

    def set_enhancement_result(self, result: dict[str, Any]) -> None:
        self.latest_enhancement_result = dict(result)
        self._render_enhancement_studio_status(result)
        self.set_dsp_result(result)

    def _render_enhancement_studio_status(self, result: dict[str, Any]) -> None:
        if not hasattr(self, "enhancement_status_label"):
            return
        acceptance = result.get("enhancement", {}).get("acceptance", {})
        audio = result.get("audio", {})
        enhanced = audio.get("enhanced", {}) if isinstance(audio, dict) else {}
        status = str(acceptance.get("status", "Unknown")).upper()
        self.enhancement_status_label.setObjectName("EmptyStateLabel")
        self.enhancement_status_label.style().unpolish(self.enhancement_status_label)
        self.enhancement_status_label.style().polish(self.enhancement_status_label)
        enhanced_path = Path(str(enhanced.get("path", "")))
        resolved_path = Path(str(result.get("_resolved_enhanced_path", "")))
        if not enhanced_path.is_file() and resolved_path.is_file():
            enhanced_path = resolved_path
        if not enhanced_path.is_file():
            enhanced_key = self._latest_variant_key("enhanced")
            session_path = Path(str(self.audio_variants.get(enhanced_key, {}).get("path", "")))
            if session_path.is_file():
                enhanced_path = session_path
        delivered = enhancement_output_is_usable(result, enhanced_path)
        output_name = result_comparison_labels(result)[1]
        output_label = f"{output_name} ready"
        self.enhancement_status_label.setText(
            output_label if delivered else "No enhanced version created"
        )
        self.enhancement_reason_label.setText(
            self._audio_metadata_text(enhanced_path)
            if delivered
            else "Adjust the enhancement controls and try again."
        )
        self.enhancement_output_label.setText(
            self._format_path_for_label(enhanced_path)
            if delivered
            else "No enhanced version was accepted; the source remains active."
        )
        available = delivered
        self.set_button_enabled("play_session_enhanced", available)
        self.set_button_enabled("analyze_session_enhanced", available)
        source_key = str(self.enhance_variant_combo.currentData() or "")
        source_path = Path(str(self.audio_variants.get(source_key, {}).get("path", "")))
        self.set_button_enabled("regenerate_enhanced_audio", source_path.is_file())
        self.set_button_enabled("enhancement_file_details", bool(result))

    def _show_enhancement_file_details(self) -> None:
        result = self.latest_enhancement_result or {}
        dialog = QDialog(self)
        dialog.setWindowTitle("Enhanced Audio Details")
        dialog.resize(760, 540)
        body = QVBoxLayout(dialog)
        report = QTextEdit()
        report.setObjectName("MarkdownBox")
        report.setReadOnly(True)
        acceptance = result.get("enhancement", {}).get("acceptance", {}) if isinstance(result, dict) else {}
        audio = result.get("audio", {}) if isinstance(result, dict) else {}
        enhanced = audio.get("enhanced", {}) if isinstance(audio, dict) else {}
        report.setMarkdown(
            "# Enhanced Audio\n\n"
            f"- Status: **{acceptance.get('status', 'Unknown')}**\n"
            f"- Reason: {acceptance.get('reason', '-')}\n"
            f"- File: `{enhanced.get('path', self.enhancement_output_label.text())}`\n"
        )
        body.addWidget(report, 1)
        dialog.exec()

    def _set_dsp_plot_actions(self, result: dict[str, Any]) -> None:
        if not hasattr(self, "dsp_plot_actions_layout"):
            return
        self._clear_layout(self.dsp_plot_actions_layout)
        try:
            from src.dsp_engine.evidence_schema import plot_definitions
            definitions = plot_definitions()
        except Exception:
            definitions = {}
        for index, (key, info) in enumerate(list(definitions.items())):
            button = self._button(str(info.get("title", key)))
            button.setToolTip(str(info.get("description", "Open interactive evidence plot")))
            button.clicked.connect(lambda _checked=False, plot_key=key: self._open_dsp_interactive_plot(plot_key))
            self.dsp_plot_actions_layout.addWidget(button, index // 4, index % 4)

    def _open_dsp_interactive_plot(self, key: str) -> None:
        if key.startswith("inference:"):
            path = Path(key.split(":", 1)[1])
            if path.is_file():
                dialog = PlotViewerDialog(path.stem.replace("_", " ").title(), path, self)
                dialog.setStyleSheet(self.styleSheet())
                dialog.exec()
            return
        if not self.latest_dsp_result:
            return
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
            from src.dsp_engine.plotting import generate_plot
            figure = generate_plot(self.latest_dsp_result, key, None)
            dialog = QDialog(self)
            dialog.setWindowTitle(str(key).replace("_", " ").title())
            dialog.resize(1280, 840)
            body = QVBoxLayout(dialog)
            canvas = FigureCanvas(figure)
            toolbar = NavigationToolbar(canvas, dialog)
            InteractiveEvidencePlot._configure_toolbar(toolbar)
            body.addWidget(toolbar)
            body.addWidget(canvas, 1)
            dialog.setStyleSheet(self.styleSheet())
            dialog.exec()
        except Exception as exc:
            self.append_log(f"Interactive DSP plot failed: {type(exc).__name__}: {exc}")

    def set_transcription_source(self, path: Path | str) -> None:
        new_path = Path(path)
        changed = self.transcription_source_path is None or new_path != self.transcription_source_path
        self.transcription_source_path = new_path
        self.transcription_source_label.setText(self.transcription_source_path.name)
        self.transcription_source_label.setToolTip(str(self.transcription_source_path))
        self.transcription_source_meta_label.setText(self._audio_metadata_text(self.transcription_source_path))
        self.set_button_enabled("copy_transcription_path", self.transcription_source_path.exists())
        self.set_button_enabled("open_transcription_source_folder", self.transcription_source_path.parent.exists())
        if changed and self.latest_transcription_result is not None:
            self._clear_transcription_result()
        self.transcription_status_label.setText("Audio ready. Review the setup, then start transcription.")

    def set_prediction_result(self, result: dict[str, Any]) -> None:
        self.latest_prediction_result = dict(result)
        predicted = str(result.get("predicted_class", "unknown"))
        display_confidence = self._display_confidence_value(result)
        multi = result.get("multi_fault_summary", {})
        secondary_faults = multi.get("possible_secondary_faults", [])
        detected_faults = multi.get("detected_faults", [])
        self._sync_contribution_controls_from_result(result)
        classifier_runtime = result.get("hybrid_classifier_evidence", {}).get("runtime_compatibility", {})
        model_runtime = result.get("model_runtime_compatibility", {})
        runtime_warnings = []
        for runtime_info in (classifier_runtime, model_runtime):
            if isinstance(runtime_info, dict):
                runtime_warnings.extend(str(value) for value in runtime_info.get("warnings", []) or [])
        classifier_status = self.system_status_labels.get("classifiers") if hasattr(self, "system_status_labels") else None
        if classifier_status is not None and runtime_warnings:
            classifier_status.setText("Ready - environment warning")
            classifier_status.setToolTip(
                "The classifiers loaded, but the current scikit-learn version differs from training. "
                "Install the pinned requirements for reportable results.\n" + "\n".join(runtime_warnings[:4])
            )
        sensitivity = result.get("sensitivity", {})
        if hasattr(self, "sensitivity_title_label") and isinstance(sensitivity, dict):
            self.sensitivity_title_label.setText("Reporting sensitivity")
        if hasattr(self, "analysis_progress_caption"):
            segments = int(result.get("segments_analyzed", 0) or 0)
            self.analysis_progress_caption.setText(
                f"Complete · {segments} window{'s' if segments != 1 else ''}"
                if segments
                else "Analysis complete"
            )

        healthy_needs_review = predicted == "healthy" and (bool(detected_faults) or bool(secondary_faults) or result.get("warning_level") == "review")
        if healthy_needs_review:
            self.prediction_badge.setText("Review")
        elif predicted == "healthy":
            self.prediction_badge.setText("Healthy")
        elif len(detected_faults) > 1:
            self.prediction_badge.setText(f"{len(detected_faults)} Faults")
        else:
            self.prediction_badge.setText(predicted.replace("_", " ").title())
        self.confidence_label.setText(f"{display_confidence * 100:.2f}%")
        self.segment_label.setText(str(result.get("segments_analyzed", 1)))
        if hasattr(self, "margin_label"):
            self.margin_label.setText(self._percent(result.get("probability_margin")))
        if hasattr(self, "agreement_label"):
            self.agreement_label.setText(self._percent(result.get("model_agreement")))
        if predicted == "healthy":
            if detected_faults:
                fault_text = ", ".join(self._title_label(label) for label in detected_faults)
                evidence_text = f"Primary result: Healthy\nReview evidence: {fault_text}"
            elif secondary_faults:
                fault_text = ", ".join(self._title_label(label) for label in secondary_faults)
                evidence_text = f"Primary result: Healthy\nReview evidence: {fault_text}"
            else:
                evidence_text = "Primary result: Healthy\nDetected fault set: none"
        elif detected_faults:
            fault_text = ", ".join(self._title_label(label) for label in detected_faults)
            evidence_text = f"Detected fault set: {fault_text}"
        elif secondary_faults:
            fault_text = ", ".join(self._title_label(label) for label in secondary_faults)
            evidence_text = f"Possible secondary evidence: {fault_text}"
        else:
            evidence_text = "Detected fault set: none"
        status_text = "Healthy primary" if predicted == "healthy" else self._status_text(multi.get('status', result.get('warning_level', 'unknown')))
        self.multi_fault_badge.setText(
            " | ".join(
                [
                    f"Hybrid status: {status_text}",
                    "Evidence: combined inference context",
                ]
            )
            + f"\n{evidence_text}"
        )

        fault_confidence_items = self._fault_confidence_items(result)
        composition_items = self._normalized_composition_items(result, fault_confidence_items)
        controlled_composition = result.get("controlled_signal_composition", {})
        controlled_audit = result.get("controlled_fault_audit", {})
        expected_faults = {
            str(label)
            for label in controlled_audit.get("expected_faults", [])
        } if isinstance(controlled_audit, dict) and controlled_audit.get("available") else set()
        measured_expected = {
            str(label)
            for label in controlled_audit.get("detected_expected_faults", [])
        } if isinstance(controlled_audit, dict) and controlled_audit.get("available") else set()
        detected_set = {str(label) for label in detected_faults}
        secondary_set = {str(label) for label in secondary_faults}
        if (
            isinstance(controlled_composition, dict)
            and controlled_composition.get("available")
        ) or expected_faults:
            if self.analysis_composition_title is not None:
                self.analysis_composition_title.setText("Analyzed Fault Composition")
            if self.analysis_composition_note is not None:
                self.analysis_composition_note.setText(
                    "Measured class allocation across the analyzed audio; displayed shares total 100%."
                )
                self.analysis_composition_note.setVisible(not bool(self._analysis_compact_density))
        else:
            if self.analysis_composition_title is not None:
                self.analysis_composition_title.setText("Recording Class Distribution")
            if self.analysis_composition_note is not None:
                self.analysis_composition_note.setText(
                    "Estimated share of analyzed audio assigned to each class."
                )
                self.analysis_composition_note.setVisible(not bool(self._analysis_compact_density))
        self._clear_analysis_compare_composition()
        controlled_mode = str(controlled_composition.get("mode", "")) if isinstance(controlled_composition, dict) else ""
        status_by_label: dict[str, str] = {}
        for label, _score, _share, _decision in composition_items:
            if label == "healthy":
                status_by_label[label] = "healthy"
            elif label in detected_set or label in measured_expected:
                status_by_label[label] = "detected"
            elif label in expected_faults or label in secondary_set:
                status_by_label[label] = "expected"
            elif controlled_mode == "measured_residual_composition":
                status_by_label[label] = "residual"
            else:
                status_by_label[label] = "estimated"
        pie_items = [
            (label, share, self._class_color(label))
            for label, _score, share, _decision in composition_items
            if share > 0.0
        ]
        if pie_items:
            dominant_label, dominant_share, _color = max(pie_items, key=lambda item: item[1])
            center_text = f"{dominant_share * 100:.0f}%\n{self._title_label(dominant_label)}"
        else:
            center_text = "No\nresult"
        self.analysis_composition_pie.set_items(pie_items, center_text)
        composition_by_label = {label: (share, score, decision) for label, score, share, decision in composition_items}
        ordered_composition_labels = [label for label, _score, _share, _decision in composition_items]
        for index, label in enumerate(ordered_composition_labels):
            row = self.composition_rows.get(label)
            if row is not None:
                self.composition_list_layout.insertWidget(index, row)
        for label, row in self.composition_rows.items():
            share, _score, _decision = composition_by_label.get(label, (0.0, 0.0, ""))
            row.setVisible(label in composition_by_label)
            if label in self.composition_value_labels:
                self.composition_value_labels[label].setText(f"{share * 100:.1f}%")
            self._set_composition_status(label, status_by_label.get(label, "estimated"))
        self._update_enhancement_impact_rows()

        self._render_analysis_summary(result)
        if hasattr(self, "detail_model_votes_layout"):
            self._render_model_votes_widget(self.detail_model_votes_layout, result)
        self._set_inference_plots(result)
        dsp_result = result.get("dsp_analysis")
        if isinstance(dsp_result, dict) and dsp_result.get("fault_confidence"):
            self.set_dsp_result(dsp_result)
        if hasattr(self, "open_dsp_json_button"):
            self.open_dsp_json_button.setEnabled(Path(str(result.get("json_report", ""))).exists())
        if hasattr(self, "open_dsp_segments_button"):
            standardization = result.get("audio_standardization", {})
            folder = ""
            if isinstance(standardization, dict):
                folder = str(standardization.get("standardized_segment_folder", ""))
            self.open_dsp_segments_button.setEnabled(Path(folder).exists())
        # Rendering a saved selector choice also reuses this method. Only a
        # genuinely completed background analysis should navigate the app and
        # rewrite both selectors; otherwise opening Detailed Analysis would
        # immediately throw the user back to the Analysis page.
        if not self._rendering_analysis_context:
            self._focus_completed_analysis_result(result)

    def _focus_completed_analysis_result(self, result: dict[str, Any]) -> None:
        """Show the result that just completed in both analysis selectors."""

        if not hasattr(self, "analysis_mode_combo"):
            return
        analyzed_path = Path(str(result.get("audio_path", "")))
        analyzed_key = ""
        try:
            analyzed_resolved = analyzed_path.resolve() if analyzed_path.is_file() else None
        except OSError:
            analyzed_resolved = None
        if analyzed_resolved is not None:
            for key, item in self.audio_variants.items():
                if not isinstance(item, dict):
                    continue
                try:
                    if Path(str(item.get("path", ""))).resolve() == analyzed_resolved:
                        analyzed_key = str(key)
                        break
                except OSError:
                    continue
        analyzed_key = analyzed_key or self.active_audio_variant

        if analyzed_path.is_file():
            self._set_inference_audio_path(analyzed_path)
        if analyzed_key:
            self.active_audio_variant = analyzed_key

        self._comparison_syncing = True
        try:
            analysis_mode = self.analysis_mode_combo.findData("latest")
            if analysis_mode >= 0:
                self.analysis_mode_combo.setCurrentIndex(analysis_mode)
            analysis_index = self.analysis_a_combo.findData(analyzed_key)
            if analysis_index >= 0:
                self.analysis_a_combo.setCurrentIndex(analysis_index)
            if self.analysis_b_combo.count():
                self.analysis_b_combo.setCurrentIndex(0)

            if hasattr(self, "evidence_mode_combo"):
                evidence_mode = self.evidence_mode_combo.findData("latest")
                if evidence_mode >= 0:
                    self.evidence_mode_combo.setCurrentIndex(evidence_mode)
                self._populate_evidence_variant_sources()
                evidence_index = self.evidence_a_combo.findData(analyzed_key)
                if evidence_index >= 0:
                    self.evidence_a_combo.setCurrentIndex(evidence_index)
                if self.evidence_b_combo.count():
                    self.evidence_b_combo.setCurrentIndex(0)
                baseline_index = self.evidence_difference_combo.findData("baseline")
                if baseline_index >= 0:
                    self.evidence_difference_combo.setCurrentIndex(baseline_index)
        finally:
            self._comparison_syncing = False

        self.sidebar.setCurrentRow(self.PAGE_ANALYSIS)
        self._analysis_context_changed()
        if hasattr(self, "evidence_mode_combo"):
            self._evidence_mode_changed(self.evidence_mode_combo.currentIndex())

    def _render_analysis_summary(self, result: dict[str, Any]) -> None:
        QTimer.singleShot(0, self._apply_display_preferences)
        if not hasattr(self, "analysis_severity_ring"):
            return
        fusion = result.get("fusion", {}) if isinstance(result, dict) else {}
        predicted_key = str(result.get("predicted_class", "unknown"))
        scores = fusion.get("scores", {}) if isinstance(fusion.get("scores"), dict) else {}
        burden = float(
            fusion.get(
                "fault_burden_index",
                fusion.get("fault_burden", 0.0),
            )
        ) if isinstance(fusion, dict) else 0.0
        detected = list(fusion.get("detected_faults", result.get("detected_faults", [])) or [])
        segments = int(result.get("segments_analyzed", 0) or 0)
        self.analysis_severity_ring.set_single(burden)
        self.analysis_score_eyebrow.setText("FAULT EVIDENCE")
        self.analysis_result_eyebrow.setText("CURRENT CONDITION")
        detected_labels = [self._title_label(label) for label in detected]
        has_evidence = segments > 0 and bool(scores)
        headline, explanation, state = analysis_finding_state(
            burden,
            detected_labels,
            self._title_label(predicted_key),
            has_evidence,
        )
        severity_color = {
            "good": "#32d38f",
            "watch": "#ffad32",
            "fault": "#ff6678",
            "neutral": "#7dc4ef",
        }[state]
        detected_text = ", ".join(detected_labels) if detected_labels else "None"
        if has_evidence:
            self.analysis_severity_caption.setText(f"{burden * 100:.1f} / 100")
        else:
            self.analysis_severity_caption.setText("Not calculated")
            detected_text = "Not calculated"
        self.analysis_severity_caption.setStyleSheet(f"color: {severity_color};")
        self.analysis_result_headline.setText(headline)
        self.analysis_result_headline.setStyleSheet(f"color: {severity_color};")
        self.analysis_result_explanation.setText(explanation)
        self.analysis_detected_faults.setText(f"Reported faults   {detected_text}")
        self._render_analysis_evidence(result)
        self._render_speech_coverage(result)

    def _render_analysis_evidence(self, result: dict[str, Any]) -> None:
        QTimer.singleShot(0, self._apply_display_preferences)
        values = {label: value for label, value, _decision in self._fault_confidence_items(result)}
        fusion = result.get("fusion", {}) if isinstance(result.get("fusion"), dict) else {}
        scores = fusion.get("scores", {}) if isinstance(fusion.get("scores"), dict) else {}
        detected = {
            str(label)
            for label in fusion.get("detected_faults", result.get("detected_faults", [])) or []
        }
        possible = {
            str(label)
            for label in fusion.get("possible_faults", result.get("possible_secondary_faults", [])) or []
        }
        controlled_audit = result.get("controlled_fault_audit", {})
        expected = {
            str(label)
            for label in controlled_audit.get("expected_faults", [])
        } if isinstance(controlled_audit, dict) and controlled_audit.get("available") else set()
        measured = {
            str(label)
            for label in controlled_audit.get("detected_expected_faults", [])
        } if isinstance(controlled_audit, dict) and controlled_audit.get("available") else set()
        for fault, scale in self.analysis_evidence_scales.items():
            value = float(values.get(fault, scores.get(fault, 0.0)))
            if fault in detected or fault in measured:
                status = "detected"
                color = "#ff6678"
            elif fault in expected:
                status = "review"
                color = "#ffad32"
            elif fault in possible:
                status = "review"
                color = "#ffad32"
            else:
                status = "neutral"
                color = "#f4f8ff"
            scale.set_single(value, status=status)
            self.analysis_evidence_values[fault].setText(f"{value * 100:.1f}%")
            self.analysis_evidence_values[fault].setStyleSheet(f"color: {color};")
            if fault in self.analysis_evidence_name_labels:
                self.analysis_evidence_name_labels[fault].setStyleSheet(f"color: {color};")
        top_class = str(fusion.get("predicted_class", result.get("predicted_class", "unknown")))
        source_evidence = fusion.get("aggregate_source_evidence", {})
        favored = 0
        total = 0
        if isinstance(source_evidence, dict):
            source_names = {
                str(item.get("source", ""))
                for items in source_evidence.values()
                if isinstance(items, list)
                for item in items
                if isinstance(item, dict) and item.get("source")
            }
            for source in source_names:
                candidates = []
                for label, items in source_evidence.items():
                    match = next(
                        (
                            item for item in items
                            if isinstance(item, dict) and str(item.get("source", "")) == source
                        ),
                        None,
                    ) if isinstance(items, list) else None
                    if match is not None:
                        candidates.append((str(label), float(match.get("support", 0.0))))
                if candidates:
                    total += 1
                    favored += int(max(candidates, key=lambda item: item[1])[0] == top_class)
        if isinstance(controlled_audit, dict) and controlled_audit.get("available"):
            missed = sorted(expected - measured)
            summary = f"Detection coverage   {len(measured)}/{len(expected)} fault classes reported"
            if missed:
                summary += " · needs confirmation: " + ", ".join(self._title_label(label) for label in missed)
                legend = (
                    '<span style="color:#ff6678">● Reported fault</span>&nbsp;&nbsp;'
                    '<span style="color:#ffad32">● Needs confirmation</span>'
                )
            else:
                legend = '<span style="color:#ff6678">● Reported fault</span>'
        else:
            summary = (
                f"Evidence-source summary   {favored}/{total} groups favor {self._title_label(top_class)}"
                if total
                else f"Strongest fused class   {self._title_label(top_class)}"
            )
            legend = '<span style="color:#35d4ca">● Current evidence</span>'
        self.analysis_evidence_summary.setText(
            f"{legend}&nbsp;&nbsp;·&nbsp;&nbsp;{summary}"
        )

    @staticmethod
    def _result_speech_coverage(result: dict[str, Any]) -> tuple[float | None, float | None]:
        standardization = result.get("audio_standardization", {}) if isinstance(result, dict) else {}
        if not isinstance(standardization, dict):
            return None, None
        activity = standardization.get("activity_trim", {})
        if isinstance(activity, dict) and not bool(
            activity.get("activity_estimate_available", True)
        ):
            return None, None
        source = standardization.get("source_duration_seconds")
        active = standardization.get("active_duration_seconds")
        try:
            source_value = float(source)
            active_value = float(active)
        except (TypeError, ValueError):
            return None, None
        if source_value <= 0:
            return None, None
        return max(0.0, min(1.0, active_value / source_value)), active_value

    def _render_speech_coverage(self, result: dict[str, Any]) -> None:
        QTimer.singleShot(0, self._apply_display_preferences)
        coverage, _active_seconds = self._result_speech_coverage(result)
        segments = int(result.get("segments_analyzed", 0) or 0)
        if coverage is None:
            self.analysis_coverage_ring.set_single(0.0)
            self.analysis_coverage_caption.setText("Coverage unavailable")
            self.analysis_active_speech_bar.setValue(0)
            self.analysis_silence_bar.setValue(0)
            self.analysis_active_speech_value.setText("Not available")
            self.analysis_silence_value.setText("Not available")
        else:
            idle = 1.0 - coverage
            self.analysis_coverage_ring.set_single(coverage)
            self.analysis_coverage_caption.setText(
                f"{self._speech_coverage_status(coverage).upper()} SPEECH ACTIVITY   {coverage * 100:.1f}%"
            )
            self.analysis_active_speech_bar.setValue(int(round(coverage * 1000)))
            self.analysis_silence_bar.setValue(int(round(idle * 1000)))
            self.analysis_active_speech_value.setText(f"{coverage * 100:.1f}%")
            self.analysis_silence_value.setText(f"{idle * 100:.1f}%")
        self.analysis_window_summary.setText(
            f"{segments} standardized 3-second analysis windows"
            if segments
            else "Analysis windows unavailable"
        )

    @staticmethod
    def _speech_coverage_status(value: float) -> str:
        if value < 0.25:
            return "Very Low"
        if value < 0.45:
            return "Limited"
        if value < 0.70:
            return "Adequate"
        return "Strong"

    def _active_enhancement_dsp_result(self) -> dict[str, Any] | None:
        variant = self.audio_variants.get(self.active_audio_variant, {})
        metadata = variant.get("metadata", {}) if isinstance(variant, dict) else {}
        dsp = metadata.get("dsp_result") if isinstance(metadata, dict) else None
        if not isinstance(dsp, dict) or dsp.get("operational_mode") != "analysis_and_enhancement":
            return None
        return dsp

    def _active_enhancement_impacts(self) -> dict[str, tuple[float, float]]:
        """Return measured DSP before/after scores for enhanced fault families."""

        dsp = self._active_enhancement_dsp_result()
        if dsp is None:
            return {}
        confidence = dsp.get("fault_confidence", {})
        before = confidence.get("before", {}).get("faults", []) if isinstance(confidence, dict) else []
        after = confidence.get("after", {}).get("faults", []) if isinstance(confidence, dict) else []
        before_by_key = {str(item.get("key")): item for item in before if isinstance(item, dict)}
        after_by_key = {str(item.get("key")): item for item in after if isinstance(item, dict)}
        enhancement = dsp.get("enhancement", {})
        mappings = {
            "noise": ("broadband_noise", "noise"),
            "hum_interference": ("hum_interference", "hum"),
        }
        impacts: dict[str, tuple[float, float]] = {}
        for label, (evidence_key, enhancement_key) in mappings.items():
            before_score = before_by_key.get(evidence_key, {}).get("score_percent")
            after_score = after_by_key.get(evidence_key, {}).get("score_percent")
            component = enhancement.get(enhancement_key, {}) if isinstance(enhancement, dict) else {}
            applied = bool(component.get("applied")) if isinstance(component, dict) else False
            if applied and isinstance(before_score, (int, float)) and isinstance(after_score, (int, float)):
                impacts[label] = (
                    max(0.0, min(1.0, float(before_score) / 100.0)),
                    max(0.0, min(1.0, float(after_score) / 100.0)),
                )
        return impacts

    def _update_enhancement_impact_rows(self) -> None:
        impacts = self._active_enhancement_impacts()
        for label, row in self.enhancement_impact_rows.items():
            values = impacts.get(label)
            row.setVisible(values is not None)
            if values is None:
                continue
            before, after = values
            self.enhancement_before_bars[label].setValue(int(round(before * 1000)))
            self.enhancement_after_bars[label].setValue(int(round(after * 1000)))
            delta = (after - before) * 100.0
            self.enhancement_impact_labels[label].setText(
                f"{before * 100:.1f}% -> {after * 100:.1f}%  ({delta:+.1f} pp)"
            )

    def set_fault_result(self, result: dict[str, Any]) -> None:
        self.latest_fault_result = dict(result)
        exported_text = str(result.get("exported_audio_path", ""))
        exported = Path(exported_text) if exported_text else None
        self.faulted_audio_path = exported
        self.fault_output_label.setText(self._format_path_for_label(exported) if exported else "No exported file yet")
        context = presentation.faulted_audio_description(result)
        if hasattr(self, "fault_playback_context_label"):
            self.fault_playback_context_label.setText(context or "No applied-fault metadata found")
            self.fault_playback_context_label.setObjectName(
                "PredictionBadge" if exported and exported.exists() else "EmptyStateLabel"
            )
            self.fault_playback_context_label.style().unpolish(self.fault_playback_context_label)
            self.fault_playback_context_label.style().polish(self.fault_playback_context_label)
        if exported is not None and context:
            self.faulted_audio_contexts[str(exported.resolve())] = context
        exported_exists = exported is not None and exported.exists()
        self.set_button_enabled("play_faulted_audio", exported_exists)
        self.set_button_enabled("analyze_faulted_audio", exported_exists)
        self.set_button_enabled("regenerate_faulted_audio", bool(self.fault_source_path and self.fault_source_path.exists()))
        self.set_button_enabled("fault_file_details", bool(result))
        analyze_button = self._registered_button("analyze_faulted_audio")
        if analyze_button is not None:
            analyze_button.setVisible(True)
        if exported_exists:
            self._set_inference_audio_path(exported)
            if context:
                self.player_status_label.setText(context)
        markdown = self._fault_report_markdown(result)
        self._set_markdown(self.fault_summary_text, markdown)
        if hasattr(self, "fault_result_meta"):
            details = result.get("audio", {}) if isinstance(result.get("audio"), dict) else {}
            duration = details.get("duration_seconds", result.get("duration_seconds"))
            sample_rate = details.get("sample_rate", result.get("sample_rate"))
            channels = details.get("channels", result.get("channels"))
            parts = []
            if isinstance(duration, (int, float)):
                parts.append(f"{float(duration):.2f} s")
            if isinstance(sample_rate, (int, float)):
                parts.append(f"{int(sample_rate)} Hz")
            if isinstance(channels, (int, float)):
                parts.append("Mono" if int(channels) == 1 else f"{int(channels)} channels")
            self.fault_result_meta.setText(" · ".join(parts) or "Faulted variant ready for preview or analysis.")

    def set_transcription_result(self, result: dict[str, Any]) -> None:
        self.latest_transcription_result = dict(result)
        native_segments = result.get("native_segments", [])
        english_segments = result.get("english_segments", [])
        speech_detected = result.get("speech_detected")
        transcript_available = bool(native_segments)
        native_empty = (
            "No reliable spoken voice was detected. Background music or aircraft noise is not transcribed."
            if speech_detected is False
            else "No reliable native transcript segments were returned."
        )
        english_empty = (
            "Translation is unavailable because no spoken transcript was produced."
            if speech_detected is False
            else "No reliable English translation segments were returned."
        )
        self.native_transcript_text.setHtml(
            presentation.transcription_segments_html(native_segments, native_empty)
        )
        self.english_transcript_text.setHtml(
            presentation.transcription_segments_html(english_segments, english_empty)
        )
        language = presentation.transcription_language_name(result.get("detected_language", "unknown"))
        self.native_transcript_heading.setText(
            f"Native Language - {language}" if transcript_available else "No Reliable Transcript"
        )
        self.transcription_progress.setRange(0, 100)
        self.transcription_progress.setValue(100)
        self.transcription_progress.setVisible(True)
        if transcript_available:
            accepted_coverage = float(
                result.get("accepted_transcript_coverage_percent", 100.0) or 0.0
            )
            if accepted_coverage < 20.0:
                self.transcription_status_label.setText(
                    f"Complete · reliable speech: {accepted_coverage:.1f}%"
                )
            else:
                self.transcription_status_label.setText("Transcription complete.")
        elif speech_detected is False:
            self.transcription_status_label.setText(
                "Processing complete; no reliable spoken voice was detected."
            )
        else:
            self.transcription_status_label.setText(
                "Processing complete; no transcript segment passed the reliability checks."
            )
        self.set_button_enabled("copy_native_transcript", bool(presentation.transcription_segments_text(native_segments)))
        self.set_button_enabled(
            "copy_english_transcript",
            bool(presentation.transcription_segments_text(english_segments)),
        )
        self.set_button_enabled(
            "copy_all_transcript",
            bool(
                presentation.transcription_segments_text(native_segments)
                or presentation.transcription_segments_text(english_segments)
            ),
        )

    def set_transcription_busy(self, busy: bool, message: str = "") -> None:
        if not hasattr(self, "transcription_progress"):
            return
        self.transcription_progress.setVisible(busy or self.latest_transcription_result is not None)
        self.transcription_progress.setRange(0, 0 if busy else 100)
        if not busy and self.latest_transcription_result is None:
            self.transcription_progress.setValue(0)
        if busy:
            self.transcription_status_label.setText(
                "Loading the model and processing audio. The first run can take longer while model files are prepared."
            )
        elif message:
            self.transcription_status_label.setText(message)

    def set_transcription_error(self, message: str) -> None:
        self.transcription_progress.setRange(0, 100)
        self.transcription_progress.setValue(0)
        self.transcription_progress.setVisible(False)
        self.transcription_status_label.setText(message)

    def _fault_report_markdown(self, result: dict[str, Any]) -> str:
        return presentation.fault_report_markdown(result)

    def _set_markdown(self, widget: QTextEdit, markdown: str) -> None:
        if hasattr(widget, "setMarkdown"):
            widget.setMarkdown(markdown)
        else:
            widget.setText(markdown)

    def _title_label(self, value: Any) -> str:
        return presentation.title_label(value)

    def _class_color(self, label: str) -> str:
        return presentation.class_color(label)

    def _status_text(self, value: Any) -> str:
        return presentation.status_text(value)

    def _percent(self, value: Any) -> str:
        return presentation.percent(value)

    def append_log(self, message: str) -> None:
        clean = str(message).replace("\r", "").strip()
        if not clean:
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        if "\n" in clean:
            trimmed = clean if len(clean) <= 16000 else clean[:16000] + "\n... truncated; see the saved log file for the complete traceback."
            entry = f"{timestamp}\n{trimmed}"
            rendered_lines = "<br>".join(escape(line) for line in trimmed.split("\n"))
            rendered = f"<p><code>{timestamp}</code>&nbsp;&nbsp;{rendered_lines}</p>"
        else:
            entry = f"{timestamp} {clean}"
            rendered = f"<p><code>{timestamp}</code>&nbsp;&nbsp;{escape(clean)}</p>"
        self.log_messages.append(entry)
        if len(self.log_messages) > 300:
            del self.log_messages[:-300]
        filters_active = (
            hasattr(self, "log_search")
            and (
                bool(self.log_search.text().strip())
                or self.log_level_filter.currentIndex() > 0
                or self.log_component_filter.currentIndex() > 0
            )
        )
        if filters_active:
            self._filter_runtime_logs()
        else:
            self.log_output.append(rendered)
        if not hasattr(self, "log_autoscroll") or self.log_autoscroll.isChecked():
            self.log_output.verticalScrollBar().setValue(self.log_output.verticalScrollBar().maximum())

    def set_busy(self, is_busy: bool, message: str, progress_known: bool = False) -> None:
        self._busy_status_message = " ".join(str(message).split()) or "Working"
        self.status_label.setText(self._busy_status_message if is_busy else message)
        self.global_progress.setVisible(is_busy)
        self.global_progress_value.setVisible(is_busy)
        if is_busy:
            self._busy_started_at = time.monotonic()
            self._busy_timer.start()
            if progress_known:
                self.global_progress.setRange(0, 100)
                self.global_progress.setValue(0)
                self.global_progress_value.setText("0%")
            else:
                # An indeterminate bar is honest for jobs without measurable stages.
                self.global_progress.setRange(0, 0)
                self.global_progress_value.setText("Active")
        if not is_busy:
            self._busy_timer.stop()
            self._busy_started_at = 0.0
            self.global_progress.setRange(0, 100)
            self.global_progress.setValue(100)
            self.global_progress_value.setText("100%")
        if "transcription" in message.lower():
            self.set_transcription_busy(is_busy, "Transcription finished." if not is_busy else message)
        if is_busy:
            self._button_state_before_busy = {
                name: button.isEnabled()
                for name, button in self._live_button_items()
                if name != "open_run_folder"
            }
            for name, button in self._live_button_items():
                if name != "open_run_folder":
                    button.setEnabled(False)
        else:
            for name, was_enabled in self._button_state_before_busy.items():
                button = self._registered_button(name)
                if button is not None:
                    button.setEnabled(was_enabled)
            self._button_state_before_busy = {}

    def set_task_progress(self, value: int, message: str) -> None:
        """Display stage progress emitted by a background pipeline."""

        if not self._busy_timer.isActive():
            return
        bounded = max(0, min(100, int(value)))
        bounded = max(self.global_progress.value(), bounded)
        clean_message = " ".join(str(message).split())
        self._busy_status_message = clean_message or "Working"
        self._update_busy_status()
        self.global_progress.setVisible(True)
        self.global_progress.setRange(0, 100)
        self.global_progress.setValue(bounded)
        self.global_progress.setFormat(f"{bounded}%")
        self.global_progress_value.setText(f"{bounded}%")

    def _update_busy_status(self) -> None:
        if not self._busy_timer.isActive() and self._busy_started_at <= 0.0:
            return
        elapsed = max(0, int(time.monotonic() - self._busy_started_at))
        minutes, seconds = divmod(elapsed, 60)
        self.status_label.setText(f"{self._busy_status_message}  ·  {minutes:02d}:{seconds:02d}")

    def set_button_enabled(self, button_name: str, enabled: bool) -> None:
        if button_name == "transcribe_audio":
            enabled = enabled and self.transcription_backend_available
        button = self._registered_button(button_name)
        if button is not None:
            button.setEnabled(enabled)

    def _apply_style(self) -> None:
        self.setFont(QFont(_ui_font_family(), 10))
        style_sheet = """
            QWidget#Root {
                background: #070b12;
                color: #edf4ff;
            }
            QWidget#Content, QWidget#Page, QStackedWidget#MainStack {
                background: #0a0f18;
                color: #edf4ff;
            }
            QListWidget#Sidebar {
                background: #08111f;
                border: 0;
                border-right: 1px solid #1d2a3e;
                padding: 18px 16px;
                outline: 0;
                color: #c9d7eb;
                font-size: 15px;
                font-weight: 700;
            }
            QListWidget#Sidebar::item {
                border-radius: 14px;
                padding: 10px 8px;
                margin: 2px 0;
            }
            QListWidget#Sidebar::item:hover {
                background: #121d2e;
                color: #ffffff;
            }
            QListWidget#Sidebar::item:selected {
                background: #e8f8ff;
                color: #04101a;
                font-weight: 900;
            }
            QFrame#Panel, QFrame#AudioPlayer, QFrame#EvidenceToolbar, QFrame#EvidencePanel {
                background: #101823;
                border: 1px solid #26364d;
                border-radius: 16px;
            }
            QFrame#WorkflowSourceStrip {
                background: #0d1622;
                border: 1px solid #26364d;
                border-radius: 14px;
            }
            QFrame#AdvancedSettings {
                background: #0b131e;
                border: 1px solid #21324a;
                border-radius: 12px;
                padding: 8px;
            }
            QFrame#MetricCard, QFrame#CompositionRow, QFrame#ContributionRow, QFrame#PlotCard, QFrame#StatusPill {
                background: #0c1420;
                border: 1px solid #24344b;
                border-radius: 12px;
            }
            QFrame#StatusPill[state="ready"] { border-color: #237963; }
            QFrame#StatusPill[state="warning"] { border-color: #8d6c25; }
            QFrame#StatusPill[state="error"] { border-color: #9a4050; }
            QFrame#StatusPill[state="neutral"] { border-color: #33465f; }
            QFrame#EvidenceTableHeader {
                background: #0a111c;
                border: 0;
                border-bottom: 1px solid #2a3b54;
                min-height: 30px;
            }
            QFrame#EvidenceMetricRow {
                background: transparent;
                border: 0;
                border-bottom: 1px solid #1d2c40;
            }
            QFrame#MetricGroupHeader {
                background: #0b1b27;
                border: 0;
                border-left: 3px solid #35d5c8;
                border-radius: 4px;
                margin-top: 4px;
            }
            QLabel#MetricGroupTitle {
                color: #f3f7fc;
                font-size: 12px;
                font-weight: 900;
            }
            QLabel#MetricGroupDescription {
                color: #88a3c2;
                font-size: 10px;
                font-weight: 600;
            }
            QToolButton#MetricInfoButton {
                background: #112638;
                color: #70e9dc;
                border: 1px solid #31536c;
                border-radius: 9px;
                font-size: 11px;
                font-weight: 900;
                padding: 0;
            }
            QToolButton#MetricInfoButton:hover {
                background: #174054;
                border-color: #43d8ca;
                color: #ffffff;
            }
            QDialog#MetricInfoPopup {
                background: transparent;
            }
            QFrame#MetricInfoCard {
                background: #0b1420;
                border: 1px solid #34506b;
                border-radius: 10px;
            }
            QLabel#MetricInfoTitle {
                color: #ffffff;
                font-size: 18px;
                font-weight: 900;
            }
            QLabel#MetricInfoGroup {
                color: #4de1d3;
                font-size: 11px;
                font-weight: 800;
            }
            QLabel#MetricInfoBody, QLabel#MetricInfoSymbols {
                color: #c6d5e8;
                font-size: 12px;
                font-weight: 500;
            }
            QLabel#MetricInfoEyebrow {
                color: #77a8d4;
                font-size: 9px;
                font-weight: 900;
            }
            QFrame#MetricFormulaBand {
                background: #07101a;
                border: 1px solid #223951;
                border-radius: 7px;
            }
            QLabel#MetricFormula {
                color: #ffffff;
                min-height: 38px;
            }
            QFrame#MetricCurrentValues {
                background: #0e2430;
                color: #eaf5ff;
                border: 1px solid #245064;
                border-radius: 7px;
            }
            QLabel#MetricCurrentValueLine {
                background: transparent;
                color: #eaf5ff;
                border: 0;
                padding: 0;
                font-size: 12px;
            }
            QLabel#MetricInfoSource {
                background: #07101a;
                color: #9db2cc;
                border: 1px solid #1f3248;
                border-radius: 7px;
                padding: 9px 11px;
                font-size: 11px;
            }
            QToolButton#MetricInfoClose {
                background: transparent;
                color: #93aac4;
                border: 0;
                font-size: 20px;
                font-weight: 700;
                min-width: 26px;
                min-height: 26px;
            }
            QToolButton#MetricInfoClose:hover {
                color: #ffffff;
                background: #1a2a3d;
                border-radius: 6px;
            }
            QLabel#EvidenceColumnHeader {
                color: #7fa7d2;
                font-size: 11px;
                font-weight: 850;
            }
            QLabel#EvidenceMetricName {
                color: #c9d7eb;
                font-size: 12px;
                font-weight: 750;
            }
            QLabel#EvidenceAvailability {
                color: #f3b35c;
                font-size: 9px;
                font-weight: 800;
            }
            QLabel#EvidenceMetricValue {
                color: #ffffff;
                font-size: 13px;
                font-weight: 900;
            }
            QLabel#EvidenceMetricAfter {
                color: #65e6d6;
                font-size: 11px;
                font-weight: 850;
                padding-left: 4px;
            }
            QLabel#EvidenceMetricAfterImproved {
                color: #55e6a5;
                font-size: 11px;
                font-weight: 900;
                padding-left: 4px;
            }
            QLabel#EvidenceMetricAfterRegressed {
                color: #ff6f7d;
                font-size: 11px;
                font-weight: 900;
                padding-left: 4px;
            }
            QLabel#EvidenceMetricDelta {
                color: #88b8ff;
                font-size: 12px;
                font-weight: 850;
            }
            QLabel#EvidenceMetricDeltaImproved {
                color: #55e6a5;
                font-size: 12px;
                font-weight: 900;
            }
            QLabel#EvidenceMetricDeltaRegressed {
                color: #ff6f7d;
                font-size: 12px;
                font-weight: 900;
            }
            QLabel#EvidencePlaceholder {
                background: #08111c;
                border: 1px dashed #30445f;
                border-radius: 16px;
                color: #91a5bf;
                padding: 22px;
            }
            QLabel#EvidenceContextNotice {
                background: #0b1f2b;
                border: 1px solid #2f6072;
                border-radius: 9px;
                color: #ccefff;
                padding: 7px 10px;
                font-size: 11px;
                font-weight: 750;
            }
            QLabel#EvidenceContextNotice[severity="warning"] {
                background: #2b2110;
                border-color: #8b6624;
                color: #ffd99a;
            }
            QLabel#PlotThumb {
                background: #08111c;
                border: 1px solid #24344b;
                border-radius: 14px;
                color: #a8b8cf;
                padding: 2px;
            }
            QLabel#PlotViewerImage, QScrollArea#PlotViewerScroll {
                background: #08111c;
                border: 1px solid #24344b;
                border-radius: 16px;
                color: #a8b8cf;
            }
            QFrame#VoteMatrix {
                background: #0b1320;
                border: 1px solid #263950;
                border-radius: 18px;
            }
            QFrame#MetricStrip {
                background: #0c1420;
                border: 1px solid #24344b;
                border-radius: 20px;
            }
            QLabel#PanelTitle {
                color: #ffffff;
                font-size: 17px;
                font-weight: 850;
            }
            QLabel#PanelSubtitle, QLabel#InfoText, QLabel#PlayerStatus, QLabel#NarrativeText {
                color: #a8b8cf;
            }
            QLabel#PlayerTime, QLabel#PlayerLabel {
                color: #dce8f7;
                font-weight: 750;
            }
            QLabel#NarrativeText {
                font-size: 13px;
                line-height: 140%;
            }
            QLabel#MiniTitle, QLabel#MetricTitle, QLabel#InfoTitle {
                color: #61e6ff;
                font-weight: 850;
            }
            QLabel#TranscriptionRuntime {
                background: #0c1d2a;
                border: 1px solid #2b5368;
                border-radius: 16px;
                color: #bcefff;
                font-size: 12px;
                font-weight: 750;
                padding: 8px 10px;
            }
            QLabel#TranscriptHeading {
                color: #ffffff;
                font-size: 13px;
                font-weight: 850;
            }
            QLabel#FaultPlaybackContext {
                background: #102f2b;
                border: 1px solid #31dcc9;
                border-radius: 18px;
                color: #efffff;
                font-size: 13px;
                font-weight: 900;
                padding: 9px 12px;
            }
            QLabel#SensitivityValue {
                color: #61e6ff;
                font-weight: 850;
                min-width: 42px;
            }
            QLabel#ProgressValue {
                color: #7ff7e9;
                font-size: 12px;
                font-weight: 900;
                min-width: 42px;
            }
            QLabel#SmallCaption {
                color: #a8b8cf;
                font-size: 12px;
                font-weight: 800;
            }
            QLabel#JourneyCard {
                background: #0c1420;
                border: 1px solid #24344b;
                border-radius: 12px;
                color: #d8e5f6;
                font-size: 12px;
                padding: 8px 10px;
            }
            QLabel#VoteHeader {
                color: #8fb2d8;
                font-size: 11px;
                font-weight: 850;
                padding: 2px 2px;
            }
            QLabel#VoteModelName {
                color: #ffffff;
                font-size: 12px;
                font-weight: 900;
                padding: 6px 2px;
            }
            QLabel#VotePrediction {
                background: #102f2b;
                border: 1px solid #31dcc9;
                border-radius: 12px;
                color: #7ff7e9;
                font-size: 11px;
                font-weight: 900;
                padding: 5px 6px;
            }
            QLabel#VoteWeight {
                color: #74eaff;
                font-size: 11px;
                font-weight: 900;
                padding: 5px 2px;
            }
            QLabel#VoteCell, QLabel#VoteCellStrong, QLabel#VoteCellPrimary,
            QLabel#VoteCellImproved, QLabel#VoteCellRegressed,
            QLabel#VoteDeltaImproved, QLabel#VoteDeltaWorse {
                border-radius: 12px;
                font-size: 11px;
                font-weight: 900;
                padding: 6px 6px;
                min-width: 36px;
            }
            QLabel#VoteCell {
                background: #08111c;
                border: 1px solid #24344b;
                color: #b9cbe1;
            }
            QLabel#VoteCellStrong {
                background: #111f34;
                border: 1px solid #4b6fff;
                color: #dfeaff;
            }
            QLabel#VoteCellPrimary {
                background: #103b36;
                border: 1px solid #31dcc9;
                color: #ffffff;
            }
            QLabel#VoteCellImproved {
                background: #0d2d25;
                border: 1px solid #36c98f;
                color: #63efb4;
            }
            QLabel#VoteCellRegressed {
                background: #321821;
                border: 1px solid #d95467;
                color: #ff7f8e;
            }
            QLabel#VoteDeltaImproved {
                background: #0d332d;
                border: 1px solid #2bd8b8;
                color: #8fffe8;
            }
            QLabel#VoteDeltaWorse {
                background: #3a211d;
                border: 1px solid #e18462;
                color: #ffd3c2;
            }
            QLabel#ValueLabel {
                color: #ffffff;
                font-size: 14px;
                font-weight: 800;
            }
            QLabel#PathLabel {
                background: #090f18;
                border: 1px solid #2b3d56;
                border-radius: 14px;
                padding: 8px 14px;
                color: #eff6ff;
            }
            QLabel#PredictionBadge {
                background: #102f2b;
                border: 1px solid #2dd4bf;
                border-radius: 26px;
                padding: 8px;
                color: #ffffff;
                font-size: 21px;
                font-weight: 900;
            }
            QLabel#EmptyStateLabel {
                background: #0b1420;
                border: 1px dashed #38506d;
                border-radius: 12px;
                padding: 12px 14px;
                color: #c7d6e9;
                font-size: 14px;
                font-weight: 800;
            }
            QLabel#MultiFaultBadge {
                background: #131d2d;
                border: 1px solid #4b6fff;
                border-radius: 22px;
                padding: 10px 14px;
                color: #eef4ff;
                font-size: 12px;
                font-weight: 750;
            }
            QLabel#ProbabilityName {
                color: #d6e2f4;
                font-weight: 750;
            }
            QLabel#ProbabilityValue {
                color: #e8f8ff;
                font-size: 12px;
                font-weight: 900;
                padding-left: 8px;
            }
            QLabel#EnhancementImpactCaption {
                color: #8fa4bd;
                font-size: 10px;
                font-weight: 750;
            }
            QLabel#EnhancementImpactValue {
                color: #7ff7e9;
                font-size: 10px;
                font-weight: 900;
            }
            QLabel#CompositionSwatch {
                border: 1px solid #9fb1c8;
            }
            QFrame#AnalysisSourcePanel {
                background: #101823;
                border: 1px solid #26364d;
                border-radius: 16px;
            }
            QLabel#SectionEyebrow {
                color: #35d3c7;
                font-size: 11px;
                font-weight: 900;
            }
            QLabel#FieldLabel, QLabel#ScaleCaption {
                color: #8296af;
                font-size: 10px;
                font-weight: 750;
            }
            QLabel#AnalysisSourcePath {
                background: transparent;
                border: 0;
                color: #ffffff;
                font-size: 14px;
                font-weight: 900;
                padding: 0;
            }
            QLabel#AnalysisProgressCaption {
                color: #55e6a5;
                font-size: 10px;
                font-weight: 850;
            }
            QWidget#AnalysisSourceActions QPushButton#PrimaryButton,
            QWidget#AnalysisSourceActions QPushButton#SecondaryButton {
                border-radius: 10px;
                padding: 4px 10px;
                min-height: 0;
                max-height: 32px;
            }
            QPushButton#AnalysisMoreActionsButton {
                background: #0b1420;
                border: 1px solid #263b52;
                border-radius: 8px;
                color: #b8c8dc;
                padding: 1px 10px;
                min-height: 0;
                max-height: 22px;
                font-size: 10px;
                font-weight: 750;
            }
            QPushButton#AnalysisMoreActionsButton:hover {
                background: #162235;
                border-color: #3b536f;
                color: #ffffff;
            }
            QLabel#AnalysisHeadline {
                color: #32d38f;
                font-size: 17px;
                font-weight: 900;
            }
            QLabel#SeverityScore {
                color: #61e6ff;
                font-size: 25px;
                font-weight: 900;
            }
            QFrame#AnalysisFindingDivider {
                background: #293b51;
                border: 0;
                max-width: 1px;
            }
            QLabel#WorkflowSourceName {
                color: #ffffff;
                font-size: 13px;
                font-weight: 850;
            }
            QLabel#RecipeSummary {
                background: #0b1f2b;
                border: 1px solid #2f6072;
                border-radius: 10px;
                color: #d9f7ff;
                padding: 8px 10px;
                font-size: 12px;
                font-weight: 800;
            }
            QLabel#GaugeCaption {
                color: #e8f3ff;
                font-size: 12px;
                font-weight: 850;
            }
            QLabel#DetectedFaultStrip, QLabel#EvidenceSummaryStrip, QLabel#AnalysisWindowSummary {
                background: #0b1420;
                border: 1px solid #1d2c40;
                border-radius: 8px;
                color: #c9d7eb;
                padding: 4px 7px;
                font-size: 9px;
                font-weight: 750;
            }
            QLabel#EvidenceFaultName, QLabel#CoverageLabel {
                color: #e6eef9;
                font-size: 10px;
                font-weight: 850;
            }
            QLabel#EvidenceFaultValue, QLabel#CoverageValue {
                color: #ffffff;
                font-size: 10px;
                font-weight: 900;
            }
            QLabel#ComparisonPieTitle {
                color: #dce8f5;
                font-size: 11px;
                font-weight: 850;
            }
            QFrame#CompositionCompareLegend {
                background: #09131f;
                border: 1px solid #243750;
                border-radius: 12px;
            }
            QPushButton#TertiaryButton {
                background: transparent;
                border: 0;
                border-radius: 8px;
                color: #b8c8dc;
                padding: 3px 8px;
                min-height: 18px;
                font-size: 10px;
            }
            QPushButton#TertiaryButton:hover {
                background: #162235;
                color: #ffffff;
            }
            QPushButton#SegmentButton, QPushButton#DisclosureButton {
                background: #0b1420;
                border: 1px solid #2b3d56;
                border-radius: 11px;
                color: #cbd9ea;
                padding: 8px 12px;
                min-height: 24px;
            }
            QPushButton#SegmentButton:checked, QPushButton#DisclosureButton:checked {
                background: #123d36;
                border-color: #31dcc9;
                color: #ffffff;
            }
            QPushButton#PlayerButton {
                border-radius: 11px;
                padding: 6px 7px;
                min-height: 22px;
                font-size: 11px;
            }
            QPushButton {
                background: #1f2c40;
                border: 1px solid #344963;
                border-radius: 14px;
                padding: 10px 14px;
                color: #f5f9ff;
                font-weight: 850;
                min-height: 22px;
            }
            QPushButton:hover {
                background: #2a3a54;
            }
            QPushButton:disabled {
                background: #101823;
                color: #65758b;
                border-color: #1e2b3e;
            }
            QPushButton#PrimaryButton {
                background: #13a995;
                border-color: #38e5cd;
                color: #ffffff;
            }
            QPushButton#PrimaryButton:hover {
                background: #18bda6;
            }
            QPushButton#PrimaryButton:disabled {
                background: #101823;
                color: #65758b;
                border-color: #1e2b3e;
            }
            QComboBox#InputBox, QComboBox#TranscriptionCombo, QComboBox#CompactCombo, QComboBox#PlayerCombo, QLineEdit#InputBox, QLineEdit#CompactInput, QTextEdit#MarkdownBox, QTextEdit#LogBox, QTextEdit#TranscriptionText, QDoubleSpinBox#ContributionSpin {
                background: #080e17;
                border: 1px solid #2a3b54;
                border-radius: 12px;
                padding: 11px;
                color: #edf4ff;
                selection-background-color: #1f6feb;
            }
            QComboBox#InputBox {
                min-height: 30px;
            }
            QComboBox#TranscriptionCombo {
                min-height: 24px;
                max-height: 34px;
                border-radius: 15px;
                padding: 5px 9px;
            }
            QComboBox#CompactCombo {
                min-height: 22px;
                max-height: 30px;
                border-radius: 14px;
                padding: 5px 9px;
            }
            QComboBox#PlayerCombo {
                min-height: 22px;
                max-height: 30px;
                border-radius: 14px;
                padding: 5px 9px;
            }
            QLineEdit#InputBox {
                min-height: 24px;
            }
            QLineEdit#CompactInput {
                min-height: 22px;
                max-height: 30px;
                border-radius: 14px;
                padding: 5px 10px;
            }
            QTabWidget#SystemTabs::pane {
                background: transparent;
                border: 0;
                top: 5px;
            }
            QTabWidget#SystemTabs QTabBar::tab {
                background: #111b29;
                color: #aec0d7;
                border: 1px solid #26364d;
                border-radius: 10px;
                padding: 9px 24px;
                margin-right: 6px;
                font-weight: 800;
            }
            QTabWidget#SystemTabs QTabBar::tab:selected {
                background: #12342f;
                color: #ffffff;
                border-color: #31dcc9;
            }
            QTabWidget#EvidenceTabs::pane {
                background: #0b121d;
                border: 1px solid #26364d;
                border-radius: 14px;
                top: 4px;
            }
            QTabWidget#EvidenceTabs QTabBar::tab {
                background: #111b29;
                color: #aec0d7;
                border: 1px solid #26364d;
                border-radius: 9px;
                padding: 8px 11px;
                margin-right: 4px;
                min-width: 0;
                font-size: 12px;
            }
            QTabWidget#EvidenceTabs QTabBar::tab:selected {
                background: #12342f;
                color: #ffffff;
                border-color: #31dcc9;
            }
            QScrollArea#MetricScroll {
                background: transparent;
                border: 0;
            }
            QScrollArea#MetricScroll > QWidget > QWidget {
                background: transparent;
            }
            QDialog#MetricsDialog, QWidget#MetricsDialogHost {
                background: #08111c;
                color: #edf4ff;
            }
            QDialog#MetricsDialog QScrollArea#MetricScroll {
                background: #08111c;
            }
            QScrollBar:vertical {
                background: #08111c;
                width: 10px;
                margin: 2px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background: #3b5673;
                min-height: 32px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical:hover {
                background: #4c6f92;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                height: 0;
                background: transparent;
            }
            QDoubleSpinBox#ContributionSpin {
                border-radius: 12px;
                padding: 7px 10px;
                font-weight: 850;
            }
            QComboBox#InputBox QLineEdit, QComboBox#TranscriptionCombo QLineEdit {
                background: transparent;
                border: 0;
                color: #edf4ff;
                padding: 0;
            }
            QTextEdit#MarkdownBox, QTextEdit#LogBox, QTextEdit#TranscriptionText {
                font-size: 13px;
            }
            QTextEdit#TranscriptionText {
                border-radius: 18px;
                padding: 10px;
            }
            QProgressBar#TranscriptionProgress {
                height: 12px;
                border-radius: 7px;
            }
            QProgressBar#TranscriptionProgress::chunk {
                border-radius: 6px;
            }
            QCheckBox#FaultCheck {
                background: #0c1420;
                border: 1px solid #263950;
                border-radius: 12px;
                padding: 10px 12px;
                color: #d8e5f6;
                font-weight: 800;
                spacing: 10px;
            }
            QCheckBox#FaultCheck::indicator {
                width: 18px;
                height: 18px;
                border-radius: 6px;
                border: 1px solid #607895;
                background: #08101a;
            }
            QCheckBox#FaultCheck::indicator:checked {
                background: #31dcc9;
                border-color: #7ff7e9;
            }
            QCheckBox#FaultCheck:checked {
                background: #12342f;
                border-color: #31dcc9;
                color: #ffffff;
            }
            QCheckBox#OptionCheck {
                color: #d8e5f6;
                font-weight: 800;
                spacing: 8px;
                padding: 4px 8px;
            }
            QCheckBox#CompactCheck {
                color: #b9c9dc;
                font-size: 10px;
                spacing: 5px;
            }
            QCheckBox#OptionCheck::indicator {
                width: 16px;
                height: 16px;
                border-radius: 5px;
                border: 1px solid #607895;
                background: #08101a;
            }
            QCheckBox#OptionCheck::indicator:checked {
                background: #31dcc9;
                border-color: #7ff7e9;
            }
            QLabel#StatusGood {
                color: #7ff7e9;
                font-weight: 850;
            }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 30px;
                border: 0;
                background: #0d1724;
                border-top-right-radius: 11px;
                border-bottom-right-radius: 11px;
            }
            QComboBox::down-arrow {
                image: url(__COMBO_ARROW__);
                width: 16px;
                height: 16px;
            }
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
                width: 24px;
                border: 0;
                background: #0d1724;
            }
            QProgressBar {
                background: #07101a;
                border: 1px solid #2c3d55;
                border-radius: 11px;
                height: 18px;
            }
            QProgressBar::chunk {
                background: #31dcc9;
                border-radius: 10px;
            }
            QProgressBar#CompositionBar {
                height: 14px;
                border-radius: 8px;
            }
            QProgressBar#CompositionBar::chunk {
                background: #31dcc9;
                border-radius: 7px;
            }
            QProgressBar#CompositionBarA, QProgressBar#CompositionBarB {
                height: 10px;
                border-radius: 6px;
            }
            QProgressBar#CompositionBarA::chunk {
                background: #ffad32;
                border-radius: 5px;
            }
            QProgressBar#CompositionBarB::chunk {
                background: #35d3c7;
                border-radius: 5px;
            }
            QProgressBar#CoverageActiveBar, QProgressBar#CoverageSilenceBar {
                min-height: 10px;
                max-height: 10px;
                border-radius: 6px;
            }
            QProgressBar#CoverageActiveBar::chunk {
                background: #32d38f;
                border-radius: 5px;
            }
            QProgressBar#CoverageSilenceBar::chunk {
                background: #35d3c7;
                border-radius: 5px;
            }
            QProgressBar#EnhancementBeforeBar, QProgressBar#EnhancementAfterBar {
                min-height: 7px;
                max-height: 7px;
                border-radius: 4px;
            }
            QProgressBar#EnhancementBeforeBar::chunk {
                background: #f0a43a;
                border-radius: 3px;
            }
            QProgressBar#EnhancementAfterBar::chunk {
                background: #31dcc9;
                border-radius: 3px;
            }
            QProgressBar#HeaderProgress {
                background: #09131f;
                border: 1px solid #31506b;
                border-radius: 9px;
                height: 16px;
            }
            QProgressBar#HeaderProgress::chunk {
                background: #31dcc9;
                border-radius: 8px;
            }
            QSlider::groove:horizontal {
                background: #07101a;
                height: 9px;
                border-radius: 5px;
            }
            QSlider::handle:horizontal {
                background: #e8f8ff;
                border: 1px solid #83f4e9;
                width: 20px;
                margin: -6px 0;
                border-radius: 10px;
            }
            """
        arrow_path = (Path(__file__).resolve().parent / "assets" / "chevron-down.svg").as_posix()
        self.setStyleSheet(style_sheet.replace("__COMBO_ARROW__", arrow_path))
