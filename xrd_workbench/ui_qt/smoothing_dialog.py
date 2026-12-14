"""Smooth and Fourier filter windows: non-modal, with a live preview in the Viewer."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal, QObject, QEvent, QPointF
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from ..localization import localised, tr
from ..models.analysis import SmoothingSettings
from ..services.smoothing import power_spectrum, whittaker_range
from .pyqtgraph_interaction import handle_navigation_drag

STRENGTH_STEPS = 100        # slider positions per decade of λ


BAND_BRUSH = QColor(46, 134, 193, 31)
CUT_BRUSH = QColor(192, 57, 43, 77)
SELECTION_BRUSH = QColor(192, 57, 43, 64)


def _region(values, brush: QColor, *, movable: bool, **options) -> pg.LinearRegionItem:
    """A band whose edges are drawn in its own, opaque colour."""
    edge = QColor(brush)
    edge.setAlpha(200)
    hover = QColor(brush)
    hover.setAlpha(255)
    return pg.LinearRegionItem(values, brush=brush, movable=movable, pen=pg.mkPen(edge),
                               hoverPen=pg.mkPen(hover, width=2), **options)


class SpectrumViewBox(pg.ViewBox):
    """Left drag selects a band of frequencies; right drag pans, wheel zooms x."""

    selection_dragged = Signal(float, float, bool)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseEnabled(x=True, y=False)

    def mouseDragEvent(self, event, axis=None) -> None:
        if handle_navigation_drag(self, event, axis):
            return
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        event.accept()
        start = self.mapSceneToView(event.buttonDownScenePos()).x()
        end = self.mapSceneToView(event.scenePos()).x()
        self.drag_selection(start, end, finished=event.isFinish())

    def drag_selection(self, start: float, end: float, finished: bool) -> None:
        """Report a drag between two frequency positions (also used by tests)."""
        self.selection_dragged.emit(float(start), float(end), bool(finished))


class _SpectrumHandles(QObject):
    """Own a left-button edge drag from press to release, even without hover."""

    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.plot = dialog.spectrum_plot
        self.view = dialog.spectrum_view
        self.viewport = self.plot.viewport()
        self.edges = dialog.band_region.lines
        self.active = self.hover = None
        self.offset = 0.
        # Point into the passband so the triangles remain visible even
        # when both boundaries coincide with the plot edges.
        for line, marker in zip(self.edges, ("|>", "<|")):
            line.setMovable(False)
            line.addMarker(marker, position=.035, size=13)
            line.addMarker(marker, position=.965, size=13)
        self.viewport.setMouseTracking(True)
        self.viewport.installEventFilter(self)

    def edge_at(self, pos):
        bounds = self.view.sceneBoundingRect().adjusted(-8, 0, 8, 0)
        if not bounds.contains(pos):
            return None
        distances = [abs(pos.x()-self.view.mapViewToScene(QPointF(line.value(), 0)).x())
                     for line in self.edges]
        return distances.index(min(distances)) if min(distances) <= 8.5 else None

    def highlight(self, index):
        if self.hover == index:
            return
        self.hover = index
        for i, line in enumerate(self.edges):
            line.setPen(pg.mkPen("#007ab8" if i == index else "#3689bf",
                                 width=2 if i == index else 1))
        if index is None:
            self.viewport.unsetCursor()
        else:
            self.viewport.setCursor(Qt.CursorShape.SizeHorCursor)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.Leave and self.active is None:
            self.highlight(None)
        if kind in (QEvent.Type.UngrabMouse, QEvent.Type.Hide):
            self.active = None
            self.highlight(None)
        if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
                        QEvent.Type.MouseButtonRelease):
            return False
        pos = self.plot.mapToScene(event.position().toPoint())
        coord = self.view.mapSceneToView(pos).x()
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            self.active = self.edge_at(pos)
            self.highlight(self.active)
            if self.active is not None:
                self.offset = self.edges[self.active].value() - coord
                return True
        if self.active is None:
            if kind == QEvent.Type.MouseMove and not event.buttons():
                self.highlight(self.edge_at(pos))
                return self.hover is not None
            return False
        if kind == QEvent.Type.MouseButtonRelease and event.button() != Qt.MouseButton.LeftButton:
            return False
        low, high = self.dialog.low_spin, self.dialog.high_spin
        value = round(coord+self.offset)
        if self.active == 0:
            low.setValue(min(value, high.value()-1))
        else:
            high.setValue(max(value, low.value()+1))
        if kind == QEvent.Type.MouseButtonRelease:
            self.active = None
            self.highlight(self.edge_at(pos))
        return True


class SmoothingDialog(QDialog):
    """Edit one measurement's smoothing; ``preview`` carries every change.

    ``mode`` is ``"smooth"`` (Whittaker or Savitzky–Golay) or ``"fourier"``.
    ``y`` are the measured values along increasing x.
    """

    preview = Signal(object)

    def __init__(self, y: np.ndarray, current: SmoothingSettings | None, mode: str,
                 title: str, parent=None, *, detector=None) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self._y = np.asarray(y, dtype=float)
        self.detector = detector
        self._mode = mode
        self._base = current or SmoothingSettings()
        self._applied = current is not None
        self._selection: tuple[int, int] | None = None
        self._cuts: list[tuple[int, int]] = []
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        n = self._y.size
        if mode == "fourier":
            self._build_fourier(layout, n)
        else:
            self._build_smooth(layout, n)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.apply_button = QPushButton(tr("text.apply"))
        self.close_button = QPushButton(tr("text.close"))
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self.accept)
        self.close_button.clicked.connect(self.reject)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(lambda: self.preview.emit(self.settings()))

    # ------------------------------------------------------------ smoothing

    def _build_smooth(self, layout: QVBoxLayout, n: int) -> None:
        self.resize(420, 0)
        base = self._base
        self.method_combo = QComboBox()
        self.method_combo.addItem("Whittaker", "whittaker")
        self.method_combo.addItem("Savitzky–Golay", "savgol")
        form = QFormLayout()
        form.addRow(localised("Method", "Méthode", "Метод"), self.method_combo)
        layout.addLayout(form)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)

        low, default, high = whittaker_range(self._y)
        self._default_strength = default
        page = QWidget()
        grid = QFormLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(round(low * STRENGTH_STEPS), round(high * STRENGTH_STEPS))
        strength = base.strength if base.method == "whittaker" and self._applied else default
        self.strength_slider.setValue(round(np.clip(strength, low, high) * STRENGTH_STEPS))
        self.strength_label = QLabel()
        self.strength_label.setMinimumWidth(80)
        row = QHBoxLayout()
        row.addWidget(self.strength_slider, 1)
        row.addWidget(self.strength_label)
        self.default_button = QPushButton(localised("Default", "Par défaut", "По умолчанию"))
        self.default_button.setToolTip(localised(
            "Strength chosen by cross-validation: removes point noise, keeps peaks.",
            "Force choisie par validation croisée : enlève le bruit, garde les pics.",
            "Сила по перекрёстной проверке: убирает шум точек, сохраняет пики."))
        self.default_button.clicked.connect(
            lambda: self.strength_slider.setValue(round(default * STRENGTH_STEPS)))
        row.addWidget(self.default_button)
        grid.addRow(localised("Strength", "Force", "Сила"), row)
        ends = QHBoxLayout()
        ends.addWidget(QLabel(localised("weak", "faible", "слабее")))
        ends.addStretch(1)
        ends.addWidget(QLabel(localised("strong", "forte", "сильнее")))
        grid.addRow("", ends)
        self.pages.addWidget(page)

        page = QWidget()
        grid = QFormLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        self.window_spin = QSpinBox()
        largest = max(3, n if n % 2 else n - 1)
        self.window_spin.setRange(3, min(largest, 401))
        self.window_spin.setSingleStep(2)
        self.window_spin.setSuffix(localised(" points", " points", " точек"))
        self.window_spin.setValue(min(base.window, self.window_spin.maximum()))
        self.order_combo = QComboBox()
        for order in (2, 4):
            self.order_combo.addItem(str(order), order)
        self.order_combo.setCurrentIndex(1 if base.order == 4 else 0)
        grid.addRow(localised("Window", "Fenêtre", "Окно"), self.window_spin)
        grid.addRow(localised("Polynomial order", "Ordre du polynôme", "Порядок полинома"),
                    self.order_combo)
        self.pages.addWidget(page)

        self.method_combo.setCurrentIndex(1 if base.method == "savgol" else 0)
        self.pages.setCurrentIndex(self.method_combo.currentIndex())
        self.method_combo.currentIndexChanged.connect(self._method_changed)
        self.strength_slider.valueChanged.connect(self._changed)
        self.window_spin.valueChanged.connect(self._window_changed)
        self.order_combo.currentIndexChanged.connect(self._window_changed)
        self._update_strength_label()

    def _method_changed(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self._changed()

    def _window_changed(self, *_args) -> None:
        window = self.window_spin.value()
        if window % 2 == 0:
            self.window_spin.setValue(window + 1)
            return
        order = self.order_combo.currentData()
        if window <= order:
            self.window_spin.setValue(order + 1 if (order + 1) % 2 else order + 2)
            return
        self._changed()

    def _update_strength_label(self) -> None:
        if hasattr(self, "strength_slider"):
            self.strength_label.setText(
                f"λ = {10 ** (self.strength_slider.value() / STRENGTH_STEPS):.3g}")

    # ------------------------------------------------------------ Fourier

    def _build_fourier(self, layout: QVBoxLayout, n: int) -> None:
        self.resize(620, 520)
        base = self._base if self._base.method == "fourier" else SmoothingSettings("fourier")
        index, power = power_spectrum(self._y)
        self._index, self._power = index, power
        self.spectrum_view = SpectrumViewBox()
        self.spectrum_plot = pg.PlotWidget(viewBox=self.spectrum_view)
        self.spectrum_plot.setMinimumHeight(200)
        layout.addWidget(self.spectrum_plot, 1)
        hint = QLabel(localised(
            "Drag on the spectrum to select a band, then cut it out. "
            "The mean (frequency 0) is always kept.",
            "Faites glisser sur le spectre pour choisir une bande, puis découpez-la. "
            "La moyenne (fréquence 0) est toujours conservée.",
            "Протяните мышью по спектру, чтобы выбрать полосу, и вырежьте её. "
            "Среднее (частота 0) всегда сохраняется."))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        self.low_spin = QSpinBox()
        self.high_spin = QSpinBox()
        for spin in (self.low_spin, self.high_spin):
            spin.setRange(0, n)
            spin.setKeyboardTracking(False)
        self.low_spin.setValue(round(base.band[0] * n))
        self.high_spin.setValue(round(base.band[1] * n))
        form.addRow(localised("Low cut-off", "Coupure basse", "Нижняя граница"), self.low_spin)
        form.addRow(localised("High cut-off", "Coupure haute", "Верхняя граница"), self.high_spin)
        layout.addLayout(form)

        cut_row = QHBoxLayout()
        self.cut_button = QPushButton(localised("Cut out", "Découper", "Вырезать кусок"))
        self.cut_button.setEnabled(False)
        self.cut_button.clicked.connect(self._cut_selection)
        self.remove_cut_button = QPushButton(localised(
            "Restore selected", "Rétablir la sélection", "Вернуть выбранный"))
        self.remove_cut_button.setEnabled(False)
        self.remove_cut_button.clicked.connect(self._remove_cut)
        cut_row.addWidget(self.cut_button)
        cut_row.addWidget(self.remove_cut_button)
        cut_row.addStretch(1)
        layout.addLayout(cut_row)
        self.cuts_list = QListWidget()
        self.cuts_list.setMaximumHeight(90)
        self.cuts_list.itemSelectionChanged.connect(
            lambda: self.remove_cut_button.setEnabled(bool(self.cuts_list.selectedItems())))
        layout.addWidget(self.cuts_list)
        for low, high in base.cuts:
            self._add_cut(round(low * n), round(high * n))

        self.low_spin.valueChanged.connect(self._band_changed)
        self.high_spin.valueChanged.connect(self._band_changed)
        self._build_spectrum(n)
        self.guide_lines = []
        if self.detector:
            for index in self.detector.markers(n):
                guide = pg.InfiniteLine(index, angle=90, movable=False,
                    pen=pg.mkPen("#d68a2d", width=1.3, style=Qt.PenStyle.DashLine))
                guide.setZValue(3)
                self.spectrum_plot.addItem(guide, ignoreBounds=True)
                self.guide_lines.append(guide)
        if self.guide_lines:
            label = localised("Detector period", "Période du détecteur", "Период детектора")
            unit = localised("samples", "points", "отсчётов")
            note = f"{label} ≈ {self.detector.expected:.3f} {unit}"
            if self.detector.period:
                note += "   ·   " + localised("Measured", "Mesuré", "По спектру")
                note += f" ≈ {self.detector.period:.3f}   ({self.detector.votes}/6)"
            self.guide_toggle = QCheckBox(note)
            self.guide_toggle.setChecked(True)
            for guide in self.guide_lines:
                self.guide_toggle.toggled.connect(guide.setVisible)
            layout.insertWidget(1, self.guide_toggle)
        self._draw_spectrum()

    def _build_spectrum(self, n: int) -> None:
        item = self.spectrum_plot.getPlotItem()
        item.setMenuEnabled(False)
        item.hideButtons()
        item.setLogMode(x=False, y=True)
        item.setLabel("bottom", localised("Frequency index", "Indice de fréquence", "Номер частоты"))
        item.setLabel("left", localised("Power", "Puissance", "Мощность"))
        palette = self.palette()
        foreground = palette.color(QPalette.ColorRole.Text)
        self.spectrum_plot.setBackground(palette.color(QPalette.ColorRole.Base))
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(foreground)
            axis.setTextPen(foreground)
            axis.enableAutoSIPrefix(False)
        positive = np.where(self._power > 0, self._power, np.nan)
        item.plot(self._index, positive, pen=pg.mkPen("#34495e", width=1), connect="finite")

        # The kept band: its edges can be dragged; a drag inside it selects
        # a band to cut out, as anywhere else on the spectrum.
        self.band_region = _region(
            (self.low_spin.value(), self.high_spin.value()), BAND_BRUSH, movable=True,
            bounds=(0, n), swapMode="block")
        self.band_region.setMovable(False)
        self.handles = _SpectrumHandles(self)
        self.band_region.setZValue(4)
        self.band_region.sigRegionChangeFinished.connect(self._band_dragged)
        item.addItem(self.band_region)
        self.selection_region = _region((0, 1), SELECTION_BRUSH, movable=False)
        self.selection_region.setZValue(-5)
        self.selection_region.hide()
        item.addItem(self.selection_region, ignoreBounds=True)
        self.cut_regions: list[pg.LinearRegionItem] = []
        self.spectrum_view.selection_dragged.connect(self._drag_selected)

        item.enableAutoRange(False)
        self.spectrum_view.setLimits(xMin=0, xMax=n)
        item.setXRange(0, n, padding=0)
        finite = positive[1:][np.isfinite(positive[1:])]
        if finite.size:
            # A few near-zero bins (e.g. Nyquist of the mirrored curve) would
            # stretch the log axis over tens of decades.
            low = max(np.percentile(finite, 0.5) / 3, finite.max() * 1e-12)
            high = np.nanmax(positive) * 3
            item.setYRange(math.log10(low), math.log10(high), padding=0)

    def _band_dragged(self, *_args) -> None:
        n = self._y.size
        low, high = (int(round(value)) for value in self.band_region.getRegion())
        low = min(max(low, 0), n - 1)
        high = min(max(high, low + 1), n)
        for spin, value in ((self.low_spin, low), (self.high_spin, high)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._draw_spectrum()
        self._changed()

    def _drag_selected(self, start: float, end: float, finished: bool) -> None:
        n = self._y.size
        low, high = sorted((int(round(start)), int(round(end))))
        low, high = max(low, 0), min(high, n)
        if high <= low:
            self.selection_region.hide()
            self.select_band(0, 0)
            return
        self.selection_region.setRegion((low, high))
        self.selection_region.show()
        if finished:
            self.select_band(low, high)
        else:
            self.cut_button.setEnabled(False)

    def _band_changed(self, *_args) -> None:
        if self.low_spin.value() >= self.high_spin.value():
            sender = self.sender()
            if sender is self.low_spin:
                self.low_spin.setValue(self.high_spin.value() - 1)
            else:
                self.high_spin.setValue(self.low_spin.value() + 1)
            return
        self._draw_spectrum()
        self._changed()

    def select_band(self, low: int, high: int) -> None:
        """Select a band of frequency indices (also what a mouse drag does)."""
        self._selection = (low, high) if high > low else None
        self.cut_button.setEnabled(self._selection is not None)
        if self._selection is not None:
            self.selection_region.setRegion(self._selection)
            self.selection_region.show()

    def _add_cut(self, low: int, high: int) -> None:
        self._cuts.append((low, high))
        item = QListWidgetItem(f"{low} – {high}")
        item.setData(Qt.ItemDataRole.UserRole, (low, high))
        self.cuts_list.addItem(item)

    def _cut_selection(self) -> None:
        if self._selection is None:
            return
        self._add_cut(*self._selection)
        self._selection = None
        self.cut_button.setEnabled(False)
        self.selection_region.hide()
        self._draw_spectrum()
        self._changed()

    def _remove_cut(self) -> None:
        for item in self.cuts_list.selectedItems():
            self._cuts.remove(item.data(Qt.ItemDataRole.UserRole))
            self.cuts_list.takeItem(self.cuts_list.row(item))
        self._draw_spectrum()
        self._changed()

    def _draw_spectrum(self) -> None:
        """Show the kept band and the cut-out bands on the spectrum."""
        item = self.spectrum_plot.getPlotItem()
        self.band_region.blockSignals(True)
        self.band_region.setRegion((self.low_spin.value(), self.high_spin.value()))
        self.band_region.blockSignals(False)
        for region in self.cut_regions:
            item.removeItem(region)
        self.cut_regions = []
        for low, high in self._cuts:
            region = _region((low, high), CUT_BRUSH, movable=False)
            region.setZValue(-10)
            item.addItem(region, ignoreBounds=True)
            self.cut_regions.append(region)

    # ------------------------------------------------------------ result

    def _changed(self, *_args) -> None:
        self._update_strength_label()
        self._timer.start()

    def settings(self) -> SmoothingSettings:
        base = self._base
        if self._mode == "fourier":
            n = max(self._y.size, 1)
            cuts = tuple(sorted((low / n, high / n) for low, high in self._cuts))
            return SmoothingSettings("fourier", band=(self.low_spin.value() / n,
                                                      self.high_spin.value() / n),
                                     cuts=cuts, search=base.search, fit=base.fit)
        if self.method_combo.currentData() == "savgol":
            return SmoothingSettings("savgol", window=self.window_spin.value(),
                                     order=self.order_combo.currentData(),
                                     search=base.search, fit=base.fit)
        return SmoothingSettings("whittaker",
                                 strength=self.strength_slider.value() / STRENGTH_STEPS,
                                 search=base.search, fit=base.fit)


__all__ = ["SmoothingDialog"]
