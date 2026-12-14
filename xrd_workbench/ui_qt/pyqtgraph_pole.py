"""PyQtGraph surface for calculated pole figures."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QLinearGradient, QPalette
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..localization import tr
from .pyqtgraph_interaction import handle_navigation_drag
from .plot_export import save_plot_dialog


VIRIDIS_STOPS = (
    (0.00, "#440154"),
    (0.13, "#472d7b"),
    (0.25, "#3b528b"),
    (0.38, "#2c728e"),
    (0.50, "#21918c"),
    (0.63, "#28ae80"),
    (0.75, "#5ec962"),
    (0.88, "#addc30"),
    (1.00, "#fde725"),
)

D_SPACING_STOPS = (
    (0.00, "#0000ff"),
    (0.20, "#0075ff"),
    (0.40, "#00d9ff"),
    (0.55, "#00f06a"),
    (0.72, "#76ff00"),
    (1.00, "#ff0000"),
)


class PoleViewBox(pg.ViewBox):
    """View box that reserves the left mouse button for crystal rotation."""

    drag_started = Signal(float, float)
    drag_moved = Signal(float, float)
    drag_finished = Signal(float, float)
    plot_clicked = Signal(float, float)
    context_requested = Signal(float, float)

    def _view_position(self, event):
        point = self.mapToView(event.pos())
        return float(point.x()), float(point.y())

    def mouseDragEvent(self, event, axis=None):
        if event.button() == Qt.MouseButton.LeftButton:
            x, y = self._view_position(event)
            if event.isStart():
                start = self.mapToView(event.buttonDownPos())
                self.drag_started.emit(float(start.x()), float(start.y()))
                self.drag_moved.emit(x, y)
            elif event.isFinish():
                self.drag_finished.emit(x, y)
            else:
                self.drag_moved.emit(x, y)
            event.accept()
            return
        if handle_navigation_drag(self, event, axis):
            return
        super().mouseDragEvent(event, axis=axis)

    def mouseClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            x, y = self._view_position(event)
            self.plot_clicked.emit(x, y)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.context_requested.emit(*self._view_position(event))
            event.accept()
            return
        super().mouseClickEvent(event)


class ColourScale(QWidget):
    """Small Qt-painted colour scale."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(116)
        self.setMaximumWidth(160)
        self._stops = D_SPACING_STOPS
        self._minimum = 0.0
        self._maximum = 1.0
        self._label = ""

    def set_scale(self, stops, minimum: float, maximum: float, label: str) -> None:
        self._stops = tuple(stops)
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._label = str(label)
        self.update()

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        text = self.palette().color(QPalette.ColorRole.Text)
        painter.setPen(text)
        margin = 8
        top = 58
        bottom = max(top + 30, self.height() - 30)
        bar_width = 18
        gradient = QLinearGradient(0, bottom, 0, top)
        for position, colour in self._stops:
            gradient.setColorAt(float(position), QColor(colour))
        painter.fillRect(margin, top, bar_width, bottom - top, gradient)
        painter.drawRect(margin, top, bar_width, bottom - top)
        painter.drawText(margin, 4, self.width() - 2 * margin, 48,
                         Qt.AlignmentFlag.AlignLeft
                         | Qt.AlignmentFlag.AlignVCenter
                         | Qt.TextFlag.TextWordWrap,
                         self._label)
        painter.drawText(margin + bar_width + 6, top - 8, self.width() - 34, 18,
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         f"{self._maximum:g}")
        painter.drawText(margin + bar_width + 6, bottom - 9, self.width() - 34, 18,
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         f"{self._minimum:g}")


def colour_values(
    values: Sequence[float],
    stops: Sequence[tuple[float, str]],
    minimum: float,
    maximum: float,
    opacity: float,
) -> list[QColor]:
    """Map numerical values to reusable QColor objects."""
    positions = np.asarray([item[0] for item in stops], dtype=float)
    channels = np.asarray(
        [
            (QColor(colour).red(), QColor(colour).green(), QColor(colour).blue())
            for _position, colour in stops
        ],
        dtype=float,
    )
    span = maximum - minimum
    normalized = np.zeros(len(values), dtype=float) if abs(span) < 1e-15 else (
        np.clip((np.asarray(values, dtype=float) - minimum) / span, 0.0, 1.0)
    )
    result = []
    alpha = round(255 * min(1.0, max(0.0, opacity)))
    for value in normalized:
        red, green, blue = (
            round(float(np.interp(value, positions, channels[:, index])))
            for index in range(3)
        )
        result.append(QColor(red, green, blue, alpha))
    return result


class PyQtGraphPolePlot(QWidget):
    """Qt-native interactive surface for calculated poles."""

    drag_started = Signal(float, float)
    drag_moved = Signal(float, float)
    drag_finished = Signal(float, float)
    plot_clicked = Signal(float, float)
    context_requested = Signal(float, float)
    palette_changed = Signal()

    def __init__(self, parent=None, *, initial_view=None):
        super().__init__(parent)
        self.view_box = PoleViewBox(enableMenu=False)
        self.plot_widget = pg.PlotWidget(viewBox=self.view_box, background=None)
        self.plot_item = self.plot_widget.getPlotItem()
        self.plot_item.hideAxis("left")
        self.plot_item.hideAxis("bottom")
        self.plot_item.setAspectLocked(True, ratio=1.0)
        self.plot_item.setMouseEnabled(x=True, y=True)
        self._legend = None
        self._labels = []
        self._leaders = []
        self._grid = []
        self._grid_key = self._scale_key = self._legend_key = None
        self._batches = {}
        self._trace = None

        self.colour_scale = ColourScale()
        self.colour_scale.hide()
        self.title_label = QLabel()
        self.title_label.setWordWrap(True)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(2)
        body.addWidget(self.plot_widget, 1)
        body.addWidget(self.colour_scale)

        self.home_button = QPushButton()
        self.home_button.clicked.connect(self.reset_view)
        self.save_button = QPushButton()
        self.save_button.clicked.connect(self.save_image)
        controls = QHBoxLayout()
        controls.setContentsMargins(2, 2, 2, 2)
        controls.addWidget(self.home_button)
        controls.addWidget(self.save_button)
        controls.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.graphics = QWidget()
        graphics_layout = QVBoxLayout(self.graphics)
        graphics_layout.setContentsMargins(0, 0, 0, 0)
        graphics_layout.addWidget(self.title_label)
        graphics_layout.addLayout(body, 1)
        layout.addWidget(self.graphics, 1)
        layout.addLayout(controls)

        self.view_box.drag_started.connect(self.drag_started.emit)
        self.view_box.drag_moved.connect(self.drag_moved.emit)
        self.view_box.drag_finished.connect(self.drag_finished.emit)
        self.view_box.plot_clicked.connect(self.plot_clicked.emit)
        self.view_box.context_requested.connect(self.context_requested.emit)
        self.retranslate()
        self.reset_view()
        self._initial_view = QTimer(self)
        self._initial_view.setSingleShot(True)
        self._initial_view.timeout.connect(lambda: self.view_box.setRange(
            xRange=initial_view[0], yRange=initial_view[1], padding=0)
            if initial_view is not None else self.reset_view())
        self._initial_view.start(0)

    def retranslate(self) -> None:
        self.home_button.setText(tr("qt.plot_reset_view"))
        self.save_button.setText(tr("text.save_figure"))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            QTimer.singleShot(0, self.palette_changed.emit)

    def reset_view(self) -> None:
        viewport = self.plot_widget.viewport()
        width = max(1.0, float(viewport.width()))
        height = max(1.0, float(viewport.height()))
        if width >= height:
            x_half = 1.10 * width / height
            y_half = 1.10
        else:
            x_half = 1.10
            y_half = 1.10 * height / width
        self.view_box.setRange(
            xRange=(-x_half, x_half),
            yRange=(-y_half, y_half),
            padding=0.0,
        )

    def save_image(self) -> None:
        save_plot_dialog(self.graphics, "pole_figure.png", parent=self)

    def hide_annotations(self):
        for item in self._labels + self._leaders:
            item.hide()

    def begin_frame(self, *, projection: str, angle_labels: bool, title: str, preview=False) -> None:
        self._used = set()
        self._show_scale = self._show_legend = self._show_trace = False
        if not preview:
            for item in self._labels + self._leaders:
                self.plot_item.removeItem(item)
            self._labels.clear()
            self._leaders.clear()
        elif self._labels and self._labels[0].isVisible():
            self.hide_annotations()
        if self.title_label.text() != title:
            self.title_label.setText(title)
        base = self.palette().color(QPalette.ColorRole.Base)
        foreground = self.palette().color(QPalette.ColorRole.Text)
        key = (projection, angle_labels, base.rgba(), foreground.rgba())
        if self._grid_key == key:
            return
        for item in self._grid:
            self.plot_item.removeItem(item)
        self._grid_key = key
        self.plot_widget.setBackground(base)
        start = len(self.plot_item.items)
        self._draw_grid(projection, angle_labels, foreground)
        self._grid = self.plot_item.items[start:]

    def finish_frame(self):
        for key in self._batches.keys() - self._used:
            self.plot_item.removeItem(self._batches.pop(key))
        if not self._show_scale:
            self.colour_scale.hide()
        if not self._show_legend and self._legend is not None:
            self._legend.hide()
        if not self._show_trace and self._trace is not None:
            self._trace.hide()

    def set_trace(self, points):
        self._show_trace = True
        if self._trace is None:
            self._trace = pg.PlotCurveItem(pen=pg.mkPen('#df8300', width=2))
            self._trace.setZValue(2.)
            self.plot_item.addItem(self._trace)
        self._trace.setData(x=points[:, 0], y=points[:, 1])
        self._trace.show()

    def _draw_grid(self, projection, angle_labels, foreground):
        theta = np.linspace(0.0, 2.0 * math.pi, 361)
        self.plot_item.plot(
            np.cos(theta), np.sin(theta),
            pen=pg.mkPen(foreground, width=1.5),
        )
        projection_code = str(projection)
        for chi in (15, 30, 45, 60, 75):
            chi_rad = math.radians(chi)
            radius = (
                math.sqrt(2.0) * math.sin(chi_rad / 2.0)
                if projection_code == "equal_area"
                else math.tan(chi_rad / 2.0)
            )
            grid_colour = QColor(foreground)
            grid_colour.setAlpha(72)
            self.plot_item.plot(
                radius * np.cos(theta),
                radius * np.sin(theta),
                pen=pg.mkPen(grid_colour, width=0.7),
            )
            if angle_labels:
                self._text_item((radius + 0.012, 0.012), f"{chi}°", grid_colour)
        radial_colour = QColor(foreground)
        radial_colour.setAlpha(58)
        for phi in range(0, 360, 10):
            angle = math.radians(phi)
            self.plot_item.plot(
                [0.0, math.cos(angle)],
                [0.0, math.sin(angle)],
                pen=pg.mkPen(radial_colour, width=0.6),
            )
        self._text_item((1.045, 0.0), "X", foreground, anchor=(0.5, 0.5))
        self._text_item((0.0, 1.055), "Y", foreground, anchor=(0.5, 0.5))

    def _scatter_clicked(self, _item, points, _event) -> None:
        """Forward clicks captured by a marker to the shared pole selector."""
        if not points:
            return
        position = points[0].pos()
        self.plot_clicked.emit(float(position.x()), float(position.y()))

    def _batch(self, z):
        self._used.add(z)
        if z not in self._batches:
            item = pg.ScatterPlotItem(pxMode=True)
            item.setZValue(z)
            item.sigClicked.connect(self._scatter_clicked)
            self.plot_item.addItem(item)
            self._batches[z] = item
        return self._batches[z]

    def add_scatter(
        self,
        positions: Sequence[tuple[float, float]],
        sizes: Sequence[float],
        *,
        colour: str | None = None,
        colours: Sequence[QColor] | None = None,
        opacity: float = 1.0,
        outlined: bool = True,
        z: float = 3.0,
    ):
        if not positions:
            return None
        x = np.asarray([item[0] for item in positions], dtype=float)
        y = np.asarray([item[1] for item in positions], dtype=float)
        diameters = np.sqrt(np.asarray(sizes, dtype=float))
        if colours is None:
            fill = QColor(colour or "#2d6da3")
            fill.setAlpha(round(255 * min(1.0, max(0.0, opacity))))
            brushes = pg.mkBrush(fill)
        else:
            brushes = [pg.mkBrush(item) for item in colours]
        pen = pg.mkPen("#ffffff", width=0.8) if outlined else None
        item = self._batch(z)
        item.setData(
            x=x,
            y=y,
            size=diameters,
            pen=pen,
            brush=brushes,
            pxMode=True,
        )
        return item

    def add_rings(
        self,
        positions: Sequence[tuple[float, float]],
        sizes: Sequence[float],
        *,
        colour: str,
        width: float,
        extra: float,
        z: float,
    ) -> None:
        if not positions:
            return
        item = self._batch(z)
        item.setData(
            x=[point[0] for point in positions],
            y=[point[1] for point in positions],
            size=np.sqrt(np.asarray(sizes, dtype=float)) + extra,
            pen=pg.mkPen(colour, width=width),
            brush=None,
            pxMode=True,
        )

    def add_label(self, position, text: str, colour, *, anchor=(0.0, 1.0)) -> None:
        self._labels.append(self._text_item(position, text, colour, anchor=anchor))

    def _text_item(self, position, text, colour, *, anchor=(0.0, 1.0)):
        item = pg.TextItem(text=str(text), color=colour, anchor=anchor)
        item.setPos(float(position[0]), float(position[1]))
        item.setZValue(5.0)
        self.plot_item.addItem(item)
        return item

    def add_leader(self, start, end, colour) -> None:
        item = pg.PlotCurveItem(
            x=[float(start[0]), float(end[0])],
            y=[float(start[1]), float(end[1])],
            pen=pg.mkPen(colour, width=0.55),
        )
        self._leaders.append(item)
        item.setZValue(4.5)
        self.plot_item.addItem(item)

    def set_colour_scale(self, stops, minimum: float, maximum: float, label: str) -> None:
        self._show_scale = True
        key = (stops, minimum, maximum, label)
        if key != self._scale_key:
            self._scale_key = key
            self.colour_scale.set_scale(*key)
        self.colour_scale.show()

    def set_legend(self, entries: Sequence[tuple[str, str, float]]) -> None:
        if not entries:
            return
        self._show_legend = True
        if self._legend is None:
            self._legend = pg.LegendItem(offset=(-8, 8))
            self._legend.setParentItem(self.plot_item.graphicsItem())
        legend = self._legend
        legend.show()
        key = tuple(entries), self.palette().text().color().rgba()
        if self._legend_key == key:
            return
        self._legend_key = key
        legend.clear()
        legend.setLabelTextColor(self.palette().text().color())
        for label, colour, opacity in entries:
            fill = QColor(colour)
            fill.setAlpha(round(255 * min(1.0, max(0.0, opacity))))
            sample = pg.ScatterPlotItem(
                x=[0.0], y=[0.0], size=9,
                pen=pg.mkPen("#ffffff", width=0.8),
                brush=pg.mkBrush(fill),
            )
            legend.addItem(sample, label)
        self._legend = legend

    def pixel_size(self) -> tuple[float, float]:
        x_size, y_size = self.view_box.viewPixelSize()
        return abs(float(x_size)), abs(float(y_size))

    def data_to_scene(self, positions) -> np.ndarray:
        mapped = []
        for x, y in positions:
            point = self.view_box.mapViewToScene(QPointF(float(x), float(y)))
            mapped.append((float(point.x()), float(point.y())))
        return np.asarray(mapped, dtype=float)

    def scene_to_data(self, position) -> tuple[float, float]:
        point = self.view_box.mapSceneToView(
            QPointF(float(position[0]), float(position[1]))
        )
        return float(point.x()), float(point.y())

    def scene_bounds(self) -> tuple[float, float, float, float]:
        bounds = self.view_box.sceneBoundingRect()
        return (
            float(bounds.left()),
            float(bounds.top()),
            float(bounds.right()),
            float(bounds.bottom()),
        )
