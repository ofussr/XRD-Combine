"""Plots of a Bruker RAW file for the command-line tool, with the application's plots.

A scan is drawn by the Viewer plot, a pole figure by the experimental pole
plot; files are written by the same PNG/SVG/PDF export as in the application.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from ..io.bruker_raw import BrukerRawFile, pole_grid, select_ranges
from ..localization import localised, tr
from ..models.viewer import DEFAULT_PLOT_COLOURS
from ..services.experimental_pole import centres_to_edges, split_continuous_segments

PLOT_SIZE = (900, 620)


def _application() -> QApplication:
    application = QApplication.instance()
    if application is None:
        application = QApplication(sys.argv[:1])
    return application


def _scan_plot(raw: BrukerRawFile, range_index, channel: int, logarithmic: bool) -> QWidget:
    from .pyqtgraph_viewer import PyQtGraphViewerPlot

    selected = select_ranges(raw, range_index)
    for scan in selected:
        if channel >= scan.channel_count:
            raise ValueError(localised(
                f"Range {scan.index} has no channel {channel}.",
                f"La plage {scan.index} n’a pas de canal {channel}.",
                f"В диапазоне {scan.index} нет канала {channel}."))
    names = {scan.axis_name for scan in selected}
    x_label = (f"{next(iter(names))}, °" if len(names) == 1
               else tr("text.scan_coordinate"))
    widget = QWidget()
    layout = QVBoxLayout(widget)
    title = QLabel(raw.path.name)
    layout.addWidget(title)
    plot = PyQtGraphViewerPlot(widget)
    plot.set_toolbar_visible(False)
    layout.addWidget(plot, 1)
    plot.begin_frame(
        scale_mode="log" if logarithmic else "linear", x_label=x_label,
        y_label=localised("Intensity, counts", "Intensité, coups", "Интенсивность, отсчёты"),
        separate=False, phase_height_percent=25.0)
    entries = []
    x_parts, y_parts = [], []
    for number, scan in enumerate(selected):
        name = scan.scan_type if len(selected) == 1 else localised(
            f"Range {scan.index}", f"Plage {scan.index}", f"Диапазон {scan.index}")
        colour = DEFAULT_PLOT_COLOURS[number % len(DEFAULT_PLOT_COLOURS)]
        entries.append((plot.add_scan_curve(scan.axis, scan.data[:, channel], colour, name), name))
        x_parts.append(np.asarray(scan.axis, dtype=float))
        y_parts.append(np.asarray(scan.data[:, channel], dtype=float))
    if len(selected) > 1:
        plot.add_legend(entries)
    _set_scan_range(plot, x_parts, y_parts, logarithmic)
    return widget


def _set_scan_range(plot, x_parts, y_parts, logarithmic: bool) -> None:
    # Log-scale curves are added without bounds, so the range is set here.
    x = np.concatenate(x_parts) if x_parts else np.empty(0)
    y = np.concatenate(y_parts) if y_parts else np.empty(0)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if logarithmic:
        y = np.log10(y[y > 0])
    if x.size == 0 or y.size == 0:
        return
    low, high = float(y.min()), float(y.max())
    if not high > low:
        low, high = low - 0.5, high + 0.5
    plot.scan_view_box.setRange(xRange=(float(x.min()), float(x.max())),
                                yRange=(low, high), padding=0.04)


def _pole_plot(raw: BrukerRawFile, channel: int, logarithmic: bool) -> QWidget:
    from .pyqtgraph_experimental import (
        PyQtGraphExperimentalPlot, intensity_colours, normalised_intensity,
    )

    phi, chi, intensity = pole_grid(raw, channel)
    finite = intensity[np.isfinite(intensity)]
    if logarithmic:
        finite = finite[finite > 0]
        if finite.size == 0:
            raise ValueError(localised(
                "No positive intensities for a logarithmic scale.",
                "Aucune intensité positive pour une échelle logarithmique.",
                "Для логарифмической шкалы нет положительных значений."))
    if finite.size == 0:
        raise ValueError(localised("The pole figure has no recorded points.",
                                   "La figure de pôles n’a aucun point enregistré.",
                                   "В полюсной фигуре нет записанных точек."))
    low, high = float(finite.min()), float(finite.max())
    if not high > low:
        high = low + 1.0
    mode = "log" if logarithmic else "linear"
    plot = PyQtGraphExperimentalPlot()
    first = next(scan for scan in raw.ranges if scan.point_count)
    plot.begin_frame(float(np.nanmax(chi)) if chi.size else 90.0,
                     f"{raw.path.name}\n2θ = {first.two_theta:g}°, θ = {first.theta:g}°")
    colours = intensity_colours(plot.background_colour())
    radius_edges = np.clip(centres_to_edges(chi, single_width=1.0), 0.0, None)
    for row in range(chi.size):
        for phi_part, values in split_continuous_segments(phi, intensity[row]):
            # The limits are the data range, so the minimum takes the first
            # colour of the scale; only zero counts on a log scale fall below.
            cells = normalised_intensity(values, low, high, mode)
            plot.add_cells(centres_to_edges(phi_part), radius_edges[row:row + 2],
                           cells, colours)
    scale = (localised("logarithmic", "logarithmique", "логарифмическая") if logarithmic
             else localised("linear", "linéaire", "линейная"))
    plot.set_colour_scale(low, high, localised(
        f"Intensity, counts ({scale})", f"Intensité, coups ({scale})",
        f"Интенсивность, отсчёты ({scale})"))
    return plot


def raw_plot_widget(raw: BrukerRawFile, range_index: int | None = None, channel: int = 0,
                    logarithmic: bool = False) -> QWidget:
    """The scan or, for a pole figure without ``range_index``, the pole figure."""
    _application()
    if raw.is_pole_figure and range_index is None:
        widget = _pole_plot(raw, channel, logarithmic)
    else:
        widget = _scan_plot(raw, range_index, channel, logarithmic)
    widget.resize(*PLOT_SIZE)
    widget.setWindowTitle(raw.path.name)
    return widget


def save_raw_plot(raw: BrukerRawFile, output: str | Path, range_index: int | None = None,
                  channel: int = 0, logarithmic: bool = False) -> None:
    """Write the plot to PNG, SVG or PDF without showing a window."""
    if QApplication.instance() is None and "QT_QPA_PLATFORM" not in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    application = _application()
    from .plot_export import write_plot

    widget = raw_plot_widget(raw, range_index, channel, logarithmic)
    # Laid out and painted, but never put on screen.
    widget.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    widget.show()
    application.processEvents()
    try:
        write_plot(widget, output)
    finally:
        widget.close()
        widget.deleteLater()
        application.processEvents()


def show_raw_plot(raw: BrukerRawFile, range_index: int | None = None, channel: int = 0,
                  logarithmic: bool = False) -> None:
    """Show the plot in a window until it is closed."""
    application = _application()
    widget = raw_plot_widget(raw, range_index, channel, logarithmic)
    widget.show()
    application.exec()


__all__ = ["raw_plot_widget", "save_raw_plot", "show_raw_plot"]
