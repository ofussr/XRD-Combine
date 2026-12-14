"""Plot rendering, limits, navigation, cursor and click handling."""

from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QLineEdit, QMessageBox, QScrollBar
from ...localization import localised, tr
from ...models.data_errors import XRDDataError
from ...models.diffraction import ReflectionRow
from ...models.phase_scan import ScanReflectionRow
from ...models.viewer import (
    PlotItem,
    ViewerViewport,
    axis_has_degree_units,
    axis_key,
    intensity_limits,
    is_two_theta,
    resolve_limits,
    scrolled_limits,
    scrollbar_window,
    transformed_intensity,
    two_theta_to_d,
)
from ...services.diffraction import d_spacing_from_two_theta
from .common import DEFAULT_PHASE_LIMITS, SCROLL_RESOLUTION, _axis_label


class ViewerPlottingMixin:
    """Plot rendering, limits, navigation, cursor and click handling.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def _connect_plot_events(self) -> None:
        plot = self.pyqtgraph_plot
        plot.plot_clicked.connect(self._pyqtgraph_plot_clicked)
        plot.cursor_moved.connect(self._pyqtgraph_cursor_moved)
        plot.peak_region_selected.connect(self._pyqtgraph_peak_region)
        plot.manual_peak_drawn.connect(self._pyqtgraph_peak_region)
        plot.range_changed.connect(self._pyqtgraph_range_changed)
        plot.reset_requested.connect(self.reset_limits)
        plot.settings_changed.connect(lambda: self._draw(preserve_view=True))
        plot.palette_changed.connect(self._pyqtgraph_palette_changed)

    def _show_cursor_position(self, source, x, y):
        if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
            self.cursor_position.clear()
            return
        scans = self.viewer_state.visible_scans()
        label = self._phase_axis_label() if source == "phase" or not scans else self._viewer_x_label(
            [(item,None,None) for item in scans])
        name,separator,unit = label.partition(',')
        if source == "scan":
            mode = self.viewer_state.plot.intensity_scale
            if mode == "sqrt":
                y = max(0.,y)*max(0.,y)
            elif mode == "square":
                y = math.sqrt(max(0.,y))
        if not math.isfinite(y):
            self.cursor_position.clear()
            return
        self.cursor_position.setText(f"{name.strip()} = {x:.5f}{unit.strip() if separator else ''}; Y = {y:.6g}")

    def _pyqtgraph_cursor_moved(self, source, x, y):
        if y is not None and source == "scan":
            try:
                y = self.pyqtgraph_plot.view_to_data_y(y)
            except OverflowError:
                y = None
        self._show_cursor_position(source,x,y)

    def _position_peak_preview_bar(self) -> None:
        if not hasattr(self, "peak_preview_bar"):
            return
        bar = self.peak_preview_bar
        size = bar.layout().sizeHint()
        bar.resize(min(size.width(), max(120, self.plot_stack.width() - 24)), size.height())
        bar.move(max(8, self.plot_stack.width() - bar.width() - 12), 12)
        bar.raise_()

    def _active_scan_limits(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        return self.pyqtgraph_plot.scan_limits()

    def _active_phase_limits(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        return self.pyqtgraph_plot.phase_limits()

    def _phase_plot_visible(self) -> bool:
        return self.pyqtgraph_plot.phase_visible

    def _set_phase_x_limits(self, limits: tuple[float, float]) -> None:
        if not all(np.isfinite(limits)) or limits[0] >= limits[1]:
            return
        _old_x, old_y = self.pyqtgraph_plot.phase_limits()
        self.pyqtgraph_plot.set_phase_range(limits, old_y)

    def _pyqtgraph_range_changed(self, source: str) -> None:
        if self._drawing:
            return
        if (
            self.viewer_state.plot.axes_linked
            and self.pyqtgraph_plot.phase_visible
            and not self._syncing_x_limits
        ):
            self._syncing_x_limits = True
            try:
                if source == "scan":
                    scan_x, _scan_y = self.pyqtgraph_plot.scan_limits()
                    _phase_x, phase_y = self.pyqtgraph_plot.phase_limits()
                    self.pyqtgraph_plot.set_phase_range(scan_x, phase_y)
                else:
                    phase_x, _phase_y = self.pyqtgraph_plot.phase_limits()
                    _scan_x, scan_y = self.pyqtgraph_plot.scan_limits()
                    self.pyqtgraph_plot.set_scan_range(phase_x, scan_y)
            finally:
                self._syncing_x_limits = False
        self._update_navigation_scrollbars()

    def _pyqtgraph_palette_changed(self) -> None:
        self._draw(preserve_view=True)

    @staticmethod
    def _optional_number(edit: QLineEdit) -> float | None:
        value = edit.text().strip().replace(",", ".")
        return None if not value else float(value)

    def apply_limits(self) -> None:
        try:
            x_minimum = self._optional_number(self.x_min_edit)
            x_maximum = self._optional_number(self.x_max_edit)
            y_minimum = self._optional_number(self.y_min_edit)
            y_maximum = self._optional_number(self.y_max_edit)
        except (TypeError, ValueError, ArithmeticError):
            QMessageBox.warning(
                self,
                tr("text.plot_limits"),
                tr("qt.viewer_limits_numeric"),
            )
            return
        try:
            x_limits = resolve_limits(
                self.viewer_state.plot.navigation_x_bounds,
                x_minimum,
                x_maximum,
            )
            y_bounds = self.viewer_state.plot.navigation_y_bounds
            physical_nonlinear_limits = (
                self.viewer_state.plot.intensity_scale in {"sqrt", "square"})
            if physical_nonlinear_limits:
                y_bounds = self.pyqtgraph_plot.physical_y_limits(y_bounds)
            y_limits = resolve_limits(
                y_bounds,
                y_minimum,
                y_maximum,
            )
        except XRDDataError:
            QMessageBox.warning(
                self,
                tr("text.plot_limits"),
                tr("text.the_lower_limit_must_be_below_the_upper_limit"),
            )
            return
        if self.viewer_state.plot.intensity_scale == "log" and y_limits[0] <= 0:
            QMessageBox.warning(
                self,
                tr("text.plot_limits"),
                tr("text.the_lower_limit_must_be_positive_for_a_logarithmic_scale"),
            )
            return
        if physical_nonlinear_limits and y_limits[0] < 0:
            QMessageBox.warning(
                self,
                tr("text.plot_limits"),
                tr("qt.plot_settings_invalid"),
            )
            return
        if physical_nonlinear_limits:
            y_limits = self.pyqtgraph_plot.display_y_limits(y_limits)
        self.viewer_state.plot.manual_limits = (x_minimum, x_maximum, y_minimum, y_maximum)
        self._set_limits(x_limits, y_limits)

    def reset_limits(self) -> None:
        self.viewer_state.plot.manual_limits = (None,) * 4
        for edit in (self.x_min_edit, self.x_max_edit, self.y_min_edit, self.y_max_edit):
            edit.clear()
        self._draw(preserve_view=False)

    def _visible_plot_arrays(self) -> list[tuple[PlotItem, np.ndarray, np.ndarray]]:
        mode = self.viewer_state.plot.intensity_scale
        offset = self.viewer_state.plot.vertical_offset
        result = []
        for index, item in enumerate(self.viewer_state.visible_scans()):
            x_values, physical_y = item.display_arrays()
            x_values = self._display_x_values(item, x_values)
            plotted_y = transformed_intensity(physical_y, mode)
            if offset:
                plotted_y = plotted_y + index * offset
            result.append((item, x_values, plotted_y))
        return result

    def _display_x_values(
        self,
        item: PlotItem,
        values: np.ndarray,
    ) -> np.ndarray:
        if (
            self.viewer_state.plot.x_display_mode == "d"
            and item.scan is not None
            and is_two_theta(item.scan.axis_name)
        ):
            return two_theta_to_d(
                values,
                self.viewer_state.plot.display_wavelength,
            )
        return np.asarray(values, dtype=float)

    @staticmethod
    def _finite_x_limits(parts: list[np.ndarray]) -> tuple[float, float] | None:
        finite_parts = [part[np.isfinite(part)] for part in parts]
        finite_parts = [part for part in finite_parts if part.size]
        if not finite_parts:
            return None
        merged = np.concatenate(finite_parts)
        low, high = float(np.min(merged)), float(np.max(merged))
        if math.isclose(low, high, rel_tol=0.0, abs_tol=1.0e-15):
            padding = max(abs(low) * 0.01, 1.0e-6)
            return low - padding, high + padding
        return low, high

    def _viewer_x_label(
        self,
        arrays: list[tuple[PlotItem, np.ndarray, np.ndarray]],
    ) -> str:
        if self.viewer_state.plot.x_display_mode == "d":
            return "d, Å"
        visible_axes = {
            item.scan.axis_name
            for item, _x, _y in arrays
            if item.scan is not None
        }
        label = (
            _axis_label(next(iter(visible_axes)))
            if len(visible_axes) == 1
            else tr("text.scan_coordinate")
        )
        if len(visible_axes) == 1 and axis_has_degree_units(next(iter(visible_axes))):
            label += ", °"
        return label

    def _phase_axis_label(self) -> str:
        if self.phase_scan_controls.mode != "powder":
            return {"phi": "φ, °", "chi": "χ, °", "omega": "ω, °",
                    "two_theta": "2θ, °"}[self.phase_scan_controls.axis]
        return (
            "d, Å"
            if self.viewer_state.plot.x_display_mode == "d"
            else "2θ, °"
        )

    def _draw_pyqtgraph(
        self,
        *,
        preserve_view: bool,
        preserve_y: bool = True,
    ) -> None:
        plot = self.pyqtgraph_plot
        if plot is None or self._drawing:
            return
        self._drawing = True
        self.cursor_position.clear()
        old_x, old_y = plot.scan_limits()
        old_phase_x, _old_phase_y = plot.phase_limits()
        phase_was_visible = plot.phase_visible
        had_data = self._has_drawn_data
        mode = self.viewer_state.plot.intensity_scale
        arrays = self._visible_plot_arrays()
        scans = [item for item, _x, _y in arrays]
        self._update_phase_controls()
        self._desired_row_keys.clear()
        self._phase_row_error = ""
        phases = self._phase_plot_items()
        overlay_compatible = self._phase_overlay_compatible()
        self.viewer_state.plot.axes_linked = bool(scans) and overlay_compatible
        if (
            phases
            and not overlay_compatible
            and self.viewer_state.plot.phase_layout == "overlay"
        ):
            self.viewer_state.plot.phase_layout = "separate"
            self.phase_layout_combo.blockSignals(True)
            index = self.phase_layout_combo.findData("separate")
            if index >= 0:
                self.phase_layout_combo.setCurrentIndex(index)
            self.phase_layout_combo.blockSignals(False)
        separate = bool(phases) and self.viewer_state.plot.phase_layout == "separate"
        try:
            plot.begin_frame(
                scale_mode=mode,
                x_label=self._viewer_x_label(arrays),
                y_label=tr("qt.viewer_intensity"),
                separate=separate,
                phase_height_percent=self.viewer_state.plot.phase_height_percent,
                phase_x_label=self._phase_axis_label(),
            )
            legend_entries = []
            analysis_theme = plot.theme == "peak_analysis"
            dark = plot.palette().color(QPalette.ColorRole.Base).lightness() < 128
            data_colour, bg_colour, fit_colour = (
                ("#a9b5c3", "#5ed7ad", "#84baff") if dark else
                ("#6f8399", "#087c61", "#245eaa")
            ) if analysis_theme else (None, "#c05a28", "#8e44ad")
            primary_colours = ("#dd823f", "#9d71c1", "#25a494", "#bf9a2e", "#cc577a") if analysis_theme else ()
            shade_sample = fit_sample = background_sample = step_sample = None
            line_style = Qt.PenStyle.SolidLine if analysis_theme else Qt.PenStyle.DashLine
            for curve_index, (item, x_values, plotted_y) in enumerate(arrays):
                curve = plot.add_scan_curve(
                    x_values,
                    plotted_y,
                    data_colour if data_colour is not None and len(arrays) == 1 else item.colour,
                    item.name,
                )
                legend_entries.append((curve, item.name))
                if analysis_theme:
                    curve.setZValue(1.)
                for shade_x, shade_low, shade_high, colour, refined in self._peak_shades(
                        item, curve_index, primary_colours=primary_colours):
                    plot.add_peak_shade(shade_x, shade_low, shade_high, colour,
                                        opacity=67 if analysis_theme else 23)
                    if analysis_theme and shade_sample is None:
                        shade_sample = plot.shade_legend_sample(colour, 67)
                    if not refined:
                        plot.add_scan_curve(shade_x, shade_high, colour, "",
                                            line_width=1.3, line_style=Qt.PenStyle.DashLine)
                smoothed = self._smoothed_curve(item, curve_index)
                if smoothed is not None:
                    smooth_curve = plot.add_scan_curve(
                        *smoothed, "#16a085",
                        localised("Smoothed", "Lissé", "Сглаженная"), line_width=1.6)
                    smooth_curve.setZValue(1.5)
                peak_sum = self._peak_sum_curve(item, curve_index)
                if peak_sum is not None:
                    fit_sample = plot.add_scan_curve(
                        *peak_sum, fit_colour,
                        localised("Fit + background", "Ajustement + fond",
                                  "Подгонка + фон"),
                        line_width=1.8,
                        line_style=line_style,
                    )
                    if analysis_theme:
                        fit_sample.setZValue(2.)
                background_curve = self._background_curve(item, curve_index)
                if background_curve is not None:
                    background_sample = plot.add_scan_curve(
                        *background_curve, bg_colour, "Background",
                        line_width=1.8 if analysis_theme else 1.4,
                        line_style=line_style,
                        alpha=1.0 if analysis_theme else .85)
                    if analysis_theme:
                        background_sample.setZValue(2.)
                    else:
                        plot.add_scan_curve(*self._background_curve(item, curve_index, anchors=True),
                                            "#c05a28", "Background anchors", symbols=True)
                for position, preview in self._step_markers(item):
                    marker_colour = "#7f93a5" if analysis_theme else "#c05a28"
                    line = plot.add_scan_marker(position, "#7570b3" if preview else marker_colour)
                    if analysis_theme and step_sample is None:
                        step_sample = plot.line_legend_sample(line.pen)
            if analysis_theme:
                legend_entries.extend(
                    (sample, label) for sample, label in (
                        (background_sample, localised("Background", "Fond", "Фон")),
                        (fit_sample, localised("Fit + background", "Ajustement + fond", "Подгонка + фон")),
                        (shade_sample, localised("Peak contributions", "Contributions des pics", "Вклады пиков")),
                        (step_sample, localised("Background step", "Saut de fond", "Ступенька фона")),
                    ) if sample is not None
                )
            if arrays:
                self.viewer_state.plot.navigation_x_bounds = self._finite_x_limits(
                    [x_values for _item, x_values, _y in arrays]
                ) or (0.0, 1.0)
                self.viewer_state.plot.navigation_y_bounds = intensity_limits(
                    [values for _item, _x, values in arrays],
                    logarithmic=mode == "log",
                )
                plot.add_legend(legend_entries)
            else:
                self.viewer_state.plot.navigation_x_bounds = (0.0, 1.0)
                self.viewer_state.plot.navigation_y_bounds = (
                    (1.0, 10.0) if mode == "log" else (0.0, 1.0)
                )

            phase_limits = self._phase_limits(scans) if phases else DEFAULT_PHASE_LIMITS
            if phases and not arrays:
                self.viewer_state.plot.navigation_x_bounds = phase_limits
            self.viewer_state.plot.overlay_phase_top = 0.0
            phase_error = ""
            if phases:
                try:
                    if separate:
                        self._draw_pyqtgraph_separate_phases(phases, phase_limits)
                    else:
                        self._draw_pyqtgraph_overlay_phases(phases, phase_limits)
                except (OSError, ValueError, XRDDataError) as exc:
                    phase_error = str(exc)

            self.status.setText(
                phase_error or self._status_text(len(arrays), len(phases))
            )
            self._has_drawn_data = bool(arrays or phases)

            x_limits = self.viewer_state.plot.navigation_x_bounds
            y_limits = self.viewer_state.plot.navigation_y_bounds
            scan_has_content = bool(arrays or (phases and not separate))
            if preserve_view and had_data and scan_has_content:
                previous_x = (
                    old_phase_x
                    if phase_was_visible and not arrays and not separate
                    else old_x
                )
                if all(np.isfinite(previous_x)) and previous_x[0] < previous_x[1]:
                    x_limits = previous_x
                if (
                    arrays
                    and preserve_y
                    and all(np.isfinite(old_y))
                    and old_y[0] < old_y[1]
                ):
                    if mode != "log" or old_y[0] > 0:
                        y_limits = old_y

            plot.set_axes_linked(self.viewer_state.plot.axes_linked)
            plot.set_scan_range(x_limits, y_limits)
            if separate:
                phase_x = phase_limits
                if self.viewer_state.plot.axes_linked:
                    phase_x = x_limits
                elif preserve_view and had_data:
                    previous_phase_x = old_phase_x if phase_was_visible else old_x
                    if (
                        all(np.isfinite(previous_phase_x))
                        and previous_phase_x[0] < previous_phase_x[1]
                    ):
                        phase_x = previous_phase_x
                plot.set_phase_range(
                    phase_x,
                    (-0.1, len(phases) + 0.05),
                )
            if not arrays and not phases:
                plot.show_placeholder(
                    self._status_text(0, 0),
                    x_limits,
                    y_limits,
                )
            self._update_phase_controls()
            self._refresh_selection_info()
            self._update_navigation_scrollbars()
        finally:
            self._drawing = False
            if self._pending_peak_fit is not None:
                self._show_pending_peak_fit()
            elif self._full_peak_review is not None:
                self._show_full_peak_preview()

    def _status_text(self, scan_count: int, phase_count: int) -> str:
        if any(self._desired_row_keys.get(uid) == key and not self._pending_row_events[(uid, key)].is_set()
               for uid, key in self._pending_row_jobs):
            return localised(
                "Calculating phase reflections…",
                "Calcul des réflexions de phase…",
                "Расчёт отражений фазы…",
            )
        if self._phase_row_error:
            return self._phase_row_error
        if scan_count or phase_count:
            return tr(
                "qt.viewer_visible_objects",
                scans=scan_count,
                phases=phase_count,
            )
        return (
            tr("qt.viewer_no_visible_measurements")
            if self.items
            else tr("qt.viewer_no_measurements")
        )

    def _draw(self, *, preserve_view: bool, preserve_y: bool = True) -> None:
        self._draw_pyqtgraph(preserve_view=preserve_view, preserve_y=preserve_y)
        self._refresh_peak_table()

    def _set_limits(
        self,
        x_limits: tuple[float, float],
        y_limits: tuple[float, float],
    ) -> None:
        self._drawing = True
        try:
            self.pyqtgraph_plot.set_scan_range(x_limits, y_limits)
            if self.viewer_state.plot.axes_linked and self.pyqtgraph_plot.phase_visible:
                _phase_x, phase_y = self.pyqtgraph_plot.phase_limits()
                self.pyqtgraph_plot.set_phase_range(x_limits, phase_y)
            self._update_navigation_scrollbars()
        finally:
            self._drawing = False

    def _active_x_navigation_limits(self) -> tuple[float, float]:
        if self.pyqtgraph_plot.phase_visible and not self.viewer_state.visible_scans():
            return self.pyqtgraph_plot.phase_limits()[0]
        return self.pyqtgraph_plot.scan_limits()[0]

    def _configure_scrollbar(
        self,
        scrollbar: QScrollBar,
        bounds: tuple[float, float],
        current: tuple[float, float],
        *,
        vertical: bool,
    ) -> None:
        first, last, movable = scrollbar_window(bounds, current, vertical=vertical)
        scrollbar.blockSignals(True)
        if not movable:
            scrollbar.setRange(0, 0)
            scrollbar.setPageStep(SCROLL_RESOLUTION)
            scrollbar.setValue(0)
            scrollbar.setEnabled(False)
        else:
            size = last - first
            maximum = max(1, round((1.0 - size) * SCROLL_RESOLUTION))
            scrollbar.setRange(0, maximum)
            scrollbar.setPageStep(max(1, round(size * SCROLL_RESOLUTION)))
            scrollbar.setSingleStep(max(1, round(0.02 * SCROLL_RESOLUTION)))
            scrollbar.setValue(round(first * SCROLL_RESOLUTION))
            scrollbar.setEnabled(True)
        scrollbar.blockSignals(False)

    def _record_viewport(self) -> None:
        if self._restoring_state or not self._has_drawn_data:
            return
        try:
            self.viewer_state.plot.viewport = ViewerViewport(*self._active_scan_limits())
            if self._phase_plot_visible():
                self.viewer_state.plot.phase_viewport = ViewerViewport(*self._active_phase_limits())
        except ValueError:
            return

    def _update_navigation_scrollbars(self) -> None:
        if self._syncing_scrollbars or getattr(self, "pyqtgraph_plot", None) is None:
            return
        self._record_viewport()
        self._syncing_scrollbars = True
        try:
            self._configure_scrollbar(
                self.x_scrollbar,
                self.viewer_state.plot.navigation_x_bounds,
                self._active_x_navigation_limits(),
                vertical=False,
            )
            _scan_x, scan_y = self._active_scan_limits()
            self._configure_scrollbar(
                self.y_scrollbar,
                self.viewer_state.plot.navigation_y_bounds,
                scan_y,
                vertical=True,
            )
        finally:
            self._syncing_scrollbars = False

    def _scrollbar_changed(self, dimension: str, value: int) -> None:
        if self._syncing_scrollbars or self._drawing:
            return
        bounds = self.viewer_state.plot.navigation_x_bounds if dimension == "x" else self.viewer_state.plot.navigation_y_bounds
        if dimension == "x":
            current = self._active_x_navigation_limits()
        else:
            _scan_x, current = self._active_scan_limits()
        low, high = scrolled_limits(
            bounds,
            current,
            "moveto",
            float(value) / SCROLL_RESOLUTION,
            vertical=dimension == "y",
        )
        self._drawing = True
        try:
            plot = self.pyqtgraph_plot
            if dimension == "x":
                if plot.phase_visible and not self.viewer_state.visible_scans():
                    _phase_x, phase_y = plot.phase_limits()
                    plot.set_phase_range((low, high), phase_y)
                else:
                    _scan_x, scan_y = plot.scan_limits()
                    plot.set_scan_range((low, high), scan_y)
                    if self.viewer_state.plot.axes_linked and plot.phase_visible:
                        _phase_x, phase_y = plot.phase_limits()
                        plot.set_phase_range((low, high), phase_y)
            else:
                scan_x, _scan_y = plot.scan_limits()
                plot.set_scan_range(scan_x, (low, high))
        finally:
            self._drawing = False
        self._update_navigation_scrollbars()

    def _pyqtgraph_plot_clicked(self, source: str, x_value: float, y_value: float) -> None:
        plot = self.pyqtgraph_plot
        if source == "phase":
            self._select_nearest_phase_reflection_pyqtgraph(
                x_value,
                y_value,
                separate=True,
            )
            return
        nearest: tuple[float, PlotItem, int] | None = None
        mode = self.viewer_state.plot.intensity_scale
        offset = self.viewer_state.plot.vertical_offset
        for curve_index, item in enumerate(self.viewer_state.visible_scans()):
            x_values, physical_y = item.display_arrays()
            x_values = self._display_x_values(item, x_values)
            plotted_y = transformed_intensity(physical_y, mode) + curve_index * offset
            finite_x = np.flatnonzero(np.isfinite(x_values))
            if not finite_x.size:
                continue
            insertion = int(
                finite_x[np.argmin(np.abs(x_values[finite_x] - x_value))]
            )
            for index in range(max(0, insertion - 2), min(len(x_values), insertion + 3)):
                candidate_y = plot.data_to_view_y(float(plotted_y[index]))
                if not math.isfinite(candidate_y):
                    continue
                distance = plot.scan_distance(
                    (float(x_values[index]), candidate_y),
                    (x_value, y_value),
                )
                if nearest is None or distance < nearest[0]:
                    nearest = (distance, item, index)
        phase_nearest = None
        if (
            self.viewer_state.visible_phases()
            and self.viewer_state.plot.phase_layout == "overlay"
        ):
            phase_nearest = self._nearest_phase_reflection_pyqtgraph(
                x_value,
                plot.scan_fraction_y(y_value),
                separate=False,
            )
        if phase_nearest is not None and (
            nearest is None or phase_nearest[0] < nearest[0]
        ):
            _distance, item, row = phase_nearest
            self._selected_point = (item.uid, "phase", row)
            self._refresh_selection_info()
            return
        if nearest is None:
            return
        _distance, item, index = nearest
        self._selected_point = (item.uid, "scan", index)
        self._refresh_selection_info()

    def _d_suffix(self, item: PlotItem, x_value: float) -> str:
        if item.scan is None or axis_key(item.scan.axis_name) not in {"2theta", "twotheta", "2θ"}:
            return ""
        values = []
        for name, wavelength, _weight in self.radiation_settings.lines():
            spacing = d_spacing_from_two_theta(x_value, wavelength)
            if spacing is not None:
                values.append((name, spacing))
        if len(values) == 1:
            return tr("viewer.scan_d_single", value=f"{values[0][1]:.5f}")
        if values:
            rendered = "; ".join(f"{name} = {spacing:.5f} Å" for name, spacing in values)
            return tr("viewer.scan_d_multiple", values=rendered)
        return ""

    def _refresh_selection_info(self) -> None:
        if not hasattr(self, "selection_info"):
            return
        selection = self._selected_point
        item = self.items.get(selection[0]) if selection else None
        if item is None or not item.visible or selection is None:
            self._selected_point = None
            self.selection_info.setText(tr("text.select_a_point_or_reflection_on_the_plot"))
            return
        kind = selection[1]
        if kind == "phase":
            row = selection[2]
            if item.structure is None or not isinstance(row, ReflectionRow):
                self._selected_point = None
                self.selection_info.setText(
                    tr("text.select_a_point_or_reflection_on_the_plot")
                )
                return
            intensity = "—" if row.intensity is None else f"{row.intensity:.2f}%"
            self.selection_info.setText(
                tr(
                    "qt.viewer_phase_selection",
                    name=item.name,
                    hkl=self._full_hkl(row),
                    d=f"{row.d:.5f}",
                    two_theta=f"{row.two_theta:.5f}",
                    intensity=intensity,
                )
                + (f"; {self._phase_axis_label().split(',')[0]} = {row.coordinate:.5f}°"
                   if isinstance(row, ScanReflectionRow) else "")
            )
            return
        if kind != "scan" or item.scan is None:
            self._selected_point = None
            self.selection_info.setText(tr("text.select_a_point_or_reflection_on_the_plot"))
            return
        index = int(selection[2])
        x_values, physical_y = item.display_arrays()
        if not 0 <= index < len(x_values):
            self._selected_point = None
            self.selection_info.setText(tr("text.select_a_point_or_reflection_on_the_plot"))
            return
        label = _axis_label(item.scan.axis_name)
        unit = "°" if axis_has_degree_units(item.scan.axis_name) else ""
        displayed_x = self._display_x_values(item, x_values)
        value = displayed_x[index]
        d_suffix = self._d_suffix(item, float(x_values[index]))
        if self.viewer_state.plot.x_display_mode == "d":
            label = "d"
            unit = "Å"
            d_suffix = localised(
                f"; 2θ = {x_values[index]:.5f}°",
                f" ; 2θ = {x_values[index]:.5f}°",
                f"; 2θ = {x_values[index]:.5f}°",
            )
        self.selection_info.setText(
            tr(
                "viewer.scan_selection",
                name=item.name,
                axis=label,
                value=f"{value:.5f}",
                unit=unit,
                d_suffix=d_suffix,
                intensity=f"{physical_y[index]:.6g}",
            )
        )
