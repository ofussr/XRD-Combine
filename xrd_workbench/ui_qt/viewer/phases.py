"""Calculated phase reflections, phase controls and phase drawing."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
import numpy as np
from ...localization import localised, tr
from ...models.data_errors import XRDDataError
from ...io.reflections import read_scattering_factors, scattering_factor_path
from ...models.diffraction import ReflectionRow
from ...models.phase_scan import ScanReflectionRow, angular_axis
from ...services.phase_scan import calculate_scan_reflections, scan_profile, shift_phi_reflections
from ...models.viewer import (
    PlotItem,
    d_to_two_theta,
    is_two_theta,
    overlay_phase_geometry,
    two_theta_to_d,
)
from ...services.diffraction import calculate_reflections, gaussian_powder_profile
from .common import DEFAULT_PHASE_LIMITS
from .workers import _PhaseReflectionTask


class ViewerPhasesMixin:
    """Calculated phase reflections, phase controls and phase drawing.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def _phase_layout_changed(self, _index: int) -> None:
        code = self.phase_layout_combo.currentData()
        if not code:
            return
        if code == "overlay" and not self._phase_overlay_compatible():
            code = "separate"
            self.phase_layout_combo.blockSignals(True)
            self.phase_layout_combo.setCurrentIndex(
                self.phase_layout_combo.findData("separate")
            )
            self.phase_layout_combo.blockSignals(False)
            self.status.setText(
                localised("Phase and measurement axes must match for overlay.",
                          "Les axes de phase et de mesure doivent correspondre.",
                          "Для наложения оси фазы и измерения должны совпадать.")
            )
        self.viewer_state.plot.phase_layout = str(code)
        self._update_phase_controls()
        self._draw(preserve_view=True)

    def _phase_style_changed(self, _index: int) -> None:
        code = self.phase_style_combo.currentData()
        if code:
            self.viewer_state.plot.phase_style = str(code)
            self._draw(preserve_view=True)

    def _phase_height_changed(self, value: int) -> None:
        height = self.viewer_state.plot.set_phase_height(float(value))
        self.phase_height_value.setText(f"{height:.0f}%")
        self._draw(preserve_view=True)

    def _overlay_arrangement_changed(self, checked: bool) -> None:
        self.viewer_state.plot.overlay_single_line = bool(checked)
        self._update_phase_controls()
        self._draw(preserve_view=True)

    def _overlay_height_changed(self, value: int) -> None:
        height = self.viewer_state.plot.set_overlay_height(float(value))
        self.overlay_height_value.setText(f"{height:.0f}%")
        self._draw(preserve_view=True)

    def _radiation_changed(self) -> None:
        self._profile_buttons(self._selected_item())
        if self._selected_point and self._selected_point[1] == "phase":
            self._selected_point = None
        self._row_cache.clear()
        self._populate_display_wavelengths()
        self._draw(preserve_view=True)
        self._refresh_selection_info()

    def _phase_geometry_changed(self) -> None:
        self._selected_point = None
        self._phase_row_error = ""
        self._phase_row_errors.clear()
        self._row_cache.clear()
        for cancel in self._pending_row_events.values():
            cancel.set()
        self._desired_row_keys.clear()
        self._update_x_display_controls()
        self._draw(preserve_view=False)

    def _phase_phi_shift_changed(self, _uid) -> None:
        if self.phase_scan_controls.mode == "phi":
            self._selected_point = None
            self._draw(preserve_view=True)
        else:
            self._phase_geometry_changed()

    def _phase_overlay_compatible(self) -> bool:
        axis = self.phase_scan_controls.axis
        return all(angular_axis(item.scan.axis_name) == axis
                   for item in self.viewer_state.visible_scans())

    def _phase_plot_items(self) -> list[PlotItem]:
        if any(angular_axis(item.scan.axis_name) is None
               for item in self.viewer_state.visible_scans()):
            return []
        return self.viewer_state.visible_phases()

    def close_phase_calculations(self) -> None:
        self.close_analysis()
        self._phase_calculations_closed = True
        for cancel in self._pending_row_events.values():
            cancel.set()
        self._phase_thread_pool.clear()
        self._desired_row_keys.clear()

    def _update_phase_controls(self, *, prefer_selected=False) -> None:
        if not hasattr(self, "phase_section"):
            return
        has_phases = any(item.is_phase for item in self.items.values())
        self.phase_section.setVisible(has_phases)
        self.phase_scan_controls.sync(
            self.viewer_state.visible_scans(), self.viewer_state.visible_phases(),
            self._selected_uid() if prefer_selected else None,
        )
        available = bool(self._phase_plot_items())
        active_uids = {item.uid for item in self._phase_plot_items()}
        for (uid, _key), event in self._pending_row_events.items():
            if uid not in active_uids:
                event.set()
        unsupported = [item.scan.axis_name for item in self.viewer_state.visible_scans()
                       if angular_axis(item.scan.axis_name) is None]
        self.phase_scan_controls.setEnabled(not unsupported)
        self.phase_scan_controls.message.setText(localised(
            "Phase reflections are unavailable for scan axes: ",
            "Les réflexions de phase sont indisponibles pour les axes : ",
            "Расчётные рефлексы недоступны для осей: ") + ', '.join(unsupported)
            if unsupported else self._phase_row_error)
        for widget in (self.phase_layout_combo, self.phase_style_combo, self.fwhm_spin,
                       self.radiation_selector):
            widget.setEnabled(available)
        compatible = self._phase_overlay_compatible()
        if not compatible and self.viewer_state.plot.phase_layout == "overlay":
            self.viewer_state.plot.phase_layout = "separate"
            self.phase_layout_combo.blockSignals(True)
            index = self.phase_layout_combo.findData("separate")
            if index >= 0:
                self.phase_layout_combo.setCurrentIndex(index)
            self.phase_layout_combo.blockSignals(False)
        layout = self.viewer_state.plot.phase_layout
        separate = layout == "separate"
        self.phase_height_slider.setEnabled(separate and available)
        self.overlay_single_check.setEnabled(not separate and available)
        self.overlay_height_slider.setEnabled(
            available and not separate and self.viewer_state.plot.overlay_single_line
        )
        self.phase_height_value.setText(
            f"{self.viewer_state.plot.phase_height_percent:.0f}%"
        )
        self.overlay_height_value.setText(
            f"{self.viewer_state.plot.overlay_height_percent:.0f}%"
        )
        self._update_x_display_controls()

    def _phase_limits(self, scans: list[PlotItem]) -> tuple[float, float]:
        if self.phase_scan_controls.mode != "powder":
            reference = self.viewer_state.phase_scan.reference_uid
            matching = [item for item in scans
                        if angular_axis(item.scan.axis_name) == self.phase_scan_controls.axis]
            selected = [item for item in matching if item.uid == reference]
            parts = [item.display_arrays()[0] for item in (selected or matching)]
            limits = self._finite_x_limits(parts)
            if limits is not None:
                return limits
            return {"phi": (0.0, 360.0), "chi": (-90.0, 90.0),
                    "omega": (0.0, 90.0)}.get(self.phase_scan_controls.axis, DEFAULT_PHASE_LIMITS)
        if scans and all(
            item.scan is not None and is_two_theta(item.scan.axis_name)
            for item in scans
        ):
            parts = []
            for item in scans:
                x_values, _physical_y = item.display_arrays()
                parts.append(self._display_x_values(item, x_values))
            limits = self._finite_x_limits(parts)
            if limits is not None:
                return limits
        if self.viewer_state.plot.x_display_mode == "d":
            converted = two_theta_to_d(
                np.asarray(DEFAULT_PHASE_LIMITS, dtype=float),
                self.viewer_state.plot.display_wavelength,
            )
            return tuple(sorted(map(float, converted)))
        return DEFAULT_PHASE_LIMITS

    def _phase_request(
        self,
        limits: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple, tuple]:
        if self.viewer_state.plot.x_display_mode == "d":
            wavelength = float(self.viewer_state.plot.display_wavelength)
            converted = d_to_two_theta(np.asarray(limits, dtype=float), wavelength)
            if not np.all(np.isfinite(converted)):
                raise XRDDataError("viewer_d_limits")
            angular_limits = tuple(sorted(map(float, converted)))
            radiations = (("Display", wavelength, 1.0),)
            key = ("d", *angular_limits, radiations, self.anomalous_setting.enabled)
            return angular_limits, radiations, key
        angular_limits = tuple(sorted(map(float, limits)))
        radiations = tuple(self.radiation_settings.lines())
        key = ("angle", *angular_limits, radiations, self.anomalous_setting.enabled)
        return angular_limits, radiations, key

    def _phase_x(self, row: ReflectionRow) -> float:
        if isinstance(row, ScanReflectionRow):
            return float(row.coordinate)
        return (
            float(row.d)
            if self.viewer_state.plot.x_display_mode == "d"
            else float(row.two_theta)
        )

    def _ensure_factors(self):
        if self._factors is None:
            self._factors = read_scattering_factors(scattering_factor_path())
        return self._factors

    def _phase_display_request(self, item, limits):
        if self.phase_scan_controls.mode == "powder":
            bounds, radiations, key = self._phase_request(limits)
            return bounds, radiations, (*key, id(item.structure)), None, None, None
        geometry = self.phase_scan_controls.geometry()
        orientation = self.phase_scan_controls.orientation(item.uid)
        document = self.store.documents.get(item.uid)
        crystal = getattr(getattr(document, "payload", None), "crystal", None)
        if crystal is None:
            raise ValueError(localised("No crystal geometry is available for this phase.",
                                       "La géométrie cristalline de cette phase est indisponible.",
                                       "Для этой фазы недоступна геометрия кристалла."))
        bounds = tuple(sorted(map(float, limits)))
        if geometry.mode == "phi":
            bounds = (0.0,360.0)
            orientation = replace(orientation,phi_zero=0.0)
        radiations = tuple(self.radiation_settings.lines())
        key = ("oriented", bounds, radiations, geometry, orientation,
               id(crystal), id(item.structure))
        return bounds, radiations, key, crystal, geometry, orientation

    def _display_phase_rows(self, item, rows, limits):
        if self.phase_scan_controls.mode == "phi":
            return shift_phi_reflections(rows,self.phase_scan_controls.orientation(item.uid).phi_zero,limits)
        return rows

    def _rows_for(
        self,
        item: PlotItem,
        limits: tuple[float, float],
    ) -> list[ReflectionRow]:
        if item.structure is None:
            return []
        angular_limits, radiations, key, crystal, geometry, orientation = self._phase_display_request(item, limits)
        cached = self._row_cache.get(item.uid)
        if cached is not None and cached[0] == key:
            return self._display_phase_rows(item,cached[1],limits)
        factors = (
            {}
            if bool(getattr(item.structure, "cell_only", False))
            else self._ensure_factors()
        )
        if geometry is not None:
            rows = calculate_scan_reflections(crystal, item.structure, factors, radiations,
                                               geometry, orientation, angular_limits)
        else:
            rows = calculate_reflections(
                item.structure, factors, radiations,
                min_two_theta=max(0.0, float(angular_limits[0])),
                max_two_theta=min(179.9, float(angular_limits[1])), min_intensity=0.1,
                anomalous=self.anomalous_setting.enabled,
            )
        self._row_cache[item.uid] = (key, rows)
        return self._display_phase_rows(item,rows,limits)

    def _rows_for_display(
        self,
        item: PlotItem,
        limits: tuple[float, float],
    ) -> list[ReflectionRow]:
        """Return cached rows and start a non-blocking first calculation."""

        if item.structure is None:
            return []
        try:
            angular_limits, radiations, key, crystal, geometry, orientation = self._phase_display_request(item, limits)
        except (ValueError, XRDDataError) as exc:
            self._desired_row_keys.pop(item.uid, None)
            self._phase_row_error = str(exc)
            return []
        self._desired_row_keys[item.uid] = key
        cached = self._row_cache.get(item.uid)
        if cached is not None and cached[0] == key:
            error = self._phase_row_errors.get((item.uid, key), "")
            if error:
                self._phase_row_error = error
            return self._display_phase_rows(item,cached[1],limits)
        job_key = (item.uid, key)
        if job_key not in self._pending_row_jobs:
            for job, event in self._pending_row_events.items():
                if job[0] == item.uid and job != job_key:
                    event.set()
            factors = (
                {}
                if bool(getattr(item.structure, "cell_only", False))
                else self._ensure_factors()
            )
            self._pending_row_jobs.add(job_key)
            cancel_event = Event()
            self._pending_row_events[job_key] = cancel_event
            task = _PhaseReflectionTask(
                item.uid,
                key,
                item.structure,
                factors,
                radiations,
                angular_limits,
                crystal, geometry, orientation, cancel_event,
                anomalous=self.anomalous_setting.enabled,
            )
            task.signals.finished.connect(self._phase_rows_ready)
            if self._deferred_phase_jobs is None:
                self._phase_thread_pool.start(task)
            else:
                self._deferred_phase_jobs.append(task)
        return []

    def start_deferred_phase_jobs(self) -> None:
        tasks, self._deferred_phase_jobs = self._deferred_phase_jobs, None
        for task in tasks or ():
            self._phase_thread_pool.start(task)

    def _phase_rows_ready(self, uid, key, rows, error) -> None:
        self._pending_row_jobs.discard((uid, key))
        event = self._pending_row_events.pop((uid, key), None)
        item = self.items.get(uid)
        if (getattr(self, "_phase_calculations_closed", False)
                or item is None or self._desired_row_keys.get(uid) != key):
            return
        if event is not None and event.is_set():
            self._draw(preserve_view=True)
            return
        self._row_cache[uid] = (key, list(rows))
        self._phase_row_errors[(uid, key)] = "" if error is None else str(error)
        self._phase_row_error = "" if error is None else str(error)
        self._draw(preserve_view=True)

    def _phase_profile(
        self,
        rows: list[ReflectionRow],
        limits: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.phase_scan_controls.mode != "powder":
            return scan_profile(rows, limits, self.viewer_state.plot.profile_fwhm)
        angular_limits, _radiations, _key = self._phase_request(limits)
        minimum, maximum = angular_limits
        count = max(1200, min(100000, int((maximum - minimum) * 30)))
        profile = gaussian_powder_profile(
            rows,
            minimum,
            maximum,
            self.viewer_state.plot.profile_fwhm,
            point_count=count,
            normalize_to=1.0,
            missing_intensity=100.0,
        )
        x_values = np.asarray(profile.x, dtype=float)
        y_values = np.asarray(profile.total, dtype=float)
        if self.viewer_state.plot.x_display_mode == "d":
            x_values = two_theta_to_d(
                x_values,
                self.viewer_state.plot.display_wavelength,
            )
            order = np.argsort(x_values)
            x_values = x_values[order]
            y_values = y_values[order]
        return x_values, y_values

    def _draw_pyqtgraph_overlay_phases(
        self,
        phases: list[PlotItem],
        limits: tuple[float, float],
    ) -> None:
        plot = self.pyqtgraph_plot
        if plot is None:
            return
        bands, occupied_height = overlay_phase_geometry(
            len(phases),
            single_line=self.viewer_state.plot.overlay_single_line,
            height_percent=self.viewer_state.plot.overlay_height_percent,
        )
        span = max(float(limits[1] - limits[0]), 1e-12)
        for index, (item, geometry) in enumerate(zip(phases, bands)):
            rows = self._rows_for_display(item, limits)
            baseline, amplitude = geometry
            profile_allowed = not bool(getattr(item.structure, "cell_only", False))
            if (
                rows
                and self.viewer_state.plot.phase_style == "profile"
                and profile_allowed
            ):
                grid, profile = self._phase_profile(rows, limits)
                plot.add_overlay_profile(
                    grid,
                    baseline,
                    baseline + profile * amplitude,
                    item.colour,
                )
            else:
                positions = np.asarray([self._phase_x(row) for row in rows], dtype=float)
                heights = np.asarray(
                    [
                        amplitude
                        if row.intensity is None
                        else amplitude * (0.18 + 0.82 * row.intensity / 100.0)
                        for row in rows
                    ],
                    dtype=float,
                )
                plot.add_overlay_sticks(
                    positions,
                    np.full(positions.shape, baseline),
                    baseline + heights,
                    item.colour,
                )
            if self.viewer_state.plot.overlay_single_line:
                label_fraction = (index + 0.5) / len(phases)
                label_x = limits[0] + label_fraction * span
                label_y = min(0.99, occupied_height + 0.01)
                anchor = (0.5, 1.0 if occupied_height > 0.9 else 0.0)
            else:
                band_height = amplitude / 0.75
                label_fraction = 0.01
                label_x = limits[0] + label_fraction * span
                label_y = baseline + band_height * 0.9
                anchor = (0.0, 1.0)
            plot.add_overlay_label(
                item.name,
                label_x,
                label_y,
                item.colour,
                anchor=anchor,
                x_fraction=label_fraction,
            )
        self.viewer_state.plot.overlay_phase_top = occupied_height

    def _draw_pyqtgraph_separate_phases(
        self,
        phases: list[PlotItem],
        limits: tuple[float, float],
    ) -> None:
        plot = self.pyqtgraph_plot
        if plot is None:
            return
        label_x = limits[0] + 0.01 * max(limits[1] - limits[0], 1e-12)
        for index, item in enumerate(phases):
            rows = self._rows_for_display(item, limits)
            baseline = float(len(phases) - index - 1)
            profile_allowed = not bool(getattr(item.structure, "cell_only", False))
            if (
                rows
                and self.viewer_state.plot.phase_style == "profile"
                and profile_allowed
            ):
                grid, profile = self._phase_profile(rows, limits)
                plot.add_separate_profile(
                    grid,
                    baseline,
                    baseline + profile * 0.75,
                    item.colour,
                )
            else:
                positions = np.asarray([self._phase_x(row) for row in rows], dtype=float)
                heights = np.asarray(
                    [
                        0.85
                        if row.intensity is None
                        else 0.15 + 0.7 * row.intensity / 100.0
                        for row in rows
                    ],
                    dtype=float,
                )
                plot.add_separate_sticks(
                    positions,
                    np.full(positions.shape, baseline),
                    baseline + heights,
                    item.colour,
                )
            plot.add_separate_label(
                item.name,
                label_x,
                baseline + 0.87,
                item.colour,
            )

    def _select_nearest_phase_reflection_pyqtgraph(
        self,
        x_value: float,
        y_value: float,
        *,
        separate: bool,
    ) -> bool:
        nearest = self._nearest_phase_reflection_pyqtgraph(
            x_value,
            y_value,
            separate=separate,
        )
        if nearest is None:
            return False
        _distance, item, row = nearest
        self._selected_point = (item.uid, "phase", row)
        self._refresh_selection_info()
        return True

    def _nearest_phase_reflection_pyqtgraph(
        self,
        x_value: float,
        y_value: float,
        *,
        separate: bool,
    ) -> tuple[float, PlotItem, ReflectionRow] | None:
        plot = self.pyqtgraph_plot
        phases = self._phase_plot_items()
        if plot is None or not phases:
            return None
        try:
            limits = self._phase_limits(self.viewer_state.visible_scans())
        except (TypeError, ValueError, ArithmeticError):
            return None
        nearest: tuple[float, PlotItem, ReflectionRow] | None = None
        if separate:
            for phase_index, item in enumerate(phases):
                baseline = float(len(phases) - phase_index - 1)
                for row in self._rows_for_display(item, limits):
                    distance = plot.phase_distance(
                        (self._phase_x(row), baseline + 0.45),
                        (x_value, y_value),
                    )
                    if nearest is None or distance < nearest[0]:
                        nearest = (distance, item, row)
        else:
            bands, _occupied = overlay_phase_geometry(
                len(phases),
                single_line=self.viewer_state.plot.overlay_single_line,
                height_percent=self.viewer_state.plot.overlay_height_percent,
            )
            for item, (baseline, amplitude) in zip(phases, bands):
                for row in self._rows_for_display(item, limits):
                    distance = plot.overlay_distance(
                        (self._phase_x(row), baseline + 0.5 * amplitude),
                        (x_value, y_value),
                    )
                    if nearest is None or distance < nearest[0]:
                        nearest = (distance, item, row)
        return nearest

    @staticmethod
    def _full_hkl(row: ReflectionRow) -> str:
        if not row.equivalents:
            return row.hkl
        return "+".join(f"({h} {k} {l})" for h, k, l in row.equivalents)

