"""Peak search, drawn peaks, previews and single-region peak fitting."""

from __future__ import annotations

import math
from typing import Callable
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QMessageBox
from ...localization import localised, tr
from ...models.data_errors import XRDDataError
from ...models.viewer import PlotItem, d_to_two_theta, is_two_theta, transformed_intensity
from ...services.peak_fitting import (
    draw_voigt_peak,
    fit_gaussian_peak,
    fit_voigt_region,
)
from ...models.background import FittedBackground
from ...services.background import estimate_background, estimate_search_background
from ...services.analysis import WIDTH_GROWTH
from ...services.full_peak_search import search_full_scan
from ...services.spectral_lines import companion_center
from ...services.joint_fit import shape as component_shape
from ...services.reference_peaks import (
    read_reference_peaks,
    reference_peak_path as legacy_reference_peak_path,
)
from ..full_peak_search_dialog import FullPeakSearchDialog
from ..peak_table import PEAK_COLOURS, UNREFINED_COLOUR
from .common import PendingPeakFit, _FullPeakReview, _reference_peak_path
from .dialogs import PeakTargetDialog


class ViewerPeaksMixin:
    """Peak search, drawn peaks, previews and single-region peak fitting.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def _cancel_peak_fit(self) -> None:
        self._close_full_peak_review()
        self._discard_peak_preview()
        if self.pyqtgraph_plot is not None:
            self.pyqtgraph_plot.set_peak_selection_enabled(False)
            self.pyqtgraph_plot.set_manual_peak_enabled(False)
        self._clear_peak_fit_artifacts()
        self._fit_uid = None
        self._fit_callback = None
        self._peak_search_active = False
        self._manual_peak_active = False
        self._redraw_number = None
        self._background_selection_uid = None
        self._background_selection_kind = "excluded"

    def _clear_peak_fit_artifacts(self) -> None:
        if getattr(self, "pyqtgraph_plot", None) is not None:
            self.pyqtgraph_plot.clear_peak_fit()

    def _discard_peak_preview(self) -> None:
        self._pending_peak_fit = None
        if hasattr(self, "peak_preview_bar"):
            self.peak_preview_bar.hide()
        self._clear_peak_fit_artifacts()

    def _update_peak_preview_bar(self) -> None:
        pending = self._pending_peak_fit
        if pending is None:
            return
        count = len(pending.result.peaks)
        self.peak_preview_count.setText(localised(
            f"Drawn peaks: {count}" if pending.manual else f"Found peaks: {count}",
            f"Pics dessinés : {count}" if pending.manual else f"Pics trouvés : {count}",
            f"Нарисовано пиков: {count}" if pending.manual else f"Найдено пиков: {count}"
        ))
        self.peak_preview_confirm.setToolTip(localised(
            "Insert drawn peak and local background" if pending.manual else "Confirm selected peaks",
            "Insérer le pic dessiné et le fond local" if pending.manual else "Confirmer les pics sélectionnés",
            "Вставить нарисованный пик и местный фон" if pending.manual else "Добавить выбранные пики",
        ))
        while len(self.peak_preview_checks) < count:
            check = QCheckBox(self.peak_preview_bar)
            check.setChecked(True)
            self.peak_preview_checks.append(check)
            index = len(self.peak_preview_checks) - 1
            self.peak_preview_checks_layout.addWidget(check, index // 3, index % 3)
        item = self.items.get(pending.uid)
        for index, check in enumerate(self.peak_preview_checks):
            check.setVisible(index < count and count > 1)
            if index < count and item is not None:
                display_x = self._display_x_values(
                    item, np.asarray([pending.source_centers[index] * item.x_scale + item.x_shift])
                )[0]
                check.setText(f"{display_x:.5f}")
        self.peak_preview_bar.show()
        self._position_peak_preview_bar()

    def _show_pending_peak_fit(self) -> None:
        """Draw the unconfirmed Voigt sum over the current displayed measurement."""

        pending = self._pending_peak_fit
        if pending is None:
            return
        item = self.items.get(pending.uid)
        if item is None or item.scan is None or item.scan.axis_name != pending.axis_name:
            self._discard_peak_preview()
            return
        if item.uid not in {scan.uid for scan in self.viewer_state.visible_scans()}:
            self._discard_peak_preview()
            return
        offset = next(index for index, scan in enumerate(self.viewer_state.visible_scans())
                      if scan.uid == item.uid) * self.viewer_state.plot.vertical_offset
        def display_x(source_x):
            return self._display_x_values(item, source_x * item.x_scale + item.x_shift)

        def display_y(source_y):
            return transformed_intensity(
                source_y * item.y_factor + item.y_shift,
                self.viewer_state.plot.intensity_scale,
            ) + offset

        selected_x = display_x(pending.selected_source_x)
        selected_y = display_y(pending.selected_source_y)
        fit_x = display_x(pending.source_x)
        fit_y = display_y(pending.source_fitted)
        baseline_y = display_y(pending.source_background) if pending.manual else None
        centres = [float(display_x(np.asarray([center]))[0])
                   for center in pending.source_centers]
        centre_y = [float(display_y(np.asarray([np.interp(center, pending.source_x,
                                                         pending.source_fitted)]))[0])
                    for center in pending.source_centers]
        self._clear_peak_fit_artifacts()
        self.pyqtgraph_plot.show_peak_region(
            selected_x, selected_y, fit_x, fit_y, centres, centre_y,
            baseline_y=baseline_y,
        )

    def _confirm_peak_preview(self) -> None:
        pending = self._pending_peak_fit
        if pending is None or self._refuse_while_fitting(pending.uid):
            return
        item = self.items.get(pending.uid)
        if item is None or item.scan is None or item.scan.axis_name != pending.axis_name:
            self._discard_peak_preview()
            return
        chosen = (list(range(len(pending.result.peaks))) if len(pending.result.peaks) == 1
                  else [i for i, check in enumerate(self.peak_preview_checks[:len(pending.result.peaks)])
                        if check.isChecked()])
        spacing = float(np.median(np.diff(pending.selected_source_x)))
        changed_numbers: set[int] = set()
        with self.analysis.batch():
            for index in chosen:
                peak = pending.result.peaks[index]
                # Accepted peaks are prepared components: the shared background
                # is not changed and nothing is refined until Do Fit.
                accepted = self.analysis.accept_peak(
                    item.uid, pending.axis_name, center_tolerance=abs(spacing) / 2,
                    manual=pending.manual, replace_number=pending.replace_number,
                    source_center=pending.source_centers[index], source_x=pending.source_x,
                    source_background=pending.source_background,
                    source_profile=peak.profile / pending.fit_y_factor,
                    source_height=peak.height / pending.fit_y_factor,
                    source_area=peak.area / (pending.fit_y_factor * abs(pending.fit_x_scale)),
                    source_fwhm=peak.fwhm / abs(pending.fit_x_scale),
                    source_sigma=peak.sigma / abs(pending.fit_x_scale),
                    source_gamma=peak.gamma / abs(pending.fit_x_scale),
                    refined=False, hint_level=pending.hint_level, errors={},
                    asymmetry=None,
                    max_fwhm=WIDTH_GROWTH * peak.fwhm / abs(pending.fit_x_scale),
                )
                if accepted is not None:
                    changed_numbers.add(accepted.number)
                    companion = pending.result.companion
                    if companion is not None and not any(
                            p.linked and p.parent_number == accepted.number
                            for p in self.analysis.peaks_for(item.uid, pending.axis_name)):
                        self._add_linked_alpha2(item, accepted, companion)
            self._discard_peak_preview()
        if changed_numbers:
            self.status.setText(localised(
                "Peak added (grey: not refined yet); press Do Fit to refine all peaks "
                "with the background.",
                "Pic ajouté (gris : pas encore ajusté) ; cliquez sur Do Fit pour ajuster "
                "tous les pics avec le fond.",
                "Пик добавлен (серый — ещё не уточнён); нажмите Do Fit, чтобы уточнить "
                "все пики вместе с фоном.",
            ))

    def _add_linked_alpha2(self, item: PlotItem, parent, companion) -> None:
        """Add the Kα2 row of an accepted doublet (Do Fit recomputes it)."""
        center = companion_center(parent.source_center, companion.wavelength_ratio)
        if not np.isfinite(center):
            return
        ratio = companion.intensity_ratio
        window = parent.source_x + (center - parent.source_center)
        self.analysis.add_peak(
            item.uid, parent.axis_name, source_center=center, source_x=window,
            source_background=np.interp(window, parent.source_x, parent.source_background),
            source_profile=ratio * parent.source_height * component_shape(
                window, center, parent.source_sigma, parent.source_gamma),
            source_height=ratio * parent.source_height, source_area=ratio * parent.source_area,
            source_fwhm=parent.source_fwhm, source_sigma=parent.source_sigma,
            source_gamma=parent.source_gamma, refined=False, kind="ka2",
            parent_number=parent.number, linked=True, filled=parent.filled)

    def activate_peak_fit(self) -> None:
        item = self._selected_item()
        uid = self._selected_uid()
        if item is None or item.scan is None or uid is None:
            return
        self._begin_peak_selection(uid)

    def activate_peak_search(self) -> None:
        """Select a region of the currently selected measurement for Voigt fitting."""

        item = self._selected_item()
        uid = self._selected_uid()
        if item is None or item.scan is None or uid is None:
            return
        self._begin_peak_selection(uid)
        if self._fit_uid == uid:
            self._peak_search_active = True
            self.status.setText(localised(
                "Select an x range around peaks on the main plot.",
                "Sélectionnez une plage en x autour des pics sur le graphique.",
                "Выделите по горизонтали область с пиками на основном графике.",
            ))

    def _resolution_for(self, item):
        if item is None or item.scan is None or not is_two_theta(item.scan.axis_name):
            return None
        entry = self._instrument_profiles.get(item.uid)
        if entry and entry[0] is item.scan and entry[1] == self.radiation_settings.lines():
            return entry[2]
        return None

    def _profile_buttons(self, item):
        angular = item and item.scan and is_two_theta(item.scan.axis_name)
        self.instrument_button.setEnabled(bool(angular))
        self.instrument_clear.setEnabled(bool(angular and item.uid in self._instrument_profiles))
        self.instrument_button.setText(
            localised("Profile active · Change…", "Profil actif · Modifier…", "Профиль применён · Сменить…")
            if self._resolution_for(item) is not None else
            localised("Load resolution profile…", "Charger le profil instrumental…",
                      "Загрузить профиль прибора…"))

    def _clear_resolution(self):
        item = self._selected_item()
        if item:
            self._instrument_profiles.pop(item.uid, None)
        self._profile_buttons(item)

    def _load_resolution(self):
        import json
        from pathlib import Path
        from PySide6.QtWidgets import QFileDialog
        from ...io.powder_result import read_instrument
        from ...services.whole_pattern import Instrument
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        label = self.instrument_button.text()
        path, _ = QFileDialog.getOpenFileName(self, label, "", "JSON (*.json)")
        if not path:
            return
        try:
            lines = list(self.radiation_settings.lines())
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            values, _ = read_instrument(data, lines)
            instrument = Instrument(**values)
            from ...services.powder_model import widths
            theta = np.asarray(item.scan.x)
            widths(theta[(theta > 0) & (theta < 180)], lines[0][1], instrument)
        except (ValueError, TypeError, OSError, ArithmeticError) as exc:
            QMessageBox.warning(self, label, str(exc))
            return
        self._instrument_profiles[item.uid] = (item.scan, lines, instrument)
        self._profile_buttons(item)

    def search_peaks_full_scan(self) -> None:
        """Review initial peak components over the selected scan's entire axis."""
        item = self._selected_item()
        if (item is None or item.scan is None or not item.visible
                or self._refuse_while_fitting(item.uid)):
            return
        if self._full_peak_review is not None and self._full_peak_review.uid == item.uid:
            dialog = self._full_peak_review.dialog
            dialog.raise_()
            dialog.activateWindow()
            return
        self._cancel_peak_fit()
        scan = item.scan
        axis = scan.axis_name
        title = localised("Peak search", "Recherche de pics", "Поиск пиков")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            with self._timings.operation("peaks.whole_scan", points=scan.x.size) as counts:
                existing = self.analysis.peaks_for(item.uid, axis)
                background = self._background_for(item)
                candidates = search_full_scan(
                    scan.x, scan.y, axis_name=axis, settings=self._background_settings(item),
                    existing_profiles=self._accepted_peak_profiles(item, scan.x) if existing else None,
                    existing_centers=tuple(peak.source_center for peak in existing),
                    background=background.values(scan.x) if background is not None else None,
                    companion=self._fit_companion(item), beta_ratio=self._beta_ratio(item),
                    smoothed=self._search_smoothed(item),
                    optics=scan.metadata.get("powder_optics"), instrument=self._resolution_for(item),
                    wavelength=self._primary_wavelength() or 1.54056,
                )
                if counts is not None:
                    counts["candidates"] = len(candidates)
        except XRDDataError as exc:
            candidates = ()
            error = (localised(
                "The scan needs at least twelve measured points.",
                "Le balayage doit comporter au moins douze points de mesure.",
                "В измерении должно быть не менее двенадцати точек.",
            ) if exc.code == "peak_find_points" else self._peak_fit_error(exc))
        else:
            error = None
        finally:
            QApplication.restoreOverrideCursor()
        if error is not None:
            QMessageBox.warning(self, title, error)
            return
        if not candidates:
            self.status.setText(localised(
                "No new peaks found across the full scan.",
                "Aucun nouveau pic sur l’ensemble du balayage.",
                "Новых пиков по всему диапазону не найдено.",
            ))
            return
        lines = []
        for candidate in candidates:
            if candidate.beta_parent is not None:
                parent = candidates[candidate.beta_parent].center
                lines.append(localised(f"Kβ of {parent:.3f}?", f"Kβ de {parent:.3f} ?",
                                       f"Kβ от {parent:.3f}?"))
            else:
                lines.append("Kα1 + Kα2" if candidate.companion is not None else "")
        dialog = FullPeakSearchDialog(
            scan.name, axis, [c.center for c in candidates], [c.height for c in candidates], self,
            lines=lines if any(lines) else None,
        )
        valid = np.isfinite(scan.x) & np.isfinite(scan.y)
        order = np.argsort(scan.x[valid], kind="stable")
        measured_y = np.interp([c.center for c in candidates], scan.x[valid][order],
                               scan.y[valid][order])
        self._full_peak_review = _FullPeakReview(item.uid, scan, axis, candidates, dialog, measured_y)
        dialog.preview_changed.connect(self._show_full_peak_preview)
        dialog.finished.connect(self._finish_full_peak_review)
        dialog.move(self.mapToGlobal(QPoint(12, 42)))
        dialog.show()
        self._show_full_peak_preview()

    def _close_full_peak_review(self) -> None:
        if self._full_peak_review is not None:
            self._full_peak_review.dialog.reject()

    def _full_peak_review_item(self, review: _FullPeakReview) -> PlotItem | None:
        item = self.items.get(review.uid)
        if (item is None or not item.visible or item.scan is not review.scan
                or item.scan.axis_name != review.axis):
            return None
        return item

    def _show_full_peak_preview(self) -> None:
        review = self._full_peak_review
        if review is None:
            return
        item = self._full_peak_review_item(review)
        if item is None:
            self._close_full_peak_review()
            return
        self._clear_peak_fit_artifacts()
        rows = review.dialog.selected_rows()
        if not rows:
            return
        centers = np.asarray([review.candidates[row].center for row in rows])
        x = self._display_x_values(item, centers * item.x_scale + item.x_shift)
        curve_index = next(i for i, scan in enumerate(self.viewer_state.visible_scans())
                           if scan.uid == item.uid)
        scale = self.viewer_state.plot.intensity_scale
        y = transformed_intensity(review.measured_y[rows] * item.y_factor + item.y_shift, scale)
        y += curve_index * self.viewer_state.plot.vertical_offset
        valid = np.isfinite(x) & np.isfinite(y)
        focus = np.asarray(rows) == review.dialog.table.currentRow()
        focus_x = next(iter(x[valid & focus]), None)
        self.pyqtgraph_plot.show_full_scan_peaks(x[valid], y[valid], focus[valid], focus_x)

    def _finish_full_peak_review(self, result: int) -> None:
        review = self._full_peak_review
        if review is None:
            return
        self._full_peak_review = None
        self._clear_peak_fit_artifacts()
        dialog = review.dialog
        rows = dialog.selected_rows() if result == QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        item = self._full_peak_review_item(review)
        if not rows or item is None or self._refuse_while_fitting(review.uid):
            return
        accepted: dict[int, int] = {}
        with self.analysis.batch():
            for row in rows:
                peak = review.candidates[row]
                stored = self.analysis.accept_peak(
                    review.uid, review.axis, center_tolerance=peak.spacing / 2.0,
                    source_center=peak.center, source_x=peak.x,
                    source_background=peak.background, source_profile=peak.profile,
                    source_height=peak.height, source_area=peak.area,
                    source_fwhm=peak.fwhm, source_sigma=peak.sigma, source_gamma=peak.gamma,
                    refined=False, max_fwhm=WIDTH_GROWTH * peak.fwhm,
                )
                if stored is None:
                    continue
                accepted[row] = stored.number
                if peak.companion is not None:
                    self._add_linked_alpha2(item, stored, peak.companion)
            betas = {accepted[row]: accepted[review.candidates[row].beta_parent]
                     for row in accepted
                     if review.candidates[row].beta_parent in accepted}
            if betas:
                self.analysis.classify_companions(review.uid, "kb", betas)
        self.status.setText(localised(
            "Peaks added; press Do Fit to refine them with the background.",
            "Pics ajoutés ; cliquez sur Do Fit pour les ajuster avec le fond.",
            "Пики добавлены. Нажмите Do Fit, чтобы уточнить их вместе с фоном.",
        ))

    def activate_drawn_peak(self) -> None:
        """Draw a peak's top, baseline and half-width on the selected scan."""
        item = self._selected_item()
        uid = self._selected_uid()
        if item is None or item.scan is None or uid is None:
            return
        self._begin_peak_selection(uid, manual=True)
        if self._fit_uid == uid:
            self.status.setText(localised(
                "Click the peak top, drag to its background level and half-width, then release.",
                "Cliquez sur le sommet du pic, glissez jusqu'au fond et à la demi-largeur, puis relâchez.",
                "Нажмите на вершину пика и проведите к уровню фона на расстояние полуширины.",
            ))

    def _remove_session_peak(self, number: int, scan_uid: str | None = None) -> None:
        peak = self.analysis.peak(number, scan_uid)
        if peak is not None and self._refuse_while_fitting(peak.scan_uid):
            return
        self.analysis.remove_peak(number, scan_uid)

    def _clear_session_peaks(self, scan_uid: str | None = None) -> None:
        if self._refuse_while_fitting(scan_uid):
            return
        self.analysis.clear_peaks(scan_uid)

    def _peak_shades(self, item: PlotItem, curve_index: int, *, primary_colours=()):
        """Return shading arrays transformed with the current scan and plot settings."""

        if item.scan is None:
            return
        mode = self.viewer_state.plot.intensity_scale
        offset = curve_index * self.viewer_state.plot.vertical_offset
        current_background = self._background_for(item)
        primary_index = 0
        for peak in self.analysis.peaks:
            if peak.scan_uid != item.uid or peak.axis_name != item.scan.axis_name:
                continue
            colour = PEAK_COLOURS[peak.kind] if peak.refined else UNREFINED_COLOUR
            if peak.kind == "primary":
                if primary_colours and peak.refined:
                    colour = primary_colours[primary_index % len(primary_colours)]
                primary_index += 1
            if not (peak.filled or not peak.refined):
                continue
            # A stored window is for the preview and persistence. A refined
            # analytic profile can still have visible tails outside it.
            if current_background is not None and peak.source_sigma > 0 and peak.source_gamma > 0:
                source_x = np.asarray(item.scan.x, dtype=float)
                profile = self._peak_profile_at(peak, source_x)
            else:
                source_x, profile = peak.source_x, peak.source_profile
            x = self._display_x_values(item, source_x * item.x_scale + item.x_shift)
            baseline_source = (current_background.values(source_x)
                               if current_background is not None else peak.source_background)
            baseline = baseline_source * item.y_factor + item.y_shift
            top = (baseline_source + profile) * item.y_factor + item.y_shift
            low = transformed_intensity(baseline, mode) + offset
            high = transformed_intensity(top, mode) + offset
            valid = (np.isfinite(x) & np.isfinite(low) & np.isfinite(high)
                     & (profile > .001 * peak.source_height))
            if np.count_nonzero(valid) >= 3:
                yield x[valid], low[valid], high[valid], colour, peak.refined

    @staticmethod
    def _peak_profile_at(peak, source_x: np.ndarray) -> np.ndarray:
        if peak.source_sigma > 0 and peak.source_gamma > 0:
            return peak.source_height * component_shape(
                source_x, peak.source_center, peak.source_sigma,
                peak.source_gamma, peak.asymmetry or 1.0)
        order = np.argsort(peak.source_x)
        return np.interp(source_x, peak.source_x[order], peak.source_profile[order],
                         left=0.0, right=0.0)

    def _accepted_peak_profiles(self, item: PlotItem, source_x: np.ndarray, *,
                                omit_number: int | None = None) -> np.ndarray:
        """Evaluate existing components on the requested coordinates."""
        source_x = np.asarray(source_x, dtype=float)
        total = np.zeros_like(source_x, dtype=float)
        for peak in self.analysis.peaks:
            if (item.scan is None or peak.scan_uid != item.uid
                    or peak.axis_name != item.scan.axis_name
                    or peak.number == omit_number):
                continue
            total += self._peak_profile_at(peak, source_x)
        return total

    def _peak_sum_curve(self, item: PlotItem, curve_index: int):
        """Return the shared baseline plus all confirmed components on scan X."""
        if (item.scan is None or not item.show_peak_sum):
            return None
        peaks = [peak for peak in self.analysis.peaks
                 if peak.scan_uid == item.uid and peak.axis_name == item.scan.axis_name]
        if not peaks:
            return None
        source_x = np.asarray(item.scan.x, dtype=float)
        valid = np.isfinite(source_x)
        profile_sum = self._accepted_peak_profiles(item, source_x)
        common = self._background_for(item)
        if common is not None:
            support = valid
            baseline = common.values(source_x)
        else:
            support = np.zeros(source_x.shape, dtype=bool)
            local_background = np.zeros(source_x.shape, dtype=float)
            background_count = np.zeros(source_x.shape, dtype=int)
            for peak in peaks:
                order = np.argsort(peak.source_x)
                fit_x = np.asarray(peak.source_x, dtype=float)[order]
                inside = valid & (source_x >= fit_x[0]) & (source_x <= fit_x[-1])
                if not np.any(inside):
                    continue
                support |= inside
                local_background[inside] += np.interp(
                    source_x[inside], fit_x, peak.source_background[order]
                )
                background_count[inside] += 1
            baseline = np.divide(local_background, background_count,
                                 out=np.zeros_like(local_background),
                                 where=background_count > 0)
        if not np.any(support):
            return None
        intensity = (baseline + profile_sum) * item.y_factor + item.y_shift
        y = transformed_intensity(intensity, self.viewer_state.plot.intensity_scale)
        y += curve_index * self.viewer_state.plot.vertical_offset
        y[~support] = np.nan
        x = self._display_x_values(item, source_x * item.x_scale + item.x_shift)
        return x, y

    def _fit_voigt_bounds(self, item: PlotItem, x_low: float, x_high: float) -> None:
        if self.viewer_state.plot.x_display_mode == "d" and is_two_theta(item.scan.axis_name):
            converted = d_to_two_theta(
                np.asarray([x_low, x_high], dtype=float),
                self.viewer_state.plot.display_wavelength,
            )
            if not np.all(np.isfinite(converted)):
                QMessageBox.warning(self, localised("Peak search", "Recherche de pics", "Поиск пиков"),
                                    localised("Choose a valid d-spacing range.",
                                              "Sélectionnez une plage d valide.",
                                              "Выберите допустимый интервал межплоскостных расстояний."))
                return
            x_low, x_high = sorted(map(float, converted))
        values_x, values_y = item.display_arrays()
        x_low, x_high = sorted((x_low, x_high))
        selection = np.isfinite(values_x) & (values_x >= x_low) & (values_x <= x_high)
        selected_x = values_x[selection]
        step = (float(np.median(np.diff(np.sort(selected_x))))
                if selected_x.size >= 3 else 0.0)
        # The dragged interval chooses centres. Include neighbouring data in
        # the actual fit so peak tails are not truncated at the drag boundary.
        margin = max(8.0 * step, 0.25 * (x_high - x_low))
        mask = (np.isfinite(values_x) & (values_x >= x_low - margin)
                & (values_x <= x_high + margin))
        try:
            with self._timings.operation(
                "peaks.selected_region", points=int(np.count_nonzero(mask)),
            ) as timing_counts:
                background = self._background_for(item)
                fitted_background = None
                source_x = (values_x[mask] - item.x_shift) / item.x_scale
                accepted = self._accepted_peak_profiles(item, source_x) * item.y_factor
                if background is not None:
                    fitted_background = background.values(source_x) * item.y_factor + item.y_shift
                fit_y = values_y[mask] - accepted
                inside = selection[mask] & np.isfinite(fit_y)
                steps = ()
                if (isinstance(background, FittedBackground)
                        and not (background.excluded or background.ignored) and np.any(inside)):
                    a, b = source_x[inside][[0, -1]]
                    steps = tuple((p, w) for p, w, _h in background.steps
                                  if a < p < b)
                local = None
                fresh = background is None and not np.any(accepted)
                raw_selected = item.scan.y[mask][inside]
                counts = np.all((raw_selected >= 0) & (raw_selected == np.rint(raw_selected)))
                if (fresh or steps) and item.y_factor > 0:
                    # The selected interval supplies the background anchors.
                    # Surrounding points still constrain the tails of the peaks.
                    local = estimate_search_background(source_x[inside], fit_y[inside], steps=steps)
                fit_x = values_x[mask]
                # Doublets in displayed (corrected) 2θ; in the d display the
                # lines are not related this way, and Do Fit adds Kα2 later.
                companion = (self._fit_companion(item)
                             if self.viewer_state.plot.x_display_mode == "angle" else None)
                from ...services.detector_noise import detector_noise, locate_signal, supported
                scan = item.scan
                signal = detector_noise(scan.x, scan.y, scan.metadata.get("powder_optics"), scan.axis_name)
                period = signal.period if signal else None
                instrument = self._resolution_for(item)
                detect = self._search_smoothed(item)
                if period:
                    base = scan.y if detect is None else detect
                    base = base - self._accepted_peak_profiles(item, scan.x)
                    detect = locate_signal(scan.x, base, period, self._background_settings(item))
                    detect = detect[mask] * item.y_factor + item.y_shift
                elif detect is not None:
                    detect = (detect[mask] * item.y_factor + item.y_shift) - accepted
                def fit_with_previous_background():
                    return fit_voigt_region(fit_x, fit_y, background=fitted_background,
                                            search_bounds=(x_low, x_high),
                                            allow_local_background=True, companion=companion,
                                            smoothed=detect)

                if local is not None:
                    if fitted_background is None:
                        preview_bg = np.interp(source_x, source_x[inside], local)
                    else:
                        correction = local - fitted_background[inside]
                        preview_bg = fitted_background + np.interp(source_x, source_x[inside], correction)
                    try:
                        result = fit_voigt_region(fit_x, fit_y, background=preview_bg,
                                                  search_bounds=(x_low, x_high),
                                                  companion=companion, smoothed=detect)
                    except XRDDataError as exc:
                        if exc.code not in {"peak_fit_flat", "peak_fit_many"}:
                            raise
                        local = None
                if local is None:
                    result = fit_with_previous_background()
                elif fresh and not counts:
                    # Calculated, noise-free curves can already have an exact
                    # straight baseline. Keep the 30-grid estimate on counts.
                    try:
                        straight = fit_with_previous_background()
                    except XRDDataError as exc:
                        if exc.code not in {"peak_fit_flat", "peak_fit_many"}:
                            raise
                    else:
                        if len(straight.peaks) == len(result.peaks):
                            def error_on_selection(fit):
                                residual = np.interp(fit_x[inside], fit.x, fit.fitted) - fit_y[inside]
                                return np.dot(residual, residual)
                            if error_on_selection(straight) < error_on_selection(result):
                                result = straight
                if period or instrument is not None:
                    from ...services.peak_fitting import supported_region
                    raw = scan.y - self._accepted_peak_profiles(item, scan.x)
                    peaks = tuple(p for p in result.peaks if supported(
                        scan.x, raw, (p.center-item.x_shift)/item.x_scale, p.fwhm/abs(item.x_scale),
                        period=period, instrument=instrument,
                        wavelength=self._primary_wavelength() or 1.54056))
                    if not peaks:
                        self.status.setText(localised(
                            "No supported peaks in the selected range.",
                            "Aucun pic confirmé dans la sélection.",
                            "В выбранной области пики не подтвердились."))
                        return
                    if len(peaks) != len(result.peaks):
                        result = supported_region(result, peaks)
                if timing_counts is not None:
                    timing_counts["candidates"] = len(result.peaks)
        except Exception as exc:
            if (isinstance(exc, XRDDataError) and exc.code == "peak_fit_flat"
                    and any(peak.scan_uid == item.uid
                            and peak.axis_name == item.scan.axis_name
                            and x_low <= peak.source_center * item.x_scale + item.x_shift <= x_high
                            for peak in self.analysis.peaks)):
                self.status.setText(localised(
                    "No new peaks in this range.",
                    "Aucun nouveau pic dans cette plage.",
                    "В этой области новых пиков нет.",
                ))
                return
            QMessageBox.warning(
                self, localised("Peak search", "Recherche de pics", "Поиск пиков"),
                self._peak_fit_error(exc),
            )
            return
        source_x = (result.x - item.x_shift) / item.x_scale
        self._pending_peak_fit = PendingPeakFit(
            uid=item.uid,
            axis_name=item.scan.axis_name,
            result=result,
            selected_source_x=(values_x[selection] - item.x_shift) / item.x_scale,
            selected_source_y=(values_y[selection] - item.y_shift) / item.y_factor,
            source_x=source_x,
            source_background=(result.background - item.y_shift) / item.y_factor,
            source_fitted=(result.fitted + np.interp(result.x, values_x[mask], accepted)
                           - item.y_shift) / item.y_factor,
            source_centers=tuple((peak.center - item.x_shift) / item.x_scale
                                 for peak in result.peaks),
            fit_x_scale=item.x_scale,
            fit_y_factor=item.y_factor,
        )
        for check in self.peak_preview_checks:
            check.setChecked(True)
        self._update_peak_preview_bar()
        self._show_pending_peak_fit()
        self.status.setText(localised(
            "Inspect the fitted curve and confirm the peaks with ✓, or discard with ✕.",
            "Examinez la courbe ajustée ; confirmez avec ✓ ou annulez avec ✕.",
            "Проверьте кривую подгонки; подтвердите пики ✓ или отмените ✕.",
        ))

    def _fit_drawn_bounds(self, item: PlotItem, x_start: float, y_start: float,
                          x_end: float, y_end: float, *, redraw: int | None = None) -> None:
        """Use a drawn top-to-background gesture to seed one fixed-background fit."""
        if item.scan is None or item.x_scale == 0 or item.y_factor == 0:
            return
        try:
            x_gesture = np.asarray([x_start, x_end], dtype=float)
            if (self.viewer_state.plot.x_display_mode == "d"
                    and is_two_theta(item.scan.axis_name)):
                x_gesture = d_to_two_theta(
                    x_gesture, self.viewer_state.plot.display_wavelength)
            x_gesture = (x_gesture - item.x_shift) / item.x_scale
            visible = self.viewer_state.visible_scans()
            offset = next((index * self.viewer_state.plot.vertical_offset
                           for index, scan in enumerate(visible)
                           if scan.uid == item.uid), 0.0)
            display_y = np.asarray([y_start, y_end], dtype=float) - offset
            mode = self.viewer_state.plot.intensity_scale
            if mode == "sqrt":
                display_y = np.maximum(display_y, 0.0) ** 2
            elif mode == "square":
                display_y = np.sqrt(np.maximum(display_y, 0.0))
            source_y = (display_y - item.y_shift) / item.y_factor
            center, dragged_x = map(float, x_gesture)
            top, level = map(float, source_y)
            source_x = np.asarray(item.scan.x, dtype=float)
            source_intensity = np.asarray(item.scan.y, dtype=float)
            sorted_x = np.sort(source_x[np.isfinite(source_x)])
            step = float(np.median(np.diff(sorted_x)))
            half_width = abs(dragged_x - center)
            if (not np.all(np.isfinite((*x_gesture, *source_y)))
                    or step <= 0 or half_width < 2 * step
                    or center <= sorted_x[0] or center >= sorted_x[-1]
                    or top <= level):
                raise ValueError(localised(
                    "Draw the peak from its top toward a lower background level, "
                    "with a visible horizontal width.",
                    "Dessinez le pic du sommet vers un fond plus bas, "
                    "avec une largeur horizontale visible.",
                    "Проведите от вершины пика к более низкому уровню фона "
                    "и задайте его ширину по горизонтали.",
                ))
            window = max(4 * half_width, 12 * step)
            mask = (np.isfinite(source_x) & np.isfinite(source_intensity)
                    & (source_x >= center - window)
                    & (source_x <= center + window))
            # Only an explicit "Redraw selected" replaces a peak; a drawn
            # component is otherwise new, even right under an existing one.
            replacing = None
            if redraw is not None:
                replacing = self.analysis.peak(redraw, item.uid)
                if replacing is None or replacing.axis_name != item.scan.axis_name:
                    raise ValueError(localised(
                        "The peak being redrawn no longer exists.",
                        "Le pic à redessiner n'existe plus.",
                        "Перерисовываемого пика больше нет.",
                    ))
            previous_profiles = self._accepted_peak_profiles(
                item, source_x[mask],
                omit_number=replacing.number if replacing is not None else None)
            # The top is read on the measured curve: components already there
            # are not counted twice in the new peak's height.
            existing = float(self._accepted_peak_profiles(
                item, np.array([center]),
                omit_number=replacing.number if replacing is not None else None)[0])
            height = top - level - existing
            if height <= 0:
                raise ValueError(localised(
                    "The drawn top lies below the peaks already accepted here.",
                    "Le sommet dessiné est sous les pics déjà validés ici.",
                    "Нарисованная вершина ниже уже принятых здесь пиков.",
                ))
            # Preview only: the shared background moves to the drawn level near
            # the peak. The stored background is unchanged; the level is kept
            # as a hint for Do Fit.
            background = self._background_for(item)
            base = (background.values(source_x[mask]) if background is not None else
                    estimate_background(source_x, source_intensity,
                                        axis_name=item.scan.axis_name,
                                        spacing=self.viewer_state.background_spacing
                                        ).values(source_x[mask]))
            at_center = float(np.interp(center, source_x[mask], base))
            taper = (1.0 + np.cos(np.pi * np.minimum(
                np.abs(source_x[mask] - center) / max(4 * half_width, 3 * step), 1.0))) / 2.0
            preview_base = base + (level - at_center) * taper
            result = draw_voigt_peak(source_x[mask], preview_base,
                                     center=center, half_width=half_width, height=height)
        except (ValueError, XRDDataError) as exc:
            QMessageBox.warning(
                self, localised("Draw peak", "Dessiner un pic", "Нарисовать пик"),
                self._peak_fit_error(exc),
            )
            return
        self._pending_peak_fit = PendingPeakFit(
            uid=item.uid, axis_name=item.scan.axis_name, result=result,
            selected_source_x=source_x[mask],
            selected_source_y=source_intensity[mask], source_x=result.x,
            source_background=result.background,
            source_fitted=result.fitted + np.interp(
                result.x, source_x[mask], previous_profiles),
            source_centers=(result.peaks[0].center,), fit_x_scale=1.0,
            fit_y_factor=1.0, manual=True,
            replace_number=replacing.number if replacing is not None else None,
            hint_level=float(level),
        )
        for check in self.peak_preview_checks:
            check.setChecked(True)
        self._update_peak_preview_bar()
        self._show_pending_peak_fit()
        self.status.setText(localised(
            "Review the drawn peak; confirm to add it. Do Fit refines it with the background.",
            "Vérifiez le pic dessiné ; confirmez pour l'ajouter. Do Fit l'ajuste avec le fond.",
            "Проверьте нарисованный пик и подтвердите. Do Fit уточнит его вместе с фоном.",
        ))

    def _begin_peak_selection(
        self,
        uid: str,
        callback: Callable[[float, float], None] | None = None,
        *,
        manual: bool = False,
    ) -> None:
        item = self.items.get(uid)
        if item is None or item.scan is None:
            return
        self._cancel_peak_fit()
        self._fit_uid = uid
        self._fit_callback = callback
        self._manual_peak_active = manual
        self.pyqtgraph_plot.set_zoom_enabled(False)
        self.pyqtgraph_plot.set_peak_selection_enabled(not manual)
        self.pyqtgraph_plot.set_manual_peak_enabled(manual)
        self.status.setText(
            localised(
                "Drag a rectangle around one peak on the main plot.",
                "Tracez un rectangle autour d’un pic sur le graphique principal.",
                "Выделите прямоугольником один пик на основном графике.",
            )
        )

    def _peak_fit_error(self, exc: Exception) -> str:
        if isinstance(exc, XRDDataError):
            messages = {
                "peak_fit_scipy": localised(
                    "SciPy is required for peak fitting.",
                    "SciPy est requis pour l’ajustement du pic.",
                    "Для аппроксимации пика требуется SciPy.",
                ),
                "peak_fit_points": localised(
                    "Select at least seven data points around the peak.",
                    "Sélectionnez au moins sept points autour du pic.",
                    "Выберите вокруг пика не менее семи точек.",
                ),
                "peak_find_points": localised(
                    "Select at least twelve measured points around a peak.",
                    "Sélectionnez au moins douze points de mesure autour d'un pic.",
                    "Выделите вокруг пика не менее двенадцати измеренных точек.",
                ),
                "peak_fit_flat": localised(
                    "The selected region contains no measurable peak.",
                    "La zone sélectionnée ne contient aucun pic mesurable.",
                    "В выбранной области нет измеримого пика.",
                ),
                "peak_fit_axis": localised(
                    "The selected scan coordinates must be distinct.",
                    "Les coordonnées sélectionnées doivent être distinctes.",
                    "Координаты выбранных точек должны различаться.",
                ),
                "peak_fit_many": localised(
                    "More than six peaks were found. Select a narrower interval.",
                    "Plus de six pics ont été trouvés. Réduisez la plage.",
                    "Найдено больше шести пиков. Выделите более узкую область.",
                ),
            }
            if exc.code in messages:
                return messages[exc.code]
        return str(exc)

    def _pyqtgraph_peak_region(
        self,
        x_start: float,
        y_start: float,
        x_end: float,
        y_end: float,
    ) -> None:
        if self.pyqtgraph_plot is None:
            return
        self._fit_peak_bounds(
            x_start,
            self.pyqtgraph_plot.view_to_data_y(y_start),
            x_end,
            self.pyqtgraph_plot.view_to_data_y(y_end),
        )

    def _fit_peak_bounds(
        self,
        x_start: float,
        y_start: float,
        x_end: float,
        y_end: float,
    ) -> None:
        uid = self._fit_uid
        callback = self._fit_callback
        peak_search = self._peak_search_active
        manual_peak = self._manual_peak_active
        redraw = self._redraw_number
        background_uid = self._background_selection_uid
        background_kind = self._background_selection_kind
        item = self.items.get(uid) if uid else None
        self._cancel_peak_fit()
        if item is None or item.scan is None:
            return
        x_low, x_high = sorted((float(x_start), float(x_end)))
        if background_uid == uid:
            self._exclude_background_region(item, x_low, x_high, background_kind)
            return
        if peak_search:
            self._fit_voigt_bounds(item, x_low, x_high)
            return
        if manual_peak:
            self._fit_drawn_bounds(item, x_start, y_start, x_end, y_end, redraw=redraw)
            return
        y_low, y_high = sorted((float(y_start), float(y_end)))
        x_values, physical_y = item.display_arrays()
        plotted_y = transformed_intensity(
            physical_y, self.viewer_state.plot.intensity_scale
        )
        mask = (
            np.isfinite(x_values)
            & np.isfinite(plotted_y)
            & (x_values >= x_low)
            & (x_values <= x_high)
            & (plotted_y >= y_low)
            & (plotted_y <= y_high)
        )
        old_x, old_y = self._active_scan_limits()
        try:
            fit_x, fit_y, centre, intensity = fit_gaussian_peak(
                x_values[mask], physical_y[mask]
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                localised(
                    "Peak fitting",
                    "Ajustement du pic",
                    "Аппроксимация пика",
                ),
                self._peak_fit_error(exc),
            )
            return

        fitted_display_y = transformed_intensity(
            fit_y,
            self.viewer_state.plot.intensity_scale,
        )
        centre_y = transformed_intensity(
            np.asarray([intensity]), self.viewer_state.plot.intensity_scale
        )[0]
        self.pyqtgraph_plot.show_peak_fit(
            x_values[mask],
            plotted_y[mask],
            fit_x,
            fitted_display_y,
            centre,
            centre_y,
        )
        self._set_limits(old_x, old_y)

        if callback is not None:
            callback(float(centre), float(intensity))
            self._clear_peak_fit_artifacts()
            return

        references = read_reference_peaks(
            _reference_peak_path(), fallback_path=legacy_reference_peak_path())
        dialog = PeakTargetDialog(centre, intensity, references, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._clear_peak_fit_artifacts()
        if not accepted:
            return
        try:
            target = float(dialog.target_text().strip().replace(",", "."))
            if not math.isfinite(target):
                raise ValueError
        except ValueError:
            QMessageBox.critical(
                self,
                localised(
                    "Invalid value",
                    "Valeur incorrecte",
                    "Некорректное значение",
                ),
                localised(
                    "Enter a finite reference coordinate.",
                    "Saisissez une coordonnée de référence finie.",
                    "Введите конечную координату опорного пика.",
                ),
            )
            return
        item.x_shift += target - centre
        self._load_processing_controls(item)
        self._draw(preserve_view=True)
        self.status.setText(
            tr(
                "qt.correction_peak_aligned",
                centre=f"{centre:.6f}",
                target=f"{target:.6f}",
                shift=f"{item.x_shift:+.6f}",
            )
        )
