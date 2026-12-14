"""Background settings, steps, excluded regions and background curves."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
from PySide6.QtWidgets import QDialog
from ...localization import localised
from ...models.viewer import PlotItem, d_to_two_theta, is_two_theta, transformed_intensity
from ...models.background import FittedBackground
from ...services.analysis import (
    BackgroundSettings,
    prepare_background,
    prepare_fit,
    settings_for,
    suggest_steps,
)
from ...services.background_steps import refine_step
from ...services.joint_fit import BASE_BEND
from ..background_steps_dialog import BackgroundStepsDialog, StepRow


class ViewerBackgroundMixin:
    """Background settings, steps, excluded regions and background curves.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def _background_for(self, item: PlotItem):
        if item.scan is None:
            return None
        return self.analysis.background_for(item.uid, item.scan.axis_name)

    def _update_background_controls(self) -> None:
        item = self._selected_item()
        valid = item is not None and item.scan is not None
        background = self._background_for(item) if valid else None
        self.background_spacing_spin.blockSignals(True)
        if background is not None:
            self.viewer_state.background_spacing = background.spacing
        self.background_spacing_spin.setValue(BASE_BEND * self.viewer_state.background_spacing)
        self.background_spacing_spin.blockSignals(False)
        idle = not valid or item.uid not in self._analysis_jobs
        valid = valid and idle
        self.background_scale_presets.setEnabled(valid)
        self.background_spacing_spin.setEnabled(valid)
        self.background_auto_button.setEnabled(valid)
        self.background_exclude_button.setEnabled(bool(valid and item.visible))
        self.background_ignore_button.setEnabled(bool(valid and item.visible))
        self.background_steps_button.setEnabled(valid)
        self.background_reset_button.setEnabled(background is not None and idle)

    def _background_settings(self, item: PlotItem) -> BackgroundSettings:
        return settings_for(self._background_for(item), self.viewer_state.background_spacing)

    def _primary_wavelength(self) -> float | None:
        try:
            return float(self.radiation_settings.lines()[0][1])
        except (IndexError, TypeError, ValueError):
            return None

    def _refit_background(self, item: PlotItem, settings: BackgroundSettings, *,
                          restart: bool = True) -> bool:
        """Recalculate the background (and refine accepted peaks) with ``settings``."""
        title = localised("Background", "Fond", "Фон")
        done = localised("Background updated.", "Fond mis à jour.", "Фон обновлён.")
        if restart:
            return self._start_analysis(item, title, lambda: prepare_background(
                self.analysis, item.uid, item.scan, settings.spacing, settings=settings,
                companion=self._fit_companion(item)),
                done, operation="background.refit")
        return self._start_analysis(item, title, lambda: prepare_fit(
            self.analysis, item.uid, item.scan, settings=settings,
            companion=self._fit_companion(item)),
            done, operation="background.refit")

    def _step_rows(self, item: PlotItem, settings: BackgroundSettings,
                   candidates) -> list[StepRow]:
        current = self._background_for(item)
        heights = ({round(p, 9): h for p, _w, h in current.steps}
                   if isinstance(current, FittedBackground) else {})
        rows = [StepRow(p, w, heights.get(round(p, 9)), "accepted") for p, w in settings.steps]
        rows += [StepRow(p, 0.01, None, "rejected", checked=False)
                 for p in settings.rejected_steps]
        rows += [StepRow(c.position, c.width, c.height, c.source, c.parent) for c in candidates]
        return rows

    def _review_steps(self, item: PlotItem, settings: BackgroundSettings,
                      candidates, *, always: bool) -> BackgroundSettings | None:
        """Show the step dialog; None when the user cancels."""
        if not candidates and not always:
            return settings
        x = np.asarray(item.scan.x, dtype=float)
        y = np.asarray(item.scan.y, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        order = np.argsort(x[valid], kind="stable")
        x, y = x[valid][order], y[valid][order]

        def refine(position: float) -> StepRow:
            # Positions in the dialog are in the measurement's own coordinates.
            found = refine_step(x, y, position)
            return StepRow(found.position, found.width, found.height, "manual")

        dialog = BackgroundStepsDialog(self._step_rows(item, settings, candidates),
                                       refine=refine, parent=self)
        dialog.preview_changed.connect(
            lambda positions, uid=item.uid: self._preview_steps(uid, positions))
        self._preview_steps(item.uid, dialog.checked_positions())
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
        finally:
            self._step_preview = None
            self._draw(preserve_view=True)
        return replace(settings, steps=dialog.accepted_steps(),
                       rejected_steps=dialog.rejected_positions())

    def _preview_steps(self, uid: str, positions) -> None:
        self._step_preview = (uid, tuple(float(p) for p in positions))
        self._draw(preserve_view=True)

    def _find_background_steps(self, item: PlotItem, settings: BackgroundSettings):
        with self._timings.operation("background.find_steps", points=item.scan.x.size) as counts:
            candidates = suggest_steps(item.scan, settings, wavelength=self._primary_wavelength())
            if counts is not None:
                counts["candidates"] = len(candidates)
            return candidates

    def calculate_background(self) -> None:
        """Estimate the background afresh, offering any newly found steps first."""
        item = self._selected_item()
        if item is None or item.scan is None or self._refuse_while_fitting(item.uid):
            return
        settings = self._background_settings(item)
        candidates = self._find_background_steps(item, settings)
        settings = self._review_steps(item, settings, candidates, always=False)
        if settings is not None:
            self._refit_background(item, settings)

    def open_background_steps(self) -> None:
        item = self._selected_item()
        if item is None or item.scan is None or self._refuse_while_fitting(item.uid):
            return
        settings = self._background_settings(item)
        candidates = self._find_background_steps(item, settings)
        updated = self._review_steps(item, settings, candidates, always=True)
        if updated is not None and (updated != settings or self._background_for(item) is None
                                    or candidates):
            self._refit_background(item, updated)

    def _background_spacing_changed(self, value: float) -> None:
        self.viewer_state.background_spacing = value / BASE_BEND
        item = self._selected_item()
        if (item is not None and self._background_for(item) is not None
                and item.uid not in self._analysis_jobs):
            self._refit_background(item, self._background_settings(item))

    def select_background_gap(self) -> None:
        self._select_background_region("excluded", localised(
            "Select an X region where the background should run straight.",
            "Sélectionnez la plage X où le fond doit être droit.",
            "Выделите область X, где фон должен идти прямо."))

    def select_ignored_region(self) -> None:
        self._select_background_region("ignored", localised(
            "Select an X region to leave out of the fit.",
            "Sélectionnez la plage X à exclure de l'ajustement.",
            "Выделите область X, которую нужно исключить из подгонки."))

    def _select_background_region(self, kind: str, prompt: str) -> None:
        item = self._selected_item()
        if (item is None or not item.visible or item.scan is None
                or self._refuse_while_fitting(item.uid)):
            return
        self._begin_peak_selection(item.uid)
        if self._fit_uid == item.uid:
            self._background_selection_uid = item.uid
            self._background_selection_kind = kind
            self.status.setText(prompt)

    def _source_interval(self, item: PlotItem, low: float, high: float):
        if self.viewer_state.plot.x_display_mode == "d" and is_two_theta(item.scan.axis_name):
            converted = d_to_two_theta(np.asarray([low, high]),
                                       self.viewer_state.plot.display_wavelength)
            if not np.all(np.isfinite(converted)):
                return None
            low, high = sorted(map(float, converted))
        if item.x_scale == 0:
            return None
        return tuple(sorted(((low - item.x_shift) / item.x_scale,
                             (high - item.x_shift) / item.x_scale)))

    def _exclude_background_region(self, item: PlotItem, low: float, high: float,
                                   kind: str = "excluded") -> None:
        interval = self._source_interval(item, low, high)
        if interval is None:
            return
        settings = self._background_settings(item).with_interval(kind, *interval)
        self._refit_background(item, settings, restart=False)

    def clear_background(self) -> None:
        item = self._selected_item()
        if item is None or item.scan is None or self._refuse_while_fitting(item.uid):
            return
        self.analysis.clear_background(item.uid, item.scan.axis_name)
        if self._pending_peak_fit is not None and self._pending_peak_fit.uid == item.uid:
            self._discard_peak_preview()

    def _background_curve(self, item: PlotItem, curve_index: int, *, anchors=False):
        background = self._background_for(item)
        if background is None or item.scan is None:
            return None
        if anchors:
            source_x, source_y = background.active_anchors()
        else:
            x = item.scan.x
            # Decimate the visible line to avoid doubling the plot workload.
            step = max(1, x.size // 5000)
            indices = np.unique(np.r_[np.arange(0, x.size, step), x.size - 1])
            source_x = x[indices]
            source_y = background.values(source_x)
        display_x = self._display_x_values(item, source_x * item.x_scale + item.x_shift)
        physical_y = source_y * item.y_factor + item.y_shift
        display_y = transformed_intensity(physical_y, self.viewer_state.plot.intensity_scale)
        display_y += curve_index * self.viewer_state.plot.vertical_offset
        return display_x, display_y

    def _step_markers(self, item: PlotItem):
        """Display positions of background steps; preview positions while reviewing."""
        if item.scan is None:
            return []
        preview = self._step_preview is not None and self._step_preview[0] == item.uid
        if preview:
            positions = self._step_preview[1]
        else:
            background = self._background_for(item)
            if not isinstance(background, FittedBackground):
                return []
            positions = tuple(p for p, _w, _h in background.steps)
        if not positions:
            return []
        display = self._display_x_values(
            item, np.asarray(positions, dtype=float) * item.x_scale + item.x_shift)
        return [(float(x), preview) for x in display if np.isfinite(x)]
