"""Smoothing of a measurement in the Viewer: windows, overlay, search/fit flags, export."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ...io.correction import write_processed_scan
from ...localization import localised
from ...models.analysis import SmoothingSettings
from ...models.viewer import PlotItem, transformed_intensity
from ...services.smoothing import smoothed_values
from ..smoothing_dialog import SmoothingDialog


class ViewerSmoothingMixin:
    """Smoothing is a setting of the measurement: the points are not replaced."""

    _smoothing_dialog: SmoothingDialog | None = None
    _smoothing_preview: tuple[str, str, SmoothingSettings] | None = None
    _refreshing_smoothing = False

    # ------------------------------------------------------------ values

    def _shown_smoothing(self, item: PlotItem) -> SmoothingSettings | None:
        if item.scan is None:
            return None
        preview = self._smoothing_preview
        if preview is not None and preview[:2] == (item.uid, item.scan.axis_name):
            return preview[2]
        return self.analysis.smoothing_for(item.uid, item.scan.axis_name)

    def _search_smoothed(self, item: PlotItem) -> np.ndarray | None:
        """Smoothed values on the scan's points when peak search should use them."""
        if item is None or item.scan is None:
            return None
        settings = self.analysis.smoothing_for(item.uid, item.scan.axis_name)
        if settings is None or not settings.search:
            return None
        return smoothed_values(item.scan.x, item.scan.y, settings)

    def _smoothed_curve(self, item: PlotItem, curve_index: int):
        settings = self._shown_smoothing(item)
        if settings is None:
            return None
        try:
            values = smoothed_values(item.scan.x, item.scan.y, settings)
        except ValueError:
            return None
        intensity = values * item.y_factor + item.y_shift
        y = transformed_intensity(intensity, self.viewer_state.plot.intensity_scale)
        y = y + curve_index * self.viewer_state.plot.vertical_offset
        x = self._display_x_values(item, np.asarray(item.scan.x, dtype=float)
                                   * item.x_scale + item.x_shift)
        order = np.argsort(x, kind="stable")
        return x[order], y[order]

    # ------------------------------------------------------------ windows

    def open_smoothing(self) -> None:
        self._open_smoothing_window("smooth")

    def open_fourier_filter(self) -> None:
        self._open_smoothing_window("fourier")

    def _open_smoothing_window(self, mode: str) -> None:
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        self._close_smoothing_window()
        scan = item.scan
        x = np.asarray(scan.x, dtype=float)
        y = np.asarray(scan.y, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        order = np.argsort(x[valid], kind="stable")
        sorted_x, sorted_y = x[valid][order], y[valid][order]
        if mode == "fourier" and sorted_x.size > 2:
            steps = np.diff(sorted_x)
            if np.ptp(steps) > 0.05 * abs(float(np.median(steps))):
                QMessageBox.warning(self, localised("Fourier filter", "Filtre de Fourier",
                                                    "Фурье-фильтр"), localised(
                    "The Fourier filter needs a uniform step; this measurement's step varies.",
                    "Le filtre de Fourier exige un pas constant ; le pas de cette mesure varie.",
                    "Фурье-фильтру нужен постоянный шаг, а у этого измерения он меняется."))
                return
        current = self.analysis.smoothing_for(item.uid, scan.axis_name)
        title = (localised("Fourier filter", "Filtre de Fourier", "Фурье-фильтр")
                 if mode == "fourier" else localised("Smooth", "Lissage", "Сглаживание"))
        from ...services.detector_noise import detector_noise
        detector = None
        if mode == "fourier":
            detector = detector_noise(sorted_x, sorted_y, scan.metadata.get("powder_optics"),
                                      scan.axis_name)
        dialog = SmoothingDialog(sorted_y, current, mode, f"{title} — {item.name}", self,
                                 detector=detector)
        key = (item.uid, scan.axis_name)
        dialog.preview.connect(lambda settings: self._set_smoothing_preview(key, settings))
        dialog.accepted.connect(lambda: self._apply_smoothing(key, dialog.settings()))
        dialog.finished.connect(lambda _result: self._smoothing_window_closed(dialog))
        self._smoothing_dialog = dialog
        self._smoothing_preview = (*key, dialog.settings())
        dialog.show()
        self._draw(preserve_view=True)

    def _set_smoothing_preview(self, key, settings: SmoothingSettings) -> None:
        if self._smoothing_dialog is None:
            return
        self._smoothing_preview = (*key, settings)
        self._draw(preserve_view=True)

    def _apply_smoothing(self, key, settings: SmoothingSettings) -> None:
        self._smoothing_preview = None
        self.analysis.set_smoothing(*key, settings)

    def _smoothing_window_closed(self, dialog: SmoothingDialog) -> None:
        if self._smoothing_dialog is not dialog:
            return
        self._smoothing_dialog = None
        if self._smoothing_preview is not None:
            self._smoothing_preview = None
            self._draw(preserve_view=True)
        dialog.deleteLater()

    def _close_smoothing_window(self) -> None:
        dialog = self._smoothing_dialog
        if dialog is not None:
            dialog.reject()

    # ------------------------------------------------------------ flags

    def _smoothing_flags_changed(self, *_args) -> None:
        if self._refreshing_smoothing:
            return
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        settings = self.analysis.smoothing_for(item.uid, item.scan.axis_name)
        if settings is None:
            return
        self.analysis.set_smoothing(item.uid, item.scan.axis_name, replace(
            settings, search=self.smooth_search_check.isChecked(),
            fit=self.smooth_fit_check.isChecked()))

    def remove_smoothing(self) -> None:
        item = self._selected_item()
        if item is not None and item.scan is not None:
            self.analysis.set_smoothing(item.uid, item.scan.axis_name, None)

    def _update_smoothing_controls(self) -> None:
        if not hasattr(self, "smooth_button"):
            return
        item = self._selected_item()
        scan = item.scan if item is not None else None
        idle = item is None or item.uid not in self._analysis_jobs
        settings = (self.analysis.smoothing_for(item.uid, scan.axis_name)
                    if scan is not None else None)
        self.smooth_button.setEnabled(scan is not None and idle)
        self.fourier_button.setEnabled(scan is not None and idle)
        self._refreshing_smoothing = True
        try:
            self.smooth_search_check.setChecked(settings.search if settings else True)
            self.smooth_fit_check.setChecked(settings.fit if settings else False)
        finally:
            self._refreshing_smoothing = False
        for widget in (self.smooth_search_check, self.smooth_fit_check,
                       self.smooth_remove_button, self.smooth_save_button):
            widget.setEnabled(settings is not None and idle)

    # ------------------------------------------------------------ export

    def save_smoothed_scan(self) -> None:
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        scan = item.scan
        settings = self.analysis.smoothing_for(item.uid, scan.axis_name)
        if settings is None:
            return
        source = Path(scan.source)
        suggested = source.with_name(f"{source.stem} smoothed.xy")
        path_text, _filter = QFileDialog.getSaveFileName(
            self, localised("Save smoothed curve", "Enregistrer la courbe lissée",
                            "Сохранить сглаженную кривую"),
            str(suggested), "XY (*.xy);;All files (*)")
        if not path_text:
            return
        path = Path(path_text)
        if not path.suffix:
            path = path.with_suffix(".xy")
        metadata = copy.deepcopy(scan.metadata)
        metadata.pop("_base_y", None)
        smoothed = type(scan)(
            name=f"{scan.name} smoothed", x=np.asarray(scan.x, dtype=float).copy(),
            y=smoothed_values(scan.x, scan.y, settings), source=source, kind=scan.kind,
            axis_name=scan.axis_name, metadata=metadata)
        try:
            write_processed_scan(smoothed, path)
        except OSError as exc:
            QMessageBox.warning(self, localised("Save smoothed curve",
                                                "Enregistrer la courbe lissée",
                                                "Сохранить сглаженную кривую"), str(exc))


__all__ = ["ViewerSmoothingMixin"]
