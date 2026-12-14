"""Manual corrections, processed results and substrate calibration."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox
from ...localization import localised, tr
from ...models.data_errors import XRDDataError
from ...io.correction import write_processed_scan
from ...models.project import VIEWER
from ...models.correction import CorrectionRequest, validate_result_mode
from ...models.viewer import PlotItem, is_two_theta
from ...services.correction import apply_correction
from ...services.reference_peaks import (
    read_reference_peaks,
    reference_peak_path as legacy_reference_peak_path,
)
from ...services.substrate_calibration import SubstrateCalibration
from .common import _reference_peak_path
from .dialogs import SubstrateCorrectionDialog


class ViewerProcessingMixin:
    """Manual corrections, processed results and substrate calibration.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    @staticmethod
    def _processing_slider_value(kind: str, position: int, limit: float) -> float:
        if kind == "factor":
            return 0.05 + (float(position) / 1000.0) * 4.95
        return float(position) / 1000.0 * limit

    @staticmethod
    def _processing_slider_position(kind: str, value: float, limit: float) -> int:
        if kind == "factor":
            return round((float(value) - 0.05) / 4.95 * 1000.0)
        return round(float(value) / max(limit, 1.0e-12) * 1000.0)

    def _load_processing_controls(self, item: PlotItem | None) -> None:
        scan_item = item if item is not None and item.scan is not None else None
        self._syncing_processing = True
        controls_to_block = (
            self.processing_x_slider,
            self.processing_y_slider,
            self.processing_factor_slider,
            self.processing_x_spin,
            self.processing_y_spin,
            self.processing_factor_spin,
            self.shift_omega_check,
        )
        for control in controls_to_block:
            control.blockSignals(True)
        try:
            if scan_item is None:
                self.processing_name.setText(
                    tr("text.select_a_measurement_in_the_list")
                )
                values = (0.0, 0.0, 1.0)
                self._processing_x_limit = 1.0
                self._processing_y_limit = 1.0
            else:
                assert scan_item.scan is not None
                self.processing_name.setText(
                    tr("qt.correction_selected_measurement", name=scan_item.name)
                )
                values = (
                    scan_item.x_shift,
                    scan_item.y_shift,
                    scan_item.y_factor,
                )
                x_values = np.asarray(scan_item.scan.x, dtype=float)
                y_values = np.asarray(scan_item.scan.y, dtype=float)
                x_span = float(np.ptp(x_values)) if x_values.size else 0.0
                y_span = float(np.ptp(y_values)) if y_values.size else 0.0
                y_size = float(np.max(np.abs(y_values))) if y_values.size else 0.0
                self._processing_x_limit = max(
                    1.0, 0.1 * x_span, 1.2 * abs(scan_item.x_shift)
                )
                self._processing_y_limit = max(
                    1.0,
                    y_span,
                    0.25 * y_size,
                    1.2 * abs(scan_item.y_shift),
                )
            self.processing_x_spin.setRange(
                -self._processing_x_limit, self._processing_x_limit
            )
            self.processing_y_spin.setRange(
                -self._processing_y_limit, self._processing_y_limit
            )
            self.processing_x_spin.setValue(values[0])
            self.processing_y_spin.setValue(values[1])
            self.processing_factor_spin.setValue(values[2])
            self.processing_x_slider.setValue(
                self._processing_slider_position(
                    "x", values[0], self._processing_x_limit
                )
            )
            self.processing_y_slider.setValue(
                self._processing_slider_position(
                    "y", values[1], self._processing_y_limit
                )
            )
            self.processing_factor_slider.setValue(
                self._processing_slider_position("factor", values[2], 1.0)
            )
            self.shift_omega_check.setChecked(
                scan_item.shift_omega if scan_item is not None else True
            )
        finally:
            for control in controls_to_block:
                control.blockSignals(False)
            self._syncing_processing = False

        enabled = scan_item is not None
        for control in self.processing_controls:
            control.setEnabled(enabled)
        angular_view = self.viewer_state.plot.x_display_mode == "angle"
        self.fit_button.setEnabled(
            bool(scan_item is not None and scan_item.visible and angular_view)
        )
        self.substrate_correction_button.setEnabled(
            bool(
                scan_item is not None
                and scan_item.visible
                and scan_item.scan is not None
                and is_two_theta(scan_item.scan.axis_name)
                and angular_view
            )
        )

    def _processing_slider_changed(self, kind: str, position: int) -> None:
        if self._syncing_processing:
            return
        spin = {
            "x": self.processing_x_spin,
            "y": self.processing_y_spin,
            "factor": self.processing_factor_spin,
        }[kind]
        limit = {
            "x": self._processing_x_limit,
            "y": self._processing_y_limit,
            "factor": 1.0,
        }[kind]
        spin.blockSignals(True)
        spin.setValue(self._processing_slider_value(kind, position, limit))
        spin.blockSignals(False)
        self._processing_values_changed()

    def _processing_spin_changed(self, kind: str, value: float) -> None:
        if self._syncing_processing:
            return
        slider = {
            "x": self.processing_x_slider,
            "y": self.processing_y_slider,
            "factor": self.processing_factor_slider,
        }[kind]
        limit = {
            "x": self._processing_x_limit,
            "y": self._processing_y_limit,
            "factor": 1.0,
        }[kind]
        slider.blockSignals(True)
        slider.setValue(self._processing_slider_position(kind, value, limit))
        slider.blockSignals(False)
        self._processing_values_changed()

    def _processing_values_changed(self, _checked: bool | None = None) -> None:
        if self._syncing_processing:
            return
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        try:
            request = CorrectionRequest(
                x_shift=self.processing_x_spin.value(),
                x_scale=item.x_scale,
                y_shift=self.processing_y_spin.value(),
                y_factor=self.processing_factor_spin.value(),
                shift_omega_half=self.shift_omega_check.isChecked(),
            )
        except (TypeError, ValueError, ArithmeticError, XRDDataError):
            self.status.setText(
                localised(
                    "X and Y shifts must be finite numbers; the Y scale must be positive.",
                    "Les décalages X et Y doivent être finis ; l’échelle Y doit être positive.",
                    "Сдвиги X и Y должны быть конечными числами, а масштаб Y — положительным.",
                )
            )
            self._load_processing_controls(item)
            return
        item.x_shift = request.x_shift
        item.y_shift = request.y_shift
        item.y_factor = request.y_factor
        item.shift_omega = request.shift_omega_half
        self._draw(preserve_view=True)
        self._refresh_peak_table()

    def reset_processing(self) -> None:
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        item.reset_transform()
        self._load_processing_controls(item)
        self._draw(preserve_view=True)
        self._refresh_peak_table()

    def build_processed_scan(self, uid: str | None = None):
        uid = uid or self._selected_uid()
        item = self.items.get(uid) if uid else None
        if item is None or item.scan is None:
            return None
        return apply_correction(
            item.scan,
            CorrectionRequest(
                x_shift=item.x_shift,
                x_scale=item.x_scale,
                y_shift=item.y_shift,
                y_factor=item.y_factor,
                shift_omega_half=item.shift_omega,
            ),
        )

    def apply_processing_result(self) -> None:
        mode = self.viewer_state.result_mode
        validate_result_mode(mode)
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        scan = self.build_processed_scan(uid)
        if uid is None or item is None or scan is None:
            return
        old_x, old_y = self._active_scan_limits()
        if mode == "add":
            document = self.store.add_scan(scan, derived=True, parent_uid=uid)
            self.store.assign(document.uid, VIEWER, True)
        else:
            self.store.replace_scan(uid, scan)
        item.reset_transform()
        self._selected_point = None
        self._refresh_tree()
        self._draw(preserve_view=True)
        if all(np.isfinite(old_x)) and all(np.isfinite(old_y)):
            if old_x[0] < old_x[1] and old_y[0] < old_y[1]:
                self._set_limits(old_x, old_y)

    def _choose_processing_save_path(self, scan) -> Path | None:
        source = Path(scan.source)
        is_xrdml = source.suffix.lower() in {".xrdml", ".xml"}
        extension = source.suffix if is_xrdml else ".xy"
        suggested = source.with_name(f"{source.stem} shifted{extension}")
        file_filter = (
            "XRDML (*.xrdml *.xml);;XY (*.xy);;All files (*)"
            if is_xrdml
            else "XY (*.xy);;All files (*)"
        )
        path_text, _selected_filter = QFileDialog.getSaveFileName(
            self,
            localised(
                "Save shifted data",
                "Enregistrer les données décalées",
                "Сохранить сдвинутые данные",
            ),
            str(suggested),
            file_filter,
        )
        if not path_text:
            return None
        path = Path(path_text)
        if not path.suffix:
            path = path.with_suffix(extension)
        return path

    @staticmethod
    def _processing_export_error(exc: Exception) -> str:
        if not isinstance(exc, XRDDataError):
            return str(exc)
        messages = {
            "correction_xrdml_source": localised(
                "XRDML export requires an XRDML source file.",
                "L’export XRDML nécessite un fichier source XRDML.",
                "Для экспорта XRDML нужен исходный файл XRDML.",
            ),
            "correction_xrdml_range": localised(
                "The selected XRDML range was not found in the source file.",
                "La plage XRDML sélectionnée est introuvable dans le fichier source.",
                "Выбранный диапазон XRDML не найден в исходном файле.",
            ),
            "correction_xrdml_intensity": localised(
                "The XRDML intensity array was not found.",
                "Le tableau d’intensité XRDML est introuvable.",
                "В XRDML не найден массив интенсивностей.",
            ),
            "correction_xrdml_array_length": localised(
                "The processed and source XRDML arrays have different lengths.",
                "Les tableaux XRDML traité et source ont des longueurs différentes.",
                "Массивы обработанного и исходного XRDML имеют разную длину.",
            ),
            "correction_xrdml_axis_length": localised(
                "An XRDML coordinate axis has an unexpected length.",
                "Un axe de coordonnées XRDML a une longueur inattendue.",
                "Одна из координатных осей XRDML имеет неверную длину.",
            ),
        }
        return messages.get(exc.code, str(exc))

    def save_processing_result(self) -> None:
        scan = self.build_processed_scan()
        if scan is None:
            return
        path = self._choose_processing_save_path(scan)
        if path is None:
            return
        try:
            same_as_source = path.resolve() == Path(scan.source).resolve()
        except OSError:
            same_as_source = False
        if same_as_source:
            answer = QMessageBox.question(
                self,
                localised(
                    "Overwrite source",
                    "Écraser la source",
                    "Перезапись исходника",
                ),
                localised(
                    "This is the original measurement file. Overwrite it explicitly?",
                    "Il s’agit du fichier de mesure d’origine. Voulez-vous vraiment l’écraser ?",
                    "Это исходный файл измерения. Действительно перезаписать его?",
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            write_processed_scan(scan, path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                localised(
                    "Save error",
                    "Erreur d’enregistrement",
                    "Ошибка сохранения",
                ),
                self._processing_export_error(exc),
            )
            return
        self.status.setText(tr("qt.correction_saved", name=path.name))

    def open_substrate_correction(self) -> None:
        item = self._selected_item()
        uid = self._selected_uid()
        if (
            item is None
            or item.scan is None
            or uid is None
            or not is_two_theta(item.scan.axis_name)
        ):
            return
        if self._substrate_dialog is not None:
            self._substrate_dialog.raise_()
            self._substrate_dialog.activateWindow()
            return
        dialog = SubstrateCorrectionDialog(
            item.name,
            read_reference_peaks(_reference_peak_path(), fallback_path=legacy_reference_peak_path()),
            self,
        )
        dialog.add_peak_requested.connect(
            lambda: self._begin_peak_selection(uid, dialog.add_peak)
        )
        dialog.apply_requested.connect(
            lambda calibration: self._apply_substrate_calibration(
                uid,
                calibration,
            )
        )
        dialog.finished.connect(self._substrate_dialog_closed)
        self._substrate_dialog = dialog
        dialog.show()

    def _substrate_dialog_closed(self, _result: int) -> None:
        self._cancel_peak_fit()
        dialog = self._substrate_dialog
        self._substrate_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def _apply_substrate_calibration(
        self,
        uid: str,
        calibration: SubstrateCalibration,
    ) -> None:
        item = self.items.get(uid)
        if item is None or item.scan is None:
            return
        item.x_shift = (
            calibration.x_scale * item.x_shift + calibration.x_shift
        )
        item.x_scale = calibration.x_scale * item.x_scale
        self._load_processing_controls(item)
        self._selected_point = None
        self._draw(preserve_view=True)
        self._refresh_peak_table()
        self.status.setText(
            localised(
                f"Angular calibration set as a correction preview: 2θtrue = {calibration.x_scale:.9f} · 2θmeas {calibration.x_shift:+.8f}°. Apply it in Processing to change the data.",
                f"Étalonnage angulaire en aperçu de correction : 2θvrai = {calibration.x_scale:.9f} · 2θmesuré {calibration.x_shift:+.8f}°. Appliquez-le dans Traitement pour modifier les données.",
                f"Угловая коррекция задана как предпросмотр: 2θист = {calibration.x_scale:.9f} · 2θизм {calibration.x_shift:+.8f}°. Чтобы изменить данные, примените её в Processing.",
            )
        )
