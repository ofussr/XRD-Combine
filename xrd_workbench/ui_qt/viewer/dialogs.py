"""Dialogs opened from the Viewer page."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from ...localization import localised, tr
from ...models.data_errors import XRDDataError
from ...services.substrate_calibration import SubstrateCalibration, fit_substrate_calibration


class PeakTargetDialog(QDialog):
    """Qt counterpart of the existing peak-alignment input dialog."""

    def __init__(
        self,
        centre: float,
        intensity: float,
        references: dict[str, float],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("text.align_peak"))
        self.setModal(True)
        self.setMinimumWidth(300)

        layout = QVBoxLayout(self)
        selected = QLabel(
            tr(
                "qt.correction_selected_peak",
                centre=f"{centre:.6f}",
                intensity=f"{intensity:.2f}",
            )
        )
        selected.setWordWrap(True)
        layout.addWidget(selected)
        layout.addWidget(QLabel(tr("text.select_a_database_reference")))

        self.reference_combo = QComboBox()
        self.reference_combo.addItem("")
        for name, value in references.items():
            self.reference_combo.addItem(name, float(value))
        self.reference_combo.currentIndexChanged.connect(self._reference_selected)
        layout.addWidget(self.reference_combo)

        layout.addWidget(QLabel(tr("text.or_enter_the_true_two_theta_value")))
        self.target_edit = QLineEdit()
        self.target_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.target_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("text.ok"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            tr("text.cancel_2")
        )
        self.target_edit.setFocus()

    def _reference_selected(self, index: int) -> None:
        value = self.reference_combo.itemData(index)
        if value is not None:
            self.target_edit.setText(str(value))

    def target_text(self) -> str:
        return self.target_edit.text()


class SubstrateCorrectionDialog(QDialog):
    """Modeless editor for calibration from one harmonic substrate family."""

    add_peak_requested = Signal()
    apply_requested = Signal(object)

    def __init__(
        self,
        measurement_name: str,
        references: dict[str, float],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowTitle(
            localised(
                "Substrate peak correction",
                "Correction par les pics du substrat",
                "Коррекция по пикам подложки",
            )
        )
        self.setMinimumSize(720, 430)
        self.calibration: SubstrateCalibration | None = None

        root = QVBoxLayout(self)
        note = QLabel(
            localised(
                f"Measurement: {measurement_name}. Add two or three successive orders of one substrate reflection family.",
                f"Mesure : {measurement_name}. Ajoutez deux ou trois ordres successifs d’une même famille de réflexions du substrat.",
                f"Измерение: {measurement_name}. Добавьте два или три последовательных порядка одной семьи отражений подложки.",
            )
        )
        note.setWordWrap(True)
        root.addWidget(note)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            (
                localised("Order", "Ordre", "Порядок"),
                localised("Measured 2θ, °", "2θ mesuré, °", "Измеренное 2θ, °"),
                localised("Expected 2θ, °", "2θ attendu, °", "Ожидаемое 2θ, °"),
                localised("Applied correction, °", "Correction appliquée, °", "Применяемая поправка, °"),
                localised("Residual, °", "Résidu, °", "Остаток, °"),
            )
        )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        root.addWidget(self.table, 1)

        peak_buttons = QHBoxLayout()
        self.add_button = QPushButton("+")
        self.add_button.setToolTip(
            localised(
                "Select another peak on the main plot",
                "Sélectionner un autre pic sur le graphique principal",
                "Выбрать следующий пик на основном графике",
            )
        )
        self.remove_button = QPushButton("−")
        self.remove_button.setToolTip(
            localised("Remove selected peak", "Supprimer le pic sélectionné", "Удалить выбранный пик")
        )
        self.add_button.clicked.connect(self.add_peak_requested.emit)
        self.remove_button.clicked.connect(self.remove_selected_peak)
        peak_buttons.addWidget(self.add_button)
        peak_buttons.addWidget(self.remove_button)
        peak_buttons.addStretch(1)
        root.addLayout(peak_buttons)

        reference_form = QFormLayout()
        self.reference_combo = QComboBox()
        self.reference_combo.addItem(
            localised(
                "Unknown — fit a common shift",
                "Inconnue — ajuster un décalage commun",
                "Неизвестно — рассчитать общий сдвиг",
            ),
            None,
        )
        for name, value in references.items():
            self.reference_combo.addItem(name, float(value))
        self.reference_combo.currentIndexChanged.connect(self._reference_selected)
        reference_form.addRow(
            localised("Reference", "Référence", "Опорное положение"),
            self.reference_combo,
        )

        self.true_position_edit = QLineEdit()
        self.true_position_edit.setPlaceholderText(
            localised("optional", "facultatif", "необязательно")
        )
        self.true_position_edit.textChanged.connect(self.invalidate)
        reference_form.addRow(
            localised("True 2θ, °", "2θ vrai, °", "Истинное 2θ, °"),
            self.true_position_edit,
        )

        self.reference_order_combo = QComboBox()
        self.reference_order_combo.currentIndexChanged.connect(self.invalidate)
        reference_form.addRow(
            localised("Reference order", "Ordre de référence", "Порядок опорного пика"),
            self.reference_order_combo,
        )
        root.addLayout(reference_form)

        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        root.addWidget(self.result_label)

        actions = QHBoxLayout()
        self.calculate_button = QPushButton(tr("text.calculate"))
        self.apply_button = QPushButton(
            localised("Apply calibration", "Appliquer l’étalonnage", "Применить коррекцию")
        )
        self.close_button = QPushButton(tr("text.close"))
        self.calculate_button.clicked.connect(self.calculate)
        self.apply_button.clicked.connect(self._apply)
        self.close_button.clicked.connect(self.close)
        actions.addStretch(1)
        actions.addWidget(self.calculate_button)
        actions.addWidget(self.apply_button)
        actions.addWidget(self.close_button)
        root.addLayout(actions)
        self._update_buttons()

    @staticmethod
    def _readonly_item(text: str = "") -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        return item

    def add_peak(self, centre: float, _intensity: float | None = None) -> None:
        if self.table.rowCount() >= 3:
            return
        row = self.table.rowCount()
        self.table.insertRow(row)
        order = QSpinBox()
        order.setRange(1, 99)
        order.setValue(row + 1)
        order.valueChanged.connect(self._orders_changed)
        self.table.setCellWidget(row, 0, order)
        self.table.setItem(row, 1, self._readonly_item(f"{float(centre):.8f}"))
        for column in range(2, 5):
            self.table.setItem(row, column, self._readonly_item())
        self.table.selectRow(row)
        self._orders_changed()

    def remove_selected_peak(self) -> None:
        row = self.table.currentRow()
        if row < 0 and self.table.rowCount():
            row = self.table.rowCount() - 1
        if row >= 0:
            self.table.removeRow(row)
            self._orders_changed()

    def _orders(self) -> list[int]:
        result = []
        for row in range(self.table.rowCount()):
            widget = self.table.cellWidget(row, 0)
            result.append(int(widget.value()))
        return result

    def _measured(self) -> list[float]:
        return [
            float(self.table.item(row, 1).text())
            for row in range(self.table.rowCount())
        ]

    def _orders_changed(self, _value: int | None = None) -> None:
        previous = self.reference_order_combo.currentData()
        self.reference_order_combo.blockSignals(True)
        self.reference_order_combo.clear()
        for order in self._orders():
            self.reference_order_combo.addItem(str(order), order)
        index = self.reference_order_combo.findData(previous)
        self.reference_order_combo.setCurrentIndex(index if index >= 0 else 0)
        self.reference_order_combo.blockSignals(False)
        self.invalidate()

    def _reference_selected(self, index: int) -> None:
        value = self.reference_combo.itemData(index)
        if value is None:
            self.true_position_edit.clear()
        else:
            self.true_position_edit.setText(f"{float(value):.8f}")
        self.invalidate()

    def invalidate(self, *_args) -> None:
        self.calibration = None
        self.result_label.clear()
        for row in range(self.table.rowCount()):
            for column in range(2, 5):
                item = self.table.item(row, column)
                if item is not None:
                    item.setText("")
        self._update_buttons()

    def _update_buttons(self) -> None:
        count = self.table.rowCount()
        self.add_button.setEnabled(count < 3)
        self.remove_button.setEnabled(count > 0)
        self.calculate_button.setEnabled(count >= 2)
        self.apply_button.setEnabled(self.calibration is not None)
        self.reference_order_combo.setEnabled(count > 0)

    def _error_text(self, exc: Exception) -> str:
        if not isinstance(exc, XRDDataError):
            return str(exc)
        messages = {
            "substrate_calibration_peaks": localised(
                "Add at least two peaks.",
                "Ajoutez au moins deux pics.",
                "Добавьте не менее двух пиков.",
            ),
            "substrate_calibration_angles": localised(
                "Peak positions must lie between 0° and 180°.",
                "Les positions des pics doivent être comprises entre 0° et 180°.",
                "Положения пиков должны находиться между 0° и 180°.",
            ),
            "substrate_calibration_orders": localised(
                "Orders must be positive and must not repeat.",
                "Les ordres doivent être positifs et distincts.",
                "Порядки должны быть положительными и не должны повторяться.",
            ),
            "substrate_calibration_reference": localised(
                "Enter a true position between 0° and 180°.",
                "Saisissez une position vraie comprise entre 0° et 180°.",
                "Введите истинное положение между 0° и 180°.",
            ),
            "substrate_calibration_harmonic": localised(
                "The selected orders cannot belong to this harmonic series.",
                "Les ordres sélectionnés ne peuvent pas appartenir à cette série harmonique.",
                "Выбранные порядки не могут принадлежать этой серии отражений.",
            ),
            "substrate_calibration_reference_order": localised(
                "Select the order of the known reference peak.",
                "Sélectionnez l’ordre du pic de référence connu.",
                "Выберите порядок известного опорного пика.",
            ),
            "substrate_calibration_fit": localised(
                "The angular correction could not be fitted to these peaks.",
                "La correction angulaire ne peut pas être ajustée à ces pics.",
                "Не удалось рассчитать угловую коррекцию по этим пикам.",
            ),
            "substrate_calibration_scipy": localised(
                "SciPy is required for substrate peak correction.",
                "SciPy est requis pour la correction par les pics du substrat.",
                "Для коррекции по пикам подложки требуется SciPy.",
            ),
        }
        return messages.get(exc.code, str(exc))

    def calculate(self) -> None:
        target_text = self.true_position_edit.text().strip().replace(",", ".")
        try:
            true_position = float(target_text) if target_text else None
            reference_order = (
                int(self.reference_order_combo.currentData())
                if true_position is not None
                else None
            )
            calibration = fit_substrate_calibration(
                self._measured(),
                self._orders(),
                true_position=true_position,
                reference_order=reference_order,
            )
        except (TypeError, ValueError, ArithmeticError, XRDDataError) as exc:
            QMessageBox.critical(
                self,
                localised("Calibration error", "Erreur d’étalonnage", "Ошибка коррекции"),
                self._error_text(exc),
            )
            return
        self.calibration = calibration
        measured = np.asarray(self._measured(), dtype=float)
        applied = calibration.corrected(measured) - measured
        for row, (expected, correction, residual) in enumerate(
            zip(calibration.expected, applied, calibration.residuals)
        ):
            self.table.item(row, 2).setText(f"{expected:.8f}")
            self.table.item(row, 3).setText(f"{correction:+.8f}")
            self.table.item(row, 4).setText(f"{residual:+.8f}")
        if calibration.mode == "common_shift":
            equation = f"2θtrue = 2θmeas {calibration.x_shift:+.8f}°"
        else:
            equation = (
                f"2θtrue = {calibration.x_scale:.9f} · 2θmeas "
                f"{calibration.x_shift:+.8f}°"
            )
        self.result_label.setText(
            localised(
                f"{equation}; RMS residual = {calibration.rms:.6g}°",
                f"{equation} ; résidu RMS = {calibration.rms:.6g}°",
                f"{equation}; среднеквадратичный остаток = {calibration.rms:.6g}°",
            )
        )
        self._update_buttons()

    def _apply(self) -> None:
        if self.calibration is not None:
            self.apply_requested.emit(self.calibration)
            self.accept()
