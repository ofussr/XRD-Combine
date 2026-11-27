"""Review of suggested background steps: checked rows are accepted."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHBoxLayout, QInputDialog, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ..localization import localised


@dataclass
class StepRow:
    position: float
    width: float
    height: float | None     # None when not known yet (accepted earlier, not refitted)
    source: str              # "edge", "data", "manual" or "accepted"
    parent: float | None = None
    checked: bool = True


def _source_text(row: StepRow) -> str:
    if row.source == "edge" and row.parent is not None:
        return localised(f"filter edge of the peak at {row.parent:.2f}°",
                         f"seuil du filtre du pic à {row.parent:.2f}°",
                         f"край фильтра от пика {row.parent:.2f}°")
    return {
        "data": localised("found in the data", "trouvé dans les données", "найдена по данным"),
        "manual": localised("added by hand", "ajouté à la main", "добавлена вручную"),
        "accepted": localised("accepted earlier", "acceptée auparavant", "принята ранее"),
        "rejected": localised("rejected earlier", "rejetée auparavant", "отклонена ранее"),
    }.get(row.source, row.source)


class BackgroundStepsDialog(QDialog):
    """Checkbox list of steps; unchecking rejects a step, OK applies the choice.

    ``refine`` turns an approximate position typed by the user into a fitted
    step row, or raises ValueError when no step can be fitted there.
    ``preview_changed`` reports the checked positions so the plot can mark them.
    """

    preview_changed = Signal(object)

    def __init__(self, rows: list[StepRow], *, refine: Callable[[float], StepRow],
                 unit: str = "°", parent=None) -> None:
        super().__init__(parent)
        self.rows = list(rows)
        self._refine = refine
        self._unit = unit
        self.setWindowTitle(localised("Background steps", "Marches du fond", "Ступеньки фона"))
        self.resize(560, 300)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(localised(
            "Checked steps become part of the background. Unchecked ones are remembered "
            "and not suggested again.",
            "Les marches cochées font partie du fond. Les marches décochées sont mémorisées "
            "et ne seront plus proposées.",
            "Отмеченные ступеньки станут частью фона. Снятые запоминаются и больше "
            "не предлагаются.",
        )))
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels((
            localised("Position", "Position", "Положение"),
            localised("Step height", "Hauteur", "Высота скачка"),
            localised("Source", "Origine", "Источник"),
        ))
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._item_changed)
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        self.add_button = QPushButton(localised("Add…", "Ajouter…", "Добавить…"))
        self.add_button.clicked.connect(self._add)
        actions.addWidget(self.add_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._populate()

    def _populate(self) -> None:
        self.table.blockSignals(True)
        self.rows.sort(key=lambda row: row.position)
        self.table.setRowCount(len(self.rows))
        for index, row in enumerate(self.rows):
            position = QTableWidgetItem(f"{row.position:.3f}{self._unit}")
            position.setFlags(position.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            position.setCheckState(Qt.CheckState.Checked if row.checked
                                   else Qt.CheckState.Unchecked)
            height = QTableWidgetItem("—" if row.height is None else f"{row.height:+.4g}")
            source = QTableWidgetItem(_source_text(row))
            for column, cell in enumerate((position, height, source)):
                self.table.setItem(index, column, cell)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self.preview_changed.emit(self.checked_positions())

    def _item_changed(self, cell: QTableWidgetItem) -> None:
        if cell.column() != 0 or not 0 <= cell.row() < len(self.rows):
            return
        self.rows[cell.row()].checked = cell.checkState() == Qt.CheckState.Checked
        self.preview_changed.emit(self.checked_positions())

    def _add(self) -> None:
        value, accepted = QInputDialog.getDouble(
            self, localised("Add a step", "Ajouter une marche", "Добавить ступеньку"),
            localised("Approximate position:", "Position approximative :",
                      "Примерное положение:"),
            self.rows[-1].position if self.rows else 20.0, -1e6, 1e6, 3)
        if not accepted:
            return
        try:
            row = self._refine(float(value))
        except ValueError:
            QMessageBox.warning(self, self.windowTitle(), localised(
                "No sharp step can be fitted near this position.",
                "Aucune marche nette ne peut être ajustée près de cette position.",
                "Рядом с этим положением нельзя подогнать резкую ступеньку."))
            return
        self.rows = [r for r in self.rows if abs(r.position - row.position) > 0.05]
        self.rows.append(row)
        self._populate()

    def checked_positions(self) -> list[float]:
        return [row.position for row in self.rows if row.checked]

    def accepted_steps(self) -> tuple[tuple[float, float], ...]:
        return tuple((row.position, row.width) for row in self.rows if row.checked)

    def rejected_positions(self) -> tuple[float, ...]:
        return tuple(row.position for row in self.rows if not row.checked)
