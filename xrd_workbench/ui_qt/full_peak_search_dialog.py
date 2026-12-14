"""Review of initial peaks from the full scan."""

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QHeaderView, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ..localization import localised, tr


class FullPeakSearchDialog(QDialog):
    preview_changed = Signal()

    def __init__(self, dataset: str, axis_name: str, centers: list[float],
                 heights: list[float], parent=None, *, lines: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle(localised(
            "Peaks across the full scan", "Pics sur tout le balayage", "Пики по всему диапазону",
        ))
        self.setModal(False)
        self.resize(410, 450)
        layout = QVBoxLayout(self)
        name = QLabel(dataset)
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.setWordWrap(True)
        layout.addWidget(name)
        note = QLabel(localised(
            "Checked peaks appear on the plot. Select a row to highlight its peak. "
            "Do Fit refines added peaks together with the background.",
            "Les pics cochés s’affichent sur le graphique. Sélectionnez une ligne pour mettre son pic "
            "en évidence. Do Fit ajuste les pics ajoutés avec le fond.",
            "Отмеченные пики видны на графике. Выберите строку, чтобы выделить её пик. "
            "Do Fit уточнит добавленные пики вместе с фоном.",
        ))
        note.setWordWrap(True)
        layout.addWidget(note)
        select_all = QCheckBox(localised("Select all", "Tout sélectionner", "Выбрать все"))
        select_all.setTristate(False)
        select_all.setChecked(True)
        layout.addWidget(select_all)
        table = self.table = QTableWidget(len(centers), 3 if lines is None else 4)
        table.setHorizontalHeaderLabels([
            tr("text.add"),
            f'{localised("Center", "Centre", "Положение")} ({axis_name})',
            localised("Estimated height", "Hauteur estimée", "Оценка высоты"),
            *([] if lines is None else [tr("text.line")]),
        ])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        locale = QLocale()
        locale.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator)
        for row, (center, height) in enumerate(zip(centers, heights, strict=True)):
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
                           | Qt.ItemFlag.ItemIsSelectable)
            check.setCheckState(Qt.CheckState.Checked)
            table.setItem(row, 0, check)
            table.setItem(row, 1, QTableWidgetItem(locale.toString(center, "g", 8)))
            table.setItem(row, 2, QTableWidgetItem(locale.toString(height, "g", 5)))
            if lines is not None:
                table.setItem(row, 3, QTableWidgetItem(lines[row]))
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        add = buttons.addButton(
            localised("Add selected", "Ajouter la sélection", "Добавить выбранные"),
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        def refresh():
            checked = len(self.selected_rows())
            add.setEnabled(bool(checked))
            state = (Qt.CheckState.Checked if checked == table.rowCount()
                     else Qt.CheckState.PartiallyChecked if checked else Qt.CheckState.Unchecked)
            select_all.blockSignals(True)
            select_all.setCheckState(state)
            select_all.blockSignals(False)
            self.preview_changed.emit()

        def toggle_all(checked):
            state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
            table.blockSignals(True)
            for row in range(table.rowCount()):
                table.item(row, 0).setCheckState(state)
            table.blockSignals(False)
            refresh()

        table.itemChanged.connect(refresh)
        table.currentCellChanged.connect(lambda *_args: self.preview_changed.emit())
        select_all.clicked.connect(toggle_all)
        layout.addWidget(buttons)

    def selected_rows(self) -> list[int]:
        return [row for row in range(self.table.rowCount())
                if self.table.item(row, 0).checkState() == Qt.CheckState.Checked]
