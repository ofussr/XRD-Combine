"""Filters and batch selection for the parameter editor."""
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout, QWidget)

from ..localization import localised as tr


def family(name):
    if "." not in name:
        return "instrument"
    key = name.split(".")[-1]
    if key in ("a", "b", "c", "alpha", "beta", "gamma"):
        return "cell"
    if key in ("x", "y", "z"):
        return "xyz"
    if key == "occ":
        return "occ"
    if key == "B" or key.startswith("U"):
        return "adp"
    return "phase"


class ModelFilters(QWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.table = editor.table
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        line = QHBoxLayout()
        layout.addLayout(line)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(tr("Find parameter", "Rechercher", "Поиск параметра"))
        self.group = QComboBox()
        for key, label in [
            ("", tr("All parameters", "Tous", "Все параметры")),
            ("active", tr("Selected", "Sélection", "Отмеченные")),
            ("linked", tr("Linked", "Liés", "Связанные")),
            ("locked", tr("Locked", "Verrouillés", "Заблокированные")),
            ("instrument", tr("Instrument", "Instrument", "Прибор и сдвиг")),
            ("cell", tr("Unit cell", "Maille", "Ячейка")),
            ("phase", tr("Broadening & texture", "Largeur et texture", "Уширение и текстура")),
            ("xyz", tr("Coordinates", "Coordonnées", "Координаты")),
            ("occ", tr("Occupancies", "Occupations", "Заселённости")),
            ("adp", tr("Displacements", "Déplacements", "Смещения атомов"))]:
            self.group.addItem(label, key)
        line.addWidget(self.group)
        line.addWidget(self.search, 1)
        line = QHBoxLayout()
        layout.addLayout(line)
        self.mark = QPushButton(tr("Select visible", "Cocher la vue", "Отметить видимые"))
        self.clear = QPushButton(tr("Clear visible", "Décocher", "Снять отметки"))
        self.count = QLabel()
        self.bounds = QCheckBox(tr("Bounds", "Bornes", "Границы"))
        for w in (self.mark, self.clear, self.count, self.bounds):
            line.addWidget(w)
        self.mark.clicked.connect(lambda: self.apply(True))
        self.clear.clicked.connect(lambda: self.apply(False))
        self.search.textChanged.connect(self.refresh)
        self.group.currentIndexChanged.connect(self.refresh)
        self.bounds.toggled.connect(self.limits)
        self.table.itemChanged.connect(self.refresh)
        self.table.currentCellChanged.connect(self.describe)
        self.description = QLabel()
        self.description.setTextFormat(Qt.TextFormat.PlainText)
        self.description.setWordWrap(True)
        self.description.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.results = {}
        self.limits(False)

    def limits(self, show):
        for i in (3, 4):
            self.table.setColumnHidden(i, not show)

    def describe(self, *_):
        if self.editor._building:
            return
        i = self.table.currentRow()
        if i < 0 or self.table.isRowHidden(i) or self.table.item(i, 1) is None:
            self.description.clear()
            self.description.hide()
            return
        key = self.table.item(i, 1).text()
        flag = self.table.item(i, 0)
        if self.is_linked(key):
            state = tr("Linked", "Lié", "Связан")
        elif not flag.flags() & Qt.ItemFlag.ItemIsEnabled:
            state = tr("Locked by profile", "Verrouillé par le profil", "Закреплён профилем")
        elif flag.checkState() == Qt.CheckState.Checked:
            state = tr("Selected for refinement", "À affiner", "Отмечен для уточнения")
        else:
            state = tr("Fixed in manual fit", "Fixé en mode manuel", "Закреплён при ручном уточнении")
        lines = [f"{key}  ·  {state}"]
        if key in self.results:
            _, role, initial, value, error, *_ = self.results[key]
            title = {"linked": tr("Linked", "Lié", "Связан"),
                     "refined": tr("Refined", "Affiné", "Уточнён"),
                     "fixed": tr("Fixed", "Fixé", "Закреплён")}.get(role, role)
            start = "" if initial is None else f"{initial:.8g} → "
            result = f"{value:.8g}" + ("" if error is None else f" ± {error:.3g}")
            lines.append(tr("Last fit", "Dernier calcul", "Последний расчёт") +
                         f" · {title.lower()}   {start}{result}")
        self.description.setText("\n".join(lines))
        self.description.show()

    def is_linked(self, key):
        return key in self.editor.link_targets or (key == "fcj_h" and self.editor.equal_fcj.isChecked()
                                                    and self.editor.profile_mode.currentData() != "fixed")

    def refresh(self, *_):
        if self.editor._building:
            return
        text = self.search.text().strip().casefold()
        group = self.group.currentData()
        n = count = 0
        for key, row in self.editor.entries().items():
            flag = self.table.item(row, 0)
            checked = flag.checkState() == Qt.CheckState.Checked
            count += checked
            parts = key.split(".")
            phase = ""
            if parts[0].startswith("p") and parts[0][1:].isdigit():
                phase = self.editor.sources[int(parts[0][1:])][1]
            locked = not flag.flags() & Qt.ItemFlag.ItemIsEnabled
            show = (text in (key+" "+phase).casefold() and
                    (not group or group == family(key) or group == "active" and checked
                     or group == "linked" and self.is_linked(key) or group == "locked" and locked))
            self.table.setRowHidden(row, not show)
            n += bool(show and flag.flags() & Qt.ItemFlag.ItemIsEnabled)
        self.count.setText(f"{count}/{self.table.rowCount()}")
        self.mark.setEnabled(n > 0)
        self.clear.setEnabled(n > 0)
        self.describe()

    def apply(self, checked):
        with QSignalBlocker(self.table):
            for i in range(self.table.rowCount()):
                flag = self.table.item(i, 0)
                if not self.table.isRowHidden(i) and flag.flags() & Qt.ItemFlag.ItemIsEnabled:
                    flag.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.refresh()
        self.editor.remember()
