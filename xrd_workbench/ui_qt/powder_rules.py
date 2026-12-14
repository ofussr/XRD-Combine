"""Editors for exact links, occupancy balances and weighted restraints."""
from copy import deepcopy
import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..localization import localised as tr
from ..services.powder_model import shared_sites
from ..services.whole_pattern import Geometry, Link, Restraint


def _titles():
    return dict(link=tr("Link", "Relation", "Связь"),
                sum=tr("Occupancies", "Occupations", "Заселённости"),
                linear=tr("Linear restraint", "Contrainte linéaire", "Линейное ограничение"),
                distance=tr("Distance", "Distance", "Расстояние"),
                angle=tr("Angle", "Angle", "Угол"))


def _num(field):
    value = float(field.text().strip().replace(",", "."))
    if not math.isfinite(value):
        raise ValueError(tr("Invalid value", "Valeur invalide", "Недопустимое значение"))
    return value


def _combo(options, selected=None):
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(12)
    box.setMaxVisibleItems(18)
    for label, key in options:
        box.addItem(label, key)
    if selected is not None:
        box.setCurrentIndex(box.findData(selected))
    return box


def _button(layout, title, action):
    button = QPushButton(title)
    button.clicked.connect(action)
    button.setAutoDefault(False)
    layout.addWidget(button)
    return button


def _buttons(dlg, layout):
    dlg.problem = QLabel()
    dlg.problem.setTextFormat(Qt.TextFormat.PlainText)
    dlg.problem.setWordWrap(True)
    layout.addWidget(dlg.problem)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    layout.addWidget(buttons)


def _describe(key, row, phases):
    if key == "links":
        src = [row["source"], *row.get("others", [])]
        if (row["target"].endswith(".occ") and row.get("multiplier") == -1
                and all(k.endswith(".occ") for k in src)):
            return "sum", " + ".join([row["target"], *src])+f" = {row.get('offset', 0):g}"
        names = " + ".join(src)
        return "link", f"{row['target']} = {row.get('multiplier', 1):g} × ({names}) + {row.get('offset', 0):g}"
    if key == "restraints":
        names = " + ".join(f"{v:g} × {k}" for k, v in row["terms"].items())
        return "linear", f"{names} = {row['target']:g} ± {row['sigma']:g}"
    i = row["phase"]
    labels = []
    for idx, shift in zip(row["atoms"], row["shifts"]):
        label = phases[i].document.crystal.atoms[idx].label if (
            0 <= i < len(phases) and 0 <= idx < len(phases[i].document.crystal.atoms)) else "?"
        move = " ["+" ".join(map(str, shift))+"]" if any(shift) else ""
        labels.append(f"{label} #{idx}{move}")
    angle = len(labels) == 3
    return ("angle" if angle else "distance",
            f"p{i}  "+" – ".join(labels)+f" = {row['target']:g} ± {row['sigma']:g} "+("°" if angle else "Å"))


class RuleForm(QDialog):
    """Edit a single rule in a private copy. No formula interpreter."""

    def __init__(self, parent, kind, row=None):
        super().__init__(parent)
        self.kind, self.phases = kind, parent.phases
        self.setWindowTitle(_titles()[kind])
        self.resize(600, 300)
        self.keys = [(key, key) for key in parent.keys if kind != "sum" or key.endswith(".occ")]
        if kind == "sum" and not row:
            used = {r["target"] for k, r in parent.rows if k == "links"}
            for i, phase in enumerate(parent.phases):
                crystal = phase.document.crystal
                occ = {a.label+".occ": a.occupancy for a in crystal.atoms}
                for group in shared_sites(crystal):
                    names = [f"p{i}."+s for s in group]
                    if not used.intersection(names) and all(k in parent.keys for k in names):
                        row = dict(target=names[-1], source=names[0], others=names[1:-1],
                                   offset=min(1., round(sum(occ[k] for k in group), 12)))
                        break
                if row:
                    break
        row = row or {}
        layout = QVBoxLayout(self)
        self.form = form = QFormLayout()
        layout.addLayout(form)
        self.terms = []
        if kind in ("link", "sum"):
            self.dest = _combo(self.keys, row.get("target"))
            form.addRow(tr("Dependent variable", "Variable dépendante", "Зависимый параметр"), self.dest)
            if kind == "sum":
                note = QLabel(tr("Total = 1 for full occupancy. Use a smaller total for vacancies.",
                                 "Total = 1 pour un site plein. Réduire le total pour des lacunes.",
                                 "Сумма 1 соответствует полной заселённости. Для вакансий укажите меньшую сумму."))
                note.setWordWrap(True)
                form.addRow(note)
                self.total = QLineEdit(str(row.get("offset", 1)))
                form.addRow(tr("Total occupancy", "Occupation totale", "Сумма заселённостей"), self.total)
            else:
                self.mult = QLineEdit(str(row.get("multiplier", 1)))
                self.offset = QLineEdit(str(row.get("offset", 0)))
                form.addRow(tr("Multiplier", "Facteur", "Множитель"), self.mult)
                form.addRow(tr("Offset", "Décalage", "Слагаемое"), self.offset)
            terms = [(row.get("source"), 1)]+[(s, 1) for s in row.get("others", [])]
        else:
            self.target = QLineEdit(str(row.get("target", {"distance": 2, "angle": 90}.get(kind, 1))))
            self.sigma = QLineEdit(str(row.get("sigma", 1 if kind == "angle" else .01)))
            unit = {"distance": " (Å)", "angle": " (°)"}.get(kind, "")
            form.addRow(tr("Target", "Cible", "Целевое значение")+unit, self.target)
            form.addRow("σ"+unit, self.sigma)
            terms = list(row.get("terms", {None: 1}).items())
        if kind in ("distance", "angle"):
            self.phase = _combo([(f"p{i}  {p.document.source.stem}", i) for i, p in enumerate(self.phases)
                                 if p.document.crystal.atoms], row.get("phase"))
            form.addRow(tr("Phase", "Phase", "Фаза"), self.phase)
            form.addRow(QLabel(tr("Choose symmetry images and integer cell translations (a, b, c).",
                                  "Choisir les images et les translations entières (a, b, c).",
                                  "Выберите образы атомов и целые сдвиги по a, b, c.")))
            self.images = []
            for j in range(3 if kind == "angle" else 2):
                bar = QHBoxLayout()
                atom = _combo([])
                bar.addWidget(atom, 3)
                spins = []
                for k in range(3):
                    spin = QSpinBox()
                    spin.setRange(-999, 999)
                    if row:
                        spin.setValue(row["shifts"][j][k])
                    spins.append(spin)
                    bar.addWidget(spin)
                self.images.append((atom, spins))
                form.addRow("ABC"[j], bar)
            self.phase.currentIndexChanged.connect(self._images)
            self._images()
            if row:
                for idx, (box, _) in zip(row["atoms"], self.images):
                    box.setCurrentIndex(box.findData(idx))
        else:
            self.rows = QVBoxLayout()
            layout.addWidget(QLabel(tr("Source parameters", "Paramètres sources", "Исходные параметры")))
            layout.addLayout(self.rows)
            for key, coefficient in terms:
                self.add_term(key, coefficient)
            _button(layout, tr("+ Parameter", "+ Paramètre", "+ Параметр"), lambda: self.add_term())
        layout.addStretch()
        _buttons(self, layout)

    def _images(self, *_):
        phase = self.phase.currentData()
        if phase is None:
            return
        atoms = self.phases[phase].document.crystal.atoms
        for j, (box, _) in enumerate(self.images):
            box.clear()
            for i, atom in enumerate(atoms):
                coords = " ".join(f"{x:.4f}" for x in atom.fractional)
                box.addItem(f"#{i}  {atom.label}  ({coords})", i)
            box.setCurrentIndex(min(j, len(atoms)-1))

    def add_term(self, key=None, number=1):
        widget = QWidget()
        bar = QHBoxLayout(widget)
        bar.setContentsMargins(0, 0, 0, 0)
        box = _combo(self.keys, key)
        if key is None:
            selected = {c.currentData() for c, _, _ in self.terms}
            if self.kind != "linear":
                selected.add(self.dest.currentData())
            box.setCurrentIndex(next((i for i in range(box.count()) if box.itemData(i) not in selected), -1))
        value = QLineEdit(str(number))
        if self.kind == "linear":
            bar.addWidget(value, 1)
            bar.addWidget(QLabel("×"))
        bar.addWidget(box, 3)
        term = (box, value, widget)
        self.terms.append(term)

        def remove():
            self.terms.remove(term)
            self.rows.removeWidget(widget)
            widget.deleteLater()
        _button(bar, "−", remove).setMaximumWidth(36)
        self.rows.addWidget(widget)

    def value(self):
        if self.kind in ("distance", "angle", "linear"):
            value, sigma = _num(self.target), _num(self.sigma)
            if sigma <= 0:
                raise ValueError("σ > 0")
        if self.kind in ("distance", "angle"):
            phase = self.phase.currentData()
            ids = [w.currentData() for w, _ in self.images]
            moves = [[s.value() for s in spins] for _, spins in self.images]
            if (phase is None or None in ids or value <= 0 or self.kind == "angle" and value > 180
                    or len({(i, *v) for i, v in zip(ids, moves)}) != len(ids)):
                raise ValueError(tr("Check geometry", "Vérifier la géométrie", "Проверьте геометрию"))
            return "geometry", dict(phase=phase, atoms=ids, shifts=moves, target=value, sigma=sigma)
        names = [c.currentData() for c, _, _ in self.terms]
        if not names or None in names or len(set(names)) != len(names):
            raise ValueError(tr("Select distinct parameters", "Choisir des paramètres distincts",
                                "Выберите разные параметры"))
        if self.kind == "linear":
            terms = {c.currentData(): _num(v) for c, v, _ in self.terms}
            if not any(terms.values()):
                raise ValueError("Σ |c| > 0")
            return "restraints", dict(terms=terms, target=value, sigma=sigma)
        dest = self.dest.currentData()
        if not dest or dest in names:
            raise ValueError(tr("Check the dependent variable", "Vérifier la variable dépendante",
                                "Проверьте зависимый параметр"))
        if self.kind == "sum":
            factor, offset = -1., _num(self.total)
            if not 0 <= offset <= 1:
                raise ValueError("0 ≤ Σ occ ≤ 1")
        else:
            factor, offset = _num(self.mult), _num(self.offset)
        result = dict(target=dest, source=names[0], multiplier=factor, offset=offset)
        if len(names) > 1:
            result["others"] = names[1:]
        return "links", result

    def accept(self):
        try:
            self.rule = self.value()
        except ValueError as exc:
            self.problem.setText(str(exc))
            return
        super().accept()


class RulesDialog(QDialog):
    def __init__(self, parent, phases, keys, extra):
        super().__init__(parent)
        self.phases, self.keys = phases, keys
        self.rows = [(k, deepcopy(r)) for k, items in extra.items() for r in items]
        self.setWindowTitle(tr("Links and restraints", "Relations et contraintes", "Связи и ограничения"))
        self.resize(850, 430)
        layout = QVBoxLayout(self)
        note = QLabel(tr("Exact links and occupancy totals determine dependent variables. Other rules use σ.",
                         "Les relations exactes et les occupations imposent les variables dépendantes. Les autres règles utilisent σ.",
                         "Связи и суммы заселённостей задают зависимые параметры точно. Для остальных ограничений задаётся σ."))
        note.setWordWrap(True)
        layout.addWidget(note)
        bar = QHBoxLayout()
        for kind, title in _titles().items():
            b = _button(bar, "+ "+title, lambda checked=False, k=kind: self.edit(k))
            if kind in ("distance", "angle"):
                b.setEnabled(any(p.document.crystal.atoms for p in phases) and any(k.endswith(".occ") for k in keys))
            if kind == "sum":
                b.setEnabled(sum(k.endswith(".occ") for k in keys) >= 2)
        layout.addLayout(bar)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([tr("Type", "Type", "Тип"), tr("Rule", "Règle", "Условие")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(lambda *_: self.edit())
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        _button(actions, tr("Edit", "Modifier", "Изменить"), lambda: self.edit())
        _button(actions, tr("Remove", "Retirer", "Удалить"), self.remove)
        _button(actions, "↑", lambda: self.move(-1))
        _button(actions, "↓", lambda: self.move(1))
        actions.addStretch()
        layout.addLayout(actions)
        _buttons(self, layout)
        self.refresh()

    def refresh(self, selected=0):
        self.table.setRowCount(len(self.rows))
        for i, (group, row) in enumerate(self.rows):
            kind, label = _describe(group, row, self.phases)
            for j, text in enumerate((_titles()[kind], label)):
                field = QTableWidgetItem(text)
                field.setToolTip(text)
                self.table.setItem(i, j, field)
        if self.rows:
            self.table.selectRow(min(selected, len(self.rows)-1))
        self.table.resizeRowsToContents()

    def remove(self):
        i = self.table.currentRow()
        if i >= 0:
            self.rows.pop(i)
            self.refresh(i)

    def move(self, offset):
        i = self.table.currentRow()
        if i >= 0 and 0 <= i+offset < len(self.rows):
            self.rows.insert(i+offset, self.rows.pop(i))
            self.refresh(i+offset)

    def edit(self, kind=None):
        i = self.table.currentRow()
        row = None
        if kind is None:
            if i < 0:
                return
            group, row = self.rows[i]
            kind = _describe(group, row, self.phases)[0]
        editor = RuleForm(self, kind, row)
        if editor.exec():
            if row is None:
                i = len(self.rows)
                self.rows.append(editor.rule)
            else:
                self.rows[i] = editor.rule
            self.refresh(i)

    def value(self):
        result = {}
        for group, row in self.rows:
            result.setdefault(group, []).append(row)
        links = [Link(**row) for row in result.get("links", [])]
        pending = {link.target for link in links}
        if len(pending) != len(links):
            raise ValueError(tr("Duplicate target", "Cible répétée", "Повторяется зависимый параметр"))
        for link in links:
            if link.target not in self.keys or any(k not in self.keys or k in pending for k in link.sources):
                raise ValueError(tr("Check link order, names or cycles", "Vérifier l’ordre, les noms et les cycles",
                                    "Проверьте порядок связей, имена параметров и отсутствие циклов"))
            pending.remove(link.target)
        for row in result.get("restraints", []):
            if any(k not in self.keys for k in Restraint(**row).terms):
                raise ValueError(tr("Unknown parameter", "Paramètre inconnu", "Неизвестный параметр"))
        for row in result.get("geometry", []):
            g = Geometry(**row)
            if not 0 <= g.phase < len(self.phases) or any(
                    not 0 <= i < len(self.phases[g.phase].document.crystal.atoms) for i in g.atoms):
                raise ValueError(tr("Check atom selection", "Vérifier les atomes", "Проверьте выбранные атомы"))
        return result

    def accept(self):
        try:
            self.value()
        except (ValueError, KeyError, TypeError) as exc:
            self.problem.setText(str(exc))
            return
        super().accept()
