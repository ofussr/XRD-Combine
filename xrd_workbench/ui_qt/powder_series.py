"""Series setup, one on-demand scan editor and linked trends."""
from copy import deepcopy
from html import escape
import csv
import json
import math
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QObject, QRunnable, QThreadPool, Signal, QSignalBlocker
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QSplitter,
    QTableWidget, QTabWidget, QVBoxLayout, QWidget,
)

from ..io.powder_series import read_series, snapshots
from ..localization import localised as tr
from ..services.joint_fit import FitCancelled
from ..services.powder_series import Pattern, global_key, refine_series
from ..services.pdcif import apply_weights
from .powder_dialog import PowderDialog, _button, _entry, _fields, _number, draft_fit, default_draft

YES, NO = Qt.CheckState.Checked, Qt.CheckState.Unchecked
ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError)


def _line(layout):
    line = QHBoxLayout()
    layout.addLayout(line)
    return line


def _check(widget, value):
    widget.setFlags(widget.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    widget.setCheckState(YES if value else NO)
    return widget


def _note(text=""):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setWordWrap(True)
    return w


def _table():
    grid = QTableWidget()
    grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    grid.setAlternatingRowColors(True)
    return grid


def _all(box, value):
    for i in range(box.count()):
        box.item(i).setCheckState(YES if value else NO)


def select_scans(viewer, scans, selected):
    dlg = QDialog(viewer)
    dlg.setWindowTitle(tr("Measurements", "Mesures", "Измерения для уточнения"))
    dlg.resize(490, 340)
    layout = QVBoxLayout(dlg)
    layout.addWidget(_note(tr("Check several scans to open a series.", "Cochez plusieurs mesures pour une série.",
                              "Отметьте несколько измерений, чтобы открыть серию.")))
    box = QListWidget()
    layout.addWidget(box)
    for scan in scans:
        box.addItem(_check(QListWidgetItem(scan.name), True))
    actions = _line(layout)
    _button(tr("All", "Tout", "Все"), lambda: _all(box, True), actions)

    def single():
        _all(box, False)
        box.item(scans.index(selected) if selected else max(box.currentRow(), 0)).setCheckState(YES)

    _button(tr("Only current", "Active seule", "Только текущее"), single, actions)
    actions.addStretch()
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    actions.addWidget(buttons)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    box.itemChanged.connect(lambda: buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
        any(box.item(i).checkState() == YES for i in range(box.count()))))
    if dlg.exec():
        return [s for i, s in enumerate(scans) if box.item(i).checkState() == YES]
    return []


class _Signals(QObject):
    done = Signal(object)
    progress = Signal(int, int)


class _Run(QRunnable):
    def __init__(self, items, **options):
        super().__init__()
        self.items, self.options = items, options
        self.signals = _Signals()
        self.stop = Event()

    def run(self):
        try:
            result = refine_series(self.items, **self.options, cancel=self.stop.is_set,
                                   progress=self.signals.progress.emit)
        except Exception as exc:
            result = exc
        self.signals.done.emit(result)


class SeriesPanel(QWidget):
    def __init__(self, page):
        super().__init__(page)
        self.page, self.state, self.docs = page, page.state, page.store.documents
        self.opts = self.state.series_options
        self._phase_drafts = {}
        self.job = self.editor = self.saved = None
        self.retired = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._setup()
        self._model()
        self._results()
        footer = _line(layout)
        self.status = _note()
        footer.addWidget(self.status, 1)
        self.stop = _button(tr("Stop", "Arrêter", "Остановить"), self.cancel, footer)
        self.stop.setEnabled(False)
        self.run_button = _button("", self.start, footer)
        self.tabs.currentChanged.connect(self.switch)
        self.populate(0)
        self.refresh()
        self.restore()

    def _tab(self, name):
        w = QWidget()
        self.tabs.addTab(w, name)
        return QVBoxLayout(w)

    def _setup(self):
        layout = self._tab(tr("Measurements", "Mesures", "Измерения"))
        line = _line(layout)
        self.mode = QComboBox()
        self.mode.addItem(tr("Joint", "Simultané", "Совместное уточнение"), "joint")
        self.mode.addItem(tr("Sequential", "Séquentiel", "Последовательное уточнение"), "sequential")
        self.mode.setCurrentIndex(self.mode.findData(self.opts.get("mode", "joint")))
        line.addWidget(self.mode)
        self.auto = QCheckBox(tr("Auto selection", "Sélection auto", "Автовыбор параметров"))
        self.auto.setChecked(self.opts.get("auto", True))
        self.auto.setToolTip(tr("Use defaults if nothing is checked. Sequential refinement uses stages.",
            "Sans sélection, appliquer les valeurs par défaut. Étapes en mode séquentiel.",
            "Если ничего не отмечено, выбрать стандартные параметры. В последовательном режиме уточнять поэтапно."))
        line.addWidget(self.auto)
        line.addStretch()
        self.common = QCheckBox(tr("Same mass fractions", "Fractions massiques communes", "Общие массовые доли"))
        self.common.setChecked(self.opts.get("common", False))
        line.addWidget(self.common)
        self.hint = _note()
        layout.addWidget(self.hint)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        left = QWidget()
        split.addWidget(left)
        main = QVBoxLayout(left)
        main.setContentsMargins(0, 0, 3, 0)
        head = _line(main)
        head.addWidget(QLabel(tr("X axis", "Axe X", "Ось X")))
        self.axis = QLineEdit(self.opts.get("label", ""))
        self.axis.setPlaceholderText(tr("Scan number, time, temperature…", "Numéro, temps, température…",
                                       "Номер, время, температура…"))
        self.axis.setClearButtonEnabled(True)
        head.addWidget(self.axis)
        self.grid = _table()
        self.grid.setToolTip(tr("Double-click to edit. This panel remembers a draft per phase selection until closed.",
            "Double-cliquez pour modifier. Le panneau garde un modèle par sélection de phases jusqu’à sa fermeture.",
            "Двойной щелчок открывает модель. Пока панель открыта, для каждого набора фаз хранится свой черновик."))
        main.addWidget(self.grid)
        controls = _line(main)
        _button(tr("↑ Up", "↑ Monter", "↑ Выше"), lambda: self.move(-1), controls)
        _button(tr("↓ Down", "↓ Descendre", "↓ Ниже"), lambda: self.move(1), controls)
        controls.addStretch()
        _button(tr("Edit model", "Modifier le modèle", "Настроить модель"),
                lambda: self.open_row(self.grid.currentRow()), controls)
        self.sharing = QWidget()
        split.addWidget(self.sharing)
        split.setSizes([650, 235])
        col = QVBoxLayout(self.sharing)
        col.setContentsMargins(3, 0, 0, 0)
        col.addWidget(_note(tr("Shared parameters", "Paramètres communs", "Общие параметры")))
        self.shared = QListWidget()
        self.shared.setSpacing(2)
        col.addWidget(self.shared)
        row = _line(col)
        _button(tr("All", "Tout", "Все"), lambda: _all(self.shared, True), row)
        _button(tr("None", "Aucun", "Снять отметки"), lambda: _all(self.shared, False), row)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.common.toggled.connect(self.refresh)
        self.auto.toggled.connect(self.refresh)
        self.axis.textChanged.connect(self.axis_changed)
        self.grid.itemChanged.connect(self.change)
        self.grid.currentCellChanged.connect(self.selected_row)
        self.grid.cellDoubleClicked.connect(lambda i, j: self.open_row(i) if j == 0 else None)
        self.shared.itemChanged.connect(self.select_shared)

    def _model(self):
        self.model = self._tab(tr("Scan model", "Modèle", "Модель измерения"))
        row = _line(self.model)
        self.picker = QComboBox()
        self.picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.picker, 1)
        self.copy = _button(tr("Copy to matching scans", "Copier aux mesures compatibles",
                               "Скопировать для тех же фаз"), self.copy_model, row)
        self.copy.setToolTip(tr("Replace settings for identical phase sets. Keep exclusions and local background.",
            "Remplacer les réglages à phases identiques. Conserver exclusions et fond local.",
            "Заменить настройки измерений с теми же фазами. Интервалы исключения и исходный фон сохранятся."))
        self.picker.currentIndexChanged.connect(self.edit)
        self.empty = _note()
        self.model.addWidget(self.empty)

    def _results(self):
        layout = self._tab(tr("Series results", "Résultats de série", "Результаты серии"))
        row = _line(layout)
        self.metric = QComboBox()
        self.metric.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.metric, 1)
        _button("CSV", lambda: self.export(False), row)
        _button("JSON", lambda: self.export(True), row)
        self.summary = _note()
        layout.addWidget(self.summary)
        split = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(split)
        self.table = _table()
        split.addWidget(self.table)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMinimumHeight(105)
        self.plot.showGrid(x=True, y=True, alpha=.22)
        for key in ("bottom", "left"):
            self.plot.getAxis(key).setTextPen("#34475e")
            self.plot.getAxis(key).setPen("#75869a")
        split.addWidget(self.plot)
        split.setSizes([200, 320])
        self.table.cellDoubleClicked.connect(lambda i, _: self.open_row(i))
        self.metric.currentIndexChanged.connect(self.draw)
        self.tabs.setTabEnabled(2, False)

    def populate(self, selected):
        with QSignalBlocker(self.grid), QSignalBlocker(self.picker):
            self.picker.clear()
            labels = [tr("Measurement", "Mesure", "Измерение"), "X"] + [
                f"p{i} · {self.docs[uid].name}" for i, uid in enumerate(self.state.phase_uids)]
            self.grid.setColumnCount(len(labels))
            self.grid.setHorizontalHeaderLabels(labels)
            self.grid.setRowCount(len(self.state.patterns))
            for i, row in enumerate(self.state.patterns):
                name = self.docs[row.scan_uid].name
                self.picker.addItem(f"{i+1} · {name}")
                self.grid.setItem(i, 0, _entry(name))
                value = self.opts.get("axis", {}).get(row.scan_uid, "")
                self.grid.setItem(i, 1, _entry(value, True))
                for j, uid in enumerate(self.state.phase_uids, 2):
                    self.grid.setItem(i, j, _check(_entry(""), uid in row.phase_uids))
            self.grid.resizeColumnsToContents()
            self.grid.setColumnWidth(0, min(315, max(180, self.grid.columnWidth(0))))
            self.grid.setColumnWidth(1, 84)
            for i in range(2, len(labels)):
                self.grid.horizontalHeaderItem(i).setToolTip(labels[i])
                self.grid.setColumnWidth(i, min(180, max(76, self.grid.columnWidth(i))))
            self.grid.selectRow(selected)
            self.picker.setCurrentIndex(selected)

    def invalidate(self):
        self.state.invalidate_series()
        self.saved = None
        self.tabs.setTabEnabled(2, False)

    def selected_row(self, i, *_):
        if i >= 0 and self.tabs.currentIndex() == 0:
            with QSignalBlocker(self.picker):
                self.picker.setCurrentIndex(i)

    def move(self, delta):
        i = self.grid.currentRow()
        j = i+delta
        rows = self.state.patterns
        if i >= 0 and 0 <= j < len(rows):
            rows.insert(j, rows.pop(i))
            self.state.scan_uid = rows[0].scan_uid
            self.invalidate()
            self.populate(j)
            self.refresh()

    def change(self, item):
        i, j = item.row(), item.column()
        row = self.state.patterns[i]
        if j == 1:
            self.opts.setdefault("axis", {})[row.scan_uid] = item.text().strip()
            self.axis_changed()
        elif j >= 2:
            drafts = self._phase_drafts.setdefault(row.scan_uid, {})
            old = row.draft
            drafts[tuple(row.phase_uids)] = old, row.last_result
            row.phase_uids = [uid for k, uid in enumerate(self.state.phase_uids, 2)
                              if self.grid.item(i, k).checkState() == YES]
            key = tuple(row.phase_uids)
            restored = key in drafts
            row.draft, row.last_result = drafts.pop(key, ({}, None))
            if not restored and key and old:
                # A local p0 can describe a different phase after a toggle.
                # Never silently transfer atom constraints or phase parameters.
                sources = [(k, self.docs[k].name, self.docs[k].payload) for k in key]
                try:
                    d = default_draft(sources)
                except ERRORS:
                    pass  # The same incomplete source is diagnosed by refresh().
                else:
                    for k in ("degree", "budget", "mono", "exclude", "slit", "hint",
                              "profile_mode", "equal_fcj"):
                        if k in old:
                            d[k] = old[k]
                    for k in d["parameters"]:
                        if "." not in k and k in old["parameters"]:
                            d["parameters"][k] = old["parameters"][k].copy()
                    row.draft = d
            self.invalidate()
            self.refresh()
            if self.run_button.isEnabled():
                self.status.setText(tr("Draft restored.", "Modèle restauré.", "Черновик восстановлен.")
                    if restored else tr("New phase selection. Check phase parameters and rules.",
                    "Nouvelle sélection. Vérifiez les paramètres de phase et les règles.",
                    "Новый набор фаз. Проверьте параметры фаз и ограничения."))

    def coordinates(self):
        values = [self.opts.get("axis", {}).get(uid, "") for uid in self.state.scans]
        if not any(values):
            return list(range(1, len(values)+1))
        try:
            coords = [_number(x) for x in values]
            if all(math.isfinite(x) for x in coords):
                return coords
        except ValueError:
            pass
        raise ValueError(tr("Enter X in every row or clear all X values to use row numbers.",
            "Remplissez toute la colonne X ou videz-la pour utiliser les numéros.",
            "Заполните X во всех строках или очистите весь столбец для нумерации по порядку."))

    def axis_changed(self):
        self.opts["label"] = self.axis.text().strip()
        try:
            self.coordinates()
            if self.saved:
                self.tabs.setTabEnabled(2, True)
                self.draw()
            self.status.clear()
        except ValueError as exc:
            self.status.setText(str(exc))
            self.plot.clear()
            self.table.clearContents()
            self.tabs.setTabEnabled(2, False)

    def prepare(self):
        lines = self.page.radiation_settings.lines()
        for i, row in enumerate(self.state.patterns):
            doc = self.docs[row.scan_uid]
            sources = [(uid, self.docs[uid].name, self.docs[uid].payload) for uid in row.phase_uids]
            try:
                if not sources or not all(p.crystal.atoms for _, _, p in sources):
                    raise ValueError(tr("Select structural CIFs for this row.",
                        "Choisissez des CIF structuraux.", "Для этой строки нужны CIF с атомными позициями."))
                hint = row.background.values(doc.payload.x) if row.background is not None else None
                phases, opts, recipe = draft_fit(row.draft, sources, hint)
                if opts["mode"] != "rietveld":
                    raise ValueError(tr("Select Rietveld.", "Choisissez Rietveld.", "Выберите метод Ритвельда."))
                ids = tuple(self.state.phase_uids.index(k) for k in row.phase_uids)
                x = doc.payload.x*row.x_scale+row.x_shift
                apply_weights(doc.payload, x, opts)
                item = Pattern(x, doc.payload.y.copy(), phases, lines, ids, opts)
                yield item, doc.name, sources, recipe
            except ERRORS as exc:
                raise ValueError(f"#{i+1} · {doc.name} — {exc}") from exc

    def refresh(self):
        joint = self.mode.currentData() == "joint"
        rows = self.state.patterns
        same = all(row.phase_uids == rows[0].phase_uids for row in rows)
        self.common.setVisible(joint)
        self.common.setEnabled(same)
        self.sharing.setVisible(joint)
        if not same:
            with QSignalBlocker(self.common):
                self.common.setChecked(False)
        self.common.setToolTip(tr("Requires identical phases. Intensity remains local to each scan.",
            "Phases identiques requises. Intensités indépendantes.",
            "Нужны одинаковые наборы фаз. Общая интенсивность у каждого измерения своя."))
        self.opts.update(mode=self.mode.currentData(), auto=self.auto.isChecked(), common=self.common.isChecked())
        self.hint.setText(tr(
            "Check phases per row. Only marked parameters are shared. Each scan has its own background and intensity.",
            "Cochez les phases par ligne. Seuls les paramètres cochés sont communs. Fond et intensité restent indépendants.",
            "Отметьте фазы в таблице, общие параметры справа. Фон и интенсивность у каждого измерения свои.")
            if joint else tr("The previous fit supplies starting values for the next scan, from top to bottom.",
                "Chaque mesure reprend les valeurs affinées de la précédente, de haut en bas.",
                "Уточнение идёт сверху вниз. Найденные параметры служат начальными значениями для следующей строки."))
        self.run_button.setText(tr("Refine jointly", "Affiner ensemble", "Уточнить совместно") if joint else
                                tr("Refine in order", "Affiner en série", "Уточнить по порядку"))
        self.status.clear()
        self.run_button.setEnabled(False)
        with QSignalBlocker(self.shared):
            self.shared.clear()
            try:
                available, free = [], []
                for item, *_ in self.prepare():
                    available.append({item.key(k) for k in item.options["initial"]})
                    free.append({item.key(k) for k in item.selections(self.auto.isChecked())})
                for k in sorted(set.union(*free)):
                    relevant = [k in choice for model, choice in zip(available, free) if k in model]
                    if len(relevant) >= 2 and all(relevant):
                        self.shared.addItem(_check(QListWidgetItem(k), k in self.opts.get("shared", [])))
                self.select_shared()
                self.run_button.setEnabled(True)
                if joint and not self.shared.count():
                    self.status.setText(tr("Select parameters in the scan models to share them.",
                        "Sélectionnez des paramètres dans les modèles pour les partager.",
                        "Для совместного уточнения параметра отметьте его в моделях измерений."))
            except ERRORS as exc:
                self.status.setText(str(exc))

    def select_shared(self):
        self.opts["shared"] = [self.shared.item(i).text() for i in range(self.shared.count())
                               if self.shared.item(i).checkState() == YES]

    def switch(self, index):
        if index == 1:
            self.edit(self.picker.currentIndex())
        else:
            self.close_editor()
            if index == 0:
                self.refresh()

    def open_row(self, i):
        if i >= 0:
            if self.tabs.currentIndex() == 2 and self.saved:
                self.state.patterns[i].last_result = self.saved[0]["ids"][i]
            with QSignalBlocker(self.picker):
                self.picker.setCurrentIndex(i)
            self.tabs.setCurrentIndex(1)

    def close_editor(self):
        if self.editor is not None:
            self.editor.retired = True
            self.model.removeWidget(self.editor)
            self.editor.hide()
            self.editor.deleteLater()
            self.editor = None

    def edit(self, i):
        self.close_editor()
        if i < 0:
            return
        row = self.state.patterns[i]
        self.grid.selectRow(i)
        self.copy.setEnabled(False)
        self.status.clear()
        self.empty.setText(tr("Select at least one phase.", "Choisissez une phase.",
                              "Отметьте хотя бы одну фазу в таблице."))
        self.empty.setVisible(not row.phase_uids)
        if not row.phase_uids:
            return
        doc = self.docs[row.scan_uid]
        scan = SimpleNamespace(uid=doc.uid, name=doc.name, scan=doc.payload,
                               x_scale=row.x_scale, x_shift=row.x_shift)
        e = self.editor = PowderDialog(self.page, scan, [self.docs[k] for k in row.phase_uids], state=row)
        for w in (e.run_button, e.auto_button, e.stop_button, e.stability, e.attach_button, e.forget):
            w.hide()
        if not e.history.count():
            for w in (e.history, e.recall, e.export):
                w.hide()
        e.attachment_form.setRowVisible(e.attach, False)
        if all(p.crystal.atoms for _, _, p in e.sources):
            e.mode.setCurrentIndex(0)
            e.mode.hide()
        else:
            e.mode.setEnabled(False)
        self.model.addWidget(e, 1)
        if all(p.crystal.atoms for _, _, p in e.sources):
            self.run_button.setEnabled(True)
        self.copy.setEnabled(any(r is not row and r.phase_uids == row.phase_uids for r in self.state.patterns))
        e.show()

    def copy_model(self):
        e = self.editor
        if not e:
            return
        d = e.current_draft()
        count = 0
        for row in self.state.patterns:
            if row is not e.state and row.phase_uids == e.state.phase_uids:
                local = row.draft
                row.draft = deepcopy(d)
                row.draft.update(exclude=local.get("exclude", ""), hint=local.get("hint", True))
                count += 1
        self.status.setText(tr("Updated models", "Modèles modifiés", "Обновлено моделей")+f" · {count}")

    def start(self):
        if self.job or self.retired:
            return
        if self.editor:
            self.editor.remember()
        shared_before = self.opts.get("shared", [])
        self.refresh()
        if not self.run_button.isEnabled():
            return
        joint = self.opts["mode"] == "joint"
        if joint and shared_before != self.opts["shared"]:
            self.tabs.setCurrentIndex(0)
            self.status.setText(tr("Shared selection changed. Review before running.",
                "Vérifiez les nouveaux paramètres communs.", "Список общих параметров изменился. Проверьте выбор."))
            return
        try:
            self.coordinates()
            self.prepared = list(self.prepare())
        except ERRORS as exc:
            self.status.setText(str(exc))
            return
        self.job = _Run([p[0] for p in self.prepared], mode=self.opts["mode"], auto=self.opts["auto"],
                        shared=self.opts["shared"] if joint else (), common_fractions=joint and self.opts["common"])
        self.job.signals.progress.connect(self.progress)
        self.job.signals.done.connect(self.finish)
        self.tabs.setEnabled(False)
        self.page.radiation_selector.setEnabled(False)
        self.run_button.setEnabled(False)
        self.stop.setEnabled(True)
        self.status.setText(tr("Calculating…", "Calcul…", "Идёт расчёт…"))
        QThreadPool.globalInstance().start(self.job)

    def progress(self, i, n):
        if self.job and not self.retired:
            self.status.setText((f"{i}/{n} · "+self.prepared[i-1][1]) if n else
                                tr("Evaluations", "Évaluations", "Вычислений")+f" · {i}")

    def cancel(self):
        if self.job:
            self.job.stop.set()

    def retire(self):
        self.retired = True
        self.cancel()
        self.close_editor()

    def finish(self, run):
        if self.retired:
            return
        stopped = self.job.stop.is_set()
        self.job = None
        self.stop.setEnabled(False)
        self.tabs.setEnabled(True)
        self.run_button.setEnabled(True)
        self.page.radiation_selector.setEnabled(True)
        try:
            if stopped or isinstance(run, FitCancelled):
                self.status.setText(tr("Stopped", "Arrêté", "Остановлено"))
                return
            if isinstance(run, Exception):
                self.status.setText(str(run))
                return
            records, group = snapshots(self.state, run, self.prepared)
            drafts = []
            for row, fit, (_, _, sources, _) in zip(self.state.patterns, run.fits, self.prepared):
                d = deepcopy(row.draft) or default_draft(sources)
                for k, v in fit.parameters.items():
                    d["parameters"][k][1] = f"{v:.15g}"
                    if k.endswith(".size_nm"):
                        d["phases"][int(k.split(".")[0][1:])][0] = f"{v:.15g}"
                drafts.append(d)
            self.close_editor()
            _fields(self.page).setdefault("results", []).extend([*records, group])
            for row, rec, draft in zip(self.state.patterns, records, drafts):
                row.draft, row.last_result = draft, rec["id"]
            self.opts["result"] = group["id"]
            self.restore()
            if self.saved:
                self.tabs.setCurrentIndex(2)
                self.status.setText(tr("Double-click a row to inspect the profile.",
                    "Double-cliquez sur une ligne pour voir le profil.",
                    "Двойной щелчок по строке открывает профиль и разностную кривую."))
        except ERRORS as exc:
            self.status.setText(str(exc))
        finally:
            self.prepared = None

    def restore(self):
        try:
            self.saved = read_series(self.state, self.docs, self.page.radiation_settings.lines(),
                                     _fields(self.page).get("results", []))
            if not self.saved:
                if self.opts.get("result"):
                    self.status.setText(tr("Inputs have changed.", "Données modifiées.", "Исходные данные изменились."))
                return
            group, results = self.saved
            stats = group["statistics"]
            joint = group["mode"] == "joint"
            title = tr("Joint", "Simultané", "Совместно") if joint else tr("Sequential", "En série", "По порядку")
            label = f'{title}   ·   Rwp {stats["rwp"]:.3%}   ·   GoF {stats["gof"]:.3f}   ·   ν {stats["dof"]}'
            if joint:
                label += f'   ·   {tr("Rank", "Rang", "Ранг")} {stats["rank"]}/{len(stats["names"])}'
            active = stats.get("at_bounds", []) if joint else [f"#{i+1}.{k}" for i, d in enumerate(results)
                                                                 for k in d["at_bounds"]]
            if active:
                label += "   ·   "+tr("At bounds", "Aux bornes", "На границе")+" "+", ".join(active[:5])
            pairs = stats.get("correlated", []) if joint else [p for d in results for p in d["correlated"]]
            if pairs:
                label += f"   ·   |r| > 0.98 × {len(pairs)}"
            self.summary.setText(label)
            self.summary.setToolTip("\n".join([*active, *(f"{a} ↔ {b}  {v:.5f}" for a,b,v in pairs)]))
            self.collect(results)
            with QSignalBlocker(self.metric):
                self.metric.clear()
                for key in dict.fromkeys(k for row in self.values for k in row):
                    self.metric.addItem(self.labels.get(key, key), key)
                self.metric.setCurrentIndex(max(0, self.metric.findData(self.opts.get("metric", ""))))
            try:
                self.coordinates()
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            self.tabs.setTabEnabled(2, True)
            self.draw()
        except ERRORS as exc:
            self.saved = None
            self.tabs.setTabEnabled(2, False)
            self.status.setText(str(exc))

    def collect(self, results):
        self.labels = {"Rwp": "Rwp, %", "Rp": "Rp, %"}
        self.values = []
        for i, uid in enumerate(self.state.phase_uids):
            self.labels[f"p{i}.wt"] = f"p{i} · {self.docs[uid].name}, %"
        for row, d in zip(self.state.patterns, results):
            ids = tuple(self.state.phase_uids.index(k) for k in row.phase_uids)
            values = {"Rwp": (100*d["rwp"], None), "Rp": (100*d["rp"], None)}
            for i, pid in enumerate(ids):
                std = d["fraction_esd"]
                values[f"p{pid}.wt"] = 100*d["fractions"][i], 100*std[i] if std else None
                values[f"p{pid}.scale"] = d["amplitudes"][i], d["esd"].get(f"p{i}.scale")
            for key, val in d["parameters"].items():
                name = global_key(ids, key)
                values[name] = val, d["esd"].get(key)
            self.values.append(values)

    def data_rows(self, keys):
        name = self.opts.get("label") or tr("Number", "Numéro", "Номер")
        header = [tr("Measurement", "Mesure", "Измерение"), name]
        for k in keys:
            label = self.labels.get(k, k)
            header.extend((label, "σ "+label))
        yield header
        for uid, x, vals in zip(self.state.scans, self.coordinates(), self.values):
            yield [self.docs[uid].name, x, *(v for k in keys for v in vals.get(k, (None, None)))]

    def draw(self):
        if not self.saved or self.metric.currentIndex() < 0:
            return
        key = self.opts["metric"] = self.metric.currentData()
        keys = list(dict.fromkeys(["Rwp", key, *(k for k in self.labels if k.endswith(".wt"))]))
        rows = self.data_rows(keys)
        header = next(rows)
        self.table.setRowCount(len(self.values))
        self.table.setColumnCount(len(header))
        self.table.setHorizontalHeaderLabels(header)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                self.table.setItem(i, j, _entry("—" if v is None else v if j == 0 else f"{v:.7g}"))
        for j in range(len(header)):
            self.table.setColumnHidden(j, j >= 3 and j % 2 == 1 and
                all(v.get(keys[(j-3)//2], (None,None))[1] is None for v in self.values))
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(0, min(300, self.table.columnWidth(0)))
        self.plot.clear()
        self.plot.setLabel("bottom", escape(header[1]))
        self.plot.setLabel("left", escape(self.metric.currentText()))
        x = np.array(self.coordinates(), dtype=float)
        y, err = np.array([v.get(key, (None, None)) for v in self.values], float).T
        self.plot.plot(x, y, pen=pg.mkPen("#176a9b", width=2), symbol="o", symbolSize=8,
                       symbolBrush="#16877b", symbolPen="w", connect="finite")
        mask = np.isfinite(err) & (err > 0)
        if mask.any():
            self.plot.addItem(pg.ErrorBarItem(x=x[mask], y=y[mask], top=err[mask], bottom=err[mask],
                                             pen=pg.mkPen("#276b70", width=1.5)))
        # A shared fraction can differ in the last bit after back-conversion.
        # Avoid magnifying roundoff into a spurious trend.
        self.plot.enableAutoRange()
        for axis, vals in ((0, x), (1, y)):
            finite = vals[np.isfinite(vals)]
            if not len(finite):
                continue
            center = float(np.mean(finite))
            half = max(.01*abs(center), 1.e-6)
            if np.ptp(finite) <= max(abs(center), 1.)*1.e-12:
                if axis == 1 and mask.any():
                    half = max(half, 1.15*float(err[mask].max()))
                setter = self.plot.setYRange if axis else self.plot.setXRange
                setter(center-half, center+half, padding=0)

    def export(self, detailed):
        ext = "json" if detailed else "csv"
        name, _ = QFileDialog.getSaveFileName(self, "XRD Combine", "series."+ext, f"{ext.upper()} (*.{ext})")
        if not name:
            return
        try:
            keys = [self.metric.itemData(i) for i in range(self.metric.count())]
            header, *rows = self.data_rows(keys)
            group, profiles = self.saved
            stats = group["statistics"]
            header.extend(("series_mode", "series_Rwp", "series_GoF", "at_bounds", "warnings"))
            for row, profile in zip(rows, profiles, strict=True):
                row.extend((group["mode"], stats["rwp"], stats["gof"],
                            " | ".join(profile["at_bounds"]), " | ".join(profile["warnings"])))
            if detailed:
                data = dict(**group, columns=header, rows=rows, profiles=profiles,
                            phase_names=[self.docs[k].name for k in self.state.phase_uids],
                            phase_indices=[[self.state.phase_uids.index(k) for k in r.phase_uids]
                                           for r in self.state.patterns])
                Path(name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
            else:
                with open(name, "w", newline="", encoding="utf-8-sig") as file:
                    csv.writer(file).writerows([header, *rows])
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
