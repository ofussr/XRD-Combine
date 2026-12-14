"""Whole-pattern analysis for a Viewer measurement and its visible phases."""
from __future__ import annotations

from dataclasses import replace
from html import escape
import json
from pathlib import Path
from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QPainterPath
from PySide6.QtCore import Qt, QObject, QRunnable, QThreadPool, Signal, QSignalBlocker
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QScrollArea, QSizePolicy, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
    QSplitter, QStyledItemDelegate, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..io.powder_result import (
    KIND, fingerprint, instrument_record, read_instrument, record, stored_profile, write_profile,
    profile_statistics, parameter_rows, write_parameters,
)
from ..localization import localised as tr3
from ..models.displacement import EIGHT_PI2
from ..models.viewer import is_two_theta
from ..io.refined_cif import write_refined_cif
from .powder_rules import RulesDialog
from .powder_diagnostics import diagnostic_lines
from ..services.powder_diagnostics import check_stability
from ..services.pdcif import apply_weights, refinement_error
from ..services.joint_fit import FitCancelled
from ..services.powder_corrections import Footprint, absorption_inputs
from ..services.powder_model import Instrument, instrument_parameters, shared_sites
from ..services.whole_pattern import (
    PROFILE_KEYS, Geometry, Link, Phase, Restraint, attach_structure, automatic_refine, parameters, refine,
)


class _NumberDelegate(QStyledItemDelegate):
    """Compact numbers on screen. Keep every input digit available in the editor."""
    def displayText(self, value, locale):
        try:
            return f"{_number(str(value)):.7g}"
        except (ValueError, TypeError):
            return str(value)


class _Signals(QObject):
    done = Signal(object)
    progress = Signal(int, float)
    stage = Signal(int, int)
    check = Signal(int, int)


class _Job(QRunnable):
    def __init__(self, x, y, phases, lines, opts, automatic=False, stability=False):
        super().__init__()
        self.args = (x, y, phases, lines)
        self.opts = opts
        self.automatic = automatic
        self.stability = stability
        self.signals = _Signals()
        self.stop = Event()

    def run(self):
        try:
            opts = dict(self.opts, cancel=self.stop.is_set, progress=self.signals.progress.emit)
            if self.automatic:
                result = automatic_refine(*self.args, **opts, on_stage=self.signals.stage.emit)
            else:
                result = refine(*self.args, **opts)
            if self.stability:
                result.diagnostics["stability"] = check_stability(
                    result, *self.args, on_check=self.signals.check.emit, **opts)
        except Exception as exc:
            result = exc
        self.signals.done.emit(result)


def _button(text, slot, layout):
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(slot)
    layout.addWidget(button)
    return button


def _entry(value, editable=False):
    item = QTableWidgetItem(str(value))
    if not editable:
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


def _edit(text=""):
    w = QLineEdit(text)
    w.setClearButtonEnabled(True)
    return w


def _number(text):
    return float(text.strip().replace(",", "."))


def phase_options(d, sources):
    result = []
    for i, (_, _, doc) in enumerate(sources):
        size, axis, order, mu, diameter = (s.strip() for s in d["phases"][i])
        result.append(Phase(doc, size_nm=_number(size) if size else None,
                            axis=tuple(map(int, axis.split())), harmonic_order=int(order or 0),
                            mu_cm=_number(mu) if mu else None, diameter_um=_number(diameter) if diameter else None,
                            stephens=i in d.get("stephens", []), adp=d["adp"][i] if "adp" in d else "B"))
    return result


def default_draft(sources):
    specs = parameters([Phase(doc) for _, _, doc in sources])
    return dict(mode="rietveld", degree=5, budget=100, mono="", exclude="", slit="", hint=True,
                phases=[["", "0 0 1", "", "", ""] for _ in sources], adp=["cif"]*len(sources),
                extra="", parameters={k: ["0", f"{v.value:.12g}", str(v.low), str(v.high)]
                                      for k, v in specs.items()})


def draft_fit(d, sources, hint):
    """Use one interpretation of the controls for visible and unopened models."""
    d = d or default_draft(sources)
    phases = phase_options(d, sources)
    use_hint = hint is not None and d["hint"]
    values = {k: _number(row[1]) for k,row in d["parameters"].items()}
    vary = [k for k,row in d["parameters"].items() if row[0] == "1"]
    limits = {k: (_number(row[2]), _number(row[3])) for k,row in d["parameters"].items()}
    extra = json.loads(d["extra"].strip() or "{}")
    if not isinstance(extra, dict) or set(extra)-{"links", "restraints", "geometry"}:
        raise ValueError("Invalid rules")
    mono = d["mono"].strip()
    excluded = []
    for interval in d["exclude"].split(";"):
        if interval.strip():
            lo, hi = map(_number, interval.split())
            excluded.append((lo, hi))
    for i, phase in enumerate(phases):
        key = f"p{i}.size_nm"
        if phase.size_nm is not None and key not in values:
            raise ValueError(tr3("Apply phase options first", "Appliquez les options de phase",
                                 "Сначала примените параметры фаз"))
    profile_mode = d.get("profile_mode", "free")
    if d.get("equal_fcj", False) and profile_mode != "fixed":
        values["fcj_h"] = values["fcj_s"]
    config = dict(mode=d["mode"], initial=values, vary=vary, bounds=limits,
                  profile_mode=profile_mode,
                  excluded=excluded, background_degree=d["degree"],
                  monochromator=_number(mono) if mono else None, max_nfev=d["budget"])
    slit = d["slit"].strip()
    if set(parameters(phases, mode=config["mode"])) != set(values):
        raise ValueError(tr3("Apply phase options first", "Appliquez les options de phase",
                             "Сначала примените параметры фаз"))
    recipe = dict(**config, extra=extra, slit=slit, viewer_background=use_hint,
                       equal_fcj=d.get("equal_fcj", False),
                       phases=[dict(size_nm=p.size_nm, axis=p.axis, harmonic_order=p.harmonic_order,
                                    mu_cm=p.mu_cm, diameter_um=p.diameter_um,
                                    stephens=p.stephens, adp=p.adp) for p in phases])
    if slit:
        try:
            config["footprint"] = Footprint(*map(_number, slit.split()))
        except (TypeError, ValueError) as exc:
            raise ValueError(tr3("Enter radius, full divergence angle and specimen length.",
                                 "Indiquez le rayon, l’ouverture et la longueur de l’échantillon.",
                                 "Введите радиус, полный угол расходимости и длину образца через пробел.")) from exc
    absorption_inputs(phases, config["mode"])
    if use_hint:
        config["background_hint"] = hint
    config["links"] = [Link(**item) for item in extra.get("links", [])]
    if d.get("equal_fcj", False) and profile_mode != "fixed":
        config["links"].append(Link("fcj_h", "fcj_s"))
    config["restraints"] = ([Restraint(**item) for item in extra.get("restraints", [])] +
                            [Geometry(**item) for item in extra.get("geometry", [])])
    return phases, config, recipe


def _fields(viewer):
    instance = viewer.store.instance
    if callable(instance):
        instance = instance(viewer.workspace)
    return instance.session_fields


def open_powder(viewer):
    selected = viewer._selected_item()
    scans = [s for s in viewer.viewer_state.visible_scans() if is_two_theta(s.scan.axis_name)]
    if any(s is selected for s in scans) and (issue := refinement_error(selected.scan)):
        from ..localization import data_error_text
        QMessageBox.information(viewer, "pdCIF", data_error_text(issue))
        return
    scans = [s for s in scans if refinement_error(s.scan) is None]
    item = next((s for s in scans if s is selected), scans[0] if len(scans) == 1 else None)
    shown = viewer.viewer_state.visible_phases()
    if len(scans) > 1 and shown:
        from .powder_series import select_scans
        chosen = select_scans(viewer, scans, item)
        if chosen:
            viewer.window().open_refinement(viewer, chosen if len(chosen)>1 else chosen[0], shown)
        return
    if not item or not shown:
        QMessageBox.information(viewer, tr3("Refinement", "Affinement", "Уточнение"), tr3(
            "Select a visible 2θ measurement and show one or more phases.",
            "Sélectionnez une mesure 2θ visible et affichez au moins une phase.",
            "Выберите видимое измерение 2θ и покажите хотя бы одну фазу."))
        return
    viewer.window().open_refinement(viewer, item, shown)


class PowderDialog(QDialog):
    def __init__(self, viewer, item, shown, *, state=None):
        super().__init__(viewer)
        self.state = state
        self.retired = self._building = False
        self.hint = None
        self.peaks = []
        if state is not None:
            self.setWindowFlags(Qt.WindowType.Widget)
            if state.background is not None:
                self.hint = state.background.values(item.scan.x)
            self.peaks = [(x*item.x_scale+item.x_shift, width*item.x_scale) for x, width in state.peaks]
        self.viewer, self.item = viewer, item
        self.sources = [(p.uid, p.name, viewer.store.documents[p.uid].payload) for p in shown]
        self.lines = viewer.radiation_settings.lines()
        self.x = item.scan.x * item.x_scale + item.x_shift
        self.y = item.scan.y.copy()
        self.job = self.result = self.latest = None
        self.setWindowTitle(tr3("Refinement", "Affinement", "Уточнение") + " · " + item.name)
        self.resize(1150, 740)
        layout = QVBoxLayout(self)
        if state is not None:
            layout.setContentsMargins(0, 0, 0, 0)
        self.split = QSplitter()
        layout.addWidget(self.split)
        self.tabs = QTabWidget()
        self.split.addWidget(self.tabs)
        settings = QWidget()
        left = QVBoxLayout(settings)
        self.tabs.addTab(settings, tr3("Model", "Modèle", "Модель"))
        self.mode = QComboBox()
        for label, key in [("Rietveld", "rietveld"), ("Pawley", "pawley"), ("Le Bail", "le_bail")]:
            self.mode.addItem(label, key)
        if any(not p[2].crystal.atoms for p in self.sources):
            self.mode.setCurrentIndex(1)
        left.addWidget(self.mode)
        info = QLabel(tr3("Original intensities · transformed 2θ", "Intensités originales · 2θ transformé",
                          "Исходные интенсивности · преобразованная ось 2θ") + "\n" +
                      "  ".join(f"{line} {wave:g} Å × {weight:g}" for line, wave, weight in self.lines))
        info.setTextFormat(Qt.TextFormat.PlainText)
        info.setWordWrap(True)
        left.addWidget(info)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([tr3("Vary", "Libre", "Уточнять"),
                                              tr3("Parameter", "Paramètre", "Параметр"),
                                              tr3("Value", "Valeur", "Значение"), "Min", "Max"])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setMinimumSectionSize(40)
        for column in (2, 3, 4):
            self.table.setItemDelegateForColumn(column, _NumberDelegate(self.table))
        from .powder_controls import ModelFilters
        self.filters = ModelFilters(self)
        left.addWidget(self.filters)
        left.addWidget(self.table)
        left.addWidget(self.filters.description)
        self.phase_info = QLabel()
        self.phase_info.setTextFormat(Qt.TextFormat.PlainText)
        self.phase_info.setWordWrap(True)
        left.addWidget(self.phase_info)
        self.stability = QCheckBox(tr3("Check stability", "Vérifier la stabilité", "Проверить устойчивость"))
        self.stability.setToolTip(tr3(
            "Two other starts and a blocked prediction check. Up to four extra fits. The original result is kept.",
            "Deux autres départs et un contrôle par blocs. Jusqu’à quatre ajustements supplémentaires. Résultat initial conservé.",
            "Два других старта и прогноз по исключённым участкам. До четырёх дополнительных расчётов. Основной результат сохраняется."))
        left.addWidget(self.stability)
        self._options()
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        results = QWidget()
        output = QVBoxLayout(results)
        output.addWidget(self.details)
        self.export_phase = QComboBox()
        self.export_phase.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.export_phase.setMinimumContentsLength(12)
        output.addWidget(self.export_phase)
        export_bar = QHBoxLayout()
        output.addLayout(export_bar)
        self.cif_button = _button(tr3("Save new CIF", "Nouveau CIF", "Сохранить новый CIF"),
                                  self.export_cif, export_bar)
        self.open_cif_button = _button(tr3("Save and open in Structures", "Enregistrer et ouvrir dans Structures",
                                         "Сохранить и открыть в «Структурах»"),
                                       lambda: self.export_cif(True), export_bar)
        self.tabs.addTab(results, tr3("Results", "Résultats", "Результаты"))
        right = QWidget()
        body = QVBoxLayout(right)
        self.graph = pg.PlotWidget(background=None)
        self.graph.setLabel("bottom", "2θ", units="°")
        self.graph.setLabel("left", tr3("Intensity", "Intensité", "Интенсивность"))
        from .powder_plots import style_profile
        self.diff = pg.PlotWidget(background=None)
        style_profile(self.palette(), self.graph, self.diff)
        self.diff.setLabel("left", "ΔI")
        self.diff.getAxis("left").enableAutoSIPrefix(False)
        self.diff.setLabel("bottom", "2θ", units="°")
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.addWidget(self.graph)
        plots.addWidget(self.diff)
        plots.setSizes([420, 120])
        plots.setChildrenCollapsible(False)
        body.addWidget(plots, 1)
        self.stats = QLabel()
        self.stats.setTextFormat(Qt.TextFormat.PlainText)
        self.stats.setWordWrap(True)
        self.stats.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.addWidget(self.stats)
        self.split.addWidget(right)
        self.split.setSizes([465, 685])
        self.split.setChildrenCollapsible(False)
        self.plot()
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.history = QComboBox()
        self.history.setMinimumContentsLength(12)
        self.history.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        actions.addWidget(self.history, 1)
        self.recall = _button(tr3("Restore", "Restaurer", "Вернуть"), self.restore, actions)
        self.forget = _button(tr3("Remove", "Retirer", "Удалить"), self.remove, actions)
        self.save = _button(tr3("Keep in project", "Garder dans le projet", "В проект"), self.keep, actions)
        self.figure_button = _button("PNG / SVG", self._export_graph, actions)
        self.figure_button.setEnabled(False)
        self.export = _button("CSV / JSON", self.export_result, actions)
        self.export.setToolTip(tr3("Export the displayed result as profile, parameter table or JSON.",
                                   "Exporter le résultat affiché en profil, paramètres ou JSON.",
                                   "Сохранить показанный результат расчёта. Доступны профиль, параметры и JSON."))
        actions = QHBoxLayout()
        layout.addLayout(actions)
        actions.addStretch()
        self.run_button = _button(tr3("Refine", "Affiner", "Уточнить"), self.run, actions)
        self.run_button.setDefault(state is None)
        self.auto_button = _button(tr3("Auto-refine", "Auto-affinement", "Автоуточнение"),
                                   lambda: self.run(automatic=True), actions)
        self.auto_button.setToolTip(tr3(
            "Refine checked parameters in stages. If none are checked, use zero, cell, W, X, asymmetry, U, V, Y.",
            "Affiner par étapes les paramètres cochés. Sans sélection, utiliser zéro, maille, W, X, asymétrie, U, V, Y.",
            "Уточнять отмеченные параметры поэтапно. Без отметок — нуль, ячейка, W, X, асимметрия, U, V, Y."))
        self.default_auto_tip = self.auto_button.toolTip()
        self.stage_text = ""
        self.stop_button = _button(tr3("Stop", "Arrêter", "Остановить"), self.stop, actions)
        self.mode.currentIndexChanged.connect(self.rebuild)
        self._refresh_history()
        self.busy(False)
        self.rebuild()
        if self.state is not None:
            self.save.hide()
            self._load_state()

    def _load_state(self):
        d = self.state.draft
        for i, row in enumerate(self._records):
            if row["id"] == self.state.last_result:
                self.history.setCurrentIndex(i)
                self.restore()
                break
        if d:
            self._read_rules(d["extra"])
            self.stability.setChecked(d.get("stability", False))
            for i, row in enumerate(d["phases"]):
                self._set_adp(i, d["adp"][i] if "adp" in d else "B")
                self.phase_table.item(i, 6).setCheckState(Qt.CheckState.Checked
                    if i in d.get("stephens", []) else Qt.CheckState.Unchecked)
                for j, text in enumerate(row, 1):
                    self.phase_table.item(i, j).setText(text)
            self.mode.setCurrentIndex(self.mode.findData(d["mode"]))
            self.rebuild()
            self.degree.setValue(d["degree"])
            self.budget.setValue(d["budget"])
            self.mono.setText(d["mono"])
            self.slit.setText(d["slit"])
            self.exclude.setText(d["exclude"])
            self.use_hint.setChecked(self.hint is not None and d["hint"])
            for key, i in self.entries().items():
                row = d["parameters"].get(key)
                if row:
                    self.table.item(i, 0).setCheckState(
                        Qt.CheckState.Checked if row[0] == "1" else Qt.CheckState.Unchecked)
                    for j, text in enumerate(row[1:], 2):
                        self.table.item(i, j).setText(text)
            self._set_profile_mode(d.get("profile_mode", "free"), d.get("equal_fcj", False))
            if self.latest:
                self.summary(self.latest["data"])
        for signal in (self.table.itemChanged, self.phase_table.itemChanged, self.mode.currentIndexChanged,
                       self.degree.valueChanged, self.budget.valueChanged, self.mono.textChanged,
                       self.exclude.textChanged, self.slit.textChanged,
                       self.use_hint.toggled, self.stability.toggled):
            signal.connect(self.remember)

    def remember(self, *_):
        if self.state is None or self._building or self.retired:
            return
        self.state.draft = self.current_draft()

    def current_draft(self):
        fields = {}
        for key, i in self.entries().items():
            flag = self.table.item(i, 0).checkState() == Qt.CheckState.Checked
            fields[key] = [str(int(flag)), *(self.table.item(i, j).text() for j in (2, 3, 4))]
        return dict(
            parameters=fields, mode=self.mode.currentData(), degree=self.degree.value(),
            stability=self.stability.isChecked(),
            profile_mode=self.profile_mode.currentData(), equal_fcj=self.equal_fcj.isChecked(),
            stephens=[i for i in range(len(self.sources))
                      if self.phase_table.item(i, 6).checkState() == Qt.CheckState.Checked],
            budget=self.budget.value(), mono=self.mono.text(), exclude=self.exclude.text(),
            adp=[box.currentData() for box in self.adp_boxes],
            extra=self.extra_text, slit=self.slit.text(), hint=self.use_hint.isChecked(),
            phases=[[self.phase_table.item(i, j).text() for j in range(1, 6)]
                    for i in range(len(self.sources))])

    def _set_adp(self, i, mode):
        box = self.adp_boxes[i]
        with QSignalBlocker(box):
            box.setCurrentIndex(box.findData(mode))

    def _changed_adp(self, *_):
        if not self._building:
            self.rebuild()

    def _read_rules(self, text):
        self.extra_text = text
        self.link_targets = set()
        self.rule_links = []
        self.rule_error = False
        try:
            extra = json.loads(text.strip() or "{}")
            if not isinstance(extra, dict) or set(extra)-{"links", "restraints", "geometry"}:
                raise ValueError()
            for key, cls in (("links", Link), ("restraints", Restraint), ("geometry", Geometry)):
                if not isinstance(extra.get(key, []), list):
                    raise ValueError()
                for row in extra.get(key, []):
                    cls(**row)
            self.rule_links = [Link(**row) for row in extra.get("links", [])]
            self.link_targets = {c.target for c in self.rule_links}
            self.rule_info.setText(tr3("Rules", "Règles", "Задано условий")+" — "+
                                   str(sum(map(len, extra.values()))))
        except (ValueError, KeyError, TypeError, AttributeError):
            self.rule_error = True
            self.rule_info.setText(tr3("Invalid saved rules", "Règles enregistrées invalides",
                                       "Ошибка в сохранённых ограничениях"))

    def _sync_links(self, item=None):
        if self._building or not self.rule_links or (item is not None and item.column() != 2):
            return
        rows = self.entries()
        with QSignalBlocker(self.table):
            try:
                vals = {k: _number(self.table.item(i, 2).text()) for k, i in rows.items()}
                for link in self.rule_links:
                    vals[link.target] = link.evaluate(vals)
                    self.table.item(rows[link.target], 2).setText(str(vals[link.target]))
            except (KeyError, ValueError, TypeError):
                return

    def edit_rules(self):
        try:
            extra = {} if self.rule_error else json.loads(self.extra_text.strip() or "{}")
            dlg = RulesDialog(self, self.phases(), list(self.entries()), extra)
            if dlg.exec():
                self._read_rules(json.dumps(dlg.value(), ensure_ascii=False))
                self._lock_profile()
                self.remember()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self.status.setText(str(exc))

    def _profile_controls(self, form):
        self.profile_mode = QComboBox()
        for key, title in (
            ("free", tr3("Free profile", "Profil libre", "Свободный профиль")),
            ("calibrate", tr3("Calibrate with standard", "Étalonnage", "Калибровка по эталону")),
            ("fixed", tr3("Fixed profile", "Profil fixé", "Фиксированный профиль")),
        ):
            self.profile_mode.addItem(title, key)
        form.addRow(tr3("Instrument", "Instrument", "Прибор"), self.profile_mode)
        self.equal_fcj = QCheckBox(tr3("FCJ with equal ratios", "FCJ à rapports égaux",
                                      "FCJ с равными отношениями") + "  S/L = H/L")
        form.addRow(self.equal_fcj)
        self.profile_tip = QLabel()
        self.profile_tip.setWordWrap(True)
        self.profile_tip.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        form.addRow(self.profile_tip)
        self.profile_mode.currentIndexChanged.connect(self._lock_profile)
        self.equal_fcj.toggled.connect(self._toggle_axial)
        self.table.itemChanged.connect(self._sync_axial)
        self.table.itemChanged.connect(self._sync_links)

    def _sync_axial(self, item):
        if self._building or not self.equal_fcj.isChecked() or item.column() != 2:
            return
        fields = self.entries()
        if item.row() == fields.get("fcj_s"):
            self.table.item(fields["fcj_h"], 2).setText(item.text())

    def _toggle_axial(self, enabled):
        if self._building:
            return
        if enabled:
            try:
                ratio = _number(self.table.item(self.entries()["fcj_s"], 2).text())
            except ValueError:
                ratio = 0.
            ratio = ratio if 0 < ratio <= .2 else .02
            self.set_values(dict(fcj_s=ratio, fcj_h=ratio, asymmetry=1.))
        else:
            self.set_values(dict(fcj_s=0., fcj_h=0.))
        self._lock_profile()

    def _lock_profile(self, *_):
        mode = self.profile_mode.currentData()
        fixed, calibration = mode == "fixed", mode == "calibrate"
        self.equal_fcj.setDisabled(fixed)
        self.mono.setReadOnly(fixed)
        if hasattr(self, "estimate_button"):
            self.estimate_button.setDisabled(fixed)
        message = {
            "free": tr3("Choose variables in Model. FCJ ratios are axial half-lengths divided by radius.",
                        "Choisir les variables dans Modèle. FCJ utilise les demi-longueurs axiales divisées par le rayon.",
                        "Выбор параметров в «Модели». Для FCJ укажите отношения осевых полудлин к радиусу."),
            "calibrate": tr3("One standard. Keep its known cell fixed. Clear size, strain and displacement.",
                             "Un étalon à maille fixée. Sans taille, déformation ni déplacement.",
                             "Одна эталонная фаза с известной ячейкой. Уберите размер, микродеформацию и смещение."),
            "fixed": tr3("Instrument fixed. With no selection, auto fits the cell and enabled broadening terms.",
                         "Instrument fixé. Sans sélection, affinement de la maille et des élargissements activés.",
                         "Профиль закреплён. Без отметок уточняются ячейка и выбранные параметры уширения образца."),
        }[mode]
        self.profile_tip.setText(message)
        if hasattr(self, "auto_button"):
            self.auto_button.setToolTip(self.default_auto_tip if mode == "free" and not self.equal_fcj.isChecked()
                                        else message)
        old = self._building
        self._building = True
        tied = self.equal_fcj.isChecked()
        for key, row in self.entries().items():
            locked = fixed and key in PROFILE_KEYS
            dependent = key in self.link_targets or (tied and key in ("fcj_h", "asymmetry"))
            active = not (locked or dependent or (calibration and key not in PROFILE_KEYS))
            flag = self.table.item(row, 0)
            if not active:
                flag.setCheckState(Qt.CheckState.Unchecked)
            flag.setFlags(flag.flags() | Qt.ItemFlag.ItemIsEnabled if active
                          else flag.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            for column in (2, 3, 4):
                entry = self.table.item(row, column)
                entry.setFlags(entry.flags() & ~Qt.ItemFlag.ItemIsEditable if locked or dependent
                               else entry.flags() | Qt.ItemFlag.ItemIsEditable)
        self._building = old
        self._sync_links()
        self.filters.refresh()
        if not old and self.state is not None and self.isVisible():
            self.remember()

    def _set_profile_mode(self, mode, tied):
        self._building = True
        self.profile_mode.setCurrentIndex(self.profile_mode.findData(mode))
        self.equal_fcj.setChecked(tied)
        self._building = False
        self._lock_profile()

    def _options(self):
        panel = QWidget()
        form = QFormLayout(panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        self.tabs.addTab(scroll, tr3("Profile", "Profil", "Профиль"))
        self._profile_controls(form)
        self.slit = _edit()
        self.slit.setPlaceholderText("240 0.5 20")
        form.addRow(tr3("R (mm), slit (°), length (mm)", "R (mm), fente (°), longueur (mm)",
                        "R (мм), щель (°), длина (мм)"), self.slit)
        optics = self.item.scan.metadata.get("powder_optics", {})
        if isinstance(optics, dict) and optics:
            self._show_optics(form, optics)
        self.use_hint = QCheckBox(tr3("Viewer background + polynomial", "Fond de la visionneuse + polynôme",
                                      "Фон из просмотрщика + полином"))
        self.use_hint.setEnabled(self.hint is not None)
        self.use_hint.setChecked(self.hint is not None)
        self.use_hint.toggled.connect(self.plot)
        form.addRow(self.use_hint)
        if self.peaks:
            self.estimate_button = _button(tr3("Estimate W from peaks", "Estimer W à partir des pics",
                        "Оценить W по ширине пиков") + f" ({len(self.peaks)})", self.estimate_w, form)
        self.degree = QSpinBox()
        self.degree.setRange(0, 30)
        self.degree.setValue(5)
        form.addRow(tr3("Chebyshev degree", "Degré de Chebyshev", "Степень полинома Чебышёва"), self.degree)
        self.mono = _edit()
        form.addRow(tr3("Monochromator 2θ (°)", "Monochromateur 2θ (°)", "Монохроматор 2θ (°)"), self.mono)
        self.exclude = _edit()
        self.exclude.setPlaceholderText("10 15; 70 72")
        form.addRow(tr3("Exclude 2θ (°)", "Exclure 2θ (°)", "Исключить 2θ (°)"), self.exclude)
        self.budget = QSpinBox()
        self.budget.setRange(1, 2000)
        self.budget.setValue(100)
        form.addRow(tr3("Evaluation limit", "Limite d’évaluations", "Предел вычислений"), self.budget)
        buttons = QHBoxLayout()
        form.addRow(buttons)
        _button(tr3("Load instrument", "Charger instrument", "Загрузить профиль"), self.load_inst, buttons)
        _button(tr3("Save instrument", "Enregistrer instrument", "Сохранить профиль"), self.save_inst, buttons)
        self.rules_button = _button(tr3("Edit links and restraints…", "Relations et contraintes…",
                                       "Связи и ограничения…"), self.edit_rules, form)
        self.rule_info = QLabel()
        self.rule_info.setWordWrap(True)
        self.rule_info.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(self.rule_info)
        self._read_rules("")
        phases = QWidget()
        phase_layout = QVBoxLayout(phases)
        form = QFormLayout()
        phase_layout.addLayout(form)
        phase_layout.addStretch()
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(phases)
        self.tabs.addTab(scroll, tr3("Phases", "Phases", "Фазы"))
        labels = QLabel("\n".join(f"p{i}    {p[1]}" for i, p in enumerate(self.sources)))
        labels.setWordWrap(True)
        labels.setTextFormat(Qt.TextFormat.PlainText)
        self.phase_labels = labels
        labels.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        form.addRow(labels)
        self.phase_table = QTableWidget(len(self.sources), 8)
        self.adp_boxes = []
        self.phase_table.setHorizontalHeaderLabels(["p", "L", "March (h k l)", "H", "μ", "D", "S", "ADP"])
        self.phase_table.horizontalHeader().setMinimumSectionSize(24)
        self.phase_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col, width in ((0, 30), (2, 76), (3, 30), (6, 30), (7, 80)):
            self.phase_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.phase_table.setColumnWidth(col, width)
        self.phase_table.verticalHeader().hide()
        self.phase_table.setMaximumHeight(max(98, min(210, 30+32*len(self.sources))))
        for i, (_, name, _) in enumerate(self.sources):
            self.phase_table.setItem(i, 0, _entry(f"p{i}"))
            self.phase_table.setItem(i, 1, _entry("", True))
            self.phase_table.setItem(i, 2, _entry("0 0 1", True))
            for j in range(3, 6):
                self.phase_table.setItem(i, j, _entry("", True))
            flag = _entry("")
            flag.setFlags(flag.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            flag.setCheckState(Qt.CheckState.Unchecked)
            flag.setToolTip(tr3("Stephens anisotropic strain", "Déformation anisotrope de Stephens",
                                "Анизотропное уширение по Стивенсу"))
            self.phase_table.setItem(i, 6, flag)
            box = QComboBox()
            for title, code in (("CIF", "cif"), ("Biso", "B"), ("Uiso", "U"), ("Uij", "tensor")):
                box.addItem(title, code)
            self.phase_table.setCellWidget(i, 7, box)
            self.adp_boxes.append(box)
            box.currentIndexChanged.connect(self._changed_adp)
        self.phase_table.setMinimumHeight(112)
        self.phase_table.setCurrentCell(0, 0)
        form.addRow(self.phase_table)
        note = QLabel(tr3(
            "L is crystallite size in nm. For a fixed profile, L also enables automatic strain refinement unless S is checked. For March, leave H blank. For harmonics, enter 2 or 4. For Brindley, set μ (1/cm) and particle diameter D (µm) for all phases.",
            "L en nm. À profil fixé, L active aussi la déformation automatique si S est décoché. Laisser H vide pour March ou entrer 2 ou 4 pour les harmoniques. Pour Brindley, saisir μ (1/cm) et le diamètre D (µm) pour chaque phase.",
            "L — размер кристаллита в нм. При фиксированном профиле ввод L включает и автоуточнение микродеформации, если S отключён. Для Марча оставьте H пустым, для гармоник введите 2 или 4. Для поправки Бриндли задайте μ (1/см) и диаметр частиц D (мкм) для каждой фазы."))
        note.setText(note.text() + tr3(
            " S enables Stephens coefficients in 10^(-6) Å^(-4) for a structural phase.",
            " S active les coefficients de Stephens en 10^(-6) Å^(-4) pour une phase structurale.",
            " S включает коэффициенты Стивенса в 10^(-6) Å^(-4) для фазы с атомной моделью."))
        note.setText(note.text()+tr3(
            " ADP uses complete CIF tensors by default. Uij enables tensors for all sites, starting at U = 0.005 Å^2 if no positive B is available.",
            " ADP conserve les tenseurs complets du CIF. Uij les active partout, avec U = 0,005 Å^2 si B est absent ou nul.",
            " ADP по умолчанию сохраняет полные тензоры из CIF. Uij включает их для всех позиций. При отсутствии положительного B начальное U равно 0,005 Å^2."))
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        form.addRow(note)
        _button(tr3("Apply phase options", "Appliquer aux phases", "Применить к фазам"),
                self.rebuild, form)
        self.attach = QComboBox()
        self.attach.setMinimumContentsLength(8)
        self.attach.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for uid, plot in self.viewer.items.items():
            if plot.is_phase and not plot.structure.cell_only and uid in self.viewer.store.documents:
                self.attach.addItem(plot.name, uid)
        self.attachment_form = form
        form.addRow(tr3("CIF for cell", "CIF pour maille", "CIF для ячейки"), self.attach)
        self.attach_button = _button(tr3("Attach to selected phase", "Associer à la phase choisie",
                    "Связать с выбранной фазой"), self.attach_cif, form)

    def _show_optics(self, form, optics):
        radius, slit = optics.get("radius_mm"), optics.get("fixed_slit_deg")
        fields = [f"{label} {optics[key]}{unit}" for key, label, unit in (
            ("radius_mm", "R", " mm"), ("fixed_slit_deg", "α", "°"),
            ("kAlpha1", "Kα1", " Å"), ("kAlpha2", "Kα2", " Å"), ("kBeta", "Kβ", " Å"),
            ("ratioKAlpha2KAlpha1", "Kα2/Kα1", "")) if key in optics]
        if optics.get("filter"):
            fields.append(str(optics["filter"]))
        notice = QLabel("XRDML  ·  " + "  ·  ".join(fields))
        notice.setWordWrap(True)
        notice.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(notice)
        if radius and slit:
            self.slit.setPlaceholderText(f"{radius} {slit} " + tr3("length", "longueur", "длина"))

            def fill():
                # Keep any specimen length the user already supplied.
                parts = self.slit.text().split()
                length = parts[2] if len(parts) == 3 else ""
                self.slit.setText(f"{radius} {slit} {length}")
                self.slit.setFocus()
                if not length:
                    self.status.setText(tr3("Enter specimen length in mm", "Saisissez la longueur en mm",
                                            "Введите длину образца вдоль пучка в мм"))
            self.optics_button = _button(tr3("Use R and angle from XRDML", "Utiliser R et l’angle du XRDML",
                                             "Подставить R и угол из XRDML"), fill, form)

    def estimate_w(self):
        # Estimate only the Gaussian intercept. Do not assign size or texture
        # from a mixed instrumental and specimen profile.
        positions, widths = np.array(self.peaks).T
        fields = self.entries()
        def value(k):
            return _number(self.table.item(fields[k], 2).text())
        try:
            t = np.tan(np.deg2rad(positions/2))
            lorentz = value("X")*np.sqrt(1+t*t) + value("Y")*t
            from scipy.special import voigt_profile
            low, high = np.zeros_like(widths), widths
            for _ in range(32):
                sigma = (low+high)/2
                broad = 2*voigt_profile(widths/2, sigma, lorentz/2) > voigt_profile(0., sigma, lorentz/2)
                high = np.where(broad, sigma, high)
                low = np.where(broad, low, sigma)
            w = 8*np.log(2)*sigma**2 - value("U")*t*t - value("V")*t
            ok = (widths > lorentz) & (w > 0) & (w <= 2)
            if not ok.any():
                raise ValueError(tr3("No suitable widths", "Largeurs incompatibles", "Нет подходящих ширин"))
            self.set_values({"W": np.median(w[ok])})
            self.tabs.setCurrentIndex(0)
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def phases(self):
        return phase_options(self.current_draft(), self.sources)

    def entries(self):
        return {self.table.item(i, 1).text(): i for i in range(self.table.rowCount())}

    def rebuild(self):
        old = {key: (self.table.item(row, 2).text(), self.table.item(row, 0).checkState())
               for key, row in self.entries().items()}
        self.stability.setEnabled(self.mode.currentData() == "rietveld")
        keep = self.export_phase.currentIndex()
        self.export_phase.clear()
        for i, (_, title, _) in enumerate(self.sources):
            self.export_phase.addItem(f"p{i}  {title}", i)
            self.adp_boxes[i].setEnabled(self.mode.currentData() == "rietveld")
        self.export_phase.setCurrentIndex(max(0, keep))
        self.phase_info.setText("\n".join(f"p{i}  {p[1]}" for i, p in enumerate(self.sources)))
        try:
            specs = parameters(self.phases(), mode=self.mode.currentData())
        except (ValueError, TypeError, ArithmeticError) as exc:
            self.status.setText(str(exc))
            self.run_button.setEnabled(False)
            self.auto_button.setEnabled(False)
            return
        self.run_button.setEnabled(True)
        self.auto_button.setEnabled(True)
        self.status.clear()
        previous = {k: [self.table.item(row, j).text() for j in (3, 4)]
                    for k, row in self.entries().items()}
        self._building = True
        self.table.setRowCount(len(specs))
        for i, (name, spec) in enumerate(specs.items()):
            flag = _entry("")
            flag.setFlags(flag.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            val, state = old.get(name, (f"{spec.value:.12g}", Qt.CheckState.Unchecked))
            if name not in old and name.endswith((".Uiso", ".B")):
                to_u = name.endswith(".Uiso")
                alt = name.rsplit(".", 1)[0]+(".B" if to_u else ".Uiso")
                if alt in old:
                    scale = 1/EIGHT_PI2 if to_u else EIGHT_PI2
                    try:
                        value, lower, upper = [str(_number(v)*scale) for v in (old[alt][0], *previous[alt])]
                    except ValueError:
                        pass
                    else:
                        val, state = value, old[alt][1]
                        previous[name] = [lower, upper]
            if name.endswith(".size_nm"):
                val = str(spec.value)
            flag.setCheckState(state)
            low, high = previous.get(name, [spec.low, spec.high])
            for j, field in enumerate([flag, _entry(name), _entry(val, True),
                                       _entry(low, True), _entry(high, True)]):
                self.table.setItem(i, j, field)
        self._building = False
        self._lock_profile()
        self.filters.refresh()
        self.table.resizeRowsToContents()
        if self.state is not None and self.isVisible():
            self.remember()

    def attach_cif(self):
        i = self.phase_table.currentRow()
        uid = self.attach.currentData()
        if i < 0 or not uid or self.sources[i][2].crystal.atoms:
            self.status.setText(tr3("Select a Cell Phase row and a CIF.", "Choisissez une maille et un CIF.",
                                    "Выберите строку Cell Phase и CIF."))
            return
        doc = self.viewer.store.documents[uid]
        try:
            cell = self.phases()[i]
            if self.result is not None:
                cell = replace(cell, cell=self.result.cells[i])
            attach_structure(cell, doc.payload)
            if any(p[0] == uid for p in self.sources):
                raise ValueError(tr3("Already included", "Déjà inclus", "Фаза уже включена"))
        except (ValueError, TypeError) as exc:
            self.status.setText(str(exc))
            return
        if self.state is not None:
            self.viewer.attach_phase(i, uid)
        self.sources[i] = uid, doc.name, doc.payload
        self.phase_labels.setText("\n".join(f"p{j}    {p[1]}" for j, p in enumerate(self.sources)))
        self.result = self.latest = None
        self.filters.results = {}
        self.busy(False)
        self.plot()
        self.stats.clear()
        self.details.clear()
        self._refresh_history()
        if all(p[2].crystal.atoms for p in self.sources) and self.mode.currentIndex() != 0:
            self.mode.setCurrentIndex(0)
        else:
            self.rebuild()
        self.tabs.setCurrentIndex(0)

    def setup_fit(self):
        if self.rule_error:
            raise ValueError(self.rule_info.text())
        phases, opts, self.recipe = draft_fit(self.current_draft(), self.sources, self.hint)
        apply_weights(self.item.scan, self.x, opts)
        return phases, opts

    def busy(self, state):
        self.tabs.setDisabled(state)
        if self.state is not None and not self.retired:
            self.viewer.radiation_selector.setDisabled(state)
        self.run_button.setDisabled(state)
        self.auto_button.setDisabled(state)
        self.stop_button.setEnabled(state)
        self.save.setEnabled(not state and self.latest is not None and self.result.converged)
        self.export.setEnabled(not state and self.latest is not None)
        self.figure_button.setEnabled(not state and self.result is not None)
        data = self.latest["data"] if self.latest else {}
        ready = bool(not state and data.get("converged") and data.get("mode") == "rietveld"
                     and "rank_deficient" not in data["warnings"])
        self.export_phase.setEnabled(ready)
        self.cif_button.setEnabled(ready)
        self.open_cif_button.setEnabled(ready and hasattr(self.viewer.window(), "open_structure"))
        for obj in (self.recall, self.forget, self.history):
            obj.setEnabled(not state and self.history.count() > 0)

    def run(self, *, automatic=False):
        if self.job is not None or self.retired:
            return
        try:
            phases, opts = self.setup_fit()
        except (ValueError, TypeError, ArithmeticError) as exc:
            self.status.setText(str(exc))
            return
        self.stage_text = ""
        if automatic:
            self.recipe["automatic"] = True
        check = self.stability.isEnabled() and self.stability.isChecked()
        self.recipe["stability"] = check
        self.job = _Job(self.x, self.y, phases, self.lines, opts, automatic, check)
        self.job.signals.check.connect(self.check_changed)
        self.job.signals.stage.connect(self.stage_changed)
        self.job.signals.done.connect(self.finish)
        self.job.signals.progress.connect(self.progress)
        self.busy(True)
        self.status.setText(tr3("Calculating…", "Calcul…", "Вычисление…"))
        QThreadPool.globalInstance().start(self.job)

    def check_changed(self, current, total):
        if not self.retired and self.job:
            self.stage_text = tr3("Check", "Contrôle", "Проверка") + f" {current}/{total}    "
            self.status.setText(self.stage_text)

    def stage_changed(self, current, total):
        if not self.retired and self.job:
            self.stage_text = tr3("Stage", "Étape", "Этап") + f" {current}/{total}    "
            self.status.setText(self.stage_text)

    def progress(self, count, norm):
        if not self.retired and self.job and count % 5 == 0:
            self.status.setText(self.stage_text + f"N = {count}    ‖ΔI / σ‖ = {norm:.6g}")

    def stop(self):
        if self.job:
            self.job.stop.set()

    def reject(self):
        if self.job:
            self.stop()
        elif self.state is None:
            super().reject()

    def closeEvent(self, event):
        if self.job:
            self.stop()
            event.ignore()
        else:
            super().closeEvent(event)

    def finish(self, result):
        if self.retired:
            return
        cancelled = self.job.stop.is_set()
        self.job = None
        self.busy(False)
        if cancelled or isinstance(result, FitCancelled):
            self.status.setText(tr3("Stopped", "Arrêté", "Остановлено"))
            return
        if isinstance(result, Exception):
            self.status.setText(str(result))
            return
        try:
            snapshot = record(result, self.x, self.y, measurement=(self.item.uid, self.item.name),
                              phases=self.sources, lines=self.lines, config=self.recipe)
        except (TypeError, ValueError, OverflowError) as exc:
            self.status.setText(str(exc))
            return
        self.result, self.latest = result, snapshot
        self.busy(False)
        self.plot()
        self.summary(snapshot["data"])
        if result.converged:
            self._building = True
            self.set_values(result.parameters)
            self._building = False
            if self.state is not None:
                self.keep()
                self.remember()
                self.summary(snapshot["data"])
        else:
            self.status.setText(tr3("Not converged. Trial curve only.", "Non convergé. Courbe provisoire.",
                                    "Нет сходимости. Показана пробная кривая."))

    def set_values(self, values):
        for key, row in self.entries().items():
            if key in values:
                self.table.item(row, 2).setText(str(float(values[key])))
                if key.endswith(".size_nm"):
                    self.phase_table.item(int(key.split(".")[0][1:]), 1).setText(str(values[key]))

    def summary(self, data):
        self.filters.results = {row[0]:row for row in parameter_rows(data)}
        self.filters.refresh()
        joint = data.get("diagnostics", {}).get("joint")
        if joint:
            values = (f"Rp {data['rp']:.2%}    Rwp {data['rwp']:.2%}    "
                      + tr3("Series", "Série", "Серия") + f" · Rwp {joint['rwp']:.2%} · GoF {joint['gof']:.3g}")
        else:
            values = (f"Rp {data['rp']:.2%}    Rwp {data['rwp']:.2%}    Rexp {data['rexp']:.2%}"
                      f"    GoF {data['gof']:.3g}    χ^2 {data['gof']**2:.3g}")
        if data.get("fractions"):
            values += "\n" + "    ".join(f"{p[1]}  {w:.2%}" for p, w in
                                          zip(self.sources, data["fractions"]))
        if data.get("fractions") and len(data["fractions"]) == 1:
            values += tr3(" (one modelled phase)", " (une seule phase incluse)", " (в модели одна фаза)")
        self.stats.setText(values)
        rank = tr3("Rank", "Rang", "Ранг")
        method = {"rietveld": "Rietveld", "pawley": "Pawley", "le_bail": "Le Bail"}
        heading = method.get(data["mode"], data["mode"])
        if not data["converged"]:
            heading += " · " + tr3("Trial only", "Résultat provisoire", "Пробный расчёт")
        lines = [heading, values, f"N = {data.get('evaluations', '—')}   "
                 f"{rank} = {data['rank']} / {len(data['names'])}   ν = {data['dof']}", ""]
        if joint:
            lines[2] = (tr3("Series", "Série", "Серия") +
                        f" · {rank} = {joint['rank']} / {joint['variables']}   ν = {joint['dof']}")
            if joint.get("rexp") is not None:
                lines[2] += f"   Rexp {joint['rexp']:.3%}"
            for a, b, r in joint.get("strongest", []):
                lines.append(f"r({a}, {b}) = {r:.5f}")
        diagnostic, notices = diagnostic_lines(data)
        lines.extend([*notices, *diagnostic, ""] if diagnostic or notices else [])
        reasons = {
            "not_converged": tr3("No convergence", "Non convergé", "Нет сходимости"),
            "rank_deficient": tr3("Rank deficient", "Rang insuffisant", "Неполный ранг"),
            "objective_increased": tr3("Objective increased", "Critère en hausse", "Целевая функция выросла"),
        }
        titles = {
            "coordinates": tr3("Coordinates", "Coordonnées", "Координаты"),
            "displacement_parameters": tr3("Atomic displacements", "Déplacements atomiques", "Смещения атомов"),
            "occupancies": tr3("Occupancies", "Occupations", "Заселённости"),
        }
        for i, step in enumerate(data.get("history", []), 1):
            if "accepted" not in step:
                continue
            outcome = (tr3("Accepted", "Accepté", "Принят") if step["accepted"]
                       else reasons.get(step.get("reason"), "—"))
            params = ", ".join(step["vary"]) or tr3("Linear fit", "Ajustement linéaire", "Линейная часть")
            stage = titles.get(step.get("stage"))
            if stage:
                outcome = stage+" — "+outcome
            lines.append(f"{i}. {outcome}    Rwp {step['rwp']:.3%}    {params}")
            if step.get("fractions"):
                lines.append("    ".join(f"p{j} {w:.2%}" for j, w in enumerate(step["fractions"])))
            if step.get("at_bounds"):
                lines.append(tr3("At limit", "À la limite", "На границе") + " — " + ", ".join(step["at_bounds"]))
        if data.get("mode") == "rietveld":
            for i, (_, _, doc) in enumerate(self.sources):
                for group in shared_sites(doc.crystal):
                    keys = [f"p{i}."+k for k in group]
                    if all(k in data["parameters"] for k in keys):
                        vals = [data["parameters"][k] for k in keys]
                        title = tr3("Vacancies", "Lacunes", "Вакансии")
                        parts = [f"{k[:-4]} {v:.3%}" for k, v in zip(keys, vals)]
                        lines.append("    ".join(parts+[f"{title} {max(0., 1-sum(vals)):.3%}"]))
        zero_b = [f"p{i}" for i, atoms in enumerate(data.get("atoms", []))
                  if atoms and all(atom.get("b_iso") == 0 for atom in atoms)]
        if zero_b:
            lines.append(tr3("All sites have B = 0", "B = 0 pour tous les sites",
                             "Для всех позиций B = 0") + " — " + ", ".join(zero_b))
        if data.get("condition") is not None:
            lines.append(f"κ = {data['condition']:.5g}")
        if data.get("absorption"):
            lines.append(f"Brindley    μ = {data['absorption']['mixture_mu']:.6g} /cm")
            for i, raw in enumerate(data["raw_fractions"]):
                lines.append(f"p{i}    {raw:.3%} → {data['fractions'][i]:.3%}    "
                             f"τ = {data['absorption']['tau'][i]:.6g}    μD = {data['absorption']['mu_d'][i]:.5g}")
        if data.get("fraction_esd"):
            for i, (w, error) in enumerate(zip(data["fractions"], data["fraction_esd"])):
                lines.append(f"p{i}    {w*100:.5g} ± {error*100:.3g} " +
                             tr3("wt%", "% massique", "мас. %"))
        values = {**data["parameters"], **dict(zip(data["names"], data["amplitudes"]))}
        values.update({f"bg{j}": v for j, v in enumerate(data["background_coefficients"])})
        for name in [*data["names"], *(k for k in data["esd"] if k not in data["names"])]:
            entry = f"{name}    {values[name]:.9g}"
            if name in data["esd"]:
                entry += f" ± {data['esd'][name]:.3g}"
            lines.append(entry)
        for i, row in enumerate(data.get("correlation", ())):
            for j, r in enumerate(row[:i]):
                if abs(r) > .9:
                    lines.append(f"r({data['names'][i]}, {data['names'][j]}) = {r:.5f}")
        if not data.get("correlation"):
            lines.extend(f"r({a}, {b}) = {r:.5f}" for a, b, r in data.get("correlated", []))
        self.details.setPlainText("\n".join(lines))
        messages = {
            "weak_axial_effect": tr3("FCJ ratio within one standard uncertainty of zero",
                                     "Rapport FCJ compatible avec zéro à un écart-type",
                                     "Отношение FCJ не превышает своей стандартной неопределённости"),
            "weak_size": tr3("Size uncertainty reaches the estimate",
                             "Incertitude au moins égale à la taille",
                             "Неопределённость размера не меньше самого размера"),
            "weak_strain": tr3("Strain uncertainty reaches the estimate",
                               "Incertitude au moins égale à la déformation",
                               "Неопределённость микродеформации не меньше её оценки"),
            "axial_ratios_degenerate": tr3("Tie S/L and H/L or fix one ratio",
                                           "Lier S/L et H/L ou en fixer un",
                                           "Свяжите S/L и H/L или зафиксируйте одно из отношений"),
            "strain_y_degenerate": tr3("Fix Y or a reference strain", "Fixer Y ou une déformation",
                                       "Зафиксируйте Y или микродеформацию опорной фазы"),
            "size_x_degenerate": tr3("Fix X or a reference size", "Fixer X ou une taille",
                                     "Зафиксируйте X или размер опорной фазы"),
            "size_x_coupled": tr3("Size and X are coupled", "Couplage entre taille et X",
                                  "Размеры кристаллитов и X взаимосвязаны"),
            "stephens_u_degenerate": tr3("Fix U before Stephens refinement", "Fixer U avant Stephens",
                                         "Зафиксируйте U перед уточнением всех коэффициентов Стивенса"),
            "sequence_stopped": tr3("Sequence stopped. See Results.", "Séquence arrêtée. Voir Résultats.",
                                    "Последовательность прервана. См. «Результаты»."),
            "approximate_microabsorption": tr3("Approximate Brindley correction", "Correction de Brindley approximative", "Поправка Бриндли приближённая"),
            "negligible_microabsorption": tr3("Small μD", "Faible μD", "Микропоглощение пренебрежимо мало"),
            "untabulated_dispersion": tr3("No dispersion data for a wavelength", "Dispersion indisponible pour une longueur d’onde", "Для одной из длин волн нет данных о дисперсии"),
            "ill_conditioned": tr3("Ill-conditioned fit", "Système mal conditionné", "Плохая обусловленность"),
            "at_bound": tr3("At limit", "À la limite", "На границе") + " — " + ", ".join(data["at_bounds"]),
            "rank_deficient": tr3("Undetermined parameters", "Paramètres indéterminés",
                                  "Параметры неразличимы, доли не определены"),
            "high_correlation": tr3("High correlation", "Corrélation élevée", "Сильная корреляция"),
            "estimated_count_weights": tr3("Approximate weights", "Poids approximatifs",
                                           "Приближённые статистические веса"),
        }
        flags = [messages.get(k, k) for k in data["warnings"]]
        for step in data.get("history", []):
            if step.get("accepted") is False:
                for key in step.get("warnings", []):
                    if key.endswith(("_degenerate", "_coupled")) and key not in data["warnings"]:
                        flags.append(messages.get(key, key))
        self.details.appendPlainText("\n".join(flags))
        self.status.setText(" · ".join(msg if len(msg) < 120 else msg[:117]+"…" for msg in flags+notices))

    def plot(self):
        self.graph.clear()
        self.diff.clear()
        self.graph.plot(self.x, self.y, pen=pg.mkPen("#8696a7", width=1.2),
                        name=tr3("Measured", "Mesure", "Измерение"))
        fit = self.result
        self.diff.setVisible(fit is not None)
        if fit is None:
            if self.use_hint.isChecked() and self.hint is not None:
                self.graph.plot(self.x, self.hint, pen="#b48b36", name=tr3("Background", "Fond", "Фон"))
            if self.peaks:
                pos = [p[0] for p in self.peaks]
                self.graph.plot(pos, np.interp(pos, self.x, self.y), pen=None, symbol="t",
                                symbolSize=7, symbolBrush="#188571", symbolPen=None)
            return
        line = self.graph.plot(self.x, fit.calculated, pen=pg.mkPen("#df5642", width=1.4),
                               name=tr3("Calculated", "Calcul", "Расчёт"))
        line.setZValue(3)
        self.graph.plot(self.x, fit.background, pen="#b48b36", name=tr3("Background", "Fond", "Фон"))
        height = max(np.ptp(self.y), 1.)*.045
        for i, ((_, label, _), curve, ticks) in enumerate(zip(self.sources, fit.phase_curves, fit.ticks)):
            colour = pg.intColor(i, hues=max(4, len(self.sources)), minHue=160, maxHue=335,
                                 values=1, minValue=155, maxValue=195, sat=180)
            self.graph.plot(self.x, curve, pen=pg.mkPen(colour, style=Qt.PenStyle.DashLine),
                            name=escape(label))
            positions = [t[1] for t in ticks if t[2] > 0]
            levels = np.full(len(positions), min(0., self.y.min())-(i+1)*height)
            tick = QPainterPath()
            tick.moveTo(0, -.5)
            tick.lineTo(0, .5)
            self.graph.plot(positions, levels, pen=None, symbol=tick, symbolSize=8, symbolPen=colour)
        self.diff.plot(self.x, np.where(fit.used, fit.residual, np.nan),
                       connect="finite", pen="#349975")
        self.diff.addLine(y=0, pen="#87939a")
        self.graph.autoRange()

    def _refresh_history(self):
        self.history.clear()
        self._records = []
        ids = [self.item.uid, *(uid for uid, _, _ in self.sources)]
        for row in _fields(self.viewer).get("results", []):
            if (row.get("kind") == KIND and row.get("version") == 1
                    and [r["uid"] for r in row.get("references", [])] == ids):
                self._records.append(row)
                self.history.addItem(str(row.get("name", row["id"])))
        self.history.setCurrentIndex(len(self._records)-1)
        self.busy(self.job is not None)

    def keep(self):
        if self.latest is None or not self.result.converged:
            return
        if self.state is not None:
            self.state.last_result = self.latest["id"]
        saved = _fields(self.viewer).setdefault("results", [])
        if all(r["id"] != self.latest["id"] for r in saved):
            saved.append(self.latest)
        self._refresh_history()
        self.save.setDisabled(True)
        self.status.setText(tr3("Added to this tab. Save the project or tab to keep it on disk.",
                                "Ajouté à cet onglet. Enregistrez le projet ou l’onglet.",
                                "Добавлено во вкладку. Для записи на диск сохраните проект или вкладку."))

    def remove(self):
        idx = self.history.currentIndex()
        if idx < 0:
            return
        if QMessageBox.question(self, "Rietveld", tr3(
                "Remove this result from the tab?", "Retirer ce résultat de l’onglet ?",
                "Удалить этот результат из вкладки?")) == QMessageBox.StandardButton.Yes:
            if self.state is not None and self._records[idx]["id"] == self.state.last_result:
                self.state.last_result = None
            _fields(self.viewer)["results"].remove(self._records[idx])
            self._refresh_history()

    def restore(self):
        idx = self.history.currentIndex()
        if idx < 0:
            return
        try:
            row = self._records[idx]
            group = next((r["data"].get("statistics") for r in _fields(self.viewer).get("results", [])
                          if r.get("kind") == "xrd.powder_series" and r.get("version") == 1
                          and isinstance(r.get("data"), dict) and isinstance(r["data"].get("ids"), list)
                          and row["id"] in r["data"]["ids"]), None)
            data = profile_statistics(row["data"], group)
            if data is not row["data"]:
                row = dict(row, data=data)
            recipe = data["config"]
            key = fingerprint(self.x, self.y, [p[2] for p in self.sources], self.lines,
                              legacy=data.get("fingerprint_version", 1) == 1)
            if data["fingerprint"] != key:
                raise ValueError(tr3("Scan, phases or radiation have changed.",
                                     "Mesure, phases ou rayonnement modifiés.",
                                     "Изменились измерение, фазы или излучение."))
            self._read_rules(json.dumps(recipe["extra"]))
            self.stability.setChecked(recipe.get("stability", False))
            for i, phase in enumerate(recipe["phases"]):
                self._set_adp(i, phase.get("adp", "B"))
                self.phase_table.item(i, 6).setCheckState(Qt.CheckState.Checked
                    if phase.get("stephens") else Qt.CheckState.Unchecked)
                self.phase_table.item(i, 1).setText(str(phase["size_nm"] or ""))
                self.phase_table.item(i, 2).setText(" ".join(map(str, phase["axis"])))
                for j, key in enumerate(("harmonic_order", "mu_cm", "diameter_um"), 3):
                    self.phase_table.item(i, j).setText(str(phase.get(key) or ""))
            self.slit.setText(recipe.get("slit", ""))
            self.use_hint.setChecked(self.hint is not None and recipe.get("viewer_background", False))
            self.mode.setCurrentIndex(self.mode.findData(data["mode"]))
            self.rebuild()
            self.degree.setValue(recipe["background_degree"])
            self.mono.setText("" if recipe["monochromator"] is None else str(recipe["monochromator"]))
            self.budget.setValue(recipe["max_nfev"])
            self.exclude.setText("; ".join(f"{a} {b}" for a, b in recipe["excluded"]))
            self.set_values({"fcj_s": 0., "fcj_h": 0., **data["parameters"]})
            for k, i in self.entries().items():
                checked = k in recipe["vary"]
                self.table.item(i, 0).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                for j, v in enumerate(recipe["bounds"].get(k, (0., .2)), 3):
                    self.table.item(i, j).setText(str(v))
            self._set_profile_mode(recipe.get("profile_mode", "free"), recipe.get("equal_fcj", False))
            self.result = stored_profile(row, self.x, len(self.sources))
            self.latest = row
            if self.state is not None:
                self.state.last_result = row["id"]
            self.busy(False)
            self.save.setDisabled(True)
            self.plot()
            self.summary(data)
            self.tabs.setCurrentIndex(0)
        except (IndexError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            self.status.setText(str(exc))

    def export_cif(self, open_structure=False):
        if not self.latest or not self.cif_button.isEnabled():
            return
        i = self.export_phase.currentIndex()
        document = self.sources[i][2]
        name = Path(document.source).stem+"_refined.cif"
        path, _ = QFileDialog.getSaveFileName(self, "CIF", name, "CIF (*.cif)")
        if not path:
            return
        try:
            dest = Path(path)
            if not dest.suffix:
                dest = dest.with_suffix(".cif")
            data = self.latest["data"]
            write_refined_cif(dest, document, data, i)
            self.status.setText(tr3("Saved", "Enregistré", "Сохранено")+" — "+str(dest))
            if open_structure:
                window = self.viewer.window()
                doc = window.file_service.load_path(window.project, dest)[0]
                window.open_structure(doc.uid)
        except FileExistsError:
            self.status.setText(tr3("Choose a new CIF filename", "Choisir un nouveau nom de fichier CIF",
                                    "Выберите новое имя CIF. Файл уже существует."))
        except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
            self.status.setText(str(exc))

    def _export_graph(self):
        from .graph_export import show_refinement
        show_refinement(self)

    def export_result(self):
        if self.latest is None:
            return
        profile = tr3("Profile", "Profil", "Профиль")+" (*.csv)"
        params = tr3("Parameters", "Paramètres", "Параметры")+" (*.csv)"
        detail = "JSON (*.json)"
        path, selected = QFileDialog.getSaveFileName(
            self, "Rietveld", "profile", ";;".join((profile, params, detail)))
        if not path:
            return
        try:
            dest = Path(path)
            if not dest.suffix:
                dest = dest.with_suffix(".json" if selected == detail else ".csv")
                if dest.exists():
                    raise ValueError(tr3("Choose a new file name.", "Choisissez un nouveau nom.",
                                         "Файл уже существует. Выберите другое имя."))
            if dest.suffix.lower() == ".json":
                dest.write_text(json.dumps(self.latest, ensure_ascii=False, indent=2,
                                           allow_nan=False), encoding="utf-8")
            elif dest.suffix.lower() != ".csv" or selected == detail:
                raise ValueError(tr3("Check the format and extension.", "Vérifiez le format et l’extension.",
                                     "Проверьте выбранный формат и расширение файла."))
            elif selected == params:
                write_parameters(dest, self.latest["data"])
            else:
                write_profile(dest, self.x, self.y, self.result)
            self.status.setText(tr3("Saved", "Enregistré", "Сохранено")+" — "+str(dest))
        except (OSError, ValueError, TypeError) as exc:
            self.status.setText(str(exc))

    def save_inst(self):
        path, _ = QFileDialog.getSaveFileName(self, "Instrument", "instrument.json", "JSON (*.json)")
        if path:
            try:
                fields = self.entries()
                inst = {k: _number(self.table.item(fields[k], 2).text()) for k in PROFILE_KEYS}
                if self.equal_fcj.isChecked():
                    inst["fcj_h"] = inst["fcj_s"]
                payload = instrument_record(inst, self.lines, self.mono.text())
                Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            except (OSError, ValueError, KeyError) as exc:
                self.status.setText(str(exc))

    def load_inst(self):
        path, _ = QFileDialog.getOpenFileName(self, "Instrument", "", "JSON (*.json)")
        if path:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                values, mono = read_instrument(data, self.lines)
                # The previous instrument's custom bounds could exclude a new
                # locked value. Restore only instrument bounds on transfer.
                fields = self.entries()
                specs = instrument_parameters(Instrument())
                for key in values:
                    spec = specs[key]
                    self.table.item(fields[key], 3).setText(str(spec.low))
                    self.table.item(fields[key], 4).setText(str(spec.high))
                self.set_values(values)
                self.mono.setText(mono)
                self._set_profile_mode("fixed", values["fcj_s"] == values["fcj_h"] > 0)
                self.status.setText(tr3("Instrument loaded and locked", "Profil chargé et fixé",
                                        "Профиль загружен и зафиксирован"))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                self.status.setText(str(exc))
