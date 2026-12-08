"""Indexing UI; workers receive only immutable scientific snapshots."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import html
import json
import math
from threading import Event

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit,
    QFrame, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from ..io.atomic import atomic_output
from ..version import APP_VERSION
from ..localization import localised, tr
from ..indexing.models import IndexingCancelled, IndexingError, IndexingRequest
from ..indexing.service import METHODS, run_indexing
from ..services.timings import TimingRecorder, set_operation_status
from ..indexing.indexing_visser import VisserSettings
from ..indexing.indexing_boultif_louer import BoultifLouerSettings, CRYSTAL_SYSTEMS


def system_label(system):
    names = {
        "cubic": ("Cubic", "Cubique", "Кубическая"),
        "tetragonal": ("Tetragonal", "Tétragonale", "Тетрагональная"),
        "hexagonal": ("Hexagonal", "Hexagonale", "Гексагональная"),
        "orthorhombic": ("Orthorhombic", "Orthorhombique", "Ромбическая"),
        "monoclinic": ("Monoclinic", "Monoclinique", "Моноклинная"),
        "triclinic": ("Triclinic", "Triclinique", "Триклинная"),
    }
    return localised(*names[system])


def error_text(error):
    messages = {
        "too_few_lines": ("Too few selected peaks (required: {required}, selected: {actual}).",
            "Trop peu de pics sélectionnés (requis : {required}, sélectionnés : {actual}).",
            "Недостаточно выбранных пиков: нужно {required}, выбрано {actual}."),
        "invalid_position": ("Non-physical position for peak {peak}.",
            "Position non physique pour le pic {peak}.", "Нефизическое положение пика {peak}."),
        "invalid_uncertainty": ("The position error for peak {peak} must be positive and finite.",
            "L’erreur de position du pic {peak} doit être positive et finie.",
            "Погрешность положения пика {peak} должна быть положительным конечным числом."),
        "invalid_wavelength": ("Enter a positive wavelength.", "Entrez une longueur d’onde positive.",
            "Введите положительную длину волны."),
        "invalid_settings": ("Invalid search settings: {reason}", "Paramètres invalides : {reason}",
            "Некорректные настройки поиска: {reason}"),
        "reduction_failed": ("Cell reduction failed.", "Échec de la réduction de maille.",
            "Не удалось привести ячейку."),
    }
    if isinstance(error, IndexingError):
        return localised(*messages.get(error.code, (error.code,) * 3)).format(**error.details)
    return localised("Calculation failed: ", "Échec du calcul : ", "Ошибка расчёта: ") + str(error)


FIT_SIGMA_FACTOR = 3.0        # tolerance = k σ of the fitted centre
FIT_TOLERANCE_FLOOR = 0.01    # degrees 2θ: below this σ underestimates real errors
DOUBLET_RELATIVE = 0.01       # lines within 1 % of the first wavelength form the Kα doublet


def doublet(lines):
    """Kα1 and the weighted Kα mean of a radiation profile, or None without Kα2."""
    if not lines:
        return None
    name, first, weight = lines[0]
    partners = [(w, l) for _n, l, w in lines[1:] if abs(l - first) <= DOUBLET_RELATIVE * first]
    if not partners:
        return None
    total = weight + sum(w for w, _l in partners)
    return first, (weight * first + sum(w * l for w, l in partners)) / total


def progress_text(info):
    stage = info.get("stage")
    if stage == "zones":
        return localised("Indexing: finding zones…", "Indexation : recherche des zones…",
                         "Индексация: поиск зон…")
    if stage == "combinations":
        return localised("Indexing: combining zones…", "Indexation : combinaison des zones…",
                         "Индексация: сочетание зон…")
    if stage == "final":
        count = info.get("lattices", 0)
        return localised(f"Indexing: testing {count} lattices…", f"Indexation : test de {count} réseaux…",
                         f"Индексация: проверка решёток ({count})…")
    if stage != "search":
        return localised("Indexing…", "Indexation…", "Индексация…")
    low, high = info["volume"]
    shell, shells = info["shell"]
    parts = [system_label(info["system"]),
             localised(f"volume {low:.0f}–{high:.0f} Å^3 ({shell}/{shells})",
                       f"volume {low:.0f}–{high:.0f} Å^3 ({shell}/{shells})",
                       f"объём {low:.0f}–{high:.0f} Å^3 ({shell}/{shells})")]
    if info.get("case"):
        case, cases = info["case"]
        parts.append(localised(f"first-line hypothesis {case}/{cases}",
                               f"hypothèse des premières raies {case}/{cases}",
                               f"гипотеза первых линий {case}/{cases}"))
    if info.get("zero"):
        parts.append(localised(f"zero {info['zero']:+.3f}°", f"zéro {info['zero']:+.3f}°",
                               f"нуль {info['zero']:+.3f}°"))
    parts.append(localised(f"domains checked: {info.get('boxes', 0):,}",
                           f"domaines examinés : {info.get('boxes', 0):,}",
                           f"проверено областей: {info.get('boxes', 0):,}").replace(",", " "))
    return localised("Indexing: ", "Indexation : ", "Индексация: ") + ", ".join(parts)


def search_status_text(result, *, standalone=False):
    """Candidate count and what the search covered (diagnostics: search_status)."""
    count = len(result.candidates)
    diagnostics = result.diagnostics
    status = diagnostics.get("search_status")
    runs = diagnostics.get("system_runs", ())
    head = localised(f"Candidates: {count}.", f"Solutions : {count}.", f"Кандидатов: {count}.")
    if status == "completed" and standalone:
        return head + " " + localised(
            "The planned search was completed; see the diagnostics below for its volume limits.",
            "La recherche prévue a été menée à terme ; voir les limites de volume ci-dessous.",
            "Запланированный поиск выполнен полностью; пределы по объёму указаны в диагностике ниже.")
    if status == "completed":
        return head + " " + localised(
            "The planned search was completed; its volume limits are listed in Diagnostics.",
            "La recherche prévue a été menée à terme ; ses limites de volume figurent dans Diagnostic.",
            "Запланированный поиск выполнен полностью; пределы по объёму — во вкладке «Диагностика».")
    if status == "zone_search":
        return head + " " + localised(
            "Visser’s zone search does not guarantee a solution and does not claim completeness.",
            "La recherche de zones de Visser ne garantit pas de solution et ne prétend pas être complète.",
            "Поиск зон Виссера не гарантирует нахождение решения и не претендует на полноту.")
    stopped = list(dict.fromkeys(system_label(run["crystal_system"]).lower() for run in runs
                                 if run["status"] == "stopped_after_solution"))
    stopped_text = localised(
        f"The search stopped after the first credible solution ({', '.join(stopped)}); larger volumes "
        f"were not searched (“Scan every volume shell” continues).",
        f"La recherche s’est arrêtée après la première solution crédible ({', '.join(stopped)}) ; "
        f"les volumes plus grands n’ont pas été parcourus (voir « Parcourir tous les volumes »).",
        f"Поиск остановлен после первого достоверного решения ({', '.join(stopped)}); большие объёмы "
        f"не просматривались (продолжить — «Перебирать все объёмы»).")
    if status == "stopped_after_solution":
        return head + " " + stopped_text
    if status == "domain_limit":
        limited = ", ".join(dict.fromkeys(
            f"{system_label(run['crystal_system']).lower()} ≤ {run['complete_up_to_volume']:.0f} Å^3"
            for run in runs if run["status"] == "domain_limit"))
        text = head + " " + localised(
            f"The domain limit stopped the search ({limited}): it is incomplete, and cells beyond "
            f"these volumes are not excluded.",
            f"La limite de domaines a interrompu la recherche ({limited}) : elle est incomplète, les "
            f"mailles au-delà de ces volumes ne sont pas exclues.",
            f"Поиск остановлен пределом числа областей ({limited}): он неполон, ячейки за этими "
            f"объёмами не исключены.")
        return text + (" " + stopped_text if stopped else "")
    return head


SUMMARY_KEYS = ("search_status", "exhaustive_search", "coverage", "status_counts", "warnings")


def diagnostics_text(report):
    """JSON with the search status and coverage first, details after."""
    ordered = {key: report[key] for key in SUMMARY_KEYS if key in report}
    ordered.update((key, value) for key, value in report.items() if key not in ordered)
    return json.dumps(ordered, indent=2, ensure_ascii=False)


def _show_merit(value, lines):
    text = _show_number(value)
    if value is not None and lines is not None and lines != 20:
        text += f" (N={lines})"
    return text


def _numeric_spin(value, low, high, decimals=6):
    widget = QDoubleSpinBox()
    widget.setDecimals(decimals)
    widget.setRange(low, high)
    widget.setValue(value)
    widget.setKeyboardTracking(False)
    widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return widget


def _show_number(value, digits=7):
    if value is None or math.isnan(value):
        return "—"
    if math.isinf(value):
        return "∞" if value > 0 else "−∞"
    return f"{value:.{digits}g}"


def indexing_report_text(result, measurement_name, selected):
    """Make a standalone record of the completed request and its result."""
    request = result.request
    axis = {"two_theta": "2θ (°)", "d": "d (Å)", "q": "Q (Å^(-2))"}[request.input_kind]
    text = [
        f"XRD Combine {APP_VERSION} — " + localised("Indexing report", "Rapport d’indexation", "Отчёт об индексации"),
        localised("Measurement", "Mesure", "Измерение") + f": {measurement_name}",
        localised("Method", "Méthode", "Метод") + f": {result.method_name}",
        localised("Input coordinate", "Coordonnée d’entrée", "Входная координата") + f": {axis}",
        f"λ = {_show_number(request.wavelength, 10)} Å",
        "",
        search_status_text(result, standalone=True),
        "",
        localised("Input peaks", "Pics d’entrée", "Исходные пики"),
        localised(
            "No. | Peak ID | Label | Position | Tolerance | Included",
            "N° | ID du pic | Libellé | Position | Tolérance | Inclus",
            "№ | ID пика | Метка | Положение | Допуск | Включён",
        ),
    ]
    for i, peak in enumerate(request.peaks, 1):
        enabled = localised("yes", "oui", "да") if peak.enabled else localised("no", "non", "нет")
        text.append(f"{i} | {peak.peak_id if peak.peak_id is not None else '—'} | {peak.label or '—'} | "
                    f"{_show_number(peak.position, 10)} | {_show_number(peak.uncertainty, 10)} | {enabled}")

    if result.candidates:
        text.extend(("", localised("Candidates", "Solutions", "Кандидаты"),
                     localised("Rank | System and centring", "Rang | Système et centrage", "Место | Сингония и центрировка")
                     + " | a, b, c (Å); α, β, γ (°) | V (Å^3) | "
                     + localised("Indexed / used", "Indexées / utilisées", "Индексировано / использовано")
                     + " | M(N) | F(N) | " + localised("Zero (°)", "Zéro (°)", "Нуль (°)")))
        for cell in result.candidates:
            parameters = [_show_number(v, 10) for v in cell.cell.as_tuple()]
            indexed = len(cell.indexed_lines)
            text.append(f"{cell.rank} | {system_label(cell.crystal_system)} {cell.centring} | "
                        f"{', '.join(parameters[:3])}; {', '.join(parameters[3:])} | "
                        f"{_show_number(cell.volume, 10)} | {indexed}/{indexed + len(cell.unindexed_lines)} | "
                        f"{_show_merit(cell.m20, cell.merit_lines)} | "
                        f"{_show_merit(cell.f20, cell.merit_lines)} | {_show_number(cell.zero_shift_deg, 10)}")

    if selected is not None:
        text.extend(("", localised("Selected candidate", "Solution sélectionnée", "Выбранный кандидат")
                     + f": {selected.rank}",
                     localised("Differences: observed minus calculated.", "Écarts : observé moins calculé.",
                               "Разности: наблюдаемое минус расчётное."),
                     localised("Input row | Peak ID | Position | Status", "Ligne | ID du pic | Position | État",
                               "Входная строка | ID пика | Положение | Статус")
                     + " | h k l | Q obs. (Å^(-2)) | Q calc. (Å^(-2)) | ΔQ (Å^(-2)) | Δ2θ (°)"))
        lines = sorted((*selected.indexed_lines, *selected.unindexed_lines), key=lambda line: line.observed_q)
        for line in lines:
            peak_id = line.peak_id if line.peak_id is not None else "—"
            if hasattr(line, "calculated_q"):
                status = localised("Indexed", "Indexé", "Индексирован")
                rest = (f"{line.h} {line.k} {line.l} | {_show_number(line.observed_q, 10)} | "
                        f"{_show_number(line.calculated_q, 10)} | {_show_number(line.delta_q, 10)} | "
                        f"{_show_number(line.delta_two_theta, 10)}")
            else:
                status = localised("Unindexed", "Non indexé", "Не индексирован")
                rest = f"— | {_show_number(line.observed_q, 10)} | — | — | —"
            text.append(f"{line.observed_index + 1} | {peak_id} | "
                        f"{_show_number(line.observed_position, 10)} | {status} | {rest}")

    diagnostics = dict(result.diagnostics)
    if selected is not None:
        diagnostics["selected_candidate_diagnostics"] = selected.diagnostics
    text.extend(("", localised("Diagnostics and search settings", "Diagnostic et paramètres de recherche",
                               "Диагностика и настройки поиска"),
                 diagnostics_text(diagnostics)))
    if result.publications:
        text.extend(("", localised("References", "Références", "Источники")))
        text.extend(f"{paper.citation} {paper.url}" for paper in result.publications)
    return "\n".join(text) + "\n"


def _run_indexing_worker(request, cancel, progress, timings: TimingRecorder | None):
    """Measure computation in the worker, separately from Qt display and export."""
    if timings is None or not timings.enabled:
        return run_indexing(request, cancel, progress)
    with timings.operation(f"indexing.{request.method}",
                           peaks=sum(peak.enabled for peak in request.peaks)) as counts:
        result = run_indexing(request, cancel, progress)
        if counts is not None:
            if cancel.is_set():
                set_operation_status("cancelled")
            else:
                diagnostics = result.diagnostics
                set_operation_status(diagnostics.get("search_status", "completed"))
                counts["candidates"] = len(result.candidates)
                for key, name in (("search_line_count", "search_lines"), ("zones_found", "zones"),
                                  ("lattices", "lattices")):
                    if key in diagnostics:
                        counts[name] = diagnostics[key]
                if "system_runs" in diagnostics:
                    counts["domains"] = sum(run["domains"] for run in diagnostics["system_runs"])
        return result


class IndexingDialog(QDialog):
    create_phase_requested = Signal(object, object)

    def __init__(self, peaks, *, measurement_name, input_kind, wavelength,
                 source_signature, correction=None, radiation_lines=None,
                 fit_errors=None, ka2_companions=0, timings: TimingRecorder | None = None, parent=None):
        super().__init__(parent)
        self.radiation_lines = list(radiation_lines or [("λ", wavelength, 1.0)])
        self.fit_errors = dict(fit_errors or {})      # peak id -> centre σ (input units)
        self.ka2_companions = int(ka2_companions)
        self._timings = timings
        self._progress_info = None
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setModal(False)
        self.resize(1120, 760)
        self.peaks = tuple(peaks)
        self.measurement_name = measurement_name
        self.input_kind = input_kind
        self.source_signature = source_signature
        self.correction = correction
        self.result = None
        self._stale = False
        self._closed = False
        self._future = None
        self._cancel = Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xrd-indexing")
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._poll)
        self._build_ui(wavelength)
        self._populate_wavelengths(wavelength)
        self.retranslate()
        self._method_changed()

    def _build_ui(self, wavelength):
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        # Settings belong to the input page, leaving the results page free for
        # its two tables. Both pages let the user adjust the division of space.
        self.input_splitter = QSplitter(Qt.Orientation.Vertical)
        self.input_splitter.setChildrenCollapsible(False)
        top = QWidget()
        upper = QVBoxLayout(top)
        upper.setContentsMargins(0, 0, 0, 0)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.settings_scroll.setWidget(top)
        self.input_splitter.addWidget(self.settings_scroll)
        self.correction_label = QLabel()
        self.correction_label.setWordWrap(True)
        if self.correction:
            text, pending = self.correction
            self.correction_label.setText(text)
            if pending:
                self.correction_label.setStyleSheet(
                    "QLabel { background: #fff3cd; color: #6b4e00; padding: 3px; }")
        self.correction_label.setVisible(bool(self.correction))
        upper.addWidget(self.correction_label)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.settings_box = QGroupBox()
        grid = QGridLayout(self.settings_box)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.method_combo = QComboBox()
        for key, module in METHODS.items():
            self.method_combo.addItem(module.METHOD_NAME, key)
        self.method_combo.setCurrentIndex(self.method_combo.findData("boultif_louer"))
        self.method_combo.currentIndexChanged.connect(self._method_changed)
        self.method_label = QLabel()
        form.addRow(self.method_label, self.method_combo)
        self.wavelength = _numeric_spin(wavelength, 0.000001, 100, 8)
        self.wavelength_choice = QComboBox()
        self.wavelength_choice.currentIndexChanged.connect(self._wavelength_choice_changed)
        wavelength_row = QHBoxLayout()
        wavelength_row.addWidget(self.wavelength_choice, 1)
        wavelength_row.addWidget(self.wavelength)
        form.addRow("λ, Å", wavelength_row)
        self.wavelength_note = QLabel()
        self.wavelength_note.setWordWrap(True)
        self.wavelength_note.setStyleSheet("QLabel { color: #6b4e00; }")
        form.addRow(self.wavelength_note)
        self.error_label = QLabel()
        self.position_error = _numeric_spin(0.03 if self.input_kind == "two_theta" else 0.0001,
                                            0.000001, 10, 6)
        form.addRow(self.error_label, self.position_error)
        self.fit_tolerance = QCheckBox()
        self.fit_tolerance.toggled.connect(self._fit_tolerance_toggled)
        self.fit_tolerance.setEnabled(self.input_kind == "two_theta" and bool(self.fit_errors))
        form.addRow(self.fit_tolerance)
        self.search_label = QLabel()
        self.search_count = QSpinBox()
        self.search_count.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.search_count.setRange(8, 80)
        self.search_count.setValue(20)
        form.addRow(self.search_label, self.search_count)
        grid.addLayout(form, 0, 0)
        bounds = QFormLayout()
        bounds.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.min_length = _numeric_spin(2.5, 0.01, 199, 3)
        self.max_length = _numeric_spin(25, 0.02, 200, 3)
        self.max_volume = _numeric_spin(2500, 0.01, 1e7, 2)
        self.min_label, self.max_label, self.volume_label = QLabel(), QLabel(), QLabel()
        bounds.addRow(self.min_label, self.min_length)
        bounds.addRow(self.max_label, self.max_length)
        bounds.addRow(self.volume_label, self.max_volume)
        self.beta_label = QLabel()
        self.max_beta = _numeric_spin(130, 90.5, 179, 1)
        bounds.addRow(self.beta_label, self.max_beta)
        grid.addLayout(bounds, 0, 1)
        self.systems_box = QGroupBox()
        systems_layout = QHBoxLayout(self.systems_box)
        self.system_checks = {}
        for system in CRYSTAL_SYSTEMS:
            check = QCheckBox()
            check.setChecked(True)
            systems_layout.addWidget(check)
            self.system_checks[system] = check
        grid.addWidget(self.systems_box, 1, 0, 1, 2)
        self.spurious_label = QLabel()
        self.spurious = QSpinBox()
        self.spurious.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.spurious.setRange(0, 5)
        self.spurious.setValue(0)
        self.full_scan = QCheckBox()
        extras = QHBoxLayout()
        extras.addWidget(self.spurious_label)
        extras.addWidget(self.spurious)
        extras.addWidget(self.full_scan)
        extras.addStretch(1)
        grid.addLayout(extras, 2, 0, 1, 2)
        self.zero_check = QCheckBox()
        self.zero_check.toggled.connect(self._update_zero_controls)
        self.zero_range = _numeric_spin(0.2, 0.01, 1, 2)
        self.zero_refine = QCheckBox()
        zero_row = QHBoxLayout()
        zero_row.addWidget(self.zero_check)
        zero_row.addWidget(self.zero_range)
        zero_row.addWidget(QLabel("± °2θ"))
        zero_row.addWidget(self.zero_refine)
        zero_row.addStretch(1)
        grid.addLayout(zero_row, 3, 0, 1, 2)
        upper.addWidget(self.settings_box)
        upper.addWidget(self.note)
        self.reference = QLabel()
        self.reference.setWordWrap(True)
        self.reference.setOpenExternalLinks(True)
        upper.addWidget(self.reference)
        upper.addStretch(1)
        self.peak_table = QTableWidget(len(self.peaks), 5)
        for row, peak in enumerate(self.peaks):
            values = ("", str(peak.peak_id), f"{peak.position:.8g}",
                      "" if peak.uncertainty is None else str(peak.uncertainty),
                      "" if peak.intensity is None else f"{peak.intensity:.7g}")
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column != 3:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if column == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked)
                self.peak_table.setItem(row, column, item)
        self.peak_table.horizontalHeader().setStretchLastSection(True)
        self.input_splitter.addWidget(self.peak_table)
        self.input_splitter.setStretchFactor(0, 3)
        self.input_splitter.setStretchFactor(1, 2)
        self.input_splitter.setSizes([360, 240])
        self.tabs.addTab(self.input_splitter, "")
        self.results_splitter = QSplitter(Qt.Orientation.Vertical)
        self.results_splitter.setChildrenCollapsible(False)
        self.candidate_table = QTableWidget(0, 13)
        self.candidate_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.candidate_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.candidate_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.candidate_table.horizontalHeader().setMinimumSectionSize(55)
        self.candidate_table.itemSelectionChanged.connect(self._candidate_changed)
        self.results_splitter.addWidget(self.candidate_table)
        self.line_table = QTableWidget(0, 7)
        self.line_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.line_table.horizontalHeader().setStretchLastSection(True)
        self.results_splitter.addWidget(self.line_table)
        self.results_splitter.setStretchFactor(0, 2)
        self.results_splitter.setStretchFactor(1, 3)
        self.results_splitter.setSizes([240, 360])
        self.tabs.addTab(self.results_splitter, "")
        self.diagnostics = QPlainTextEdit()
        self.diagnostics.setReadOnly(True)
        self.tabs.addTab(self.diagnostics, "")
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        actions = QHBoxLayout()
        self.run_button = QPushButton()
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        self.create_button = QPushButton()
        self.create_button.setEnabled(False)
        self.create_button.clicked.connect(self._create_phase)
        self.report_button = QPushButton()
        self.report_button.setEnabled(False)
        self.report_button.clicked.connect(self._save_report)
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.close)
        for button in (self.run_button, self.cancel_button, self.create_button, self.report_button):
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.close_button)
        root.addLayout(actions)

    def retranslate(self):
        self.setWindowTitle(localised("Index cell", "Indexer la maille", "Индексация ячейки")
                            + " — " + self.measurement_name)
        self.note.setText(localised(
            "Boultif–Louër searches every cell within the limits below unless it stops after a credible "
            "solution or at the domain limit (the result says which); "
            "Visser's zone search is not exhaustive. Review alternative solutions: positions alone "
            "cannot separate cells that predict the same lines. "
            "Positions use the measurement coordinates; apply corrections and refit peaks before indexing.",
            "Boultif–Louër examine toutes les mailles dans les limites ci-dessous, sauf arrêt après une "
            "solution crédible ou à la limite de domaines (le résultat l’indique) ; "
            "la recherche de zones de Visser n’est pas exhaustive. Vérifiez les solutions alternatives : "
            "les positions seules ne séparent pas des mailles qui prédisent les mêmes raies. "
            "Les positions utilisent les coordonnées de mesure ; appliquez les corrections puis réajustez les pics.",
            "Boultif–Louër перебирает все ячейки в заданных ниже пределах, если не остановится после "
            "достоверного решения или на пределе числа областей (это указывается в результате); "
            "поиск зон Visser не исчерпывающий. Проверяйте альтернативные решения: по положениям "
            "нельзя различить ячейки, дающие одинаковые линии. "
            "Используются координаты измерения: перед индексацией примените коррекции и уточните пики."))
        self.settings_box.setTitle(localised("Search settings", "Paramètres de recherche", "Настройки поиска"))
        self.method_label.setText(localised("Method", "Méthode", "Метод"))
        unit = {"two_theta": "°2θ", "d": "Å", "q": "1/Å^2"}[self.input_kind]
        self.error_label.setText(localised("Position tolerance", "Tolérance de position", "Допуск положения") + ", " + unit)
        self.position_error.setToolTip(localised(
            "Largest accepted difference between observed and calculated positions, for peaks "
            "with a blank tolerance. Boultif & Louër (2004) use 0.03° 2θ. Independent of FWHM.",
            "Écart maximal admis entre positions observée et calculée, pour les pics sans tolérance "
            "propre. Boultif et Louër (2004) utilisent 0,03° 2θ. Indépendante de la largeur.",
            "Наибольшее допустимое расхождение наблюдаемого и рассчитанного положения для пиков "
            "без собственного допуска. Boultif и Louër (2004) используют 0,03° 2θ. Не связан с ПШПВ."))
        self.fit_tolerance.setText(localised(
            f"Tolerance from Do Fit errors: {FIT_SIGMA_FACTOR:g}σ, at least {FIT_TOLERANCE_FLOOR:g}°",
            f"Tolérance d’après les erreurs de Do Fit : {FIT_SIGMA_FACTOR:g}σ, au moins {FIT_TOLERANCE_FLOOR:g}°",
            f"Допуск из погрешностей Do Fit: {FIT_SIGMA_FACTOR:g}σ, не меньше {FIT_TOLERANCE_FLOOR:g}°"))
        self.fit_tolerance.setToolTip(localised(
            "Fills the tolerance column from the standard errors of the peak centres. "
            "Peaks without an error keep the common tolerance.",
            "Remplit la colonne des tolérances d’après les écarts-types des centres. "
            "Les pics sans erreur gardent la tolérance commune.",
            "Заполняет столбец допусков по стандартным погрешностям центров пиков. "
            "Пики без погрешности получают общий допуск."))
        self._update_wavelength_note()
        self.search_label.setText(localised("Low-angle search lines", "Raies de recherche", "Низкоугловых линий для поиска"))
        self.min_label.setText(localised("Minimum cell length, Å", "Longueur minimale, Å", "Минимальная длина, Å"))
        self.max_label.setText(localised("Maximum cell length, Å", "Longueur maximale, Å", "Максимальная длина, Å"))
        self.volume_label.setText(localised("Maximum volume, Å^3", "Volume maximal, Å^3", "Максимальный объём, Å^3"))
        self.beta_label.setText(localised("Maximum monoclinic β, °", "β monoclinique maximal, °", "Максимальный моноклинный β, °"))

        self.systems_box.setTitle(localised("Crystal systems", "Systèmes cristallins", "Кристаллические системы"))
        for system, check in self.system_checks.items():
            check.setText(system_label(system))
        self.spurious_label.setText(localised("Allowed unindexed search lines", "Raies non indexées admises", "Допустимо неиндексированных линий"))
        self.full_scan.setText(localised("Scan every volume shell (slow)", "Parcourir tous les volumes (lent)",
                                         "Перебирать все объёмы (медленно)"))
        self.full_scan.setToolTip(localised(
            "Off: each system stops after the first volume shell (400 Å^3) with a solution of M ≥ 10. "
            "On: every shell up to the volume limit, as in Boultif & Louër (2004).",
            "Désactivé : chaque système s’arrête après la première tranche de volume (400 Å^3) "
            "donnant une solution M ≥ 10. Activé : toutes les tranches, comme Boultif et Louër (2004).",
            "Выключено: поиск в системе останавливается после первого слоя объёмов (400 Å^3), "
            "где найдено решение с M ≥ 10. Включено: все слои до предела объёма, как у Boultif и Louër (2004)."))
        self.zero_check.setText(localised("Estimate zero shift before search (reflection pairs), window",
                                          "Estimer le décalage du zéro avant la recherche (paires de réflexions), fenêtre",
                                          "Оценить сдвиг нуля до поиска (пары отражений), окно"))
        self.zero_refine.setText(localised("Refine zero shift with the cell", "Affiner le zéro avec la maille",
                                           "Уточнять сдвиг нуля вместе с ячейкой"))
        self.zero_check.setToolTip(localised(
            "Dong et al. (1999): pairs of lines whose d-spacings are in an integer ratio give the zero "
            "correction before the search (lines above 10° 2θ, at least three pairs). "
            "Candidates show the correction used: 2θ corrected = 2θ observed + correction.",
            "Dong et al. (1999) : des paires de raies dont les distances d sont en rapport entier donnent "
            "la correction du zéro avant la recherche (raies au-delà de 10° 2θ, au moins trois paires). "
            "Les solutions indiquent la correction : 2θ corrigé = 2θ observé + correction.",
            "Dong и др. (1999): пары линий с целым отношением межплоскостных расстояний дают поправку "
            "нуля до поиска (линии выше 10° 2θ, не меньше трёх пар). В кандидатах указана поправка: "
            "2θ испр. = 2θ набл. + поправка."))
        self.zero_refine.setToolTip(localised(
            "Refines the zero correction together with the cell parameters by least squares.",
            "Affine la correction du zéro avec les paramètres de maille par moindres carrés.",
            "Уточняет поправку нуля вместе с параметрами ячейки методом наименьших квадратов."))
        self.peak_table.setHorizontalHeaderLabels([
            localised("Use", "Utiliser", "Использовать"), "ID",
            localised("Position", "Position", "Положение") + ", " + unit,
            localised("Tolerance (optional)", "Tolérance (facultative)", "Допуск (необяз.)"),
            tr("qt.viewer_intensity")])
        self.peak_table.resizeColumnsToContents()
        self.candidate_table.setHorizontalHeaderLabels([
            "#", localised("System", "Système", "Система"), "a, Å", "b, Å", "c, Å",
            "α, °", "β, °", "γ, °", "V, Å^3",
            localised("Indexed / used", "Indexés / utilisés", "Индексировано / использовано"),
            "M(N)", "F(N)", localised("Zero correction, °", "Correction du zéro, °", "Поправка нуля, °")])
        corrected = localised(
            "Observed values include the zero correction: 2θ corrected = 2θ observed + correction.",
            "Les valeurs observées incluent la correction du zéro : 2θ corrigé = 2θ observé + correction.",
            "Наблюдаемые значения включают поправку нуля: 2θ испр. = 2θ набл. + поправка.")
        candidate_tips = {
            9: localised("Indexed lines / lines reviewed (enabled peaks)",
                         "Raies indexées / raies examinées (pics utilisés)",
                         "Индексированные линии / просмотренные линии (включённые пики)"),
            10: localised("de Wolff (1968) figure of merit M(N): Q_N / (2 · mean |ΔQ| · N_calc) over the "
                          "first N = 20 lines, or over fewer indexed lines (shown as N=…). Values above 10 "
                          "usually indicate a credible cell.",
                          "Facteur de mérite de de Wolff (1968) M(N) : Q_N / (2 · |ΔQ| moyen · N_calc) sur "
                          "les N = 20 premières raies, ou moins (N=…). Au-delà de 10 la maille est en général crédible.",
                          "Критерий де Вольфа (1968) M(N): Q_N / (2 · средн. |ΔQ| · N_calc) по первым N = 20 "
                          "линиям или по меньшему числу индексированных (N=…). Значения выше 10 обычно "
                          "указывают на достоверную ячейку."),
            11: localised("Smith–Snyder (1979) figure of merit F(N) = (1 / mean |Δ2θ|) · (N / N_calc)",
                          "Facteur de mérite de Smith–Snyder (1979) F(N) = (1 / |Δ2θ| moyen) · (N / N_calc)",
                          "Критерий Смита–Снайдера (1979) F(N) = (1 / средн. |Δ2θ|) · (N / N_calc)"),
            12: corrected,
        }
        for column, tip in candidate_tips.items():
            self.candidate_table.horizontalHeaderItem(column).setToolTip(tip)
        self.line_table.setHorizontalHeaderLabels([
            "ID", "Qobs, 1/Å^2", "Qcalc, 1/Å^2", "ΔQ = Qobs − Qcalc", "hkl",
            "Δ2θ = 2θobs − 2θcalc, °", localised("Status", "État", "Статус")])
        for column in (1, 3, 5):
            self.line_table.horizontalHeaderItem(column).setToolTip(corrected)
        for index, texts in enumerate((('Peaks and settings', 'Pics et paramètres', 'Пики и параметры'),
                                      ('Candidates', 'Solutions', 'Кандидаты'),
                                      ('Diagnostics', 'Diagnostic', 'Диагностика'))):
            self.tabs.setTabText(index, localised(*texts))
        self.run_button.setText(localised("Run indexing", "Lancer l’indexation", "Запустить индексацию"))
        self.cancel_button.setText(tr("text.cancel"))
        self.create_button.setText(localised(
            "Add cell to project…", "Ajouter la maille au projet…", "Добавить ячейку в проект…"))
        self.report_button.setText(localised("Save report…", "Enregistrer le rapport…", "Сохранить отчёт…"))
        self.close_button.setText(tr("text.close"))
        self._update_reference()
        if self.result is not None:
            selected = self.candidate_table.currentRow()
            self._display_result()
            if selected >= 0:
                self.candidate_table.selectRow(selected)
            # Selecting an already selected row emits no selection signal.
            # Refresh line statuses as well as headers after a language change.
            self._candidate_changed()
            if not self._stale:
                self.status.setText(search_status_text(self.result))

    def _populate_wavelengths(self, wavelength):
        self.wavelength_choice.blockSignals(True)
        self.wavelength_choice.clear()
        pair = doublet(self.radiation_lines)
        self._doublet = pair
        if pair is not None:
            self.wavelength_choice.addItem("", pair[0])
            self.wavelength_choice.addItem("", pair[1])
        self.wavelength_choice.addItem("", None)
        if pair is not None:
            # Peaks fitted without Kα2 companions are centred on the unresolved
            # doublet; with companions the primary peak is Kα1.
            self.wavelength_choice.setCurrentIndex(1 if self.ka2_companions == 0 else 0)
            self.wavelength.setValue(self.wavelength_choice.currentData())
        else:
            self.wavelength_choice.setCurrentIndex(0)
            self.wavelength.setValue(wavelength)
        self.wavelength_choice.blockSignals(False)
        self.wavelength.setEnabled(self.wavelength_choice.currentData() is None)

    def _wavelength_choice_changed(self, *_args):
        value = self.wavelength_choice.currentData()
        if value is not None:
            self.wavelength.setValue(value)
        self.wavelength.setEnabled(value is None)
        self._update_wavelength_note()

    def _update_wavelength_note(self):
        pair = getattr(self, "_doublet", None)
        labels = []
        if pair is not None:
            labels = [localised(f"Kα1 ({pair[0]:.5f})", f"Kα1 ({pair[0]:.5f})", f"Kα1 ({pair[0]:.5f})"),
                      localised(f"Kα weighted mean ({pair[1]:.5f})", f"Moyenne pondérée Kα ({pair[1]:.5f})",
                                f"Средневзвешенная Kα ({pair[1]:.5f})")]
        labels.append(localised("Other", "Autre", "Другая"))
        for index, text in enumerate(labels):
            self.wavelength_choice.setItemText(index, text)
        if pair is None or self.input_kind != "two_theta":
            self.wavelength_note.setVisible(False)
            return
        total = len(self.peaks)
        if self.ka2_companions >= total:
            text = localised("Every peak has a Kα2 companion: its centre is Kα1.",
                             "Chaque pic a un compagnon Kα2 : son centre correspond à Kα1.",
                             "У каждого пика есть спутник Kα2: его центр соответствует Kα1.")
        elif self.ka2_companions == 0:
            text = localised(
                "The radiation has Kα2 but no peak has a Kα2 companion: unresolved doublets are "
                "centred near the weighted Kα mean; resolved high-angle peaks are Kα1.",
                "Le rayonnement contient Kα2 mais aucun pic n’a de compagnon Kα2 : les doublets non "
                "résolus sont centrés près de la moyenne pondérée Kα ; aux grands angles, Kα1.",
                "В излучении есть Kα2, но ни у одного пика нет спутника Kα2: неразрешённые дублеты "
                "центрированы около средневзвешенной Kα, разрешённые на больших углах — Kα1.")
        else:
            text = localised(
                f"Only {self.ka2_companions} of {total} peaks have a Kα2 companion; the others are "
                "centred between Kα1 and the weighted mean. Give them a larger tolerance or fit companions.",
                f"Seuls {self.ka2_companions} pics sur {total} ont un compagnon Kα2 ; les autres sont "
                "centrés entre Kα1 et la moyenne pondérée. Augmentez leur tolérance ou ajustez les compagnons.",
                f"Спутник Kα2 есть только у {self.ka2_companions} пиков из {total}; остальные центрированы "
                "между Kα1 и средневзвешенной. Дайте им больший допуск или уточните спутники.")
        self.wavelength_note.setText(text)
        self.wavelength_note.setVisible(True)

    def _fit_tolerance_toggled(self, checked):
        for row, peak in enumerate(self.peaks):
            item = self.peak_table.item(row, 3)
            sigma = self.fit_errors.get(peak.peak_id)
            if checked and sigma is not None and math.isfinite(sigma) and sigma > 0:
                item.setText(f"{max(FIT_SIGMA_FACTOR * sigma, FIT_TOLERANCE_FLOOR):.4g}")
            elif not checked:
                item.setText("" if peak.uncertainty is None else str(peak.uncertainty))

    def _update_reference(self):
        module = METHODS[self.method_combo.currentData()]
        publication = module.VISSER_PUBLICATION if module.METHOD_ID == "visser" else module.BOULTIF_LOUER_PUBLICATION
        self.reference.setText(html.escape(publication.citation) +
                               f' <a href="{publication.url}">DOI</a>')

    def _method_changed(self, *_args):
        is_bl = self.method_combo.currentData() == "boultif_louer"
        self.systems_box.setVisible(is_bl)
        for widget in (self.spurious, self.spurious_label, self.zero_check, self.zero_range,
                       self.zero_refine, self.full_scan, self.max_volume, self.volume_label,
                       self.max_beta, self.beta_label):
            widget.setEnabled(is_bl)
        if self.input_kind != "two_theta":
            for check in (self.zero_check, self.zero_refine):
                check.setEnabled(False)
                check.setChecked(False)
        self._update_zero_controls()
        self.search_count.setMinimum(8 if is_bl else 10)
        self._update_reference()

    def _update_zero_controls(self, *_args):
        # The window belongs to the a-priori estimate only.
        self.zero_range.setEnabled(self.zero_check.isEnabled() and self.zero_check.isChecked())

    def _request(self):
        peaks = []
        for row, peak in enumerate(self.peaks):
            value = self.peak_table.item(row, 3).text().strip()
            try:
                error = float(value.replace(",", ".")) if value else self.position_error.value()
            except ValueError as exc:
                raise IndexingError("invalid_uncertainty", peak=row + 1) from exc
            peaks.append(replace(peak, uncertainty=error,
                enabled=self.peak_table.item(row, 0).checkState() == Qt.CheckState.Checked))
        common = dict(search_peak_count=self.search_count.value(),
                      min_cell_length=self.min_length.value(), max_cell_length=self.max_length.value(),
                      max_input_peaks=max(80, len(peaks)))
        if self.method_combo.currentData() == "visser":
            settings = VisserSettings(**common, min_required_peaks=min(10, self.search_count.value()))
        else:
            systems = tuple(system for system, check in self.system_checks.items() if check.isChecked())
            settings = BoultifLouerSettings(**common, systems=systems,
                max_cell_volume=self.max_volume.value(), max_beta_deg=self.max_beta.value(),
                max_spurious_search_lines=self.spurious.value(),
                full_volume_scan=self.full_scan.isChecked(),
                estimate_zero_shift=self.zero_check.isChecked(),
                zero_shift_window_deg=self.zero_range.value(),
                refine_zero_shift=self.zero_refine.isChecked())
        try:
            settings.validate()
        except ValueError as exc:
            raise IndexingError("invalid_settings", reason=str(exc)) from exc
        return IndexingRequest(tuple(peaks), self.method_combo.currentData(), self.input_kind,
                               self.wavelength.value(), settings)

    def start(self):
        if self._closed or self._stale or self._future is not None:
            return
        try:
            request = self._request()
        except IndexingError as error:
            self.status.setText(error_text(error))
            return
        self.result = None
        self.candidate_table.setRowCount(0)
        self.line_table.setRowCount(0)
        self.diagnostics.clear()
        self.create_button.setEnabled(False)
        self.report_button.setEnabled(False)
        self.settings_box.setEnabled(False)
        self.peak_table.setEnabled(False)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status.setText(localised("Indexing…", "Indexation…", "Индексация…"))
        self._cancel = Event()
        self._progress_info = None
        self._future = self._executor.submit(
            _run_indexing_worker, request, self._cancel, self._report_progress, self._timings,
        )
        self._timer.start()

    def cancel(self):
        self._cancel.set()
        self.cancel_button.setEnabled(False)

    def invalidate(self):
        self._stale = True
        self.cancel()
        self.run_button.setEnabled(False)
        self.create_button.setEnabled(False)
        self.report_button.setEnabled(False)
        self.status.setText(localised(
            "Measurement, peaks or correction changed. Reopen indexing to use the current data.",
            "La mesure, les pics ou la correction ont changé. Rouvrez l’indexation avec les données actuelles.",
            "Измерение, пики или коррекция изменились. Откройте индексацию заново для актуальных данных."))

    def _report_progress(self, info):
        # Worker thread: only store the latest state; the GUI timer shows it.
        self._progress_info = info

    def _poll(self):
        if self._future is not None and not self._future.done():
            info = self._progress_info
            if info is not None:
                self.status.setText(progress_text(info))
            return
        if self._future is None:
            return
        self._timer.stop()
        future, self._future = self._future, None
        self.settings_box.setEnabled(True)
        self.peak_table.setEnabled(True)
        self.run_button.setEnabled(not self._stale)
        self.cancel_button.setEnabled(False)
        if self._stale:
            return
        try:
            result = future.result()
            if self._cancel.is_set():
                raise IndexingCancelled()
        except IndexingCancelled:
            self.status.setText(localised(
                "Cancelled: the search was not completed and no result is shown.",
                "Annulé : la recherche n’est pas terminée, aucun résultat n’est affiché.",
                "Отменено: поиск не завершён, результаты не показываются."))
        except Exception as error:
            self.status.setText(error_text(error))
        else:
            self.result = result
            self._display_result()
            self.tabs.setCurrentIndex(1)
            self.status.setText(search_status_text(result))

    def _display_result(self):
        self.report_button.setEnabled(not self._stale and self._future is None)
        self.candidate_table.setRowCount(len(self.result.candidates))
        for row, candidate in enumerate(self.result.candidates):
            total = len(candidate.indexed_lines) + len(candidate.unindexed_lines)
            values = [str(candidate.rank), system_label(candidate.crystal_system) + " " + candidate.centring,
                      *[_show_number(x) for x in candidate.cell.as_tuple()], _show_number(candidate.volume),
                      f"{len(candidate.indexed_lines)} / {total}",
                      _show_merit(candidate.m20, candidate.merit_lines),
                      _show_merit(candidate.f20, candidate.merit_lines),
                      _show_number(candidate.zero_shift_deg)]
            for column, value in enumerate(values):
                self.candidate_table.setItem(row, column, QTableWidgetItem(value))
        self.candidate_table.resizeColumnsToContents()
        if self.result.candidates:
            self.candidate_table.selectRow(0)
        else:
            self.diagnostics.setPlainText(diagnostics_text(self.result.diagnostics))

    def _selected_candidate(self):
        row = self.candidate_table.currentRow()
        if self.result is not None and 0 <= row < len(self.result.candidates):
            return self.result.candidates[row]
        return None

    def _candidate_changed(self):
        candidate = self._selected_candidate()
        self.create_button.setEnabled(candidate is not None and not self._stale and self._future is None)
        if candidate is None:
            return
        lines = sorted([*candidate.indexed_lines, *candidate.unindexed_lines], key=lambda l: l.observed_q)
        self.line_table.setRowCount(len(lines))
        for row, line in enumerate(lines):
            indexed = hasattr(line, "calculated_q")
            values = (str(line.peak_id), _show_number(line.observed_q),
                      _show_number(line.calculated_q) if indexed else "—",
                      _show_number(line.delta_q, 4) if indexed else "—",
                      f"{line.h} {line.k} {line.l}" if indexed else "—",
                      _show_number(line.delta_two_theta, 4) if indexed else "—",
                      localised("Indexed", "Indexé", "Индексирован") if indexed
                      else localised("Unindexed", "Non indexé", "Не индексирован"))
            for column, value in enumerate(values):
                self.line_table.setItem(row, column, QTableWidgetItem(value))
        self.line_table.resizeColumnsToContents()
        report = dict(self.result.diagnostics)
        report.update(candidate=asdict(candidate), publications=[asdict(p) | {"url": p.url,
            "citation": p.citation, "bibtex": p.bibtex} for p in self.result.publications])
        self.diagnostics.setPlainText(diagnostics_text(report))

    def _save_report(self):
        result, selected = self.result, self._selected_candidate()
        if result is None or self._stale or self._closed or self._future is not None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self.report_button.text(), "indexing-report.txt",
            localised("Text files (*.txt)", "Fichiers texte (*.txt)", "Текстовые файлы (*.txt)"))
        if not path or self._stale or self._closed or self._future is not None or self.result is not result:
            return
        try:
            with atomic_output(path) as temp:
                temp.write_text(indexing_report_text(result, self.measurement_name, selected), encoding="utf-8")
        except OSError as error:
            QMessageBox.critical(self, tr("text.save_error"), str(error))

    def _create_phase(self):
        candidate = self._selected_candidate()
        if candidate is not None and not self._stale and self._future is None:
            self.create_phase_requested.emit(candidate, self.result)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self._cancel.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def done(self, result):
        self.shutdown()
        super().done(result)

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)
