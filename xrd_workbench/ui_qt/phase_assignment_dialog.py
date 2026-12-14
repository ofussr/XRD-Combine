"""Review of proposed phase and hkl assignments for the peaks of one measurement."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..io.reflections import write_table_csv
from ..localization import localised, tr
from ..services.diffraction import calculate_reflections
from ..services.phase_assignment import (
    AMBIGUOUS, OVERLAP, UNEXPLAINED, UNIQUE, AssignmentResult, MatchSettings,
    MeasuredPeak, PhaseReflections, match_peaks,
)
from .cell_refinement_dialog import RefinementRow

STATUS_COLOURS = {UNIQUE: "#2e7d32", AMBIGUOUS: "#ef6c00", OVERLAP: "#6a1b9a",
                  UNEXPLAINED: "#c62828"}
CHECK_COLUMN = 0
HKL_COLUMN = 4


@dataclass(frozen=True)
class PhaseInput:
    uid: str
    name: str
    structure: Any


def status_text(status: str) -> str:
    return {
        UNIQUE: localised("Unique", "Unique", "Однозначно"),
        AMBIGUOUS: localised("Several hkl of one phase", "Plusieurs hkl d’une phase",
                             "Несколько hkl одной фазы"),
        OVERLAP: localised("Phase overlap", "Recouvrement de phases", "Перекрытие фаз"),
        UNEXPLAINED: localised("Unexplained", "Non expliqué", "Не объяснён"),
    }[status]


def _calculate(phases: list[PhaseInput], factors: dict, line: tuple[str, float],
               limits: tuple[float, float]) -> list[PhaseReflections]:
    """Kα1-only reflections of each phase (worker thread, no Qt objects)."""
    name, wavelength = line
    result = []
    for phase in phases:
        cell_only = bool(getattr(phase.structure, "cell_only", False))
        rows = calculate_reflections(
            phase.structure, {} if cell_only else factors, [(name, wavelength, 1.0)],
            min_two_theta=limits[0], max_two_theta=limits[1], min_intensity=0.0,
        )
        result.append(PhaseReflections(phase.uid, phase.name, tuple(rows)))
    return result


class PhaseAssignmentDialog(QDialog):
    """Non-modal: proposals are applied only for the rows the user checks."""

    # list of (peak number, phase uid, h, k, l)
    assign_requested = Signal(object)
    # uid of the phase whose cell should be refined
    refine_cell_requested = Signal(str)

    def __init__(self, *, measurement_name: str, peaks: list[MeasuredPeak],
                 labels: dict[int, str], phases: list[PhaseInput], line: tuple[str, float],
                 factors: Callable[[], dict], alpha2_ratio: float | None,
                 existing: dict[int, tuple], source_signature, parent=None) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.resize(1080, 680)
        self.measurement_name = measurement_name
        self.peaks = list(peaks)
        self.labels = dict(labels)
        self.phase_inputs = list(phases)
        self.line = line
        self.alpha2_ratio = alpha2_ratio
        self.existing = dict(existing)
        self.source_signature = source_signature
        self.reflections: list[PhaseReflections] | None = None
        self.result: AssignmentResult | None = None
        self._valid = True
        self._row_data: list[tuple[int, Any]] = []

        layout = QVBoxLayout(self)
        self.header = QLabel()
        self.header.setWordWrap(True)
        layout.addWidget(self.header)

        controls = QHBoxLayout()
        form = QFormLayout()
        self.fwhm_spin = self._spin(0.05, 3.0, 0.05, 2, MatchSettings.fwhm_fraction)
        self.sigma_spin = self._spin(0.0, 10.0, 0.5, 1, MatchSettings.sigma_factor)
        self.floor_spin = self._spin(0.001, 1.0, 0.005, 3, MatchSettings.minimum_tolerance)
        self.intensity_spin = self._spin(0.0, 100.0, 0.5, 1, MatchSettings.minimum_intensity)
        self.fwhm_label, self.sigma_label = QLabel(), QLabel()
        self.floor_label, self.intensity_label = QLabel(), QLabel()
        form.addRow(self.fwhm_label, self.fwhm_spin)
        form.addRow(self.sigma_label, self.sigma_spin)
        form.addRow(self.floor_label, self.floor_spin)
        form.addRow(self.intensity_label, self.intensity_spin)
        controls.addLayout(form)
        phase_box = QVBoxLayout()
        self.phase_label = QLabel()
        phase_box.addWidget(self.phase_label)
        self.phase_list = QListWidget()
        self.phase_list.setMaximumHeight(110)
        for phase in self.phase_inputs:
            entry = QListWidgetItem(phase.name)
            entry.setData(Qt.ItemDataRole.UserRole, phase.uid)
            entry.setFlags(entry.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            entry.setCheckState(Qt.CheckState.Checked)
            self.phase_list.addItem(entry)
        self.phase_list.itemChanged.connect(lambda _item: self._rematch())
        self.phase_list.currentItemChanged.connect(lambda *_args: self._update_buttons())
        phase_box.addWidget(self.phase_list)
        self.refine_button = QPushButton()
        self.refine_button.clicked.connect(self._request_refinement)
        phase_box.addWidget(self.refine_button)
        controls.addLayout(phase_box, 1)
        layout.addLayout(controls)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, 10)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        # A family of a low-symmetry phase lists many equivalents: keep the
        # column readable, the full label is in the tooltip.
        header.setSectionResizeMode(HKL_COLUMN, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(HKL_COLUMN, 190)
        header.setStretchLastSection(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setWordWrap(False)
        self.table.itemChanged.connect(self._update_buttons)
        splitter.addWidget(self.table)
        report_box = QWidget()
        report_layout = QVBoxLayout(report_box)
        report_layout.setContentsMargins(0, 0, 0, 0)
        self.report_label = QLabel()
        report_layout.addWidget(self.report_label)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        report_layout.addWidget(self.report)
        splitter.addWidget(report_box)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.check_unique_button = QPushButton()
        self.check_unique_button.clicked.connect(self._check_unique)
        buttons.addWidget(self.check_unique_button)
        self.uncheck_button = QPushButton()
        self.uncheck_button.clicked.connect(lambda: self._set_all_checks(False))
        buttons.addWidget(self.uncheck_button)
        buttons.addStretch(1)
        self.assign_button = QPushButton()
        self.assign_button.clicked.connect(self._assign)
        buttons.addWidget(self.assign_button)
        self.export_button = QPushButton()
        self.export_button.clicked.connect(self._export)
        buttons.addWidget(self.export_button)
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        for spin in (self.fwhm_spin, self.sigma_spin, self.floor_spin, self.intensity_spin):
            spin.valueChanged.connect(lambda _value: self._rematch())
        if self.phase_list.count():
            self.phase_list.setCurrentRow(0)
        self.retranslate()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future | None = self._executor.submit(
            _calculate, self.phase_inputs, factors(), line, self._limits())
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._update_buttons()

    @staticmethod
    def _spin(low, high, step, decimals, value) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def _limits(self) -> tuple[float, float]:
        values = [p.two_theta for p in self.peaks]
        widest = max((p.fwhm for p in self.peaks if math.isfinite(p.fwhm)), default=0.0)
        margin = max(1.0, 3.0 * widest)
        low = max(0.0, min(values) - margin)
        high = min(179.9, max(values) + margin)
        return (low, high) if low < high else (0.0, 179.9)

    def settings(self) -> MatchSettings:
        return MatchSettings(self.fwhm_spin.value(), self.sigma_spin.value(),
                             self.floor_spin.value(), self.intensity_spin.value())

    def selected_phase_uids(self) -> set[str]:
        return {self.phase_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.phase_list.count())
                if self.phase_list.item(i).checkState() == Qt.CheckState.Checked}

    # ------------------------------------------------------------------ texts
    def retranslate(self) -> None:
        self.setWindowTitle(localised(
            f"Assign peaks to phases — {self.measurement_name}",
            f"Répartir les pics par phases — {self.measurement_name}",
            f"Распределение пиков по фазам — {self.measurement_name}"))
        name, wavelength = self.line
        self.header.setText(localised(
            f"Refined primary peaks are compared with the reflections of the phases shown "
            f"on the plot, for {name} only ({wavelength:.5f} Å). Kα2 and Kβ companions are "
            "left out. Existing hkl assignments are kept.",
            f"Les pics principaux ajustés sont comparés aux réflexions des phases affichées, "
            f"pour {name} seulement ({wavelength:.5f} Å). Les compagnons Kα2 et Kβ sont "
            "exclus. Les hkl déjà attribués sont conservés.",
            f"Уточнённые основные пики сравниваются с отражениями фаз, показанных на графике, "
            f"только для {name} ({wavelength:.5f} Å). Спутники Kα2 и Kβ не участвуют. "
            "Уже назначенные hkl сохраняются."))
        self.fwhm_label.setText(localised("Tolerance, fraction of FWHM",
                                          "Tolérance, fraction de la L.M.H.",
                                          "Допуск, доля ПШПВ"))
        self.sigma_label.setText(localised("Tolerance, multiple of σ(centre)",
                                           "Tolérance, multiple de σ(centre)",
                                           "Допуск, кратность σ(центра)"))
        self.floor_label.setText(localised("Minimum tolerance, °2θ", "Tolérance minimale, °2θ",
                                           "Минимальный допуск, °2θ"))
        self.intensity_label.setText(localised(
            "Ignore reflections weaker than, % of the strongest",
            "Ignorer les réflexions plus faibles que, % de la plus forte",
            "Не учитывать отражения слабее, % от сильнейшего"))
        self.intensity_spin.setToolTip(localised(
            "Cell phases without atoms have no intensities; all their reflections are used.",
            "Les phases sans atomes n’ont pas d’intensités ; toutes leurs réflexions sont utilisées.",
            "У фаз без атомов нет интенсивностей; используются все их отражения."))
        self.phase_label.setText(localised("Phases shown on the plot", "Phases affichées",
                                           "Фазы, показанные на графике"))
        self.table.setHorizontalHeaderLabels((
            localised("Assign", "Attribuer", "Назначить"),
            localised("Peak", "Pic", "Пик"),
            localised("2θ meas.", "2θ mes.", "2θ изм."),
            tr("pole.search_phase"),
            "hkl",
            localised("2θ calc.", "2θ calc.", "2θ расч."),
            "Δ2θ",
            "Δ/σ",
            localised("I calc., %", "I calc., %", "I расч., %"),
            localised("Status", "Statut", "Состояние"),
        ))
        self.report_label.setText(localised("Report", "Rapport", "Отчёт"))
        self.check_unique_button.setText(localised("Check unique", "Cocher les uniques",
                                                   "Отметить однозначные"))
        self.uncheck_button.setText(localised("Uncheck all", "Tout décocher", "Снять все"))
        self.assign_button.setText(localised("Assign checked", "Attribuer la sélection",
                                             "Назначить отмеченные"))
        self.export_button.setText(localised("Save report (CSV)…", "Enregistrer le rapport (CSV)…",
                                             "Сохранить отчёт (CSV)…"))
        self.close_button.setText(tr("text.close"))
        self.refine_button.setText(localised("Refine cell of the selected phase…",
                                             "Affiner la maille de la phase choisie…",
                                             "Уточнить ячейку выбранной фазы…"))
        self.refine_button.setToolTip(localised(
            "Least-squares cell refinement from the unique peaks and the hkl already "
            "assigned to this phase.",
            "Affinement de la maille par moindres carrés à partir des pics uniques et des hkl "
            "déjà attribués à cette phase.",
            "Уточнение ячейки МНК по однозначным пикам и уже назначенным hkl этой фазы."))
        if self.result is not None:
            self._fill_table()

    # ------------------------------------------------------------ calculation
    def _poll(self) -> None:
        future = self._future
        if future is None:
            self._timer.stop()
            return
        if not future.done():
            self.status.setText(localised("Calculating reflections…", "Calcul des réflexions…",
                                          "Расчёт отражений…"))
            return
        self._timer.stop()
        self._future = None
        try:
            self.reflections = future.result()
        except Exception as exc:  # reported, the dialog stays open
            self.status.setText(localised("Reflections could not be calculated: ",
                                          "Impossible de calculer les réflexions : ",
                                          "Не удалось рассчитать отражения: ") + str(exc))
            return
        self.status.setText("")
        self._rematch()

    def wait_until_ready(self, timeout: float = 30.0) -> bool:
        """Finish the reflection calculation (tests, scripting)."""
        future = self._future
        if future is not None:
            future.result(timeout=timeout)
            self._poll()
        return self.result is not None

    def _rematch(self) -> None:
        if self.reflections is None:
            return
        chosen = self.selected_phase_uids()
        phases = [phase for phase in self.reflections if phase.uid in chosen]
        self.result = match_peaks(self.peaks, phases, self.settings(),
                                  alpha2_ratio=self.alpha2_ratio)
        self._fill_table()
        self.report.setPlainText(self.report_text())

    def set_existing(self, existing: dict[int, tuple]) -> None:
        """Refresh after assignments changed in the project."""
        self.existing = dict(existing)
        if self.result is not None:
            self._fill_table()

    def invalidate(self) -> None:
        """The peaks or phases changed: proposals can no longer be applied."""
        self._valid = False
        self.status.setText(localised(
            "The peaks or phases changed. Close this window and open it again.",
            "Les pics ou les phases ont changé. Fermez cette fenêtre et rouvrez-la.",
            "Пики или фазы изменились. Закройте это окно и откройте его заново."))
        self._update_buttons()

    # ------------------------------------------------------------------ table
    def _assigned(self, number: int, candidate) -> bool:
        return (candidate.phase_uid, *candidate.hkl) in self.existing.get(number, ())

    def _fill_table(self) -> None:
        result = self.result
        self._row_data = []
        for match in result.matches:
            if match.candidates:
                self._row_data.extend((match.peak.number, c) for c in match.candidates)
            else:
                self._row_data.append((match.peak.number, None))
        statuses = {m.peak.number: m for m in result.matches}
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._row_data))
        for row, (number, candidate) in enumerate(self._row_data):
            match = statuses[number]
            peak = match.peak
            status = match.status
            assigned = candidate is not None and self._assigned(number, candidate)
            significance = None if candidate is None else candidate.significance(peak)
            note = status_text(status)
            if status == UNEXPLAINED and number in result.alpha2_hints:
                parent = self.labels.get(result.alpha2_hints[number], "?")
                note += " · " + localised(f"Kα2 of peak {parent}?", f"Kα2 du pic {parent} ?",
                                          f"Kα2 пика {parent}?")
            if assigned:
                note += " · " + localised("assigned", "attribué", "назначено")
            values = (
                "", self.labels.get(number, str(number)), f"{peak.two_theta:.4f}",
                "" if candidate is None else candidate.phase_name,
                "" if candidate is None else candidate.label,
                "" if candidate is None else f"{candidate.two_theta:.4f}",
                "" if candidate is None else f"{candidate.delta:+.4f}",
                "" if significance is None else f"{significance:+.1f}",
                "" if candidate is None or candidate.intensity is None
                else f"{candidate.intensity:.1f}",
                note,
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if column == CHECK_COLUMN and candidate is not None:
                    flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable
                    if not assigned and self._valid:
                        flags |= Qt.ItemFlag.ItemIsEnabled
                    cell.setFlags(flags)
                    checked = status == UNIQUE and not assigned
                    cell.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                if column == HKL_COLUMN and candidate is not None:
                    h, k, l = candidate.hkl
                    cell.setToolTip(localised(
                        f"Assigned as ({h} {k} {l}). Family: {candidate.family}",
                        f"Attribué comme ({h} {k} {l}). Famille : {candidate.family}",
                        f"Назначается как ({h} {k} {l}). Семейство: {candidate.family}"))
                if column == 9:
                    cell.setForeground(QBrush(QColor(STATUS_COLOURS[status])))
                if column == 2:
                    cell.setToolTip(localised(f"Tolerance ±{match.tolerance:.4f}°",
                                              f"Tolérance ±{match.tolerance:.4f}°",
                                              f"Допуск ±{match.tolerance:.4f}°"))
                self.table.setItem(row, column, cell)
        self.table.blockSignals(False)
        self._update_buttons()

    def checked_assignments(self) -> list[tuple[int, str, int, int, int]]:
        chosen = []
        for row, (number, candidate) in enumerate(self._row_data):
            cell = self.table.item(row, CHECK_COLUMN)
            if (candidate is not None and cell is not None
                    and cell.checkState() == Qt.CheckState.Checked
                    and not self._assigned(number, candidate)):
                chosen.append((number, candidate.phase_uid, *candidate.hkl))
        return chosen

    def _set_all_checks(self, checked: bool, statuses: set[str] | None = None) -> None:
        if self.result is None:
            return
        by_number = {m.peak.number: m.status for m in self.result.matches}
        self.table.blockSignals(True)
        for row, (number, candidate) in enumerate(self._row_data):
            cell = self.table.item(row, CHECK_COLUMN)
            if candidate is None or not cell.flags() & Qt.ItemFlag.ItemIsEnabled:
                continue
            on = checked and (statuses is None or by_number[number] in statuses)
            cell.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.table.blockSignals(False)
        self._update_buttons()

    def _check_unique(self) -> None:
        self._set_all_checks(True, {UNIQUE})

    def _update_buttons(self, *_args) -> None:
        ready = self.result is not None
        self.assign_button.setEnabled(ready and self._valid and bool(self.checked_assignments()))
        self.export_button.setEnabled(ready)
        self.check_unique_button.setEnabled(ready and self._valid)
        self.uncheck_button.setEnabled(ready and self._valid)
        current = self.phase_list.currentItem()
        self.refine_button.setEnabled(
            ready and self._valid and current is not None
            and current.data(Qt.ItemDataRole.UserRole) in {p.uid for p in self.result.phases})

    def current_phase_uid(self) -> str | None:
        current = self.phase_list.currentItem()
        return None if current is None else current.data(Qt.ItemDataRole.UserRole)

    def _request_refinement(self) -> None:
        uid = self.current_phase_uid()
        if uid is not None and self._valid and self.result is not None:
            self.refine_cell_requested.emit(uid)

    def refinement_rows(self, phase_uid: str) -> list[RefinementRow]:
        """Reflections of one phase for cell refinement.

        hkl already assigned to the phase are used as given; otherwise the
        proposals of the current matching, checked only when unique.
        """
        if self.result is None:
            return []
        rows = []
        assigned_note = localised("assigned", "attribué", "назначено")
        for match in self.result.matches:
            peak = match.peak
            label = self.labels.get(peak.number, str(peak.number))
            own = [entry[1:] for entry in self.existing.get(peak.number, ())
                   if entry[0] == phase_uid]
            if own:
                rows.extend(RefinementRow(peak.number, label, tuple(hkl), peak.two_theta,
                                          peak.center_error, assigned_note, index == 0)
                            for index, hkl in enumerate(own))
                continue
            for candidate in match.candidates:
                if candidate.phase_uid != phase_uid:
                    continue
                rows.append(RefinementRow(
                    peak.number, label, tuple(candidate.hkl), peak.two_theta, peak.center_error,
                    status_text(match.status), match.status == UNIQUE
                    and len([c for c in match.candidates if c.phase_uid == phase_uid]) == 1))
        return rows

    def _assign(self) -> None:
        chosen = self.checked_assignments()
        if chosen and self._valid:
            self.assign_requested.emit(chosen)

    # ----------------------------------------------------------------- report
    def report_lines(self) -> list[str]:
        result = self.result
        if result is None:
            return []
        label = self.labels
        lines = []
        for phase in result.phases:
            families = result.families(phase.uid)
            peaks = [m for m in result.matches
                     if any(c.phase_uid == phase.uid for c in m.candidates)]
            shared = sum(1 for m in peaks if m.status == OVERLAP)
            if families:
                lines.append(localised(
                    f"{phase.name}: {len(peaks)} peak(s), {shared} shared with other phases. "
                    f"Reflections found: {', '.join(families)}",
                    f"{phase.name} : {len(peaks)} pic(s), dont {shared} partagé(s). "
                    f"Réflexions trouvées : {', '.join(families)}",
                    f"{phase.name}: пиков {len(peaks)}, из них общих с другими фазами {shared}. "
                    f"Найдены отражения: {', '.join(families)}"))
            else:
                lines.append(localised(f"{phase.name}: no matching peaks.",
                                       f"{phase.name} : aucun pic correspondant.",
                                       f"{phase.name}: совпадающих пиков нет."))
            if not phase.has_intensities:
                lines.append("  " + localised(
                    "No atoms: intensities unknown, all reflections were used.",
                    "Sans atomes : intensités inconnues, toutes les réflexions sont utilisées.",
                    "Атомов нет: интенсивности неизвестны, использованы все отражения."))
        for match in result.by_status(OVERLAP):
            options = "; ".join(f"{c.phase_name} {c.label}" for c in match.candidates)
            lines.append(localised(f"Overlap, peak {label.get(match.peak.number)}: {options}",
                                   f"Recouvrement, pic {label.get(match.peak.number)} : {options}",
                                   f"Перекрытие, пик {label.get(match.peak.number)}: {options}"))
        for match in result.by_status(AMBIGUOUS):
            options = ", ".join(c.label for c in match.candidates)
            lines.append(localised(
                f"Several hkl, peak {label.get(match.peak.number)}: "
                f"{match.candidates[0].phase_name} {options}",
                f"Plusieurs hkl, pic {label.get(match.peak.number)} : "
                f"{match.candidates[0].phase_name} {options}",
                f"Несколько hkl, пик {label.get(match.peak.number)}: "
                f"{match.candidates[0].phase_name} {options}"))
        for match in result.by_status(UNEXPLAINED):
            number = match.peak.number
            text = localised(
                f"Unexplained, peak {label.get(number)} at {match.peak.two_theta:.4f}°",
                f"Non expliqué, pic {label.get(number)} à {match.peak.two_theta:.4f}°",
                f"Не объяснён пик {label.get(number)} при {match.peak.two_theta:.4f}°")
            if number in result.alpha2_hints:
                parent = label.get(result.alpha2_hints[number])
                text += localised(
                    f" — probably Kα2 of peak {parent}; run Find Kα2 in the peak table",
                    f" — probablement Kα2 du pic {parent} ; lancez Trouver Kα2",
                    f" — вероятно, Kα2 пика {parent}; запустите «Найти Kα2» в таблице пиков")
            lines.append(text)
        if result.shift is not None:
            shift = result.shift
            lines.append(localised(
                f"All unique matches are shifted by {shift.shift:+.4f}° (spread "
                f"{shift.spread:.4f}°, {shift.count} peaks): a zero or sample-displacement "
                "error is likely. It can be refined with the correction tools.",
                f"Toutes les correspondances uniques sont décalées de {shift.shift:+.4f}° "
                f"(dispersion {shift.spread:.4f}°, {shift.count} pics) : une erreur de zéro ou "
                "de hauteur d’échantillon est probable. Corrigez-la avec les outils de correction.",
                f"Все однозначные совпадения сдвинуты на {shift.shift:+.4f}° (разброс "
                f"{shift.spread:.4f}°, пиков: {shift.count}): вероятна ошибка нуля или смещение "
                "образца. Его можно уточнить инструментами коррекции."))
        return lines

    def report_text(self) -> str:
        return "\n".join(self.report_lines())

    def report_rows(self) -> list[list[object]]:
        rows: list[list[object]] = [[localised("Measurement", "Mesure", "Измерение"),
                                     self.measurement_name],
                                    [tr("text.line"),
                                     f"{self.line[0]} {self.line[1]:.5f} Å"], []]
        headers = [self.table.horizontalHeaderItem(c).text() for c in range(1, 10)]
        rows.append(headers)
        for row in range(self.table.rowCount()):
            rows.append([self.table.item(row, c).text() for c in range(1, 10)])
        rows.append([])
        rows.extend([line] for line in self.report_lines())
        return rows

    def _export(self) -> None:
        if self.result is None:
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, self.export_button.text(), f"{self.measurement_name}_phases.csv",
            "CSV (*.csv)")
        if not path:
            return
        try:
            write_table_csv(Path(path), self.report_rows())
        except OSError as exc:
            QMessageBox.warning(self, self.export_button.text(), str(exc))

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


__all__ = ["PhaseAssignmentDialog", "PhaseInput"]
