"""Least-squares refinement of a phase's cell from the peaks assigned to it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..io.atomic import atomic_output
from ..localization import localised, tr
from ..services.cell_refinement import (
    CONSTRAINED, FIXED, REFINED, UNDETERMINED, CellRefinement, CellRefinementError,
    Observation, format_with_esd, refine_cell, rewrite_cif_cell, two_theta, volume,
)
from ..version import APP_VERSION

CHECK_COLUMN = 0
PARAMETERS = ("a, Å", "b, Å", "c, Å", "α, °", "β, °", "γ, °")


@dataclass(frozen=True)
class RefinementRow:
    number: int
    label: str
    hkl: tuple[int, int, int]
    two_theta: float
    sigma: float | None
    note: str
    checked: bool


@dataclass(frozen=True)
class CellPhaseRequest:
    phase_uid: str
    name: str
    cell: tuple[float, ...]
    setting: Any
    # (peak number, h, k, l) of the reflections used
    transfers: tuple[tuple[int, int, int, int], ...]


def status_text(status: str) -> str:
    return {
        REFINED: localised("refined", "affiné", "уточнён"),
        CONSTRAINED: localised("by symmetry", "par symétrie", "по симметрии"),
        FIXED: localised("fixed by system", "fixé par le système", "задан сингонией"),
        UNDETERMINED: localised("from CIF: not determined by these reflections",
                                "du CIF : non déterminé par ces réflexions",
                                "из CIF: не определяется этими отражениями"),
    }[status]


def warning_text(code: str) -> str:
    return {
        "zero_undetermined": localised(
            "The zero shift cannot be separated from the cell with these reflections; "
            "it was not refined.",
            "Le décalage de zéro ne peut pas être séparé de la maille avec ces réflexions ; "
            "il n’a pas été affiné.",
            "Сдвиг нуля нельзя отделить от параметров ячейки по этим отражениям; он не уточнялся."),
        "zero_correlated": localised(
            "The zero shift is strongly correlated with the cell: both are unreliable.",
            "Le zéro est fortement corrélé à la maille : les deux sont peu fiables.",
            "Сдвиг нуля сильно коррелирует с ячейкой: оба значения ненадёжны."),
        "no_redundancy": localised(
            "As many unknowns as reflections: no uncertainty can be estimated.",
            "Autant d’inconnues que de réflexions : aucune incertitude n’est estimable.",
            "Неизвестных столько же, сколько отражений: погрешности оценить нельзя."),
        "undetermined_parameters": localised(
            "Some parameters keep their CIF values: add reflections of other families to "
            "determine them.",
            "Certains paramètres gardent leur valeur du CIF : ajoutez des réflexions d’autres "
            "familles pour les déterminer.",
            "Часть параметров оставлена из CIF: для их уточнения нужны отражения других семейств."),
    }.get(code, code)


def error_text(code: str) -> str:
    return {
        "no_reflections": localised("No reflections are selected.", "Aucune réflexion choisie.",
                                    "Не выбрано ни одного отражения."),
        "undetermined": localised("These reflections determine no cell parameter.",
                                  "Ces réflexions ne déterminent aucun paramètre.",
                                  "Эти отражения не определяют ни одного параметра ячейки."),
        "failed": localised(
            "The refinement ended at a cell that cannot produce every selected reflection; "
            "no result is given.",
            "L’affinement aboutit à une maille qui ne peut produire toutes les réflexions "
            "choisies ; aucun résultat n’est donné.",
            "Уточнение пришло к ячейке, в которой часть выбранных отражений невозможна; "
            "результат не выдаётся."),
        "not_converged": localised(
            "The refinement did not converge within the evaluation limit; no result is given. "
            "Check the selected reflections and their hkl.",
            "L’affinement n’a pas convergé dans la limite d’évaluations ; aucun résultat n’est "
            "donné. Vérifiez les réflexions choisies et leurs hkl.",
            "Уточнение не сошлось за допустимое число итераций; результат не выдаётся. "
            "Проверьте выбранные отражения и их hkl."),
        "cif_cell_tag": localised("The CIF has no _cell_* value to replace.",
                                  "Le CIF n’a pas de valeur _cell_* à remplacer.",
                                  "В CIF нет значения _cell_* для замены."),
    }.get(code, code)


class CellRefinementDialog(QDialog):
    cell_phase_requested = Signal(object)

    def __init__(self, *, phase_uid: str, phase_name: str, measurement_name: str,
                 initial_cell, rules, setting, rules_from_group: bool,
                 line: tuple[str, float], rows: list[RefinementRow], refine_zero: bool,
                 cif_source: Path | None, import_cif: Callable[[Path], None] | None,
                 parent=None) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.resize(980, 680)
        self.phase_uid = phase_uid
        self.phase_name = phase_name
        self.measurement_name = measurement_name
        self.initial_cell = tuple(float(v) for v in initial_cell)
        self.rules = tuple(rules)
        self.setting = setting
        self.rules_from_group = rules_from_group
        self.line = line
        self.rows = list(rows)
        self.cif_source = cif_source
        self.import_cif = import_cif
        self.refinement: CellRefinement | None = None
        self._valid = True

        layout = QVBoxLayout(self)
        self.header = QLabel()
        self.header.setWordWrap(True)
        layout.addWidget(self.header)
        self.zero_check = QCheckBox()
        self.zero_check.setChecked(refine_zero)
        self.zero_check.toggled.connect(lambda _on: self.refine())
        layout.addWidget(self.zero_check)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(len(self.rows), 8)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._row_toggled)
        splitter.addWidget(self.table)

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        self.cell_table = QTableWidget(6, 5)
        self.cell_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cell_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.cell_table.horizontalHeader().setStretchLastSection(True)
        self.cell_table.setVerticalHeaderLabels(PARAMETERS)
        bottom_layout.addWidget(self.cell_table)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom_layout.addWidget(self.summary)
        splitter.addWidget(bottom)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.create_button = QPushButton()
        self.create_button.setDefault(True)
        self.create_button.clicked.connect(self._request_cell_phase)
        buttons.addWidget(self.create_button)
        self.cif_button = QPushButton()
        self.cif_button.clicked.connect(self.save_cif)
        buttons.addWidget(self.cif_button)
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._fill_rows()
        self.retranslate()
        self.refine()

    # ------------------------------------------------------------------ texts
    def retranslate(self) -> None:
        self.setWindowTitle(localised(
            f"Refine cell — {self.phase_name} — {self.measurement_name}",
            f"Affiner la maille — {self.phase_name} — {self.measurement_name}",
            f"Уточнение ячейки — {self.phase_name} — {self.measurement_name}"))
        name, wavelength = self.line
        group = self.setting.label if self.setting is not None else "?"
        if self.rules_from_group:
            constraints = localised(f"Constraints of space group {group}.",
                                    f"Contraintes du groupe {group}.",
                                    f"Ограничения пространственной группы {group}.")
        else:
            constraints = localised(
                f"Space group {group} gives no constraints; they follow the cell metric.",
                f"Le groupe {group} ne donne pas de contraintes ; elles suivent la métrique.",
                f"Группа {group} не задаёт ограничений; они взяты из метрики ячейки.")
        self.header.setText(localised(
            f"Peak positions ({name}, {wavelength:.5f} Å) are fitted by weighted least squares "
            f"(weights 1/σ² of the peak centres). {constraints} Unique peaks of the phase and "
            "hkl already assigned are used; tick or untick rows to change the set.",
            f"Les positions ({name}, {wavelength:.5f} Å) sont ajustées par moindres carrés "
            f"pondérés (poids 1/σ² des centres). {constraints} Les pics uniques de la phase et "
            "les hkl déjà attribués sont utilisés ; cochez ou décochez des lignes.",
            f"Положения пиков ({name}, {wavelength:.5f} Å) подгоняются взвешенным МНК "
            f"(веса 1/σ² центров). {constraints} Используются однозначные пики фазы и уже "
            "назначенные hkl; набор меняется флажками в строках."))
        self.zero_check.setText(localised("Refine the zero shift with the cell",
                                          "Affiner le décalage de zéro avec la maille",
                                          "Уточнять сдвиг нуля вместе с ячейкой"))
        self.table.setHorizontalHeaderLabels((
            localised("Use", "Utiliser", "Учитывать"),
            localised("Peak", "Pic", "Пик"),
            "hkl",
            localised("2θ meas.", "2θ mes.", "2θ изм."),
            "σ(2θ)",
            localised("2θ CIF", "2θ CIF", "2θ CIF"),
            localised("2θ refined", "2θ affiné", "2θ уточн."),
            localised("Δ2θ after", "Δ2θ après", "Δ2θ после"),
        ))
        self.cell_table.setHorizontalHeaderLabels((
            localised("CIF", "CIF", "CIF"),
            localised("Refined", "Affiné", "Уточнено"),
            "σ",
            localised("Change, %", "Variation, %", "Изменение, %"),
            localised("Status", "Statut", "Состояние"),
        ))
        self.create_button.setText(localised("Create Cell Phase…", "Créer une Cell Phase…",
                                             "Создать Cell Phase…"))
        self.create_button.setToolTip(localised(
            "A phase without atoms with the refined cell; the hkl of the used peaks move to it.",
            "Phase sans atomes avec la maille affinée ; les hkl des pics utilisés y sont transférés.",
            "Фаза без атомов с уточнённой ячейкой; hkl использованных пиков переносятся на неё."))
        self.cif_button.setText(localised("Save CIF with refined cell…",
                                          "Enregistrer le CIF avec la maille affinée…",
                                          "Сохранить CIF с уточнённой ячейкой…"))
        self.cif_button.setToolTip(localised(
            "Copy of the source CIF with new _cell_* values. Atomic coordinates are not "
            "refined: intensities are approximate.",
            "Copie du CIF source avec de nouvelles valeurs _cell_*. Les coordonnées "
            "atomiques ne sont pas affinées : intensités approximatives.",
            "Копия исходного CIF с новыми _cell_*. Координаты атомов не уточняются: "
            "интенсивности приблизительны.")
            if self.cif_source is not None else localised(
                "Available for phases loaded from a CIF file.",
                "Disponible pour les phases chargées depuis un CIF.",
                "Доступно для фаз, загруженных из CIF-файла."))
        self.close_button.setText(tr("text.close"))
        self._show_result()

    # ------------------------------------------------------------------ table
    def _fill_rows(self) -> None:
        self.table.blockSignals(True)
        wavelength = self.line[1]
        for row, data in enumerate(self.rows):
            h, k, l = data.hkl
            calc = two_theta(self.initial_cell, data.hkl, wavelength)
            values = ("", data.label, f"({h} {k} {l})", f"{data.two_theta:.4f}",
                      "" if data.sigma is None else f"{data.sigma:.4f}",
                      "" if not math.isfinite(calc) else f"{calc:.4f}", "", "")
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if column == CHECK_COLUMN:
                    cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                                  | Qt.ItemFlag.ItemIsUserCheckable)
                    cell.setCheckState(Qt.CheckState.Checked if data.checked
                                       else Qt.CheckState.Unchecked)
                if column == 1 and data.note:
                    cell.setToolTip(data.note)
                self.table.setItem(row, column, cell)
        self.table.blockSignals(False)

    def _checked(self, row: int) -> bool:
        return self.table.item(row, CHECK_COLUMN).checkState() == Qt.CheckState.Checked

    def _row_toggled(self, item: QTableWidgetItem) -> None:
        if item.column() != CHECK_COLUMN:
            return
        row = item.row()
        if self._checked(row):
            # One hkl per peak: a peak cannot be two reflections at once.
            self.table.blockSignals(True)
            for other, data in enumerate(self.rows):
                if other != row and data.number == self.rows[row].number:
                    self.table.item(other, CHECK_COLUMN).setCheckState(Qt.CheckState.Unchecked)
            self.table.blockSignals(False)
        self.refine()

    def set_checked(self, row: int, checked: bool) -> None:
        self.table.item(row, CHECK_COLUMN).setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def used_rows(self) -> list[RefinementRow]:
        return [data for row, data in enumerate(self.rows) if self._checked(row)]

    # ------------------------------------------------------------- refinement
    def refine(self) -> None:
        observations = [Observation(r.number, r.hkl, r.two_theta, r.sigma) for r in self.used_rows()]
        try:
            self.refinement = refine_cell(self.initial_cell, self.rules, observations, self.line[1],
                                          refine_zero=self.zero_check.isChecked())
            self.status.setText("")
        except CellRefinementError as exc:
            self.refinement = None
            self.status.setText(error_text(exc.code))
        self._show_result()

    def _show_result(self) -> None:
        result = self.refinement
        by_number = {}
        if result is not None:
            for observation, calc, residual in zip(result.observations, result.calculated,
                                                   result.residuals):
                by_number[(observation.number, observation.hkl)] = (calc, residual)
        self.table.blockSignals(True)
        for row, data in enumerate(self.rows):
            calc, residual = by_number.get((data.number, data.hkl), (None, None))
            if calc is None and result is not None and self.rows:
                value = two_theta(result.cell, data.hkl, self.line[1])
                calc = value if math.isfinite(value) else None
                residual = None if calc is None else data.two_theta - calc - result.zero
            self.table.item(row, 6).setText("" if calc is None else f"{calc:.4f}")
            self.table.item(row, 7).setText("" if residual is None else f"{residual:+.4f}")
        self.table.blockSignals(False)

        for index in range(6):
            values = [f"{self.initial_cell[index]:.6f}", "", "", "", ""]
            if result is not None:
                esd = result.esd[index]
                values[1] = format_with_esd(result.cell[index], esd)
                values[2] = "" if esd is None else f"{esd:.6f}"
                if result.status[index] in {REFINED, CONSTRAINED}:
                    values[3] = f"{result.change_percent(index):+.4f}"
                values[4] = status_text(result.status[index])
            for column, value in enumerate(values):
                self.cell_table.setItem(index, column, QTableWidgetItem(value))
        self.summary.setText(self.summary_text())
        self._update_buttons()

    def summary_text(self) -> str:
        result = self.refinement
        if result is None:
            return ""
        initial_volume = volume(self.initial_cell)
        change = 100.0 * (result.volume - initial_volume) / initial_volume
        lines = [localised(
            f"Volume {format_with_esd(result.volume, result.volume_esd, decimals=4)} Å³ "
            f"(CIF {initial_volume:.4f} Å³, {change:+.3f} %).",
            f"Volume {format_with_esd(result.volume, result.volume_esd, decimals=4)} Å³ "
            f"(CIF {initial_volume:.4f} Å³, {change:+.3f} %).",
            f"Объём {format_with_esd(result.volume, result.volume_esd, decimals=4)} Å³ "
            f"(CIF {initial_volume:.4f} Å³, {change:+.3f} %).")]
        if result.zero_refined:
            lines.append(localised(
                f"Zero shift {format_with_esd(result.zero, result.zero_esd)} °2θ "
                "(subtracted from the measured positions).",
                f"Décalage de zéro {format_with_esd(result.zero, result.zero_esd)} °2θ "
                "(soustrait des positions mesurées).",
                f"Сдвиг нуля {format_with_esd(result.zero, result.zero_esd)} °2θ "
                "(вычтен из измеренных положений)."))
        reduced = result.reduced_chi2
        lines.append(localised(
            f"{len(result.observations)} reflections, {result.dof} degrees of freedom"
            + ("" if reduced is None else f", χ²/ν = {reduced:.3g}") + ".",
            f"{len(result.observations)} réflexions, {result.dof} degrés de liberté"
            + ("" if reduced is None else f", χ²/ν = {reduced:.3g}") + ".",
            f"Отражений {len(result.observations)}, степеней свободы {result.dof}"
            + ("" if reduced is None else f", χ²/ν = {reduced:.3g}") + "."))
        if reduced is not None and reduced > 1:
            lines.append(localised(
                "σ are scaled by √(χ²/ν): the scatter is larger than the peak-centre errors.",
                "Les σ sont multipliés par √(χ²/ν) : la dispersion dépasse les erreurs des centres.",
                "σ умножены на √(χ²/ν): разброс больше погрешностей центров пиков."))
        lines.extend(warning_text(code) for code in result.warnings)
        return "\n".join(lines)

    def _update_buttons(self) -> None:
        ready = self.refinement is not None and self._valid
        self.create_button.setEnabled(ready)
        self.cif_button.setEnabled(ready and self.cif_source is not None)

    def invalidate(self) -> None:
        self._valid = False
        self.status.setText(localised(
            "The peaks or phases changed. Close this window and open it again.",
            "Les pics ou les phases ont changé. Fermez cette fenêtre et rouvrez-la.",
            "Пики или фазы изменились. Закройте это окно и откройте его заново."))
        self._update_buttons()

    # ---------------------------------------------------------------- results
    def suggested_name(self) -> str:
        return localised(f"{self.phase_name} (refined)", f"{self.phase_name} (affinée)",
                         f"{self.phase_name} (уточн.)")

    def cell_phase_request(self) -> CellPhaseRequest | None:
        result = self.refinement
        if result is None:
            return None
        used = {(o.number, o.hkl) for o in result.observations}
        transfers = tuple((r.number, *r.hkl) for r in self.used_rows() if (r.number, r.hkl) in used)
        return CellPhaseRequest(self.phase_uid, self.suggested_name(), tuple(result.cell),
                                self.setting, transfers)

    def _request_cell_phase(self) -> None:
        request = self.cell_phase_request()
        if request is not None and self._valid:
            self.cell_phase_requested.emit(request)

    def cif_text(self) -> str:
        result = self.refinement
        text = self.cif_source.read_text(encoding="utf-8-sig", errors="replace")
        zero = ""
        if result.zero_refined:
            zero = f"\nZero shift {format_with_esd(result.zero, result.zero_esd)} deg 2theta"
        comment = (
            f"Cell refined by XRD Combine {APP_VERSION} on {date.today().isoformat()}\n"
            f"from {len(result.observations)} peak positions of '{self.measurement_name}' "
            f"({self.line[0]}, {self.line[1]:.5f} A){zero}\n"
            f"Source: {self.cif_source.name}\n"
            "Atomic coordinates, occupancies and displacement parameters are NOT refined:\n"
            "they are copied from the source and may not match the distorted cell."
        )
        return rewrite_cif_cell(text, result, comment)

    def save_cif(self) -> None:
        if self.refinement is None or self.cif_source is None or not self._valid:
            return
        title = self.cif_button.text()
        answer = QMessageBox.warning(
            self, title, localised(
                "Only the cell parameters change. Atomic positions, occupancies and B are "
                "copied from the source CIF: in a distorted lattice the real positions, and "
                "even the symmetry, may differ, so the calculated intensities of this phase "
                "are approximate.",
                "Seuls les paramètres de maille changent. Positions, occupations et B sont "
                "copiés du CIF source : dans un réseau déformé, les positions réelles et même "
                "la symétrie peuvent différer ; les intensités calculées sont approximatives.",
                "Меняются только параметры ячейки. Координаты атомов, заселённости и B "
                "копируются из исходного CIF: при искажении решётки реальные положения и даже "
                "симметрия могут отличаться, поэтому расчётные интенсивности этой фазы "
                "приблизительны."),
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Ok:
            return
        try:
            text = self.cif_text()
        except (OSError, CellRefinementError) as exc:
            message = error_text(exc.code) if isinstance(exc, CellRefinementError) else str(exc)
            QMessageBox.warning(self, title, message)
            return
        suggested = self.cif_source.with_name(f"{self.cif_source.stem}_refined.cif")
        path, _filter = QFileDialog.getSaveFileName(self, title, str(suggested), "CIF (*.cif)")
        if not path:
            return
        try:
            with atomic_output(Path(path)) as temporary:
                Path(temporary).write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            QMessageBox.warning(self, title, str(exc))
            return
        if self.import_cif is not None and QMessageBox.question(
                self, title, localised("CIF saved. Load it into the project?",
                                       "CIF enregistré. Le charger dans le projet ?",
                                       "CIF сохранён. Загрузить его в проект?"),
        ) == QMessageBox.StandardButton.Yes:
            self.import_cif(Path(path))


__all__ = ["CellPhaseRequest", "CellRefinementDialog", "RefinementRow"]
