"""Peak table, indexing and background refinement jobs (Do Fit)."""

from __future__ import annotations

from pathlib import Path
from threading import Event
import numpy as np
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QMessageBox
from ...localization import localised
from ...models.data_errors import XRDDataError
from ...models.project import CELL_PHASE, CIF, VIEWER
from ...models.radiation import PRESETS
from ...models.viewer import PlotItem, axis_key, is_two_theta, two_theta_to_d
from ...services.analysis import (
    AnalysisFitError,
    FitProgress,
    commit_fit,
    find_companion_pairs,
    prepare_refit,
)
from ...services.cell_refinement import constraint_rules, setting_for_expressions, system_for_rules
from ...services.phase_assignment import (
    MeasuredPeak, axis_kind, phase_name_from_cif, to_two_theta, width_to_two_theta,
)
from ...models.analysis import LineSettings
from ...services.scan_axes import assign_measurement_axis
from ...services.spectral_lines import Companion
from ..peak_table import CompanionReviewDialog, PeakTableDialog
from .workers import _AnalysisTask, _RunningAnalysis


class ViewerAnalysisMixin:
    """Peak table, indexing and background refinement jobs (Do Fit).

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def open_peak_table(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        if item is None or item.scan is None:
            return
        if uid not in self._peak_table_dialogs:
            dialog = PeakTableDialog(uid, self)
            dialog.index_requested.connect(lambda scan_uid=uid: self.open_indexing(scan_uid))
            dialog.assign_phases_requested.connect(
                lambda scan_uid=uid: self.open_phase_assignment(scan_uid))
            dialog.remove_requested.connect(
                lambda number, scan_uid=uid: self._remove_session_peak(number, scan_uid)
            )
            dialog.clear_requested.connect(
                lambda scan_uid=uid: self._clear_session_peaks(scan_uid)
            )
            dialog.add_requested.connect(
                lambda scan_uid=uid: self._activate_peak_search_for(scan_uid)
            )
            dialog.draw_requested.connect(
                lambda scan_uid=uid: self._activate_drawn_peak_for(scan_uid)
            )
            dialog.redraw_requested.connect(
                lambda number, scan_uid=uid: self._activate_redraw_for(scan_uid, number)
            )
            dialog.fit_requested.connect(
                lambda scan_uid=uid: self._do_peak_fit(scan_uid)
            )
            dialog.sum_visible_changed.connect(
                lambda visible, scan_uid=uid: self._set_peak_sum_visible(scan_uid, visible)
            )
            dialog.fill_changed.connect(
                lambda number, filled, scan_uid=uid:
                    self._set_peak_fill(scan_uid, number, filled))
            dialog.symmetric_changed.connect(
                lambda number, symmetric, scan_uid=uid:
                    self._set_symmetric_only(scan_uid, number, symmetric))
            dialog.assign_hkl_requested.connect(
                lambda number, phase_uid, h, k, l, scan_uid=uid:
                    self._assign_peak_hkl(scan_uid, number, phase_uid, h, k, l))
            dialog.clear_hkl_requested.connect(
                lambda number, scan_uid=uid: self._clear_peak_hkl(scan_uid, number))
            dialog.find_alpha2_requested.connect(
                lambda scan_uid=uid: self._find_companions(scan_uid, "ka2")
            )
            dialog.find_beta_requested.connect(
                lambda scan_uid=uid: self._find_companions(scan_uid, "kb")
            )
            self._peak_table_dialogs[uid] = dialog
        self._peak_table_dialog = self._peak_table_dialogs[uid]
        self._refresh_peak_table()
        self._peak_table_dialog.show()
        self._peak_table_dialog.raise_()
        self._peak_table_dialog.activateWindow()

    def close_indexing(self) -> None:
        """Close the indexing and phase assignment windows of this page."""
        dialogs, self._indexing_dialogs = self._indexing_dialogs, {}
        phases, self._phase_assignment_dialogs = self._phase_assignment_dialogs, {}
        cells, self._cell_refinement_dialogs = self._cell_refinement_dialogs, {}
        for dialog in (*dialogs.values(), *phases.values(), *cells.values()):
            dialog.close()

    def _indexing_signature(self, uid):
        item = self.items.get(uid)
        document = self.store.documents.get(uid)
        if item is None or item.scan is None or document is None:
            return None
        peaks = tuple((p.number, p.axis_name, p.source_center, p.source_height, p.kind)
                      for p in self.analysis.peaks if p.scan_uid == uid)
        correction = (item.x_scale, item.x_shift, item.y_factor, id(item.scan))
        return id(document.payload), item.scan.axis_name, peaks, correction

    def _correction_state(self, item: PlotItem) -> tuple[str, bool]:
        """Text describing applied and previewed corrections, and whether a preview exists."""
        if item is None or item.scan is None:
            return "", False
        applied = len(item.scan.metadata.get("processing_steps", []) or [])
        pending = (item.x_shift != 0 or item.x_scale != 1
                   or item.y_shift != 0 or item.y_factor != 1)
        parts = []
        if applied:
            parts.append(localised(f"Correction applied to the data ({applied} step(s))",
                                   f"Correction appliquée aux données ({applied} étape(s))",
                                   f"Коррекция применена к данным (шагов: {applied})"))
        if pending:
            terms = []
            if item.x_shift != 0 or item.x_scale != 1:
                terms.append(f"X × {item.x_scale:.6g} {item.x_shift:+.5g}")
            if item.y_shift != 0 or item.y_factor != 1:
                terms.append(f"Y × {item.y_factor:.6g} {item.y_shift:+.5g}")
            detail = "; ".join(terms)
            parts.append(localised(
                f"Correction preview, not applied: {detail}. Positions are shown corrected.",
                f"Aperçu de correction non appliqué : {detail}. Positions affichées corrigées.",
                f"Предпросмотр коррекции, не применён: {detail}. Положения показаны с коррекцией."))
        if not parts:
            parts.append(localised("No correction", "Aucune correction", "Коррекции нет"))
        return ". ".join(parts), pending

    def open_indexing(self, uid: str) -> None:
        item = self.items.get(uid)
        if item is None or item.scan is None:
            return
        if uid in self._indexing_dialogs:
            dialog = self._indexing_dialogs[uid]
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            return
        from ...indexing.models import Peak
        from ..indexing_dialog import IndexingDialog
        coordinate = axis_key(item.scan.axis_name)
        if is_two_theta(item.scan.axis_name):
            input_kind = "two_theta"
        elif coordinate in {"d", "dspacing"}:
            input_kind = "d"
        else:
            QMessageBox.warning(self, localised("Index cell", "Indexer la maille", "Индексация"),
                localised("Indexing requires a 2theta or d-spacing axis.",
                          "L’indexation nécessite un axe 2theta ou d.",
                          "Для индексации нужна ось 2theta или межплоскостных расстояний."))
            return
        # Index exactly what the peak table shows: centres and heights including
        # any correction preview (applied corrections are already in the data).
        # The display mode (2θ or d) is only a presentation and is not applied.
        scan_peaks = [p for p in self.analysis.peaks if p.scan_uid == uid
                      and p.axis_name == item.scan.axis_name]
        primary = [p for p in scan_peaks if p.kind == "primary"]
        peaks = [Peak(p.source_center * item.x_scale + item.x_shift,
                      p.source_height * item.y_factor, peak_id=p.number, label=str(p.number))
                 for p in primary]
        # Standard errors of the fitted centres (Do Fit), in the indexed coordinate.
        fit_errors = {p.number: float(p.errors["center"]) * abs(item.x_scale)
                      for p in primary if p.errors.get("center") is not None}
        parents = {p.parent_number for p in scan_peaks if p.kind == "ka2"}
        ka2_companions = sum(1 for p in primary if p.number in parents)
        radiation = self.radiation_settings.lines()
        correction_text, correction_pending = self._correction_state(item)
        dialog = IndexingDialog(peaks, measurement_name=item.name, input_kind=input_kind,
                                wavelength=radiation[0][1], source_signature=self._indexing_signature(uid),
                                correction=(correction_text, correction_pending),
                                radiation_lines=radiation, fit_errors=fit_errors,
                                ka2_companions=ka2_companions, timings=self._timings, parent=self)
        dialog.create_phase_requested.connect(
            lambda candidate, result, scan_uid=uid: self._create_indexed_phase(scan_uid, candidate, result))
        dialog.finished.connect(lambda _result, scan_uid=uid: self._indexing_dialogs.pop(scan_uid, None))
        self._indexing_dialogs[uid] = dialog
        dialog.show()

    def _create_indexed_phase(self, uid, candidate, result) -> None:
        indexing = self._indexing_dialogs.get(uid)
        if indexing is None or indexing.source_signature != self._indexing_signature(uid):
            if indexing is not None:
                indexing.invalidate()
            return
        from ..project_panel import CellPhaseDialog
        dialog = CellPhaseDialog(self, initial_cell=candidate.cell.as_tuple(),
                                 initial_system=candidate.crystal_system,
                                 initial_centring=candidate.centring,
                                 initial_name=f"{self.items[uid].name} — {result.method_name} #{candidate.rank}")
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_document is None:
            return
        if indexing.source_signature != self._indexing_signature(uid):
            indexing.invalidate()
            return
        phase = self.store.add_cell_phase(dialog.result_document)
        self.store.assign(phase.uid, VIEWER, True)
        if np.allclose(dialog.result_document.cell, candidate.cell.as_tuple(), rtol=1e-7, atol=1e-6):
            assignments = {line.peak_id: (phase.uid, line.h, line.k, line.l)
                           for line in candidate.indexed_lines}
            with self.analysis.batch():
                for number, assignment in assignments.items():
                    self.analysis.assign_hkl(uid, number, assignment)
        else:
            indexing.status.setText(localised(
                "Cell phase created. Cell parameters changed; hkl assignments were not transferred.",
                "Phase créée. La maille a changé ; les indices hkl n’ont pas été transférés.",
                "Cell Phase создана. Параметры ячейки изменены: назначения hkl не перенесены."))

    def _activate_peak_search_for(self, uid: str) -> None:
        if uid not in self.items:
            return
        self.select_uid(uid)
        self.activate_peak_search()

    def _activate_drawn_peak_for(self, uid: str) -> None:
        if uid not in self.items:
            return
        self.select_uid(uid)
        self.activate_drawn_peak()

    def _activate_redraw_for(self, uid: str, number: int) -> None:
        """Draw an existing peak again; it keeps its number and annotations."""
        peak = self.analysis.peak(number, uid)
        if uid not in self.items or peak is None or self._refuse_while_fitting(uid):
            return
        self.select_uid(uid)
        self.activate_drawn_peak()
        if self._fit_uid == uid and self._manual_peak_active:
            self._redraw_number = number
            self.status.setText(localised(
                f"Redraw peak {number}: click its top, drag to the background level "
                "and half-width, then release.",
                f"Redessiner le pic {number} : cliquez sur le sommet, glissez jusqu'au fond "
                "et à la demi-largeur, puis relâchez.",
                f"Перерисовка пика №{number}: нажмите на вершину и проведите к уровню фона "
                "на расстояние полуширины.",
            ))

    def _companion_lines(self) -> tuple[float, float, float | None] | None:
        """Use the element's known doublet even when only Kα1 is selected."""

        key = self.radiation_settings.profile_key
        if key.startswith("cu_"):
            lines = next(preset.lines for preset in PRESETS if preset.key == "cu_ka12_kb")
            return lines[0][1], lines[1][1], lines[2][1]
        if key.startswith("co_"):
            lines = next(preset.lines for preset in PRESETS if preset.key == "co_ka12")
            return lines[0][1], lines[1][1], None
        return None

    # ------------------------------------------------------ spectral lines

    def _fit_companion(self, item: PlotItem | None) -> Companion | None:
        """The Kα2 line Do Fit and peak search add to every peak, if enabled."""
        lines = self._companion_lines()
        if item is None or item.scan is None or lines is None or not is_two_theta(item.scan.axis_name):
            return None
        settings = self.analysis.line_settings_for(item.uid, item.scan.axis_name)
        if not settings.alpha2:
            return None
        return Companion(lines[1] / lines[0], settings.alpha2_ratio)

    def _beta_ratio(self, item: PlotItem | None) -> float | None:
        lines = self._companion_lines()
        if (item is None or item.scan is None or lines is None or lines[2] is None
                or not is_two_theta(item.scan.axis_name)):
            return None
        settings = self.analysis.line_settings_for(item.uid, item.scan.axis_name)
        return lines[2] / lines[0] if settings.beta else None

    def _line_settings_changed(self, *_args) -> None:
        if self._refreshing_lines:
            return
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        self.analysis.set_line_settings(item.uid, item.scan.axis_name, LineSettings(
            self.alpha2_check.isChecked(), self.alpha2_ratio_spin.value(),
            self.beta_check.isChecked()))
        self._update_line_controls()

    def _update_line_controls(self) -> None:
        if not hasattr(self, "alpha2_check"):
            return
        item = self._selected_item()
        lines = self._companion_lines()
        scan = item.scan if item is not None else None
        settings = (self.analysis.line_settings_for(item.uid, scan.axis_name)
                    if scan is not None else LineSettings())
        idle = item is None or item.uid not in self._analysis_jobs
        usable = scan is not None and lines is not None and is_two_theta(scan.axis_name) and idle
        self._refreshing_lines = True
        try:
            self.alpha2_check.setChecked(settings.alpha2)
            self.alpha2_ratio_spin.setValue(settings.alpha2_ratio)
            self.beta_check.setChecked(settings.beta)
        finally:
            self._refreshing_lines = False
        self.alpha2_check.setEnabled(usable)
        self.alpha2_ratio_spin.setEnabled(usable and settings.alpha2)
        self.alpha2_ratio_label.setEnabled(usable and settings.alpha2)
        self.beta_check.setEnabled(usable and lines[2] is not None)
        if scan is not None and not is_two_theta(scan.axis_name):
            reason = localised(
                "Spectral lines are modelled on a 2θ axis only.",
                "Les raies spectrales ne sont modélisées que sur un axe 2θ.",
                "Спектральные линии учитываются только на оси 2θ.")
        elif lines is None:
            reason = localised(
                "The selected radiation has no known Kα2 or Kβ line.",
                "Le rayonnement choisi n'a pas de raie Kα2 ou Kβ connue.",
                "Для выбранного излучения линии Kα2 и Kβ неизвестны.")
        else:
            reason = ""
        self.alpha2_check.setToolTip(reason or localised(
            "Fit every peak as a Kα1 + Kα2 doublet: Kα2 has the same widths, its position "
            "follows from the wavelengths and its area is the ratio times the Kα1 area. "
            "Used by peak search and Do Fit; Do Fit adds or updates the Kα2 rows.",
            "Ajuster chaque pic comme un doublet Kα1 + Kα2 : Kα2 a les mêmes largeurs, sa "
            "position découle des longueurs d'onde et son aire vaut le rapport fois l'aire Kα1. "
            "Utilisé par la recherche de pics et Do Fit ; Do Fit ajoute ou met à jour les lignes Kα2.",
            "Подгонять каждый пик как дублет Kα1 + Kα2: ширины Kα2 те же, положение следует "
            "из длин волн, площадь равна доле от площади Kα1. Используется поиском пиков и "
            "Do Fit; Do Fit добавляет или обновляет строки Kα2."))
        self.alpha2_ratio_spin.setToolTip(localised(
            "Kα2/Kα1 area ratio (0.5 for most anodes without a monochromator).",
            "Rapport d'aires Kα2/Kα1 (0,5 pour la plupart des anodes sans monochromateur).",
            "Отношение площадей Kα2/Kα1 (0,5 для большинства анодов без монохроматора)."))
        self.beta_check.setToolTip(reason or (localised(
            "Mark found peaks at the Kβ position of a stronger peak. They stay ordinary "
            "peaks: the Kβ intensity depends on the filter or monochromator.",
            "Signaler les pics trouvés à la position Kβ d'un pic plus fort. Ils restent des "
            "pics ordinaires : l'intensité Kβ dépend du filtre ou du monochromateur.",
            "Отмечать найденные пики в положении Kβ более сильного пика. Они остаются "
            "обычными пиками: интенсивность Kβ зависит от фильтра или монохроматора.")
            if lines is None or lines[2] is not None else localised(
            "This anode has no tabulated Kβ line.", "Cette anode n'a pas de raie Kβ tabulée.",
            "Для этого анода линия Kβ не задана.")))

    # ------------------------------------------------------ XY abscissa

    def _assign_axis_requested(self, axis_name: str) -> None:
        item = self._selected_item()
        if item is None or item.scan is None:
            return
        scan = item.scan
        moves = (axis_name not in {"Theta", "d"}
                 and scan.metadata.get("text_column_axis", scan.axis_name) == scan.axis_name)
        if not moves and self.analysis.peaks_for(item.uid, scan.axis_name):
            answer = QMessageBox.question(self, localised("Assign axis", "Attribuer l'axe", "Назначить ось"),
                localised("The coordinates change: the peaks and background found on this axis "
                          "will be removed. Continue?",
                          "Les coordonnées changent : les pics et le fond trouvés sur cet axe "
                          "seront supprimés. Continuer ?",
                          "Координаты изменятся: пики и фон, найденные на этой оси, будут "
                          "удалены. Продолжить?"))
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.assign_axis(item.uid, axis_name)

    def assign_axis(self, uid: str, axis_name: str) -> None:
        """Give an XY measurement its abscissa (2θ, θ, ω, φ, χ or d)."""
        item = self.items.get(uid)
        if item is None or item.scan is None or self._refuse_while_fitting(uid):
            return
        self._close_full_peak_review()
        self._cancel_peak_fit()
        try:
            assign_measurement_axis(self.analysis, uid, item.scan, axis_name,
                                    wavelength=self._primary_wavelength())
        except XRDDataError as exc:
            message = {
                "scan_d_needs_wavelength": localised(
                    "Choose a radiation first: d is converted to 2θ with its wavelength.",
                    "Choisissez d'abord un rayonnement : d est converti en 2θ avec sa longueur d'onde.",
                    "Сначала выберите излучение: d пересчитывается в 2θ по его длине волны."),
                "scan_d_out_of_range": localised(
                    "Some d values are below half the wavelength and cannot be converted to 2θ.",
                    "Certaines valeurs de d sont inférieures à la moitié de la longueur d'onde "
                    "et ne peuvent pas être converties en 2θ.",
                    "Некоторые значения d меньше половины длины волны и не переводятся в 2θ."),
            }.get(exc.code, localised("Only two-column text files can be given an axis.",
                                      "Seuls les fichiers texte à deux colonnes peuvent recevoir un axe.",
                                      "Ось можно назначить только двухколоночному текстовому файлу."))
            QMessageBox.warning(self, localised("Assign axis", "Attribuer l'axe", "Назначить ось"),
                                message)
            return
        if self.viewer_state.plot.x_display_mode == "d" and not is_two_theta(item.scan.axis_name):
            self.viewer_state.plot.x_display_mode = "angle"
            self.x_display_combo.blockSignals(True)
            self.x_display_combo.setCurrentIndex(self.x_display_combo.findData("angle"))
            self.x_display_combo.blockSignals(False)
        self._selected_point = None
        self._row_cache.clear()
        self._populate_axis_combo()
        self._update_buttons()
        self._load_processing_controls(item)
        self._update_background_controls()
        self._update_phase_controls()
        self._draw(preserve_view=False)

    def _find_companions(self, scan_uid: str, kind: str) -> None:
        """Match existing table rows by the radiation's expected 2θ ratio."""

        item = self.items.get(scan_uid)
        lines = self._companion_lines()
        if (item is None or item.scan is None or lines is None
                or not is_two_theta(item.scan.axis_name)
                or (kind == "kb" and lines[2] is None)):
            return
        wavelength = lines[1] if kind == "ka2" else lines[2]
        proposals = find_companion_pairs(
            self.analysis.peaks_for(scan_uid, item.scan.axis_name), kind,
            primary_wavelength=lines[0], wavelength=wavelength,
            x_scale=item.x_scale, x_shift=item.x_shift,
        )
        if not proposals:
            label = "Kα2" if kind == "ka2" else "Kβ"
            QMessageBox.information(self, localised("Peak search", "Recherche de pics", "Поиск пиков"),
                                    localised(f"No matching {label} peaks in this table.",
                                              f"Aucun pic {label} correspondant dans ce tableau.",
                                              f"В этой таблице нет пиков, совпадающих с {label}."))
            return
        dialog = CompanionReviewDialog(kind, proposals, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = {proposals[index].existing_number: proposals[index].parent_number
                  for index in dialog.chosen_indices()}
        if not chosen:
            return
        self.analysis.classify_companions(scan_uid, kind, chosen)

    def _refresh_peak_table(self) -> None:
        for uid, dialog in self._indexing_dialogs.items():
            if dialog.source_signature != self._indexing_signature(uid):
                dialog.invalidate()
        for uid, dialog in self._phase_assignment_dialogs.items():
            if dialog.source_signature != self._phase_assignment_signature(uid):
                dialog.invalidate()
            else:
                dialog.set_existing(self._existing_hkl(uid))
        for uid, dialog in self._cell_refinement_dialogs.items():
            if dialog.source_signature != self._phase_assignment_signature(uid):
                dialog.invalidate()
        selected = self._selected_item()
        self.peak_do_fit_button.setEnabled(bool(
            selected is not None and selected.scan is not None
            and selected.uid not in self._analysis_jobs
            and any(p.scan_uid == selected.uid and p.axis_name == selected.scan.axis_name
                    for p in self.analysis.peaks)))
        lines = self._companion_lines()
        for uid, dialog in self._peak_table_dialogs.items():
            item = self.items.get(uid)
            if item is not None and item.scan is not None:
                dialog.set_sum_visible(self.items[uid].show_peak_sum)
                dialog.set_correction(*self._correction_state(item))
                dialog.refresh(
                    self.analysis.peaks, item,
                    wavelength=self.viewer_state.plot.display_wavelength,
                    display_mode=self.viewer_state.plot.x_display_mode,
                    copper=lines is not None and lines[2] is not None
                           and is_two_theta(item.scan.axis_name),
                    alpha2_available=lines is not None
                           and is_two_theta(item.scan.axis_name),
                    phases=[(phase.uid, phase.name) for phase in self.store.documents.values()
                            if phase.kind in {CIF, CELL_PHASE}],
                )

    def _set_peak_sum_visible(self, uid: str, visible: bool) -> None:
        self.items[uid].show_peak_sum = bool(visible)
        self._draw(preserve_view=True)

    def _do_peak_fit(self, uid: str) -> None:
        """Refine every peak of the measurement together with its background."""
        self._refit_session_peaks(uid, show_error=True)

    def _do_selected_peak_fit(self) -> None:
        uid = self._selected_uid()
        if uid is not None:
            self._do_peak_fit(uid)

    def _analysis_error(self, exc: AnalysisFitError) -> str:
        messages = {
            "fit_limit": localised(
                "The refinement did not converge. The previous results are kept.",
                "L'ajustement n'a pas convergé. Les résultats précédents sont conservés.",
                "Подгонка не сошлась. Прежние результаты сохранены.",
            ),
            "fit_failed": localised(
                "The refinement failed. The previous results are kept.",
                "L'ajustement a échoué. Les résultats précédents sont conservés.",
                "Подгонка не удалась. Прежние результаты сохранены.",
            ),
            "no_peaks": localised(
                "There are no peaks to refine.", "Aucun pic à ajuster.", "Нет пиков для уточнения.",
            ),
        }
        text = messages.get(exc.code, str(exc))
        return f"{text}\n\n{exc.detail}" if exc.detail else text

    def analysis_running(self, uid: str | None = None) -> bool:
        return bool(self._analysis_jobs) if uid is None else uid in self._analysis_jobs

    def _refuse_while_fitting(self, uid: str | None) -> bool:
        """True (and a status message) when ``uid`` is being refined."""
        if uid is not None and uid in self._analysis_jobs:
            self.status.setText(localised(
                "This measurement is being refined; wait or cancel first.",
                "Cette mesure est en cours d'ajustement ; attendez ou annulez d'abord.",
                "Это измерение сейчас уточняется; дождитесь окончания или отмените.",
            ))
            return True
        return False

    def _start_analysis(self, item: PlotItem, title: str, prepare, success_text: str, *,
                        operation: str) -> bool:
        """Snapshot the inputs here, refine in a worker, commit on completion."""
        if item is None or item.scan is None or self._refuse_while_fitting(item.uid):
            return False
        try:
            job = prepare()
        except AnalysisFitError as exc:
            QMessageBox.warning(self, title, self._analysis_error(exc))
            return False
        except (ValueError, XRDDataError) as exc:
            QMessageBox.warning(self, title, self._peak_fit_error(exc))
            return False
        if self._full_peak_review is not None and self._full_peak_review.uid == item.uid:
            self._close_full_peak_review()
        self._analysis_token += 1
        initial = FitProgress(0, "prepare") if operation == "fit.do_fit" else None
        self._fit_done_timer.stop()
        running = _RunningAnalysis(self._analysis_token, Event(), title, item.scan, success_text,
                                   initial)
        self._analysis_jobs[item.uid] = running
        task = _AnalysisTask(running.token, job, running.cancel_event, self._timings, operation)
        task.signals.progress.connect(self._analysis_progress)
        task.signals.finished.connect(self._analysis_finished)
        self._analysis_thread_pool.start(task)
        self._analysis_state_changed()
        return True

    def _analysis_progress(self, token: int, progress: FitProgress) -> None:
        for running in self._analysis_jobs.values():
            if running.token == token and not running.cancel_event.is_set():
                running.progress = progress
                self._refresh_analysis_status()
                return

    def _analysis_finished(self, token, outcome, error) -> None:
        uid = next((key for key, job in self._analysis_jobs.items() if job.token == token), None)
        if uid is None:
            return  # cancelled while closing or replaced
        running = self._analysis_jobs.pop(uid)
        self._analysis_state_changed()
        item = self.items.get(uid)
        # Cancel may be pressed after the worker finished but before this
        # handler ran: the request still wins and nothing is applied.
        if running.cancel_event.is_set() or (
                isinstance(error, AnalysisFitError) and error.code == "cancelled"):
            self.status.setText(localised("Refinement cancelled.", "Ajustement annulé.",
                                          "Подгонка отменена."))
            return
        if error is not None:
            message = (self._analysis_error(error) if isinstance(error, AnalysisFitError)
                       else self._peak_fit_error(error))
            QMessageBox.warning(self, running.title, message)
            return
        if item is None or item.scan is not running.scan:
            self._report_stale()
            return
        try:
            commit_fit(self.analysis, outcome)
        except AnalysisFitError as exc:
            if exc.code == "stale":
                self._report_stale()
                return
            QMessageBox.warning(self, running.title, self._analysis_error(exc))
            return
        self.status.setText(running.success_text)
        if running.progress is not None and not self._analysis_jobs:
            self._fit_done_timer.start(1100)
            self._refresh_analysis_status()

    def _report_stale(self) -> None:
        self.status.setText(localised(
            "The data changed during the refinement; its result was discarded.",
            "Les données ont changé pendant l'ajustement ; le résultat est ignoré.",
            "Данные изменились во время подгонки; её результат отброшен.",
        ))

    def cancel_analysis(self, uid: str | None = None) -> None:
        for key, running in tuple(self._analysis_jobs.items()):
            if uid is None or key == uid:
                running.cancel_event.set()
        if self._analysis_jobs:
            self._refresh_analysis_status()

    def close_analysis(self) -> None:
        """Stop refinements when the page is retired; results are dropped."""
        for running in self._analysis_jobs.values():
            running.cancel_event.set()
        self._analysis_jobs.clear()
        self._analysis_thread_pool.clear()
        self._fit_done_timer.stop()
        self._refresh_analysis_status()

    def wait_for_analysis(self, timeout: float = 120.0) -> bool:
        """Process events until running refinements finish (tests, scripting)."""
        import time
        deadline = time.monotonic() + timeout
        while self._analysis_jobs and time.monotonic() < deadline:
            self._analysis_thread_pool.waitForDone(20)
            QApplication.processEvents()
        return not self._analysis_jobs

    def _analysis_state_changed(self) -> None:
        self._refresh_analysis_status()
        self._update_buttons()
        self._update_background_controls()
        for uid, dialog in self._peak_table_dialogs.items():
            dialog.set_busy(uid in self._analysis_jobs)

    def _refresh_analysis_status(self) -> None:
        names = [self.items[uid].name for uid in self._analysis_jobs if uid in self.items]
        busy = bool(self._analysis_jobs)
        completed = not busy and self._fit_done_timer.isActive()
        uid, running = next(iter(self._analysis_jobs.items()), (None, None))
        progress = running.progress if running is not None else None
        if completed:
            self.analysis_busy_label.setText("100 %")
            self.analysis_progress_bar.set_progress(100)
        elif progress is not None:
            item = self.items.get(uid)
            name = f"{item.name} · " if item is not None else ""
            if running.cancel_event.is_set():
                phase = localised("Cancelling…", "Annulation…", "Отмена…")
            elif progress.struggling:
                phase = localised("Convergence is slow…", "Convergence lente…",
                                  "Подгонка сходится медленно…")
            elif progress.phase == "prepare":
                phase = localised("Preparing refinement…", "Préparation de l’ajustement…",
                                  "Подготовка к подгонке…")
            elif progress.phase == "profiles":
                phase = localised("Checking peak shapes…", "Vérification des profils…",
                                  "Проверка формы пиков…")
            elif progress.phase == "uncertainty":
                phase = localised("Estimating uncertainties…", "Estimation des incertitudes…",
                                  "Оценка погрешностей…")
            elif progress.phase == "apply":
                phase = localised("Applying the result…", "Application du résultat…",
                                  "Применение результата…")
            elif progress.profile_changes:
                n = progress.profile_changes
                phase = localised(f"Refining asymmetry (peaks: {n})…",
                                  f"Ajustement de l’asymétrie (pics : {n})…",
                                  f"Уточнение асимметрии (пиков: {n})…")
            else:
                phase = localised("Refining…", "Ajustement…", "Идёт подгонка…")
            self.analysis_busy_label.setText(f"{name}{phase} · ~{progress.percent} %")
            self.analysis_progress_bar.set_progress(
                progress.percent, progress.struggling and not running.cancel_event.is_set())
        elif busy:
            self.analysis_busy_label.setText(localised(
                f"Refining: {', '.join(names)}…", f"Ajustement : {', '.join(names)}…",
                f"Идёт подгонка: {', '.join(names)}…"))
        self.analysis_busy_label.setVisible(busy or completed)
        self.analysis_progress_bar.setVisible(progress is not None or completed)
        self.analysis_cancel_button.setVisible(busy)

    def _refit_session_peaks(self, uid: str, *, show_error: bool = False) -> bool:
        item = self.items.get(uid)
        if item is None or item.scan is None:
            return False
        return self._start_analysis(
            item, "Do Fit",
            lambda: prepare_refit(self.analysis, uid, item.scan,
                                  spacing=self.viewer_state.background_spacing,
                                  companion=self._fit_companion(item)),
            localised("Peaks and background refined together.",
                      "Pics et fond ajustés ensemble.",
                      "Пики и фон уточнены совместно."), operation="fit.do_fit")

    def _set_symmetric_only(self, uid: str, number: int, symmetric: bool) -> None:
        if self._refuse_while_fitting(uid):
            self._refresh_peak_table()
            return
        self.analysis.set_symmetric_only(uid, number, symmetric)

    def _set_peak_fill(self, uid: str, number: int, filled: bool) -> None:
        self.analysis.update_peak(number, scan_uid=uid, filled=bool(filled))

    def _assign_peak_hkl(self, uid: str, number: int, phase_uid: str,
                         h: int, k: int, l: int) -> None:
        phase = self.store.documents.get(phase_uid)
        if phase is None or phase.kind not in {CIF, CELL_PHASE}:
            return
        self.analysis.assign_hkl(uid, number, (phase_uid, h, k, l))

    def _clear_peak_hkl(self, uid: str, number: int) -> None:
        self.analysis.clear_hkl(uid, number)

    # ------------------------------------------------------ phase assignment
    def _phase_assignment_signature(self, uid):
        """Peaks, corrections, displayed phases and the Kα1 line the proposals used."""
        phases = tuple((item.uid, id(item.structure))
                       for item in self.viewer_state.visible_phases() if item.structure is not None)
        line = tuple(self.radiation_settings.lines()[0][:2])
        return self._indexing_signature(uid), phases, line

    def _existing_hkl(self, uid: str) -> dict[int, tuple]:
        return {p.number: tuple(p.hkl_assignments) for p in self.analysis.peaks
                if p.scan_uid == uid}

    def _peak_table_labels(self, uid: str) -> dict[int, str]:
        """Row numbers exactly as the peak table shows them."""
        item = self.items[uid]
        plot = self.viewer_state.plot

        def position(peak) -> float:
            value = peak.source_center * item.x_scale + item.x_shift
            if plot.x_display_mode == "d" and is_two_theta(peak.axis_name):
                value = float(two_theta_to_d(np.asarray([value]), plot.display_wavelength)[0])
            return value

        own = sorted((p for p in self.analysis.peaks if p.scan_uid == uid),
                     key=lambda p: (not np.isfinite(position(p)), position(p)))
        return {peak.number: str(row + 1) for row, peak in enumerate(own)}

    def _phase_name_for_assignment(self, phase_item, asked: set[str]) -> str | None:
        """Name from the CIF; ask once when the CIF declares none. None cancels."""
        document = self.store.documents.get(phase_item.uid)
        if document is None:
            return None
        if document.kind != CIF:
            return document.name
        payload = document.payload
        if document.name != getattr(payload, "name", document.name) or document.uid in asked:
            return document.name  # renamed by the user or already confirmed
        declared = phase_name_from_cif(getattr(payload, "data", None))
        if declared:
            if declared != document.name:
                self.store.rename(document.uid, declared)
            return declared
        name, accepted = QInputDialog.getText(
            self, localised("Phase name", "Nom de la phase", "Название фазы"),
            localised(f"The CIF of “{document.name}” declares no phase name. Name used in the "
                      "report and the hkl column:",
                      f"Le CIF « {document.name} » ne déclare pas de nom de phase. Nom utilisé "
                      "dans le rapport et la colonne hkl :",
                      f"В CIF «{document.name}» не указано название фазы. Название для отчёта "
                      "и столбца hkl:"),
            text=document.name)
        if not accepted or not name.strip():
            return None
        self.store.rename(document.uid, name)
        asked.add(document.uid)
        return self.store.documents[document.uid].name

    def open_phase_assignment(self, uid: str) -> None:
        item = self.items.get(uid)
        if item is None or item.scan is None or self._refuse_while_fitting(uid):
            return
        title = localised("Assign to phases", "Répartir par phases", "Распределение по фазам")
        if uid in self._phase_assignment_dialogs:
            dialog = self._phase_assignment_dialogs[uid]
            if dialog.source_signature == self._phase_assignment_signature(uid):
                dialog.show()
                dialog.raise_()
                dialog.activateWindow()
                return
            self._phase_assignment_dialogs.pop(uid).close()
        kind = axis_kind(item.scan.axis_name)
        if kind is None:
            QMessageBox.warning(self, title, localised(
                "Phase assignment requires a 2θ, θ or d-spacing axis.",
                "La répartition nécessite un axe 2θ, θ ou d.",
                "Для распределения по фазам нужна ось 2θ, θ или d."))
            return
        primary = [p for p in self.analysis.peaks_for(uid, item.scan.axis_name)
                   if p.kind == "primary"]
        if not primary or not all(p.refined for p in primary):
            QMessageBox.information(self, title, localised(
                "Refine the peaks with Do Fit first.",
                "Ajustez d’abord les pics avec Do Fit.",
                "Сначала уточните пики кнопкой Do Fit."))
            return
        shown = [phase for phase in self.viewer_state.visible_phases()
                 if phase.structure is not None]
        if not shown:
            QMessageBox.information(self, title, localised(
                "Show at least one CIF or Cell Phase on the plot.",
                "Affichez au moins un CIF ou une Cell Phase sur le graphique.",
                "Покажите на графике хотя бы один CIF или Cell Phase."))
            return
        from ..phase_assignment_dialog import PhaseAssignmentDialog, PhaseInput
        asked: set[str] = set()
        phases = []
        for phase in shown:
            name = self._phase_name_for_assignment(phase, asked)
            if name is None:
                return
            phases.append(PhaseInput(phase.uid, name, phase.structure))
        line_name, wavelength = self.radiation_settings.lines()[0][:2]
        scale = abs(item.x_scale)
        peaks = []
        for p in primary:
            value = p.source_center * item.x_scale + item.x_shift
            error = p.errors.get("center")
            peaks.append(MeasuredPeak(
                p.number, to_two_theta(value, kind, wavelength),
                width_to_two_theta(p.source_fwhm * scale, value, kind, wavelength),
                None if error is None else width_to_two_theta(float(error) * scale, value,
                                                              kind, wavelength),
                p.source_height * item.y_factor))
        lines = self._companion_lines()
        dialog = PhaseAssignmentDialog(
            measurement_name=item.name, peaks=peaks, labels=self._peak_table_labels(uid),
            phases=phases, line=(line_name, wavelength), factors=self._ensure_factors,
            alpha2_ratio=None if lines is None else lines[1] / lines[0],
            existing=self._existing_hkl(uid),
            source_signature=self._phase_assignment_signature(uid), parent=self)
        dialog.assign_requested.connect(
            lambda chosen, scan_uid=uid: self._apply_phase_assignments(scan_uid, chosen))
        dialog.refine_cell_requested.connect(
            lambda phase_uid, scan_uid=uid: self.open_cell_refinement(scan_uid, phase_uid))
        dialog.finished.connect(
            lambda _result, scan_uid=uid, window=dialog: self._forget_phase_dialog(scan_uid, window))
        self._phase_assignment_dialogs[uid] = dialog
        dialog.show()

    def _forget_phase_dialog(self, uid: str, dialog) -> None:
        if self._phase_assignment_dialogs.get(uid) is dialog:
            del self._phase_assignment_dialogs[uid]

    def _apply_phase_assignments(self, uid: str, chosen) -> None:
        dialog = self._phase_assignment_dialogs.get(uid)
        if dialog is None:
            return
        if dialog.source_signature != self._phase_assignment_signature(uid):
            dialog.invalidate()
            return
        with self.analysis.batch():
            for number, phase_uid, h, k, l in chosen:
                self._assign_peak_hkl(uid, number, phase_uid, h, k, l)
        dialog.set_existing(self._existing_hkl(uid))
        self.status.setText(localised(
            f"hkl assigned to {len(chosen)} peak(s).",
            f"hkl attribués à {len(chosen)} pic(s).",
            f"hkl назначены пикам: {len(chosen)}."))

    # ------------------------------------------------------- cell refinement
    def open_cell_refinement(self, uid: str, phase_uid: str) -> None:
        """Refine the cell of a displayed phase from the peaks of measurement ``uid``."""
        assignment = self._phase_assignment_dialogs.get(uid)
        if assignment is None:
            return
        signature = self._phase_assignment_signature(uid)
        if assignment.source_signature != signature:
            assignment.invalidate()
            return
        title = localised("Refine cell", "Affiner la maille", "Уточнение ячейки")
        phase = next((p for p in self.viewer_state.visible_phases()
                      if p.uid == phase_uid and p.structure is not None), None)
        document = self.store.documents.get(phase_uid)
        if phase is None or document is None:
            return
        rows = assignment.refinement_rows(phase_uid)
        if not rows:
            QMessageBox.information(self, title, localised(
                "No peak matches this phase.", "Aucun pic ne correspond à cette phase.",
                "Ни один пик не соответствует этой фазе."))
            return
        refine_zero = False
        shift = assignment.result.shift if assignment.result is not None else None
        if shift is not None:
            refine_zero = QMessageBox.question(self, title, localised(
                f"The unique matches are shifted by {shift.shift:+.4f}° on average "
                f"({shift.count} peaks). Refine a zero shift together with the cell?",
                f"Les correspondances uniques sont décalées de {shift.shift:+.4f}° en moyenne "
                f"({shift.count} pics). Affiner un décalage de zéro avec la maille ?",
                f"Однозначные совпадения в среднем сдвинуты на {shift.shift:+.4f}° "
                f"(пиков: {shift.count}). Уточнять сдвиг нуля вместе с ячейкой?"),
            ) == QMessageBox.StandardButton.Yes
        cell = tuple(float(v) for v in phase.structure.cell)
        setting = setting_for_expressions(phase.structure.symmetry_operations)
        rules, from_group = constraint_rules(setting, cell)
        source = None
        if document.kind == CIF and not getattr(document.payload, "block_id", ""):
            path = Path(getattr(document.payload, "source", "") or "")
            source = path if path.suffix.lower() == ".cif" and path.is_file() else None
        name = next((p.name for p in assignment.phase_inputs if p.uid == phase_uid), document.name)
        from ..cell_refinement_dialog import CellRefinementDialog
        previous = self._cell_refinement_dialogs.pop(uid, None)
        if previous is not None:
            previous.close()
        dialog = CellRefinementDialog(
            phase_uid=phase_uid, phase_name=name, measurement_name=self.items[uid].name,
            initial_cell=cell, rules=rules, setting=setting, rules_from_group=from_group,
            line=assignment.line, rows=rows, refine_zero=refine_zero, cif_source=source,
            import_cif=None if self.on_import_paths is None
            else (lambda path: self.on_import_paths([str(path)])),
            parent=self)
        dialog.source_signature = signature
        dialog.cell_phase_requested.connect(
            lambda request, scan_uid=uid: self._create_refined_phase(scan_uid, request))
        dialog.finished.connect(
            lambda _result, scan_uid=uid, window=dialog: self._forget_cell_dialog(scan_uid, window))
        self._cell_refinement_dialogs[uid] = dialog
        dialog.show()

    def _forget_cell_dialog(self, uid: str, dialog) -> None:
        if self._cell_refinement_dialogs.get(uid) is dialog:
            del self._cell_refinement_dialogs[uid]

    def _create_refined_phase(self, uid: str, request) -> None:
        refinement = self._cell_refinement_dialogs.get(uid)
        if refinement is None:
            return
        if refinement.source_signature != self._phase_assignment_signature(uid):
            refinement.invalidate()
            return
        from ..project_panel import CellPhaseDialog
        if refinement.rules_from_group and request.setting is not None:
            dialog = CellPhaseDialog(self, initial_cell=request.cell, initial_name=request.name,
                                     initial_setting=request.setting)
        else:
            dialog = CellPhaseDialog(self, initial_cell=request.cell, initial_name=request.name,
                                     initial_system=system_for_rules(refinement.rules))
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_document is None:
            return
        if refinement.source_signature != self._phase_assignment_signature(uid):
            refinement.invalidate()
            return
        phase = self.store.add_cell_phase(dialog.result_document)
        self.store.assign(phase.uid, VIEWER, True)
        if not np.allclose(dialog.result_document.cell, request.cell, rtol=1e-7, atol=1e-6):
            self.status.setText(localised(
                "Cell phase created. Cell parameters changed; hkl assignments were not transferred.",
                "Phase créée. La maille a changé ; les indices hkl n’ont pas été transférés.",
                "Cell Phase создана. Параметры ячейки изменены: назначения hkl не перенесены."))
            return
        with self.analysis.batch():
            for number, h, k, l in request.transfers:
                peak = self.analysis.peak(number, uid)
                if peak is None:
                    continue
                retained = tuple(entry for entry in peak.hkl_assignments
                                 if entry[0] != request.phase_uid)
                self.analysis.update_peak(number, scan_uid=uid,
                                          hkl_assignments=(*retained, (phase.uid, h, k, l)))
        self.status.setText(localised(
            f"Cell phase “{phase.name}” created; hkl of {len(request.transfers)} peak(s) moved to it.",
            f"Phase « {phase.name} » créée ; hkl de {len(request.transfers)} pic(s) transférés.",
            f"Cell Phase «{phase.name}» создана; hkl пиков перенесены на неё: "
            f"{len(request.transfers)}."))
