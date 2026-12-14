"""Dataset tree, selection, axis/display controls and item commands."""

from __future__ import annotations

import math
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QColorDialog, QInputDialog, QTreeWidgetItem
from ...localization import localised, tr
from ...models.project import CELL_PHASE, CIF, SCAN, VIEWER
from ...models.radiation import PRESETS
from ...models.viewer import PlotItem, is_two_theta
from .common import _axis_label


class ViewerDocumentsMixin:
    """Dataset tree, selection, axis/display controls and item commands.

    Mixed into ``ViewerPage``; relies on attributes it creates.
    """

    def refresh_documents(self, *, draw: bool = True) -> None:
        assigned = {
            document.uid: document
            for document in self.store.assigned_documents(VIEWER)
            if document.kind in {SCAN, CIF, CELL_PHASE}
        }
        attached = self._scan_payloads.keys() | self._phase_payloads.keys()
        removed = attached - assigned.keys()
        for uid in tuple(self._indexing_dialogs):
            if uid not in assigned:
                self._indexing_dialogs.pop(uid).close()
        added_scans = []
        added_phases = []
        changed_phases = False
        changed_scans = False
        for uid in removed:
            self._desired_row_keys.pop(uid, None)
            for job, event in self._pending_row_events.items():
                if job[0] == uid:
                    event.set()
            if self._background_selection_uid == uid or self._fit_uid == uid:
                self._cancel_peak_fit()
            self._scan_payloads.pop(uid, None)
            self._phase_payloads.pop(uid, None)
            dialog = self._peak_table_dialogs.pop(uid, None)
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
                if self._peak_table_dialog is dialog:
                    self._peak_table_dialog = None
            self._row_cache.pop(uid, None)
            if self._selected_point and self._selected_point[0] == uid:
                self._selected_point = None
        for uid, document in assigned.items():
            if document.kind == SCAN:
                if uid not in self._scan_payloads:
                    added_scans.append(uid)
                elif self._scan_payloads[uid] is not document.payload:
                    changed_scans = True
                    if self._fit_uid == uid:
                        self._cancel_peak_fit()
                    if self._selected_point and self._selected_point[0] == uid:
                        self._selected_point = None
                self._scan_payloads[uid] = document.payload
            else:
                if uid not in self._phase_payloads:
                    added_phases.append(uid)
                else:
                    changed_phases |= self._phase_payloads[uid] is not document.payload
                self._phase_payloads[uid] = document.payload
        self._refresh_tree()
        self._refresh_peak_table()
        self._update_phase_controls()
        if draw and (removed or added_scans or added_phases or changed_phases or changed_scans):
            self._draw(preserve_view=not bool(added_scans))
        else:
            self._update_buttons()

    def _selected_uid(self) -> str | None:
        return self.viewer_state.selected_uid

    def _selected_item(self) -> PlotItem | None:
        uid = self._selected_uid()
        return self.items.get(uid) if uid else None

    def _comparison_count(self) -> int:
        return sum(
            1
            for item in self.items.values()
            if item.scan is not None and is_two_theta(item.scan.axis_name)
        )

    def _refresh_tree(self) -> None:
        if not hasattr(self, "documents"):
            return
        selected_uid = self.viewer_state.selected_uid
        self._refreshing_tree = True
        self.documents.blockSignals(True)
        self.documents.clear()
        selected_item = None
        for item in self.items.values():
            kind = tr("text.measurement") if item.is_measurement else (
                tr("text.cell") if item.kind == CELL_PHASE else "CIF"
            )
            row = QTreeWidgetItem((item.name, "", kind, "■"))
            row.setData(0, Qt.ItemDataRole.UserRole, item.uid)
            row.setToolTip(0, str(item.source))
            row.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            row.setCheckState(
                1,
                Qt.CheckState.Checked if item.visible else Qt.CheckState.Unchecked,
            )
            row.setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
            row.setTextAlignment(2, Qt.AlignmentFlag.AlignCenter)
            row.setTextAlignment(3, Qt.AlignmentFlag.AlignCenter)
            row.setForeground(3, QBrush(QColor(item.colour)))
            self.documents.addTopLevelItem(row)
            if item.uid == selected_uid:
                selected_item = row
        if selected_item is not None:
            self.documents.setCurrentItem(selected_item)
        elif sum(item.scan is not None for item in self.items.values()) == 1:
            only_scan = next(item for item in self.items.values() if item.scan is not None)
            for index in range(self.documents.topLevelItemCount()):
                row = self.documents.topLevelItem(index)
                if row.data(0, Qt.ItemDataRole.UserRole) == only_scan.uid:
                    self.documents.setCurrentItem(row)
                    break
        self.documents.blockSignals(False)
        self._refreshing_tree = False
        self._selection_changed()
        self._refresh_peak_table()

    def _tree_item_changed(self, row: QTreeWidgetItem, column: int) -> None:
        if self._refreshing_tree or column != 1:
            return
        uid = row.data(0, Qt.ItemDataRole.UserRole)
        item = self.items.get(uid)
        if item is None:
            return
        item.visible = row.checkState(1) == Qt.CheckState.Checked
        self._update_x_display_controls()
        self._update_buttons()
        self._load_processing_controls(item)
        self._update_background_controls()
        self._refresh_selection_info()
        self._draw(preserve_view=True)

    def _selection_changed(self) -> None:
        selected = self.documents.selectedItems()
        self.viewer_state.selected_uid = (
            selected[0].data(0, Qt.ItemDataRole.UserRole) if selected else None)
        self._cancel_peak_fit()
        self._populate_axis_combo()
        self._update_buttons()
        self._load_processing_controls(self._selected_item())
        self._update_background_controls()
        previous = self.viewer_state.phase_scan.reference_uid
        self._update_phase_controls(prefer_selected=not self._restoring_state)
        if previous != self.viewer_state.phase_scan.reference_uid:
            self._draw(preserve_view=True)

    def _update_buttons(self) -> None:
        uid = self._selected_uid() if hasattr(self, "documents") else None
        item = self.items.get(uid) if uid else None
        enabled = item is not None
        for button in (
            self.visibility_button,
            self.colour_button,
            self.remove_button,
            self.rename_button,
        ):
            button.setEnabled(enabled)
        has_items = bool(self.items)
        self.show_all_button.setEnabled(has_items)
        self.clear_button.setEnabled(has_items)
        self.table_button.setEnabled(
            item is not None
            and item.is_phase
            and self.on_open_reflection_table is not None
        )
        idle = item is None or item.uid not in self._analysis_jobs
        self.figure_button.setEnabled(bool(item and item.scan and item.visible))
        self._instrument_profiles = {key: value for key, value in self._instrument_profiles.items()
                                     if key in self.items and self.items[key].scan is value[0]}
        self._profile_buttons(item)
        self.full_peak_search_button.setEnabled(
            bool(item is not None and item.scan is not None and item.visible and idle)
        )
        self.peak_search_button.setEnabled(item is not None and item.scan is not None and idle)
        self.peak_draw_button.setEnabled(item is not None and item.scan is not None and idle)
        self.peak_do_fit_button.setEnabled(bool(item is not None and item.scan is not None
            and idle and any(p.scan_uid == item.uid and p.axis_name == item.scan.axis_name
                             for p in self.analysis.peaks)))
        self.peak_table_button.setEnabled(item is not None and item.scan is not None)
        self.assign_axis_button.setEnabled(bool(
            item is not None and item.scan is not None and idle
            and item.scan.metadata.get("format") == "XY"))
        self._update_line_controls()
        self._update_smoothing_controls()
        self.pole_button.setEnabled(
            item is not None and item.is_phase and self.on_open_poles is not None
        )
        self.structure_button.setEnabled(
            item is not None and item.is_phase and self.on_open_structure is not None
        )
        self.visibility_button.setText(
            tr("text.hide") if item is not None and item.visible else tr("text.show")
        )
        group = self.viewer_state.group_uids(uid) if uid else []
        index = group.index(uid) if uid in group else -1
        self.up_button.setEnabled(index > 0)
        self.down_button.setEnabled(0 <= index < len(group) - 1)
        if hasattr(self, "comparison_button"):
            comparison_count = self._comparison_count()
            self.comparison_button.setText(
                tr("viewer.send_to_comparison_count", count=comparison_count)
            )
            self.comparison_button.setEnabled(
                comparison_count > 0 and self.on_open_comparison is not None
            )

    def _populate_axis_combo(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        self._refreshing_axis = True
        self.axis_combo.blockSignals(True)
        self.axis_combo.clear()
        if item is not None and item.scan is not None:
            for name in item.scan.available_axes:
                self.axis_combo.addItem(_axis_label(name), name)
            index = self.axis_combo.findData(item.scan.axis_name)
            self.axis_combo.setCurrentIndex(max(0, index))
        self.axis_combo.setEnabled(self.axis_combo.count() > 0)
        self.axis_combo.blockSignals(False)
        self._refreshing_axis = False
        self._update_x_display_controls()

    def _populate_display_wavelengths(self) -> None:
        if not hasattr(self, "display_wavelength_combo"):
            return
        current = float(self.viewer_state.plot.display_wavelength)
        choices: list[tuple[str, float]] = []
        seen: set[float] = set()
        for preset in PRESETS:
            for name, wavelength, _weight in preset.lines:
                key = round(float(wavelength), 10)
                if key not in seen:
                    choices.append((name, float(wavelength)))
                    seen.add(key)
        try:
            active_lines = self.radiation_settings.lines()
        except ValueError:
            active_lines = []
        for name, wavelength, _weight in active_lines:
            key = round(float(wavelength), 10)
            if key not in seen:
                choices.append((name, float(wavelength)))
                seen.add(key)
        self.display_wavelength_combo.blockSignals(True)
        self.display_wavelength_combo.clear()
        best_index = 0
        best_distance = math.inf
        for index, (name, wavelength) in enumerate(choices):
            self.display_wavelength_combo.addItem(
                f"{name} ({wavelength:.5f} Å)",
                wavelength,
            )
            distance = abs(wavelength - current)
            if distance < best_distance:
                best_distance = distance
                best_index = index
        if choices:
            self.display_wavelength_combo.setCurrentIndex(best_index)
            self.viewer_state.plot.display_wavelength = float(
                self.display_wavelength_combo.currentData()
            )
        self.display_wavelength_combo.blockSignals(False)

    def _update_x_display_controls(self) -> None:
        if not hasattr(self, "x_display_combo"):
            return
        visible_scans = self.viewer_state.visible_scans()
        compatible = not visible_scans or all(
            item.scan is not None and is_two_theta(item.scan.axis_name)
            for item in visible_scans
        )
        compatible = compatible and self.phase_scan_controls.mode == "powder"
        self.x_display_combo.setEnabled(compatible)
        d_mode = self.viewer_state.plot.x_display_mode == "d"
        if d_mode and not compatible:
            self.viewer_state.plot.x_display_mode = "angle"
            self.x_display_combo.blockSignals(True)
            self.x_display_combo.setCurrentIndex(
                self.x_display_combo.findData("angle")
            )
            self.x_display_combo.blockSignals(False)
            d_mode = False
        self.display_wavelength_label.setVisible(d_mode)
        self.display_wavelength_combo.setVisible(d_mode)

    def _x_display_mode_changed(self, _index: int) -> None:
        mode = self.x_display_combo.currentData()
        if mode not in {"angle", "d"}:
            return
        self._cancel_peak_fit()
        self.viewer_state.plot.x_display_mode = str(mode)
        self._selected_point = None
        self._row_cache.clear()
        self._update_x_display_controls()
        self._load_processing_controls(self._selected_item())
        self._draw(preserve_view=False)

    def _display_wavelength_changed(self, _index: int) -> None:
        value = self.display_wavelength_combo.currentData()
        if value is None:
            return
        self.viewer_state.plot.display_wavelength = float(value)
        self._selected_point = None
        self._row_cache.clear()
        if self.viewer_state.plot.x_display_mode == "d":
            self._draw(preserve_view=False)

    def _axis_changed(self, _index: int) -> None:
        if self._refreshing_axis:
            return
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        axis_name = self.axis_combo.currentData()
        if item is None or item.scan is None or not axis_name:
            return
        if str(axis_name) != item.scan.axis_name:
            self._close_full_peak_review()
        item.scan.use_axis(str(axis_name))
        if (
            self.viewer_state.plot.x_display_mode == "d"
            and not is_two_theta(item.scan.axis_name)
        ):
            self.viewer_state.plot.x_display_mode = "angle"
            self.x_display_combo.blockSignals(True)
            self.x_display_combo.setCurrentIndex(
                self.x_display_combo.findData("angle")
            )
            self.x_display_combo.blockSignals(False)
        self._selected_point = None
        self._update_buttons()
        self._load_processing_controls(item)
        self._update_background_controls()
        self._draw(preserve_view=False)

    def _scale_changed(self, _index: int) -> None:
        code = self.scale_combo.currentData()
        if not code:
            return
        old_code = self.viewer_state.plot.intensity_scale
        self.viewer_state.plot.intensity_scale = str(code)
        self._draw(preserve_view=True, preserve_y=old_code == code)

    def _offset_changed(self, value: float) -> None:
        self.viewer_state.plot.vertical_offset = float(value)
        self._draw(preserve_view=True)

    def toggle_selected_visibility(self) -> None:
        uid = self._selected_uid()
        if uid is None:
            return
        self.viewer_state.toggle(uid)
        self._refresh_tree()
        self._refresh_selection_info()
        self._draw(preserve_view=True)

    def choose_selected_colour(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        if item is None:
            return
        colour = QColorDialog.getColor(QColor(item.colour), self, tr("text.colour"))
        if not colour.isValid():
            return
        item.colour = colour.name()
        self._refresh_tree()
        self._draw(preserve_view=True)

    def remove_selected(self) -> None:
        """Disconnect the selected project object from Viewer."""

        uid = self._selected_uid()
        if uid is not None and uid in self.store.documents:
            self.store.assign(uid, VIEWER, False)

    def show_all(self) -> None:
        self.viewer_state.show_all()
        self._refresh_tree()
        self._refresh_selection_info()
        self._draw(preserve_view=True)

    def rename_selected(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        if item is None:
            return
        name, accepted = QInputDialog.getText(
            self,
            tr("text.rename_dataset"),
            tr("text.new_name"),
            text=item.name,
        )
        if accepted and name.strip():
            self.store.rename(uid, name)

    def clear_all(self) -> None:
        """Disconnect every currently loaded object from Viewer."""

        for uid in tuple(self.items):
            if uid in self.store.documents:
                self.store.assign(uid, VIEWER, False)
        self.status.setText(
            localised(
                "The viewer has been cleared.",
                "La visualisation a été effacée.",
                "Просмотрщик очищен.",
            )
        )

    def select_uid(self, uid: str, *, open_processing: bool = False) -> None:
        """Select one loaded object and optionally reveal its correction block."""

        for index in range(self.documents.topLevelItemCount()):
            row = self.documents.topLevelItem(index)
            if row.data(0, Qt.ItemDataRole.UserRole) != uid:
                continue
            self.documents.setCurrentItem(row)
            self.documents.scrollToItem(row)
            if open_processing:
                item = self.items.get(uid)
                if item is not None and item.scan is not None:
                    self.processing_section.set_expanded(True)
                    self.controls_scroll.ensureWidgetVisible(self.processing_section)
            return

    def open_selected_reflection_table(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        if (
            uid is not None
            and item is not None
            and item.is_phase
            and self.on_open_reflection_table is not None
        ):
            self.on_open_reflection_table(uid)

    def open_selected_structure(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        if item is not None and item.is_phase and self.on_open_structure is not None:
            self.on_open_structure(uid)

    def open_selected_poles(self) -> None:
        uid = self._selected_uid()
        item = self.items.get(uid) if uid else None
        if item is not None and item.is_phase and self.on_open_poles is not None:
            self.on_open_poles(uid)

    def move_selected(self, direction: int) -> None:
        uid = self._selected_uid()
        group = self.viewer_state.group_uids(uid) if uid else []
        if uid not in group:
            return
        index = group.index(uid) + int(direction)
        if not 0 <= index < len(group):
            return
        self.viewer_state.move_to_target(uid, group[index])
        self._refresh_tree()
        self._draw(preserve_view=True)
