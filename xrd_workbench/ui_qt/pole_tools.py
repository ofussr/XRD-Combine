"""Per-page pole tools shared by the search form and the plot context menu."""
from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QCheckBox, QLabel, QMenu

from ..localization import tr
from ..services.orientation import unit, zone_indices, zone_trace
from ..services.pole_figure import format_hkl, pole_display_position, project_reflections
from ..models.pole_figure import PoleReflection
from .pole_widgets import show_error
from .orientation_label import view_caption


class PoleTools:
    def _init_pole_tools(self, layout):
        self._phase_sources = [None, None]
        self._automatic_view = [False, False]
        self.rotation_axis = None
        self.zone_poles = []
        self.axis_button = self.button(layout, 'pole.use_axis', lambda: self._from_search(self.set_axis))
        self.axis_check = self.caption(QCheckBox(), 'pole.axis_enabled')
        self.axis_check.clicked.connect(self._toggle_axis)
        layout.addWidget(self.axis_check)
        self.zone_button = self.button(layout, 'pole.add_zone', lambda: self._from_search(self.add_zone_pole))
        self.zone_check = self.caption(QCheckBox(), 'pole.show_zone')
        self.zone_check.clicked.connect(self._toggle_zone)
        layout.addWidget(self.zone_check)
        self.tool_label = QLabel()
        self.tool_label.setTextFormat(Qt.TextFormat.PlainText)
        self.tool_label.setWordWrap(True)
        layout.addWidget(self.tool_label)

    def _phase_name(self, i):
        if self.overlay_layer is not None and self.cif_document.name == self.overlay_layer.name:
            return f'{i + 1}. {self._phase_sources[i].name}'
        return self._phase_sources[i].name

    def _sync_pole_tools(self):
        for i, layer in enumerate((self.state, self.overlay_layer)):
            doc = self.cif_document if i == 0 else getattr(layer, 'document', None)
            if self._phase_sources[i] is not doc:
                self._phase_sources[i] = doc
                self._automatic_view[i] = False
                if self.rotation_axis and self.rotation_axis[0] == i:
                    self.rotation_axis = None
                if self.zone_poles and self.zone_poles[0][0] == i:
                    self.zone_poles.clear()
                if self._selection_menu:
                    self._selection_menu.close()
            if doc is not None and not np.array_equal(layer.user_rotation, np.eye(3)):
                self._automatic_view[i] = True
        self.axis_button.setEnabled(self.crystal is not None)
        self.zone_button.setEnabled(self.crystal is not None)
        self.axis_check.setEnabled(self.rotation_axis is not None)
        self.zone_check.setEnabled(len(self.zone_poles) == 2)
        if not self.rotation_axis:
            self.axis_check.setChecked(False)
        if len(self.zone_poles) < 2:
            self.zone_check.setChecked(False)
        lines = []
        captions = []
        for i, doc in enumerate(self._phase_sources):
            if doc is None:
                continue
            _, crystal, hkl, orientation, *_ = self._layer_context(i)
            tool = not self._automatic_view[i]
            captions.append(view_caption(crystal, orientation, explicit=hkl if tool else None,
                                         tool=tool, name=self._phase_name(i) if self.overlay_layer else ''))
        self.view_label.setText('<br>'.join(captions))
        self.view_label.setVisible(bool(captions))
        if self.rotation_axis:
            phase, hkl = self.rotation_axis
            lines.append(f'{tr("qt.axis_name")} {self._phase_name(phase)} {format_hkl(hkl)}')
        if self.zone_poles:
            phase, first = self.zone_poles[0]
            text = self._phase_name(phase) + ' ' + format_hkl(first)
            if len(self.zone_poles) == 1:
                text += ' — ' + tr('pole.next_zone')
            else:
                second = self.zone_poles[1][1]
                axis = ' '.join(map(str, zone_indices(first, second)))
                text += f' × {format_hkl(second)} → [{axis}]'
            lines.append(text)
        self.tool_label.setText('\n'.join(lines))
        self.tool_label.setVisible(bool(lines))
        self._update_drag_help()

    def _from_search(self, command):
        phase = self.find_phase_var.get()
        if self._layer_context(phase) is None:
            return
        try:
            hkl = self._read_hkl_variables(self.find_hkl_vars)
        except ValueError as exc:
            show_error(tr('pole.find_hkl'), str(exc), parent=self)
            return
        command(phase, hkl)

    def set_axis(self, phase, hkl):
        self.rotation_axis = (phase, hkl)
        self._toggle_axis(True)

    def _toggle_axis(self, enabled):
        self.last_arcball = None
        self._frames.cancel()
        self.axis_check.setChecked(enabled and self.rotation_axis is not None)
        self.redraw()

    def _toggle_zone(self, enabled):
        self.zone_check.setChecked(enabled and len(self.zone_poles) == 2)
        self.redraw()

    def add_zone_pole(self, phase, hkl):
        if len(self.zone_poles) == 1:
            i, first = self.zone_poles[0]
            try:
                if i != phase:
                    raise ValueError()
                zone_indices(first, hkl)
            except ValueError:
                show_error(tr('pole.add_zone'), tr('pole.invalid_zone'), parent=self)
                return
        else:
            self.zone_poles.clear()
        self.zone_poles.append((phase, hkl))
        self._toggle_zone(len(self.zone_poles) == 2)

    def _axis_vector(self):
        if self.rotation_axis is None or not self.axis_check.isChecked():
            return None
        phase, hkl = self.rotation_axis
        _, crystal, _, orientation, *_ = self._layer_context(phase)
        return unit(orientation @ crystal.reciprocal_vector(hkl))

    def _draw_pole_tools(self, projection):
        plot = self.pyqtgraph_plot
        if self._axis_vector() is not None:
            phase, hkl = self.rotation_axis
            _, crystal, _, orientation, *_ = self._layer_context(phase)
            ref = PoleReflection(hkl, crystal.d_spacing(hkl), math.nan)
            points = project_reflections(crystal, [ref], orientation, projection)
            plot.add_rings([pole_display_position(point) for point in points], [100.] * len(points),
                           colour='#169d66', width=2.5, extra=10., z=7.)
        if self.zone_check.isChecked() and len(self.zone_poles) == 2:
            (phase, first), (_, second) = self.zone_poles
            _, crystal, _, orientation, *_ = self._layer_context(phase)
            plot.set_trace(zone_trace(crystal, orientation, first, second, projection))

    def _pole_context_menu(self, x, y):
        if self._selection_menu:
            self._selection_menu.close()
            self._selection_menu.deleteLater()
        menu = self._selection_menu = QMenu(self)
        candidates = self._pyqtgraph_nearest_candidates(x, y)
        poles = [(i, pole.hkl) for distance, i, group in candidates
                 if distance - candidates[0][0] <= 3. for pole in group]
        for phase, hkl in poles:
            target = menu
            if len(poles) > 1:
                name = self._phase_sources[phase].name.replace('&', '&&')
                target = menu.addMenu(f'{phase + 1}. {name} — {format_hkl(hkl)}')
            for key, command in (('pole.use_axis', self.set_axis), ('pole.add_zone', self.add_zone_pole)):
                target.addAction(tr(key)).triggered.connect(
                    lambda checked=False, cmd=command, i=phase, indices=hkl: cmd(i, indices))
        if poles:
            menu.addSeparator()
        for checkbox, command in ((self.axis_check, self._toggle_axis), (self.zone_check, self._toggle_zone)):
            action = menu.addAction(checkbox.text())
            action.setCheckable(True)
            action.setChecked(checkbox.isChecked())
            action.setEnabled(checkbox.isEnabled())
            action.triggered.connect(command)
        menu.popup(QCursor.pos())
