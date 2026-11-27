"""Bridge unit-cell-gui camera interaction to project-owned numeric state."""
from PySide6.QtWidgets import QDialog, QMessageBox
from unit_cell_gui import CrystalCanvas

from ..localization import tr
from .transparency_dialog import TransparencyDialog


class StatefulCrystalCanvas(CrystalCanvas):
    def __init__(self, state):
        self.project_state = state
        self.render_policy = None
        super().__init__()
        self.set_display_options()

    def set_render_policy(self, policy):
        if self.render_policy is not None:
            self.render_policy.render_policy_changed.disconnect(self._apply_render_policy)
        self.render_policy = policy
        policy.render_policy_changed.connect(self._apply_render_policy)
        self._apply_render_policy()

    def _apply_render_policy(self):
        self.set_display_options()

    def set_display_options(self, options=None, **changes):
        # DisplayOptions is often reconstructed by page controls. Always inject
        # the application policy here, rather than on each OpenGL paint frame.
        policy = self.render_policy
        flags = dict(
            weighted_blended_oit_when_rotate=(policy.weighted_blended_oit_when_rotate
                                             if policy is not None else False),
            weighted_blended_oit=(policy.weighted_blended_oit if policy is not None else False),
        )
        changes.update(flags)
        super().set_display_options(options, **changes)

    def _show_quality_menu(self, _position):
        policy = self.render_policy
        if policy is None:
            return
        self._stop_camera_motion()
        self._last_mouse = None
        self._drag_button = None
        dialog = TransparencyDialog(policy.weighted_blended_oit_when_rotate,
                                    policy.weighted_blended_oit, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                policy.set_render_policy(**dialog.controls.selected_render_policy())
            except OSError as error:
                QMessageBox.warning(self, tr("qt.debug_transparency"), str(error))
        dialog.deleteLater()

    def remember_camera(self):
        self.project_state.camera.zoom = float(self.zoom)
        self.project_state.camera.pan = (float(self.pan_x) / max(1, self.width()),
                                         float(self.pan_y) / max(1, self.height()))

    def restore_camera(self):
        camera = self.project_state.camera
        self.zoom = camera.zoom
        self.pan_x = camera.pan[0] * self.width()
        self.pan_y = camera.pan[1] * self.height()
        self._hatch_dirty = True
        self._atom_outline_dirty = True
        self.update()

    def zoom_by(self, steps):
        super().zoom_by(steps)
        self.remember_camera()

    def mouseMoveEvent(self, event):
        dragging = self._last_mouse is not None
        super().mouseMoveEvent(event)
        if dragging:
            self.remember_camera()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.restore_camera()
