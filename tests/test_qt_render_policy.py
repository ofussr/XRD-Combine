"""Debug rendering policy survives the display-options replacement regression."""
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from test_qt_sessions import window, ready
from test_sessions import project
from xrd_workbench.models.project import STRUCTURES, POLES

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason='PySide6 is unavailable')


def canvases(window):
    from xrd_workbench.ui_qt.structure_canvas_state import StatefulCrystalCanvas
    return [canvas for page in window.pages.values() for canvas in page.findChildren(StatefulCrystalCanvas)]


def assert_policy(window, rotate, always):
    found = canvases(window)
    assert len(found) >= 2
    for canvas in found:
        assert canvas.weighted_blended_oit_when_rotate is rotate
        assert canvas.weighted_blended_oit is always


def test_defaults_and_recreated_display_options_keep_both_flags_off(window):
    from unit_cell_gui import DisplayOptions
    ready(window)
    assert_policy(window, False, False)
    view = window.pages[STRUCTURES].structure_viewer
    view.polyhedra_check.setChecked(True)
    view.atom_size_slider.setValue(125)
    view.style_combo.setCurrentIndex(view.style_combo.findData('colour'))
    assert_policy(window, False, False)
    # A full fresh DisplayOptions used to reset both flags to library defaults.
    view.canvas.set_display_options(DisplayOptions())
    assert_policy(window, False, False)


@pytest.mark.parametrize('rotate,always', [(False, False), (False, True), (True, False), (True, True)])
def test_policy_persists_and_applies_to_new_reset_and_loaded_views(window, tmp_path, rotate, always):
    from xrd_workbench.ui_qt.debug_features import DebugFeatures
    from unit_cell_gui import DisplayOptions
    ready(window)
    policy = window.debug_features
    policy.set_render_policy(when_rotate=rotate, always=always)
    restored = DebugFeatures(policy.settings)
    assert restored.weighted_blended_oit_when_rotate is rotate
    assert restored.weighted_blended_oit is always
    restored.deleteLater()
    assert_policy(window, rotate, always)
    for kind in (STRUCTURES, POLES):
        window.create_workspace(kind, duplicate=True)
        assert window.reset_tab()
        window.create_workspace(kind)
    ready(window)
    for canvas in canvases(window):
        canvas.set_display_options(DisplayOptions())
    assert_policy(window, rotate, always)
    path = tmp_path/'policy.xrdproject'
    assert window.save_project_as(path)
    # Debug preferences belong to the application, not to project settings.
    policy.set_render_policy(when_rotate=not rotate, always=not always)
    assert window.open_project(path), window.test_errors
    ready(window)
    assert_policy(window, not rotate, not always)


def test_debug_cancel_and_accept_apply_to_all_canvases(window, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from xrd_workbench.ui_qt.debug_dialog import DebugDialog
    ready(window)
    def reject(dialog):
        assert not dialog.oit_rotate_check.isChecked()
        assert not dialog.oit_always_check.isChecked()
        dialog.oit_rotate_check.setChecked(False)
        dialog.oit_always_check.setChecked(True)
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(DebugDialog, 'exec', reject)
    window.open_debug()
    assert_policy(window, False, False)
    def accept(dialog):
        dialog.oit_rotate_check.setChecked(False)
        dialog.oit_always_check.setChecked(True)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(DebugDialog, 'exec', accept)
    window.open_debug()
    assert_policy(window, False, True)


def test_shift_right_click_confirms_shared_transparency_policy(window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog
    from unit_cell_gui import DisplayOptions
    from xrd_workbench.ui_qt.debug_features import DebugFeatures
    from xrd_workbench.ui_qt.transparency_dialog import TransparencyDialog

    ready(window)
    canvas = window.pages[STRUCTURES].structure_viewer.canvas
    choices = iter((QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted))
    opened = []

    def choose(dialog):
        opened.append(dialog.windowTitle())
        assert not dialog.controls.oit_rotate_check.isChecked()
        assert not dialog.controls.oit_always_check.isChecked()
        dialog.controls.oit_rotate_check.setChecked(True)
        assert_policy(window, False, False)
        return next(choices)

    monkeypatch.setattr(TransparencyDialog, 'exec', choose)
    QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=canvas.rect().center())
    assert not opened
    for expected in (False, True):
        QTest.mouseClick(canvas, Qt.MouseButton.RightButton,
                         Qt.KeyboardModifier.ShiftModifier, canvas.rect().center())
        canvas.set_display_options(DisplayOptions())
        assert_policy(window, expected, False)
    assert len(opened) == 2
    restored = DebugFeatures(window.debug_features.settings)
    assert restored.weighted_blended_oit_when_rotate
    assert not restored.weighted_blended_oit
