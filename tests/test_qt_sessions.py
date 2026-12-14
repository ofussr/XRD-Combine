"""Native save/open commands reconstruct real widgets from portable files."""
from time import monotonic, sleep
from pathlib import Path
import json

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE, QApplication
from test_sessions import project
from xrd_workbench.atom_styles import apply_session_colours, palette, custom_colours
from xrd_workbench.io.session_codec import encode
from xrd_workbench.localization import set_language
from xrd_workbench.models.project import VIEWER, STRUCTURES, POLES, RSM
from xrd_workbench.services.sessions import SessionCancelled, write_session

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason='PySide6 is unavailable')


@pytest.fixture
def window(project, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings, QEvent
    from PySide6.QtWidgets import QMessageBox
    from xrd_workbench.ui_qt.main_window import MainWindow
    from xrd_workbench.ui_qt.theme import ThemeController
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path/'ui.ini'), QSettings.Format.IniFormat)
    theme = ThemeController(app, settings)
    errors = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: errors.append(args[1:]))
    before_colours = palette(), custom_colours()
    current = MainWindow(store=project[0], file_service=project[1], theme_controller=theme)
    current._confirm_exit = lambda: True
    current.test_errors = errors
    current.show()
    app.processEvents()
    yield current
    current.close()
    for uid, page in current.pages.items():
        if current.project.instance(uid).kind == VIEWER:
            page._phase_thread_pool.waitForDone(5000)
    current.deleteLater()
    theme.set_mode('system', persist=False)
    theme.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    apply_session_colours(*before_colours)
    set_language('en')


def ready(window):
    deadline = monotonic() + 10
    viewers = [page for uid, page in window.pages.items() if window.project.instance(uid).kind == VIEWER]
    while (window.structure_preparation.busy or any(page._pending_row_jobs for page in viewers)) and monotonic() < deadline:
        QApplication.instance().processEvents()
        # Let the Python scene-preparation worker run between event batches.
        sleep(.01)
    assert not window.structure_preparation.busy
    for page in viewers:
        page._phase_thread_pool.waitForDone(5000)
    QApplication.instance().processEvents()


def test_native_project_reopens_scientific_state_appearance_and_views(window, project, tmp_path):
    store, service, scan, phase, cell, derived = project
    window.theme_controller.set_mode('dark', persist=False)
    window.sections.setCurrentIndex(2)
    window.toggle_project_panel()
    ready(window)
    pole = window.pages[POLES].calculated
    pole.state.selected_hkl = (2, 2, 0)
    pole.state.selected_layer_index = 1
    pole.rotation_vars[2].set('27')
    pole.apply_exact_rotation()
    structure = window.pages[STRUCTURES].structure_viewer
    structure.canvas.zoom_by(1)
    saved_camera = structure.state.camera.zoom
    saved_rotation = pole.state.user_rotation.copy()
    plot = window.pages[VIEWER].pyqtgraph_plot
    plot.apply_settings(line_width=3.5, grid_enabled=False, grid_alpha=.2,
        x_limits=(22, 35), y_limits=(1, 90), custom_x_label='Measured angle',
        custom_y_label='Counts', legend_enabled=False, x_major_ticks=True,
        x_minor_ticks=True, y_major_ticks=False, y_minor_ticks=True)
    pattern = window.pages[STRUCTURES].calculated_pattern.pyqtgraph_plot
    pattern.custom_x_label, pattern.line_width = 'Calculated angle', 4.0
    path = tmp_path/'session.xrdproject'
    assert window.save_project_as(path), window.test_errors
    assert set(window.session_actions) == {'open_project', 'save_project', 'save_project_as', 'load_tab', 'save_tab', 'reset_tab'}
    previous = window.project
    window.project.assign(derived.uid, VIEWER, False)
    window.theme_controller.set_mode('light', persist=False)
    assert window.open_project(path), window.test_errors
    ready(window)
    fresh = window.project
    assert fresh is not previous
    assert window.current_workspace() == POLES
    assert window.theme_controller.mode == 'dark'
    assert not window._drawer_visible
    assert len(fresh.analysis.peaks) == 2
    assert fresh.viewer.items[derived.uid].visible is False
    assert fresh.viewer.items[derived.uid].x_shift == .11
    assert fresh.viewer.phase_scan.orientations[phase.uid].phi_zero == 12.3
    assert window.pages[STRUCTURES].structure_viewer.canvas.zoom == saved_camera
    assert window.pages[POLES].calculated.state.selected_hkl == (2, 2, 0)
    assert window.pages[POLES].calculated.state.selected_layer_index == 1
    np.testing.assert_allclose(window.pages[POLES].calculated.state.user_rotation, saved_rotation)
    assert fresh.rsm.calculated.viewports['angular'] == ((30, 31), (60, 61))
    assert window._project_path == path
    plot = window.pages[VIEWER].pyqtgraph_plot
    assert plot.appearance is fresh.viewer.plot.appearance
    assert (plot.line_width, plot.grid_enabled, plot.legend_enabled) == (3.5, False, False)
    assert plot.custom_x_label == 'Measured angle' and plot.custom_y_label == 'Counts'
    assert plot.x_minor_ticks and not plot.y_major_ticks and plot.y_minor_ticks
    pattern = window.pages[STRUCTURES].calculated_pattern.pyqtgraph_plot
    assert pattern.custom_x_label == 'Calculated angle' and pattern.line_width == 4.0
    assert window.save_project()
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    calls = []
    window._save_session = lambda path, tab: calls.append((path, tab)) or True
    window.activateWindow()
    window.setFocus()
    QApplication.instance().processEvents()
    QTest.keyClick(window, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert calls == [(path, False)] # Retranslation/reloading must not duplicate shortcuts.
    assert not window.test_errors
    assert previous._listeners == [] # Old widgets and preparer cannot react to later edits.


def test_native_tab_import_keeps_other_workspace_analysis_and_comparison(window, project, tmp_path):
    store, service, scan, phase, cell, derived = project
    ready(window)
    window.open_comparison()
    comparison = window.comparison_dialog
    assert comparison is not None
    window.sections.setCurrentIndex(1)
    path = tmp_path/'structures.xrdtab'
    assert window.save_tab(path)
    original_peaks = tuple(store.analysis.peaks)
    viewer_before = encode(store.viewer)
    store.structures.viewer.atom_scale_percent = 170
    assert window.load_tab(path), window.test_errors
    ready(window)
    assert window.current_workspace() == STRUCTURES
    assert window.project.structures.viewer.atom_scale_percent != 170
    assert encode(window.project.viewer) == viewer_before
    assert tuple(window.project.analysis.peaks) == original_peaks
    assert window.comparison_dialog is comparison
    assert comparison.page is not None
    assert not window.test_errors


def test_failed_open_and_cancel_leave_live_project_and_widgets_intact(window, project, tmp_path):
    path = tmp_path/'broken.xrdproject'
    assert window.save_project_as(path)
    original_store, original_pages = window.project, window.pages
    data = json.loads(path.read_text(encoding="utf-8"))
    data['schema_version'] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not window.open_project(path)
    assert window.project is original_store and window.pages is original_pages
    assert window.test_errors
    window.test_errors.clear()
    assert window.save_project_as(path)
    project[2].source.unlink()
    def cancel(issue):
        raise SessionCancelled()
    assert not window.open_project(path, resolver=cancel)
    assert window.project is original_store and window.pages is original_pages
    assert not window.test_errors


def test_new_features_keep_active_project_and_unknown_tabs_are_read_only(window, project, tmp_path):
    from xrd_workbench.ui_qt.saved_records import SavedRecordsDialog, PreservedTab
    path = tmp_path / 'future.xrdproject'
    original = window.project
    ready(window)
    assert window.save_project_as(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['required_features'] = ['future.lines.v2']
    path.write_text(json.dumps(data), encoding='utf-8')
    assert not window.open_project(path)
    assert window.project is original and 'future.lines.v2' in str(window.test_errors)
    data.pop('required_features')
    data['tabs'].insert(1, {'id': 'future', 'kind': 'two_cifs', 'version': 1, 'data': {'a': 42}})
    data['active_tab'] = 'future'
    curve = {'version': 1, 'kind': 'scan', 'axis': '2Theta', 'x_unit': 'deg', 'y_unit': 'counts',
             'x': [10, 11, 12], 'y': [100, 120, 110]}
    data['documents'].append({'uid': 'instrument', 'kind': 'scan', 'version': 1,
                              'data': {}, 'source_format': 'vendor', 'representation': curve})
    path.write_text(json.dumps(data), encoding='utf-8')
    assert window.open_project(path), window.test_errors
    ready(window)
    assert isinstance(window.sections.widget(1), PreservedTab)
    assert window.current_workspace() == 'future'
    assert not window.session_actions['reset_tab'].isEnabled()
    dialog = SavedRecordsDialog(window.project, window)
    np.testing.assert_array_equal(dialog.plot.listDataItems()[0].getData()[1], curve['y'])
    dialog.close()
    assert window.save_project()
    assert json.loads(path.read_text(encoding='utf-8'))['tabs'][1] == data['tabs'][1]
    window._activate_workspace(VIEWER)
    assert window.session_actions['reset_tab'].isEnabled()


def test_structure_view_caption_and_actual_normal(window):
    from xrd_workbench.services.orientation import view_normal
    from xrd_workbench.services.pole_figure import pole_display_orientation, rotation_x
    ready(window)
    page = window.pages[STRUCTURES].structure_viewer
    page.hkl_editor.setText('25 3 14')
    page.apply_center()
    assert '(25 3 14)' in page.view_label.text() and 'color:' in page.view_label.text()
    page.relative_inputs[0].setValue(.0001)
    page.apply_relative_rotation()
    assert 'color:' not in page.view_label.text() and '≈' in page.view_label.text()
    page.direction_buttons['a*'].click()
    assert '(1 0 0)' in page.view_label.text() and 'color:' in page.view_label.text()
    page.direction_buttons['b'].click()
    hkl, _ = view_normal(page.crystal, page.base_rotation)
    assert ' '.join(map(str, hkl)) in page.view_label.text()
    page.orientation_from_canvas(pole_display_orientation(rotation_x(.0001) @ page.base_rotation))
    page.finish_mouse_rotation()
    assert 'color:' not in page.view_label.text()


def _example_menu(window):
    from xrd_workbench.localization import tr
    menu = window.menuBar()
    for key in ('text.file', 'session.examples', 'text.rietveld'):
        menu = next(action.menu() for action in menu.actions() if action.text() == tr(key))
    return menu


def test_refinement_examples_menu_and_history(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from xrd_workbench.application_resources import example_project
    from xrd_workbench.localization import get_language, tr
    from xrd_workbench.models.project import RIETVELD
    for language in ('en', 'ru', 'fr'):
        set_language(language)
        window.retranslate()
        assert [a.text() for a in _example_menu(window).actions()] == [
            tr('session.example_start'), tr('session.example_solved')]
    monkeypatch.setattr(window, '_confirm_example', lambda: True)
    window.theme_controller.set_mode('dark', persist=False)
    size = window.size()
    monkeypatch.chdir(tmp_path)
    _example_menu(window).actions()[0].trigger()
    ready(window)
    assert window.current_workspace() == VIEWER
    assert window._project_path is None
    assert len(window.project.documents) == 3
    viewer = window.pages[VIEWER]
    assert viewer._selected_item().scan.y.size == 5001
    assert viewer.powder_button.isEnabled()
    viewer.powder_button.click()
    editor = window.pages[RIETVELD].editor
    assert len(editor.sources) == 2 and editor.history.count() == 0
    assert [line[2] for line in editor.lines] == [1, .5]
    _example_menu(window).actions()[1].trigger()
    ready(window)
    assert not window.test_errors
    assert window.current_workspace() == RIETVELD
    assert window._project_path is None
    assert get_language() == 'fr' and window.theme_controller.mode == 'dark'
    assert window.size() == size
    editor = window.pages[RIETVELD].editor
    assert editor.history.count() == 7
    for idx, rwp in enumerate([31.484, 19.664, 12.852, 4.896, 4.544, 3.575, 3.449]):
        editor.history.setCurrentIndex(idx)
        editor.recall.click()
        assert editor.latest['data']['rwp'] * 100 == pytest.approx(rwp, abs=.00051)
    assert editor.latest['data']['fractions'] == pytest.approx([.400244, .599756], abs=.00001)
    assert len(editor.setup_fit()[1]['vary']) == 15
    solution = example_project('solved')
    original = solution.read_bytes()
    copy = tmp_path / 'Уточнение 1.xrdproject'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(copy), ''))
    window.session_actions['save_project'].trigger()
    assert window._project_path == copy and copy.exists()
    assert solution.read_bytes() == original
    assert window.open_project(copy)
    ready(window)
    assert window.pages[RIETVELD].editor.history.count() == 7
    assert not window.test_errors


def test_example_replacement_prompt_and_read_only_templates(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from xrd_workbench.application_resources import example_project
    from xrd_workbench.ui_qt import session_actions
    original = window.project

    def respond(role):
        def answer(dialog):
            next(b for b in dialog.buttons() if dialog.buttonRole(b) == role).click()
            return 0
        monkeypatch.setattr(QMessageBox, 'exec', answer)

    respond(QMessageBox.ButtonRole.RejectRole)
    assert not window.open_example('start')
    assert window.project is original
    respond(QMessageBox.ButtonRole.AcceptRole)
    monkeypatch.setattr(window, 'save_project', lambda: False)
    assert not window.open_example('start')
    assert window.project is original
    respond(QMessageBox.ButtonRole.DestructiveRole)
    assert window.open_example('start')
    ready(window)
    assert window.project is not original
    monkeypatch.setattr(session_actions, 'write_session', lambda *a, **k: pytest.fail('overwriting template'))
    assert not window.save_project_as(example_project('solved'))
    assert not window.save_tab(example_project('start'))
    assert window._project_path is None and len(window.test_errors) == 2


def test_example_missing_resource_and_relocated_install(window, tmp_path, monkeypatch):
    from xrd_workbench.ui_qt import session_actions
    original = window.project
    build = window._build_central_widget

    def check_worker_order(*, install):
        widget = build(install=install)
        viewer = window.pages[VIEWER]
        assert viewer._deferred_phase_jobs
        assert viewer._phase_thread_pool.activeThreadCount() == 0
        assert window.structure_preparation._active_task is None
        return widget

    monkeypatch.setattr(window, '_build_central_widget', check_worker_order)
    with monkeypatch.context() as change:
        change.setattr(session_actions, 'example_project', lambda key: None)
        assert not window.open_example('start')
        assert window.project is original and window.test_errors
    window.test_errors.clear()
    monkeypatch.setattr(window, '_confirm_example', lambda: True)
    assert window.open_example('start')
    ready(window)
    copy = tmp_path / 'copy.xrdproject'
    assert window.save_project_as(copy)
    data = json.loads(copy.read_text(encoding='utf-8'))
    for doc in data['documents']:
        src = doc['source']
        src['relative'] = None
        src['absolute'] = str(tmp_path / 'old version' / 'examples/refinement/01_Input'
                              / Path(src['absolute']).name)
    # Also simulate moving between Windows and a POSIX host.
    data['documents'][0]['source']['absolute'] = (
        r'C:\old installation\examples\refinement\01_Input\00_Mixture.pdcif')
    copy.write_text(json.dumps(data), encoding='utf-8')
    assert window.open_project(copy, resolver=lambda issue: pytest.fail(str(issue)))
    ready(window)
    assert window.pages[VIEWER]._deferred_phase_jobs is None
    assert len(window.pages[VIEWER]._row_cache) == 2
    assert len(window.project.documents) == 3
    assert not window.test_errors
