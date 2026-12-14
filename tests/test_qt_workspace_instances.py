"""Native multi-instance commands and project/tab persistence."""
import numpy as np
import pytest
from threading import Event
from time import monotonic

from qt_test_support import PYSIDE_AVAILABLE, QApplication
from test_qt_sessions import window, ready
from test_sessions import project
from xrd_workbench.models.project import WORKSPACES, VIEWER, STRUCTURES, POLES, RSM
from xrd_workbench.io.session_codec import encode

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason='PySide6 is unavailable')


@pytest.mark.parametrize('kind', WORKSPACES)
def test_native_duplicate_new_radiation_and_reset(window, kind):
    ready(window)
    original = window.project.instance(kind)
    page = window.pages[kind]
    page.radiation_selector.combo.setCurrentIndex(page.radiation_selector.combo.findData('co_ka1'))
    duplicate = window.create_workspace(kind, duplicate=True)
    copy = window.pages[duplicate]
    assert window.current_workspace() == duplicate
    assert window.project.instance(duplicate).assigned == original.assigned
    assert copy.radiation_settings is not page.radiation_settings
    assert copy.radiation_selector.combo.currentData() == 'co_ka1'
    copy.radiation_selector.combo.setCurrentIndex(copy.radiation_selector.combo.findData('cu_ka12'))
    assert page.radiation_selector.combo.currentData() == 'co_ka1'
    assert all(window.project.instance(ws).radiation.profile_key == 'cu_ka1' for ws in WORKSPACES if ws != kind)
    if kind == VIEWER:
        assert copy.analysis is not page.analysis
        copy.analysis.clear_peaks()
        assert page.analysis.peaks
    elif kind == STRUCTURES:
        copy.structure_viewer.state.camera.zoom = 3
        assert page.structure_viewer.state.camera.zoom != 3
    elif kind == POLES:
        copy.calculated.state.user_rotation[0, 0] = .5
        assert page.calculated.state.user_rotation[0, 0] != .5
    elif kind == 'rietveld':
        copy.store.instance.state.x_shift = .05
        assert page.store.instance.state.x_shift == 0.
    else:
        copy.calculated.state.targets['hkl'] = (3, 2, 1)
        assert page.calculated.state.targets['hkl'] != (3, 2, 1)
    accepted = window.project.context(duplicate).analysis.peaks
    assert window.reset_tab()
    assert window.current_workspace() == duplicate
    assert window.pages[duplicate].radiation_selector.combo.currentData() == 'cu_ka1'
    assert window.project.instance(duplicate).assigned == original.assigned
    assert window.project.context(duplicate).analysis.peaks == accepted
    assert page.radiation_selector.combo.currentData() == 'co_ka1'
    empty = window.create_workspace(duplicate)
    assert not window.project.instance(empty).assigned
    assert window.pages[empty].radiation_selector.combo.currentData() == 'cu_ka1'
    assert window.sections.tabText(window.sections.indexOf(window.pages[empty])).endswith(' 3')


def test_context_menu_targets_inactive_header(window):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMenu
    ready(window)
    window._activate_workspace(VIEWER)
    previous = window.current_workspace()
    observations = []
    def choose_duplicate():
        menu = next(menu for menu in window.findChildren(QMenu) if menu.isVisible())
        observations.append((previous == window.current_workspace(), len(menu.actions())))
        menu.actions()[0].trigger()
        menu.close()
    QTimer.singleShot(0, choose_duplicate)
    index = window.sections.indexOf(window.pages[STRUCTURES])
    window._workspace_menu(window.sections.tabBar().tabRect(index).center())
    assert observations == [(True, 4)]
    created = window.current_workspace()
    assert created != STRUCTURES
    assert window.project.instance(created).kind == STRUCTURES
    assert window.project.instance(created).assigned == window.project.instance(STRUCTURES).assigned


def test_local_replace_and_project_reload_keep_distinct_working_data(window, project, tmp_path):
    ready(window)
    store, _, source, *_ = project
    original = window.pages[VIEWER]
    x, y = source.payload.x.copy(), source.payload.y.copy()
    duplicate = window.create_workspace(VIEWER, duplicate=True)
    page = window.pages[duplicate]
    page.select_uid(source.uid)
    item = page.items[source.uid]
    item.x_shift, item.y_factor = .45, 2
    page.viewer_state.result_mode = 'replace'
    page.apply_processing_result()
    np.testing.assert_array_equal(source.payload.x, x)
    np.testing.assert_array_equal(original.items[source.uid].scan.x, x)
    np.testing.assert_allclose(page.items[source.uid].scan.x, x+.45)
    np.testing.assert_allclose(page.items[source.uid].scan.y, y*2)
    second_copy = window.create_workspace(duplicate, duplicate=True)
    saved = window.pages[second_copy]
    saved.items[source.uid].x_shift = .2
    saved.apply_processing_result()
    saved.radiation_selector.combo.setCurrentIndex(saved.radiation_selector.combo.findData('co_ka1'))
    # Moving tabs must change order, never the identity used for commands.
    window.sections.tabBar().moveTab(window.sections.indexOf(saved), 0)
    assert window.current_workspace() == second_copy
    order = list(window.project.instances)
    path = tmp_path/'multi.xrdproject'
    assert window.save_project_as(path), window.test_errors
    assert window.open_project(path), window.test_errors
    ready(window)
    assert list(window.project.instances) == order
    assert window.current_workspace() == second_copy
    assert window.pages[second_copy].radiation_selector.combo.currentData() == 'co_ka1'
    np.testing.assert_allclose(window.pages[second_copy].items[source.uid].scan.x, x+.65)
    np.testing.assert_allclose(window.pages[duplicate].items[source.uid].scan.x, x+.45)
    np.testing.assert_allclose(window.pages[VIEWER].items[source.uid].scan.x, x)
    assert not window.test_errors


def test_tab_load_and_queued_import_target_duplicate(window, project, tmp_path):
    ready(window)
    source = project[2]
    uid = window.create_workspace(VIEWER, duplicate=True)
    page = window.pages[uid]
    page.items[source.uid].x_shift = .7
    path = tmp_path/'viewer.xrdtab'
    assert window.save_tab(path)
    baseline = encode(window.project.viewer)
    page.items[source.uid].x_shift = 4
    assert window.load_tab(path), window.test_errors
    ready(window)
    assert window.current_workspace() == uid
    assert window.pages[uid].items[source.uid].x_shift == .7
    assert encode(window.project.viewer) == baseline
    scan = tmp_path/'queued.xy'
    scan.write_text('10 20\n11 30\n12 25\n', encoding="utf-8")
    window.open_external_files([str(scan)], activate=False)
    window._activate_workspace(STRUCTURES)
    window._external_import_timer.stop()
    window._import_external_files()
    doc = next(doc for doc in window.project.documents.values() if doc.source == scan)
    assert window.project.is_assigned(doc.uid, uid)
    assert not window.project.is_assigned(doc.uid, VIEWER)
    window.send_to_viewer(doc.payload)
    assert window.current_workspace() == uid
    assert window.pages[uid]._selected_uid() == doc.uid
    assert not window.test_errors


def test_reset_duplicate_retires_running_worker_without_touching_original(window, monkeypatch):
    from PySide6.QtTest import QTest
    from xrd_workbench.ui_qt.viewer import workers
    ready(window)
    uid = window.create_workspace(VIEWER, duplicate=True)
    old = window.pages[uid]
    old._phase_thread_pool.waitForDone(5000)
    QApplication.instance().processEvents()
    started, release = Event(), Event()
    calculate = workers.calculate_reflections
    def delayed(*args, **kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(8)
        return calculate(*args, **kwargs)
    monkeypatch.setattr(workers, 'calculate_reflections', delayed)
    original = encode(window.project.viewer)
    try:
        old._row_cache.clear()
        old._draw(preserve_view=True)
        deadline = monotonic()+5
        while not started.is_set() and monotonic() < deadline:
            QTest.qWait(10)
        assert started.is_set()
        begin = monotonic()
        assert window.reset_tab()
        assert monotonic()-begin < 1.5
        assert window.pages[uid] is not old
        assert old._phase_calculations_closed
    finally:
        release.set()
        old._phase_thread_pool.waitForDone(5000)
    QApplication.instance().processEvents()
    assert encode(window.project.viewer) == original
    assert not window.test_errors


def test_queued_import_does_not_retarget_a_tab_removed_by_project_loading(window, tmp_path):
    ready(window)
    baseline = tmp_path/'without-duplicate.xrdproject'
    assert window.save_project_as(baseline)
    uid = window.create_workspace(VIEWER)
    source = tmp_path/'late.xy'
    source.write_text('10 20\n11 30\n12 25\n', encoding="utf-8")
    window.open_external_files([str(source)], activate=False)
    window._external_import_timer.stop()
    assert window.open_project(baseline), window.test_errors
    assert uid not in window.project.instances
    window._import_external_files()
    assert all(doc.source != source for doc in window.project.documents.values())
    assert not window.test_errors
