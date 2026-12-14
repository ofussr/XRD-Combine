"""Closing real instances preserves sources and honours saved-result boundaries."""
from threading import Event
from time import monotonic

import pytest
import numpy as np

from qt_test_support import PYSIDE_AVAILABLE, QApplication
from test_qt_sessions import window, ready
from test_sessions import project
from test_analysis import peak_values
from xrd_workbench.io.session_codec import encode
from xrd_workbench.models.project import WORKSPACES, VIEWER, STRUCTURES

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason='PySide6 is unavailable')


@pytest.mark.parametrize('kind', WORKSPACES)
def test_close_original_keeps_remaining_instance_and_project_sources(window, kind, tmp_path):
    ready(window)
    copy = window.create_workspace(kind, duplicate=True)
    documents = dict(window.project.documents)
    expected = encode(window.project.instance(copy).state)
    window._confirm_close_workspace = lambda uid: True
    assert window.close_workspace(kind)
    assert kind not in window.pages and kind not in window.project.instances
    assert window.project.documents == documents
    assert encode(window.project.instance(copy).state) == expected
    assert window.current_workspace() == copy  # Closing an inactive tab preserves selection.
    assert not window.close_workspace(copy)
    path = tmp_path/'closed.xrdproject'
    assert window.save_project_as(path)
    order = list(window.project.instances)
    assert window.open_project(path), window.test_errors
    ready(window)
    assert list(window.project.instances) == order and kind not in window.pages
    assert window.current_workspace() == copy
    assert window.create_workspace(copy) in window.pages


def test_close_active_chooses_right_then_left_and_ignores_stale_import(window, tmp_path):
    ready(window)
    uid = window.create_workspace(VIEWER)
    order = list(window.project.instances)
    right = order[order.index(uid)+1]
    assert window.close_workspace(uid)
    assert window.current_workspace() == right
    uid = window.create_workspace(VIEWER)
    window.sections.tabBar().moveTab(window.sections.indexOf(window.pages[uid]), window.sections.count()-1)
    left = list(window.project.instances)[-2]
    source = tmp_path/'late.xy'
    source.write_text('10 20\n11 30\n12 25\n', encoding="utf-8")
    window.open_external_files([str(source)], activate=False)
    window._external_import_timer.stop()
    assert window.close_workspace(uid)
    assert window.current_workspace() == left
    window._import_external_files()
    assert all(doc.source != source for doc in window.project.documents.values())


@pytest.mark.parametrize('accept', [False, True])
def test_context_close_inactive_tab_confirms_loss_without_switching(window, accept):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMenu, QMessageBox
    from xrd_workbench.localization import tr
    ready(window)
    uid = window.create_workspace(VIEWER, duplicate=True)
    window._activate_workspace(STRUCTURES)
    original = encode(window.project.viewer)
    observations = []
    def answer():
        dialog = next(box for box in window.findChildren(QMessageBox) if box.isVisible())
        observations.append(window.current_workspace())
        role = QMessageBox.ButtonRole.DestructiveRole if accept else QMessageBox.ButtonRole.RejectRole
        next(button for button in dialog.buttons() if dialog.buttonRole(button) == role).click()
    def choose_close():
        menu = next(menu for menu in window.findChildren(QMenu) if menu.isVisible())
        close = next(action for action in menu.actions() if action.text() == tr('workspace.close'))
        assert close.isEnabled()
        QTimer.singleShot(0, answer)
        close.trigger()
        menu.close()
    QTimer.singleShot(0, choose_close)
    index = window.sections.indexOf(window.pages[uid])
    window._workspace_menu(window.sections.tabBar().tabRect(index).center())
    assert observations == [STRUCTURES]
    assert (uid in window.pages) is not accept
    assert window.current_workspace() == STRUCTURES
    assert encode(window.project.viewer) == original


@pytest.mark.parametrize('tab', [False, True])
def test_successful_save_suppresses_prompt_until_results_change(window, project, tmp_path, tab):
    ready(window)
    uid = window.create_workspace(VIEWER, duplicate=True)
    save = window.save_tab if tab else window.save_project_as
    assert save(tmp_path/('saved.xrdtab' if tab else 'saved.xrdproject'))
    prompts = []
    window._confirm_close_workspace = lambda target: prompts.append(target) or False
    analysis = window.project.instance(uid).analysis
    analysis.add_peak(project[2].uid, '2Theta', **peak_values())
    assert not window.close_workspace(uid)
    assert prompts == [uid]
    assert save(tmp_path/('again.xrdtab' if tab else 'again.xrdproject'))
    assert window.close_workspace(uid)
    assert prompts == [uid]


def test_local_replace_requires_confirmation_and_does_not_change_source(window, project, tmp_path):
    ready(window)
    uid = window.create_workspace(VIEWER, duplicate=True)
    page = window.pages[uid]
    assert window.save_project_as(tmp_path/'before.xrdproject')
    page.select_uid(project[2].uid)
    page.items[project[2].uid].x_shift = .4
    page.viewer_state.result_mode = 'replace'
    page.apply_processing_result()
    source = project[2].payload
    window._confirm_close_workspace = lambda target: False
    assert not window.close_workspace(uid)
    window._confirm_close_workspace = lambda target: True
    assert window.close_workspace(uid)
    assert window.project.documents[project[2].uid].payload is source
    np.testing.assert_array_equal(window.pages[VIEWER].items[project[2].uid].scan.x, source.x)
    np.testing.assert_array_equal(window.pages[VIEWER].items[project[2].uid].scan.y, source.y)


def test_close_running_worker_is_nonblocking(window, monkeypatch):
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
    window._confirm_close_workspace = lambda target: True
    try:
        old._row_cache.clear()
        old._draw(preserve_view=True)
        deadline = monotonic()+5
        while not started.is_set() and monotonic() < deadline:
            QTest.qWait(10)
        assert started.is_set()
        begin = monotonic()
        assert window.close_workspace(uid)
        assert monotonic()-begin < 1.5
        assert old._phase_calculations_closed
    finally:
        release.set()
        old._phase_thread_pool.waitForDone(5000)
    QApplication.instance().processEvents()
    window.theme_controller.set_mode('dark', persist=False)
    window.theme_controller.set_mode('light', persist=False)
    assert uid not in window.project.instances
    assert not window.test_errors


def test_failed_save_and_sibling_tab_load_do_not_mark_unsaved_results_saved(window, project, tmp_path, monkeypatch):
    from xrd_workbench.ui_qt import session_actions
    ready(window)
    uid = window.create_workspace(VIEWER, duplicate=True)
    path = tmp_path/'saved-viewer.xrdtab'
    assert window.save_tab(path)
    sibling = window.create_workspace(uid, duplicate=True)
    window.project.instance(sibling).analysis.add_peak(project[2].uid, '2Theta', **peak_values())
    prompts = []
    window._confirm_close_workspace = lambda target: prompts.append(target) or False
    with monkeypatch.context() as change:
        def fail(*args, **kwargs):
            raise OSError('test save failed')
        change.setattr(session_actions, 'write_session', fail)
        assert not window.save_tab(tmp_path/'failed.xrdtab')
    assert not window.close_workspace(sibling)
    window._activate_workspace(uid)
    assert window.load_tab(path)
    ready(window)
    assert not window.close_workspace(sibling)
    assert prompts == [sibling, sibling]
    assert window.close_workspace(uid)
