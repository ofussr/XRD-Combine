"""Native import, read-only source curves and phase links in the series editor."""
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui, settle
from test_pdcif import PROFILE, SECOND, PHASE, PHASE2
from xrd_workbench.models.project import RIETVELD, VIEWER

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")


def test_profile_and_series(ui, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox
    from xrd_workbench.ui_qt.pdcif_dialog import PowderProfileDialog
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    p = ui.root / "example.pdcif"
    p.write_text(PROFILE+PHASE+SECOND+PHASE2, encoding="utf-8")
    window = ui.window
    docs = window.import_paths([str(p)], workspace=RIETVELD)
    settle(ui)
    assert len(docs) == 4 and messages
    page = window.pages[RIETVELD]
    assert [row.phase_uids for row in page.state.patterns] == [[docs[0].uid], [docs[1].uid]]
    assert page.radiation_settings.lines()[0][1] == 1.54
    assert not window.project.instance(RIETVELD).session_fields.get("results")
    patterns = list(page.series.prepare())
    assert len(patterns) == 2 and patterns[1][0].options["excluded"] == [(22., 23.)]
    panel = window.project_panel
    panel.refresh()
    item, = panel.tree.findItems(docs[2].name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)
    panel.tree.setCurrentItem(item)
    assert not panel.pdcif_button.isHidden()
    panel.pdcif_button.click()
    dialog = panel.findChild(PowderProfileDialog)
    assert dialog.tabs.count() == 5 and dialog.residual is not None
    assert dialog.tabs.widget(1).model().rowCount() == 6
    dialog.close()
    assert len(window.import_paths([str(p)], workspace=VIEWER)) == 4
    settle(ui)
    assert len(ui.store.documents) == 4
    viewer = ui.viewer
    window.open_refinement(viewer, viewer.items[docs[2].uid], viewer.viewer_state.visible_phases())
    editor = window.pages[window.current_workspace()].editor
    assert len(editor.sources) == 1 and editor.sources[0][0] == docs[0].uid
    assert editor.setup_fit()[1]["excluded"] == [(22., 23.)]


def test_all_phase_markers_in_source_profile(ui):
    from xrd_workbench.ui_qt.pdcif_dialog import PowderProfileDialog
    from test_sessions import files
    path = ui.root / "markers.cif"
    pattern = PROFILE.replace("1 Si#a 100.0(1)", "1 Si#a 60.0(1)\n2 Si#b 40.0(1)")
    pattern = pattern.replace("1 1 1 3.14 1", "1 1 1 4.0 1\n1 2 0 3.7 2")
    path.write_text(PHASE+PHASE2+pattern, encoding="utf-8")
    doc = files().load_path(ui.store, path)[-1]
    dialog = PowderProfileDialog(ui.window, doc)
    labels = [curve.name() for curve in dialog.plot.listDataItems()]
    assert "Phase A  60.0(1) %" in labels
    assert "Phase B  40.0(1) %" in labels
    dialog.close()
