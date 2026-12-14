"""Viewer → worker → session → re-use, on a generated measurement only."""
import time

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui, settle
from test_sessions import files, assign_text_axis
from test_whole_pattern import phase, X, BG, pattern, INST, LINES
from xrd_workbench.models.project import VIEWER
from xrd_workbench.services.sessions import write_session, load_session
from xrd_workbench.io.powder_result import fingerprint, write_profile

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="Qt unavailable")


def test_viewer_refines_and_replays(ui, tmp_path):
    from PySide6.QtCore import Qt
    from xrd_workbench.ui_qt.powder_dialog import PowderDialog
    p = phase(tmp_path, "fluorite")
    path = tmp_path / "powder.xy"
    np.savetxt(path, np.c_[X, BG + .003*pattern(p, shift=.012)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    for obj in (data, doc):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    viewer = ui.viewer
    viewer.radiation_settings.profile_key = "cu_ka12"
    assert viewer.powder_button.isEnabled()
    dialog = PowderDialog(viewer, viewer.items[data.uid], [viewer.items[doc.uid]])
    dialog.show()
    dialog.set_values(vars(INST))
    dialog.table.item(dialog.entries()["zero"], 0).setCheckState(Qt.CheckState.Checked)
    dialog.run_button.click()
    deadline = time.monotonic()+30.
    while dialog.job and time.monotonic()<deadline:
        ui.app.processEvents()
        time.sleep(.01)
    assert dialog.result is not None, dialog.status.text()
    assert dialog.result.rwp < 1e-6
    assert dialog.result.parameters["zero"] == pytest.approx(.012, abs=.0001)
    assert dialog.save.isEnabled()
    dialog.keep()
    dialog.keep()
    assert dialog.history.count() == 1
    dialog.set_values(dict(zero=.18))
    dialog.restore()
    assert dialog.export.isEnabled()
    assert "p0.scale" in dialog.details.toPlainText()
    write_profile(tmp_path / "restored.csv", dialog.x, dialog.y, dialog.result)
    table = np.loadtxt(tmp_path / "restored.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(table[:, 2], dialog.y, rtol=1e-6)
    assert dialog.setup_fit()[1]["initial"]["zero"] == pytest.approx(.012)
    out = tmp_path / "fit.xrdproject"
    write_session(out, ui.store, viewer.radiation_settings)
    store = load_session(out, service).store
    fit, = store.instance(VIEWER).session_fields["results"]
    loaded = store.documents[data.uid].payload
    assert fit["data"]["fingerprint"] == fingerprint(
        loaded.x, loaded.y, [store.documents[doc.uid].payload], viewer.radiation_settings.lines())
    assert store.referenced_by_saved_data(doc.uid)
    assert fit["data"]["fractions"] == [1.]
    assert fit["references"][1]["uid"] == doc.uid
    assert fit["data"]["parameters"]["zero"] == pytest.approx(.012)
    assert fit["curves"][0]["y"] == pytest.approx((BG+.003*pattern(p, shift=.012)).tolist())
    dialog.y[0] += 5
    dialog.restore()
    assert "changed" in dialog.status.text()
    dialog.close()


def test_attach_cell_phase_keeps_refined_metric_and_refreshes_table(ui, tmp_path):
    from xrd_workbench.ui_qt.powder_dialog import PowderDialog
    from xrd_workbench.cell_phase import create_cell_phase_document
    from xrd_workbench.space_groups import setting_from_user_text

    p = phase(tmp_path, "fluorite")
    path = tmp_path / "powder.xy"
    np.savetxt(path, np.c_[X, BG + .003*pattern(p)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    empty = ui.store.add_cell_phase(create_cell_phase_document(
        "Indexed", setting_from_user_text("Fm-3m"), (5.46, 5.46, 5.46, 90., 90., 90.)))
    for obj in (data, doc, empty):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    viewer = ui.viewer
    viewer.items[doc.uid].visible = False
    dialog = PowderDialog(viewer, viewer.items[data.uid], [viewer.items[empty.uid]])
    assert dialog.mode.currentData() == "pawley"
    dialog.set_values({"p0.a": 5.463})
    dialog.mode.setCurrentIndex(0)
    assert not dialog.run_button.isEnabled()
    dialog.phase_table.setCurrentCell(0, 0)
    dialog.attach_cif()
    assert dialog.run_button.isEnabled(), dialog.status.text()
    assert "p0.Ca1.occ" in dialog.entries()
    assert dialog.setup_fit()[1]["initial"]["p0.a"] == pytest.approx(5.463)
    assert empty.payload.cell[0] == 5.46
    assert doc.payload.diffraction.cell[0] == 5.4649
    dialog.close()


def test_native_tab_transfer_run_duplicate_reload(ui, tmp_path):
    from PySide6.QtCore import Qt
    from test_analysis import peak_values
    from xrd_workbench.models.background import BackgroundAnchors
    from xrd_workbench.models.project import RIETVELD
    from xrd_workbench.ui_qt.rietveld_page import RietveldPage
    p = phase(tmp_path, "fluorite")
    path = tmp_path / "powder.xy"
    np.savetxt(path, np.c_[X, BG + .003*pattern(p, shift=.012)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    for obj in (data, doc):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    v = ui.viewer
    v.radiation_settings.profile_key = "cu_ka12"
    v.analysis.set_background(data.uid, BackgroundAnchors("2Theta", .3, X[::100], BG[::100]))
    v.analysis.add_peak(data.uid, "2Theta", **peak_values(27.5))
    v.items[data.uid].x_shift = .027
    v.powder_button.click()
    ui.app.processEvents()
    assert ui.window.current_workspace() == RIETVELD
    page = ui.window.pages[RIETVELD]
    e = page.editor
    assert e.isVisible() and not e.isWindow()
    assert e.use_hint.isChecked() and len(e.peaks) == 1
    assert e.peaks[0][0] == pytest.approx(27.527)
    assert e.lines == v.radiation_settings.lines()
    assert page.radiation_settings is not v.radiation_settings
    assert np.allclose(e.x, X+.027)
    e.estimate_w()
    e.use_hint.setChecked(False)
    e.set_values(vars(INST))
    e.table.item(e.entries()["zero"], 0).setCheckState(Qt.CheckState.Checked)
    e.run_button.click()
    ui.window._activate_workspace(VIEWER)
    deadline = time.monotonic()+30.
    while e.job and time.monotonic()<deadline:
        ui.app.processEvents()
        time.sleep(.01)
    assert e.result and e.result.converged, e.status.text()
    assert e.result.parameters["zero"] == pytest.approx(.039, abs=1.e-5)
    assert e.history.count() == 1
    assert v.items[data.uid].x_shift == .027 and v.analysis.peaks
    e.slit.setText("240 0.5 18")
    e.phase_table.item(0, 3).setText("4")
    e.rebuild()
    key, = [k for k in e.entries() if ".H" in k]
    e.set_values({key: .013})
    clone = ui.window.create_workspace(RIETVELD, duplicate=True)
    twin = ui.window.pages[clone].editor
    assert twin.result and twin.slit.text() == "240 0.5 18"
    assert twin.setup_fit()[1]["initial"][key] == pytest.approx(.013)
    twin.slit.clear()
    assert e.slit.text() and not twin.slit.text()
    for scope in ("project", RIETVELD):
        out = tmp_path / ("native.xrdproject" if scope == "project" else "native.xrdtab")
        write_session(out, ui.store, page.radiation_settings, scope=scope)
        store = load_session(out, service).store
        loaded = RietveldPage(store.context(RIETVELD), store.instance(RIETVELD).radiation)
        assert loaded.editor.result, loaded.editor.status.text()
        assert np.allclose(loaded.editor.result.calculated, e.result.calculated)
        assert loaded.editor.figure_button.isEnabled()
        loaded.editor.figure_button.click()
        preview = loaded.editor.figure_window
        assert np.allclose(preview.data.calculated, e.result.calculated)
        assert preview.data.bands[0].marks
        preview.close()
        assert loaded.editor.slit.text() == "240 0.5 18"
        assert loaded.editor.setup_fit()[1]["initial"][key] == pytest.approx(.013)
        assert len(loaded.state.peaks) == 1 and loaded.state.background is not None
        loaded.deleteLater()
    ui.window._activate_workspace(VIEWER)
    v.powder_button.click()
    other = ui.window.current_workspace()
    assert other not in (RIETVELD, clone) and ui.window.pages[other].editor.history.count() == 0
    assert e.history.count() == 1


def test_tab_from_indexed_cell_and_scan_replacement(ui, tmp_path):
    from xrd_workbench.models.project import RIETVELD
    from xrd_workbench.cell_phase import create_cell_phase_document
    from xrd_workbench.space_groups import setting_from_user_text
    from xrd_workbench.ui_qt.rietveld_page import RietveldPage
    from xrd_workbench.io.session_codec import SessionFormatError
    import json
    p = phase(tmp_path, "fluorite")
    service = files()
    cell = ui.store.add_cell_phase(create_cell_phase_document(
        "Indexed", setting_from_user_text("Fm-3m"), (5.46, 5.46, 5.46, 90., 90., 90.)))
    scans = []
    for name in ("first", "second"):
        path = tmp_path / (name+".xy")
        np.savetxt(path, np.c_[X, BG + .003*pattern(p)])
        scan = service.load_path(ui.store, path)[0]
        assign_text_axis(scan.payload, "2Theta", assumed=False)
        scans.append(scan)
    ui.store.assign(scans[0].uid, RIETVELD)
    ui.store.assign(cell.uid, RIETVELD)
    ui.window._activate_workspace(RIETVELD)
    ui.app.processEvents()
    page = ui.window.pages[RIETVELD]
    e = page.editor
    assert e.mode.currentData() == "pawley"
    e.set_values({"p0.a": 5.463})
    doc = service.load_path(ui.store, p.document.source)[0]
    assert page.editor is e
    e.attach.setCurrentIndex(e.attach.findData(doc.uid))
    e.attach_cif()
    assert e.mode.currentData() == "rietveld"
    assert page.state.phase_uids == [doc.uid]
    assert ui.store.instance(RIETVELD).assigned == {scans[0].uid, doc.uid}
    assert e.setup_fit()[1]["initial"]["p0.a"] == pytest.approx(5.463)
    assert cell.payload.cell[0] == 5.46
    tab = tmp_path/"indexed.xrdtab"
    write_session(tab, ui.store, page.radiation_settings, scope=RIETVELD)
    store = load_session(tab, service).store
    fresh = RietveldPage(store.context(RIETVELD), store.instance(RIETVELD).radiation)
    assert fresh.editor.setup_fit()[1]["initial"]["p0.a"] == pytest.approx(5.463)
    fresh.deleteLater()
    raw = json.loads(tab.read_text(encoding="utf-8"))
    raw["tabs"][0]["state"]["fields"]["phase_uids"] = [scans[0].uid]
    tab.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionFormatError):
        load_session(tab, service)
    e.run()
    worker = e.job
    assert worker is not None
    ui.store.assign(scans[1].uid, RIETVELD)
    assert worker.stop.is_set()
    assert page.editor is not e and page.state.scan_uid == scans[1].uid
    assert page.radiation_selector.isEnabled()
    assert ui.store.instance(RIETVELD).assigned == {scans[1].uid, doc.uid}
    assert not page.state.draft and not page.state.last_result
    # Finish delivery of the cancelled job before tearing down its Qt objects.
    from PySide6.QtCore import QThreadPool
    assert QThreadPool.globalInstance().waitForDone(5000)
    ui.app.processEvents()
    assert not page.state.draft and not page.state.last_result


def test_automatic_run_optics_and_replay(ui, tmp_path):
    from PySide6.QtCore import Qt
    from xrd_workbench.ui_qt.powder_dialog import PowderDialog
    p = phase(tmp_path, "fluorite")
    path = tmp_path / "powder.xy"
    np.savetxt(path, np.c_[X, BG+.003*pattern(p, shift=.012)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    for obj in (data, doc):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    viewer = ui.viewer
    viewer.radiation_settings.profile_key = "cu_ka12"
    item = viewer.items[data.uid]
    item.scan.metadata["powder_optics"] = dict(radius_mm=145., fixed_slit_deg=.25)
    dialog = PowderDialog(viewer, item, [viewer.items[doc.uid]])
    dialog.show()
    assert "footprint" not in dialog.setup_fit()[1]
    dialog.optics_button.click()
    assert dialog.slit.text().split() == ["145.0", "0.25"]
    with pytest.raises(ValueError):
        dialog.setup_fit()
    dialog.slit.insert("20")
    assert dialog.setup_fit()[1]["footprint"].length_mm == 20
    dialog.slit.clear()
    dialog.set_values(vars(INST))
    dialog.table.item(dialog.entries()["zero"], 0).setCheckState(Qt.CheckState.Checked)
    dialog.auto_button.click()
    assert not dialog.auto_button.isEnabled() and not dialog.run_button.isEnabled()
    deadline = time.monotonic()+30.
    while dialog.job and time.monotonic()<deadline:
        ui.app.processEvents()
        time.sleep(.01)
    assert dialog.result and dialog.result.converged, dialog.status.text()
    assert dialog.auto_button.isEnabled() and dialog.run_button.isEnabled()
    assert dialog.result.parameters["zero"] == pytest.approx(.012)
    dialog.keep()
    dialog.restore()
    row = dialog.latest["data"]
    assert row["config"]["automatic"] and row["history"][-1]["vary"] == ["zero"]
    assert [h["accepted"] for h in row["history"]] == [True, True]
    assert row["history"][-1]["fractions"] == [1.]
    assert dialog.details.toPlainText().count("Rwp") >= 3
    dialog.close()


def test_calibration_fixed_profile_and_phase_draft(ui, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog
    from xrd_workbench.models.project import RIETVELD
    from xrd_workbench.ui_qt.rietveld_page import RietveldPage
    from xrd_workbench.services.whole_pattern import automatic_plan, Link, PROFILE_KEYS
    import json
    p = phase(tmp_path, "fluorite")
    path = tmp_path / "powder.xy"
    np.savetxt(path, np.c_[X, BG+.003*pattern(p)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    for obj in (data, doc):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    ui.viewer.radiation_settings.profile_key = "cu_ka12"
    ui.viewer.powder_button.click()
    ui.app.processEvents()
    page = ui.window.pages[RIETVELD]
    e = page.editor
    e.profile_mode.setCurrentIndex(1)
    def field(name, column):
        return e.table.item(e.entries()[name], column)
    assert not field("p0.a", 0).flags() & Qt.ItemFlag.ItemIsEnabled
    assert field("U", 0).flags() & Qt.ItemFlag.ItemIsEnabled
    e.equal_fcj.setChecked(True)
    field("fcj_s", 2).setText(".023")
    assert float(field("fcj_h", 2).text()) == .023
    phases, opts = e.setup_fit()
    assert opts["links"] == [Link("fcj_h", "fcj_s")]
    assert "fcj_s" in automatic_plan(phases, **{k: opts[k] for k in ("links", "initial", "profile_mode")})[-1][1]
    e.mono.setText("26.6")
    target = tmp_path / "profile.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(target), ""))
    e.save_inst()
    payload = json.loads(target.read_text())
    assert payload["version"] == 2 and "displacement" not in payload["instrument"]
    e.equal_fcj.setChecked(False)
    e.profile_mode.setCurrentIndex(0)
    field("W", 0).setCheckState(Qt.CheckState.Checked)
    field("W", 3).setText("0.1")
    e.set_values({"displacement": .015, "W": .15})
    e.load_inst()
    assert e.mono.isReadOnly() and e.equal_fcj.isChecked() and not e.equal_fcj.isEnabled()
    assert e.profile_mode.currentData() == "fixed"
    for key in PROFILE_KEYS:
        assert not field(key, 0).flags() & Qt.ItemFlag.ItemIsEnabled
        assert not field(key, 2).flags() & Qt.ItemFlag.ItemIsEditable
    assert field("displacement", 0).flags() & Qt.ItemFlag.ItemIsEnabled
    e.phase_table.item(0, 6).setCheckState(Qt.CheckState.Checked)
    e.phase_table.item(0, 1).setText("120")
    e.rebuild()
    phases, opts = e.setup_fit()
    assert opts["bounds"]["W"][0] < opts["initial"]["W"]
    assert phases[0].stephens and opts["initial"]["displacement"] == .015
    assert opts["initial"]["fcj_s"] == opts["initial"]["fcj_h"] == .023
    assert not opts["links"] and not opts["vary"]
    assert set(automatic_plan(phases, profile_mode="fixed")[-1][1]) == {
        "p0.a", "p0.size_nm", "p0.S400", "p0.S220"}
    tab = tmp_path / "calibrated.xrdtab"
    write_session(tab, ui.store, page.radiation_settings, scope=RIETVELD)
    store = load_session(tab, service).store
    fresh = RietveldPage(store.context(RIETVELD), store.instance(RIETVELD).radiation)
    new_phases, new_opts = fresh.editor.setup_fit()
    assert new_opts == opts and new_phases[0].stephens
    assert fresh.editor.mono.isReadOnly() and fresh.editor.equal_fcj.isChecked()
    fresh.deleteLater()


def test_rule_forms_and_geometry(ui, tmp_path):
    from xrd_workbench.services.whole_pattern import parameters, Link, Geometry
    from xrd_workbench.ui_qt.powder_rules import RulesDialog, RuleForm
    p = phase(tmp_path, "fluorite")
    dlg = RulesDialog(ui.window, [p], list(parameters([p])), {})
    link = RuleForm(dlg, "link")
    link.dest.setCurrentIndex(link.dest.findData("p0.F1.B"))
    box = link.terms[0][0]
    box.setCurrentIndex(box.findData("p0.Ca1.B"))
    link.mult.setText("0,8")
    dlg.rows.append(link.value())
    linear = RuleForm(dlg, "linear")
    linear.terms[0][0].setCurrentIndex(linear.terms[0][0].findData("p0.F1.B"))
    linear.add_term("p0.Ca1.B", -1.)
    linear.target.setText("0")
    dlg.rows.append(linear.value())
    for name in ("distance", "angle"):
        form = RuleForm(dlg, name)
        form.images[1][0].setCurrentIndex(0)
        form.images[1][1][0].setValue(1)
        if name == "angle":
            form.images[2][0].setCurrentIndex(0)
            form.images[2][1][0].setValue(1)
            form.images[2][1][1].setValue(1)
        else:
            form.target.setText("5.4649")
        dlg.rows.append(form.value())
        assert RuleForm(dlg, name, dlg.rows[-1][1]).value() == dlg.rows[-1]
    dlg.refresh()
    extra = dlg.value()
    assert Link(**extra["links"][0]).multiplier == .8
    assert extra["restraints"][0]["terms"] == {"p0.F1.B": 1., "p0.Ca1.B": -1.}
    from xrd_workbench.services.powder_model import PhaseModel
    m = PhaseModel(p, 0, "rietveld")
    values = {k: v.value for k, v in parameters([p]).items()}
    assert all(abs(Geometry(**g).residual(values, [m])) < 1e-7 for g in extra["geometry"])
    dlg.table.selectRow(0)
    dlg.move(1)
    dlg.remove()
    assert "links" not in dlg.value()
    dlg.deleteLater()


def test_refine_mixed_site_save_reopen_and_export(ui, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog
    from xrd_workbench.models.project import RIETVELD, STRUCTURES
    from xrd_workbench.ui_qt.powder_rules import RulesDialog, RuleForm
    from xrd_workbench.ui_qt.rietveld_page import RietveldPage
    from test_whole_pattern import ktn_text
    p = phase(tmp_path, "ktn", ktn_text())
    target = phase(tmp_path, "reference", ktn_text(.63, .33))
    path = tmp_path / "ktn.xy"
    np.savetxt(path, np.c_[X, BG+.002*pattern(target)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    for obj in (data, doc):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    ui.viewer.radiation_settings.profile_key = "cu_ka12"
    ui.viewer.powder_button.click()
    ui.app.processEvents()
    page = ui.window.pages[RIETVELD]
    e = page.editor
    e.set_values({"p0.Ta1.B": .67})
    e.table.item(e.entries()["p0.Ta1.B"], 0).setCheckState(Qt.CheckState.Checked)
    e.adp_boxes[0].setCurrentIndex(e.adp_boxes[0].findData("U"))
    row = e.entries()["p0.Ta1.Uiso"]
    assert float(e.table.item(row, 2).text()) == pytest.approx(.67/(8*np.pi**2))
    assert e.table.item(row, 0).checkState() == Qt.CheckState.Checked
    e.adp_boxes[0].setCurrentIndex(e.adp_boxes[0].findData("B"))
    assert float(e.table.item(e.entries()["p0.Ta1.B"], 2).text()) == pytest.approx(.67)
    e.adp_boxes[0].setCurrentIndex(e.adp_boxes[0].findData("tensor"))
    assert "p0.Ta1.U11" in e.entries()
    e.set_values(vars(INST))
    e.profile_mode.setCurrentIndex(2)
    a, b = "p0.Ta1.occ", "p0.Nb1.occ"

    def choose_sum(dlg):
        form = RuleForm(dlg, "sum")
        assert form.dest.currentData() == b
        source = form.terms[0][0]
        assert source.currentData() == a
        form.total.setText("0,96")
        dlg.rows.append(form.value())
        dlg.refresh()
        dlg.accept()
        return dlg.result()

    monkeypatch.setattr(RulesDialog, "exec", choose_sum)
    e.rules_button.click()
    e.table.item(e.entries()[a], 0).setCheckState(Qt.CheckState.Checked)
    assert not e.table.item(e.entries()[b], 0).flags() & Qt.ItemFlag.ItemIsEnabled
    assert float(e.table.item(e.entries()[b], 2).text()) == pytest.approx(.46)
    assert not e.cif_button.isEnabled()
    assert e.stability.isEnabled() and not e.stability.isChecked()
    e.stability.setChecked(True)
    e.auto_button.click()
    deadline = time.monotonic()+60
    while e.job and time.monotonic() < deadline:
        ui.app.processEvents()
        time.sleep(.01)
    assert e.result and e.result.converged, e.status.text()
    assert e.result.parameters[a] == pytest.approx(.63, abs=1e-6)
    assert e.result.parameters[b] == pytest.approx(.33, abs=1e-6)
    assert e.cif_button.isEnabled() and e.open_cif_button.isEnabled()
    assert "4.000%" in e.details.toPlainText()
    checks = e.result.diagnostics["stability"]
    assert len(checks["restarts"]) == 2 and checks["control"]["points"] > 10
    assert "Stability check" in e.details.toPlainText()
    # Draft and last accepted calculation are distinct.
    e.set_values({a: .51})
    e.table.setCurrentCell(e.entries()[a], 2)
    assert "0.5 → 0.63" in e.filters.description.text()
    e.filters.group.setCurrentIndex(e.filters.group.findData("linked"))
    assert not e.table.isRowHidden(e.entries()[b]) and e.table.isRowHidden(e.entries()[a])
    e.filters.group.setCurrentIndex(0)
    import csv
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *args: (str(tmp_path/"params"), args[3].split(";;")[1]))
    e.export_result()
    with (tmp_path/"params.csv").open(encoding="utf-8-sig") as file:
        by_key = {r["parameter"]:r for r in csv.DictReader(file)}
    assert by_key[a]["role"] == "refined" and by_key[b]["role"] == "linked"
    assert float(by_key[a]["result"]) == pytest.approx(.63, abs=1e-6)
    assert by_key[a]["initial"] == "0.5"
    tab = tmp_path/"structure.xrdtab"
    write_session(tab, ui.store, page.radiation_settings, scope=RIETVELD)
    stored = load_session(tab, service).store
    fresh = RietveldPage(stored.context(RIETVELD), stored.instance(RIETVELD).radiation)
    phases, opts = fresh.editor.setup_fit()
    assert phases[0].adp == "tensor" and opts["links"][0].offset == .96
    assert opts["initial"][a] == .51
    assert fresh.editor.latest["data"]["parameters"][a] == pytest.approx(.63, abs=1e-6)
    assert fresh.editor.stability.isChecked()
    assert fresh.editor.latest["data"]["diagnostics"]["stability"]["spread"] == checks["spread"]
    assert fresh.editor.cif_button.isEnabled()
    fresh.deleteLater()
    destination = tmp_path/"refined.cif"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(destination), ""))
    e.open_cif_button.click()
    ui.app.processEvents()
    assert destination.exists(), e.status.text()
    assert ui.window.current_workspace() == STRUCTURES
    saved = ui.store.documents[ui.window.pages[STRUCTURES].active_uid]
    assert saved.uid != doc.uid
    ta = next(t for t in saved.payload.crystal.atoms if t.label == "Ta1")
    assert ta.occupancy == pytest.approx(.63, abs=1e-6) and ta.u_star is not None
    assert ui.store.instance(RIETVELD).assigned == {data.uid, doc.uid}
    assert p.document.source.read_text() == ktn_text()
    # Rebuild from the actual Structures document, without reusing the old crystal.
    from xrd_workbench.services.powder_model import Instrument, Phase, PhaseModel
    from xrd_workbench.services.whole_pattern import _factors
    m = PhaseModel(Phase(saved.payload), 0, "rietveld")
    m.footprint = None
    m.prepare(e.x, e.lines, _factors(), None, 8.)
    values = {k:v.value for k,v in m.params.items()}
    inst = Instrument(**{k:e.result.parameters[k] for k in vars(Instrument())})
    y = e.result.background+e.result.amplitudes[0]*m.columns(e.x, values, inst)[0][:,0]
    np.testing.assert_allclose(y, e.result.calculated, rtol=1.e-8, atol=1.e-6)


def test_reliability_details_are_conditional_and_optional():
    from xrd_workbench.ui_qt.powder_diagnostics import diagnostic_lines

    assert diagnostic_lines({"fractions": [.35, .65]}) == ([], [])
    data = dict(fractions=[.35, .65], fraction_esd=[.002, .002],
                diagnostics={"residual": dict(pairs=98, dw=.5, lag1=.75, structured=True)})
    details, messages = diagnostic_lines(data)
    assert any("Systematic errors" in text for text in details)
    assert any("correlated" in text for text in messages)
    data.update(at_bounds=["Y"], fraction_esd=None)
    details, messages = diagnostic_lines(data)
    assert any("withheld" in text for text in details)
    assert all("Systematic errors" not in text for text in details)


def test_series_viewer_selection_reorder_run_save_and_replay(ui, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog
    from xrd_workbench.ui_qt.rietveld_page import RietveldPage
    from xrd_workbench.models.project import RIETVELD
    import json
    p = phase(tmp_path, "fluorite")
    service = files()
    scans = []
    for i in [1, 4]:
        path = tmp_path / f"series{i}.xy"
        np.savetxt(path, np.c_[X, BG + .003*i*pattern(p, shift=.012)])
        data = service.load_path(ui.store, path)[0]
        assign_text_axis(data.payload, "2Theta", assumed=False)
        ui.store.assign(data.uid, VIEWER)
        scans.append(data.uid)
    doc = service.load_path(ui.store, p.document.source)[0]
    ui.store.assign(doc.uid, VIEWER)
    settle(ui)
    v = ui.viewer
    v.radiation_settings.profile_key = "cu_ka12"
    monkeypatch.setattr("xrd_workbench.ui_qt.powder_series.select_scans", lambda viewer, items, selected: items)
    v.powder_button.click()
    settle(ui)
    page = ui.window.pages[RIETVELD]
    s = page.series
    assert s and s.grid.rowCount() == 2
    assert set(s.state.scans) == set(scans)
    original = s.state.scans
    s.grid.item(0, 1).setText("10,5")
    s.grid.item(1, 1).setText("22")
    s.axis.setText("Time, s")
    s.move(1)
    assert s.coordinates() == [22., 10.5] and s.state.scans == original[::-1]
    s.grid.item(0, 2).setCheckState(Qt.CheckState.Unchecked)
    assert not s.run_button.isEnabled() and not s.common.isEnabled()
    s.grid.item(0, 2).setCheckState(Qt.CheckState.Checked)
    s.auto.setChecked(False)
    s.open_row(0)
    e = s.editor
    e.set_values(vars(INST))
    assert e.table.isColumnHidden(3)
    e.filters.bounds.click()
    assert not e.table.isColumnHidden(3)
    e.filters.search.setText("zero")
    e.filters.mark.click()
    assert e.setup_fit()[1]["vary"] == ["zero"]
    s.copy.click()
    s.tabs.setCurrentIndex(0)
    assert s.shared.count() == 1
    before = s.state.patterns[0].draft.copy()
    assert before["parameters"]["zero"][0] == "1"
    s.grid.item(0, 2).setCheckState(Qt.CheckState.Unchecked)
    s.grid.item(0, 2).setCheckState(Qt.CheckState.Checked)
    assert s.state.patterns[0].draft == before and s.shared.count() == 1
    s.shared.item(0).setCheckState(Qt.CheckState.Checked)

    def await_fit():
        until = time.monotonic()+25
        while s.job and time.monotonic() < until:
            ui.app.processEvents()
            time.sleep(.01)
        assert not s.job and s.saved, s.status.text()

    s.run_button.click()
    await_fit()
    assert s.saved[0]["statistics"]["shared"] == ["zero"]
    assert s.saved[0]["statistics"]["rwp"] < 1e-6
    s.metric.setCurrentIndex(s.metric.findData("zero"))
    assert s.values[0]["zero"][0] == pytest.approx(.012, abs=1e-6)
    assert s.table.rowCount() == 2
    assert list(s.plot.listDataItems()[0].xData) == [22., 10.5]
    for suffix in ("json","csv"):
        output = tmp_path / ("export."+suffix)
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a: (str(output), ""))
        s.export(suffix == "json")
        assert "Time, s" in output.read_text(encoding="utf-8-sig")
    exported = json.loads((tmp_path/"export.json").read_text())
    assert exported["mode"] == "joint" and exported["phase_indices"] == [[0], [0]]
    assert exported["phase_names"] == [doc.name] and "warnings" in exported["columns"]
    assert "series_Rwp" in (tmp_path/"export.csv").read_text(encoding="utf-8-sig")
    s.open_row(1)
    assert s.editor.latest and s.editor.export.isEnabled()
    assert s.editor.setup_fit()[1]["initial"]["zero"] == pytest.approx(.012, abs=1e-6)
    s.tabs.setCurrentIndex(0)
    old = s.opts["result"]
    s.mode.setCurrentIndex(1)
    s.run_button.click()
    s.stop.click()
    await_fit()
    assert s.opts["result"] == old
    s.run_button.click()
    await_fit()
    assert s.opts["result"] != old and s.saved[0]["mode"] == "sequential"
    assert s.saved[0]["statistics"]["carried"][1]["zero"] == pytest.approx(.012, abs=1e-6)
    for scope in ("project", RIETVELD):
        out = tmp_path/("series.xrdproject" if scope == "project" else "series.xrdtab")
        write_session(out, ui.store, page.radiation_settings, scope=scope)
        store = load_session(out, service).store
        loaded = RietveldPage(store.context(RIETVELD), store.instance(RIETVELD).radiation)
        assert loaded.series.saved == s.saved, loaded.series.status.text()
        assert loaded.series.coordinates() == [22.,10.5]
        loaded.series.open_row(0)
        assert loaded.series.editor.latest["data"]["config"]["series_mode"] == "sequential"
        loaded.shutdown()
        loaded.deleteLater()
    clone = ui.store.create_instance(RIETVELD, duplicate=True)
    clone.state.patterns[0].draft["degree"] = 20
    assert s.state.patterns[0].draft["degree"] != 20
    ui.store.assign(original[0], RIETVELD, False)
    assert not s.state.patterns and s.state.scan_uid == original[1]
    ui.store.assign(original[0], RIETVELD, additive=True)
    assert s.state.patterns[0].draft and s.state.patterns[0].last_result


@pytest.mark.parametrize("operation", ["unassign", "delete", "select"])
def test_single_survivor_keeps_only_its_selected_phases(ui, tmp_path, operation):
    from xrd_workbench.models.project import RIETVELD
    from xrd_workbench.ui_qt.powder_dialog import default_draft
    service = files()
    store = ui.store
    scans = []
    for i in [1, 2]:
        path = tmp_path / f"series{i}.xy"
        np.savetxt(path, np.c_[X, BG+i])
        data = service.load_path(store, path)[0]
        assign_text_axis(data.payload, "2Theta", assumed=False)
        store.assign(data.uid, RIETVELD, additive=True)
        scans.append(data.uid)
    for name in ("fluorite", "zincite"):
        doc = service.load_path(store, phase(tmp_path, name).document.source)[0]
        store.assign(doc.uid, RIETVELD)
    survivor = store.rietveld.patterns[1]
    survivor.phase_uids = [doc.uid]
    survivor.draft = default_draft([(doc.uid, doc.name, doc.payload)])
    survivor.draft["degree"] = 9
    if operation == "unassign":
        store.assign(scans[0], RIETVELD, False)
    elif operation == "delete":
        store.remove(scans[0])
    else:
        store.assign(scans[1], RIETVELD)
    path = tmp_path/"survivor.xrdtab"
    write_session(path, store, store.instance(RIETVELD).radiation, scope=RIETVELD)
    for check in (store, load_session(path, service).store):
        state = check.rietveld
        assert state.scan_uid == scans[1] and state.phase_uids == [doc.uid]
        assert not state.patterns and state.draft["degree"] == 9
        assert check.instance(RIETVELD).assigned == {scans[1], doc.uid}
