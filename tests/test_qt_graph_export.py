"""Public controls, Qt vector output and profiles without external fixtures."""
from pathlib import Path
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui, settle
from test_whole_pattern import phase, X, BG, pattern, INST, LINES, refine
from test_sessions import files, assign_text_axis
from xrd_workbench.models.project import VIEWER, RIETVELD
from xrd_workbench.localization import CATALOGS
from xrd_workbench.io.powder_result import instrument_record

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="Qt unavailable")


def prepare(ui, tmp_path):
    p = phase(tmp_path, "fluorite")
    path = tmp_path / "powder.xy"
    np.savetxt(path, np.c_[X, BG + .003*pattern(p)])
    service = files()
    data = service.load_path(ui.store, path)[0]
    assign_text_axis(data.payload, "2Theta", assumed=False)
    doc = service.load_path(ui.store, p.document.source)[0]
    for obj in (data, doc):
        ui.store.assign(obj.uid, VIEWER)
    settle(ui)
    v = ui.viewer
    v.store.viewer.selected_uid = data.uid
    v.radiation_settings.profile_key = "cu_ka12"
    v._update_buttons()
    return v, data, doc


def test_new_labels_keep_session_identity():
    assert RIETVELD == "rietveld"
    assert [CATALOGS[k]["text.rietveld"] for k in ("en", "fr", "ru")] == [
        "Refinement", "Affinement", "Уточнение"]


def test_viewer_exports_reference_positions_without_inventing_fractions(ui, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from PySide6.QtGui import QImage
    from PySide6.QtSvg import QSvgRenderer
    viewer, data, doc = prepare(ui, tmp_path)
    assert "Refinement" in viewer.powder_button.text()
    viewer.figure_button.click()
    w = viewer.figure_window
    assert w.isVisible() and w.data.bands[0].marks
    assert w.data.bands[0].curve is None and w.data.calculated is None
    assert w.data.bands[0].name == doc.name
    w.pixels.setValue(1200)
    w.title.setText("Фазы & линии <1>")
    w.low.setValue(70.)
    w.high.setValue(69.)
    assert not w.png.isEnabled() and not w.svg.isEnabled()
    w.low.setValue(25.)
    assert w.png.isEnabled() and w.svg.isEnabled()
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path/"plot"), "")))
    w.png.click()
    w.svg.click()
    png = QImage(str(tmp_path/"plot.png"))
    assert not png.isNull() and png.width() == 1200
    svg = tmp_path/"plot.svg"
    root = ElementTree.parse(svg).getroot()
    assert root.findtext("{*}title") == w.title.text()
    assert root.findall(".//{*}path")
    assert not root.findall(".//{*}image")
    assert QSvgRenderer(str(svg)).isValid()
    np.testing.assert_array_equal(w.data.measured, data.payload.y)
    w.close()


def test_measured_and_refined_profiles_have_distinct_channels(ui, tmp_path):
    from xrd_workbench.ui_qt.graph_export import GraphExport, Figure
    phases = [phase(tmp_path, k) for k in ("zincite", "corundum")]
    y = BG + .001*pattern(phases[0]) + .002*pattern(phases[1])
    fit = refine(X, y, phases, LINES, instrument=INST, excluded=((41., 42.),))
    data = Figure.from_fit("Two phases", X, y, ("A", "B"), fit, "")
    assert all(any(66.3 < m.x < 66.6 for m in band.marks) for band in data.bands)
    assert np.isnan(data.difference[(X >= 41) & (X <= 42)]).all()
    np.testing.assert_allclose(data.calculated, data.background + sum(b.curve for b in data.bands))
    w = GraphExport(ui.window, data)
    w.low.setValue(65.91)
    w.high.setValue(69.55)
    w.show()
    ui.app.processEvents()
    assert w.preview.style_data.detail == pytest.approx((65.91, 69.55))
    w.diff.click()
    w.parts.click()
    assert not w.preview.style_data.difference and not w.preview.style_data.parts
    assert not w.preview.grab().isNull()
    w.close()


def test_instrument_only_applies_to_matching_scan_and_radiation(ui, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    v, data, doc = prepare(ui, tmp_path)
    item = v.items[data.uid]
    path = tmp_path/"profile.json"
    path.write_text(json.dumps(instrument_record(vars(INST), v.radiation_settings.lines(), "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a: (str(path), "")))
    v.instrument_button.click()
    assert v._resolution_for(item).W == INST.W
    assert v._resolution_for(v.items[doc.uid]) is None
    v.radiation_settings.profile_key = "cu_ka1"
    assert v._resolution_for(item) is None
    v.radiation_settings.profile_key = "cu_ka12"
    v.instrument_clear.click()
    assert v._resolution_for(item) is None


def test_overlap_retains_both_phases_and_unweighted_cell_marks(ui):
    from xrd_workbench.ui_qt.phase_figure import Mark, Band, Figure
    a = Band("A", (Mark(41., None, "(1 0 0)", "Cu"),))
    b = Band("B", (Mark(41., 3., "(1 1 1)", "Cu"), Mark(36., .01, "(0 0 1)", "Cu")))
    obj = Figure("Cell", X, BG, (a, b))
    assert [m.x for band in obj.bands for m in band.visible(10)] == [41., 41.]
    low, high = obj.detail_range()
    assert low < 41. < high
