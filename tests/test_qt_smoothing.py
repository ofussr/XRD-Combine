"""Smooth and Fourier filter windows in the Viewer."""

from __future__ import annotations

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui  # noqa: F401
from test_smoothing import noisy
from xrd_workbench.models.analysis import SmoothingSettings
from xrd_workbench.models.project import VIEWER
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.smoothing import smooth

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")


def _scan(ui):
    x, _clean, y = noisy()
    doc = ui.store.add_scan(Scan1D("noisy", x, y, ui.root / "noisy.xy"))
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    viewer.store.viewer.selected_uid = doc.uid
    viewer._refresh_tree()
    return viewer, doc


def test_smooth_window_previews_applies_and_removes(ui):
    viewer, doc = _scan(ui)
    item = viewer.items[doc.uid]
    assert viewer.smooth_button.isEnabled()
    assert not viewer.smooth_search_check.isEnabled()
    viewer.open_smoothing()
    dialog = viewer._smoothing_dialog
    assert dialog is not None and not dialog.isModal()
    assert viewer._smoothed_curve(item, 0) is not None          # live preview
    assert viewer.analysis.smoothing_for(doc.uid, "2Theta") is None
    dialog.method_combo.setCurrentIndex(dialog.method_combo.findData("savgol"))
    dialog.window_spin.setValue(9)
    dialog.apply_button.click()
    settings = viewer.analysis.smoothing_for(doc.uid, "2Theta")
    assert settings == SmoothingSettings("savgol", window=9, order=2)
    assert viewer._smoothing_dialog is None
    x, y = viewer._smoothed_curve(item, 0)
    expected = smooth(item.scan.y, settings)
    np.testing.assert_allclose(y, expected, rtol=1e-6)   # log scale: the renderer takes logs

    assert viewer.smooth_search_check.isEnabled() and viewer.smooth_search_check.isChecked()
    assert not viewer.smooth_fit_check.isChecked()
    viewer.smooth_fit_check.setChecked(True)
    assert viewer.analysis.smoothing_for(doc.uid, "2Theta").fit
    viewer.smooth_remove_button.click()
    assert viewer.analysis.smoothing_for(doc.uid, "2Theta") is None
    assert viewer._smoothed_curve(item, 0) is None


def test_closing_the_window_discards_the_preview(ui):
    viewer, doc = _scan(ui)
    viewer.open_smoothing()
    viewer._smoothing_dialog.reject()
    assert viewer._smoothing_dialog is None
    assert viewer._smoothed_curve(viewer.items[doc.uid], 0) is None


def test_fourier_window_keeps_a_band_and_cuts_out_a_selection(ui):
    viewer, doc = _scan(ui)
    viewer.open_fourier_filter()
    dialog = viewer._smoothing_dialog
    n = viewer.items[doc.uid].scan.y.size
    assert dialog.high_spin.maximum() == n
    dialog.high_spin.setValue(n // 2)
    dialog.select_band(int(0.6 * n), int(0.7 * n))
    dialog.cut_button.click()
    assert dialog.cuts_list.count() == 1
    dialog.apply_button.click()
    settings = viewer.analysis.smoothing_for(doc.uid, "2Theta")
    assert settings.method == "fourier"
    assert settings.band == pytest.approx((0.0, (n // 2) / n))
    assert len(settings.cuts) == 1
    assert settings.cuts[0] == pytest.approx((int(0.6 * n) / n, int(0.7 * n) / n))


def test_smoothed_curve_can_be_saved_as_a_file(ui, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    viewer, doc = _scan(ui)
    settings = SmoothingSettings("whittaker", strength=1.0)
    viewer.analysis.set_smoothing(doc.uid, "2Theta", settings)
    target = tmp_path / "smoothed.xy"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "XY (*.xy)")))
    viewer.smooth_save_button.click()
    data = np.loadtxt(target)
    np.testing.assert_allclose(data[:, 1], smooth(viewer.items[doc.uid].scan.y, settings),
                               rtol=1e-6)


def test_fourier_spectrum_is_drawn_with_pyqtgraph(ui):
    import sys
    import pyqtgraph as pg
    viewer, doc = _scan(ui)
    viewer.open_fourier_filter()
    dialog = viewer._smoothing_dialog
    n = viewer.items[doc.uid].scan.y.size
    assert isinstance(dialog.spectrum_plot, pg.PlotWidget)
    source = open(sys.modules["xrd_workbench.ui_qt.smoothing_dialog"].__file__, encoding="utf-8").read()
    assert "matplotlib" not in source
    # The kept band is a region bound both ways to the spin boxes.
    dialog.high_spin.setValue(n // 2)
    assert dialog.band_region.getRegion() == pytest.approx((0, n // 2))
    dialog.band_region.setRegion((5, n // 3))
    dialog.band_region.sigRegionChangeFinished.emit(dialog.band_region)
    assert (dialog.low_spin.value(), dialog.high_spin.value()) == (5, n // 3)
    # A drag with the left button selects a band to cut out.
    dialog.spectrum_view.drag_selection(int(0.6 * n) + 0.3, int(0.7 * n) - 0.2, finished=False)
    assert dialog.selection_region.isVisible()
    assert not dialog.cut_button.isEnabled()
    dialog.spectrum_view.drag_selection(int(0.6 * n) + 0.3, int(0.7 * n) - 0.2, finished=True)
    assert dialog.cut_button.isEnabled()
    dialog.cut_button.click()
    assert not dialog.selection_region.isVisible()
    assert [region.getRegion() for region in dialog.cut_regions] == [
        pytest.approx((int(0.6 * n), int(0.7 * n)))]
    dialog.cuts_list.item(0).setSelected(True)
    dialog.remove_cut_button.click()
    assert dialog.cut_regions == []
    # Log power axis, clipped so near-zero bins do not stretch it.
    assert dialog.spectrum_plot.getPlotItem().ctrl.logYCheck.isChecked()
    low, high = dialog.spectrum_view.viewRange()[1]
    assert high - low < 20
    dialog.reject()


def test_edge_hit_on_press_without_hover_and_locked_drag(ui):
    from PySide6.QtCore import Qt, QPoint, QPointF
    from PySide6.QtTest import QTest
    viewer, doc = _scan(ui)
    viewer.open_fourier_filter()
    window = viewer._smoothing_dialog
    n = window.high_spin.maximum()
    window.low_spin.setValue(n//3)
    ui.app.processEvents()
    plot = window.spectrum_plot
    rect = window.spectrum_view.sceneBoundingRect()
    for boundary in window.band_region.lines:
        assert len(boundary.markers) == 2
        assert all(not path.isEmpty() for path, _, _ in boundary.markers)
    edge = window.spectrum_view.mapViewToScene(QPointF(n//3, 0.)).x()
    start = plot.mapFromScene(QPointF(edge, rect.center().y()))
    left = Qt.MouseButton.LeftButton
    viewport = plot.viewport()
    QTest.mousePress(viewport, left, pos=start+QPoint(8, 0))
    assert window.handles.active == 0
    QTest.mouseMove(viewport, start+QPoint(54, 0))
    QTest.mouseRelease(viewport, left, pos=start+QPoint(54, 0))
    assert window.low_spin.value() > n//3
    assert not window.selection_region.isVisible()
    QTest.mouseMove(viewport, start+QPoint(45, 1))
    assert viewport.cursor().shape() == Qt.CursorShape.SizeHorCursor
    low = window.low_spin.value()
    QTest.mousePress(viewport, left, pos=start+QPoint(68, 0))
    QTest.mouseMove(viewport, start+QPoint(100, 0))
    QTest.mouseRelease(viewport, left, pos=start+QPoint(138, 0))
    assert window.low_spin.value() == low and window.selection_region.isVisible()
    window.reject()


def test_detector_guides_are_optional_and_do_not_apply_filter(ui):
    from xrd_workbench.services.detector_noise import DetectorNoise
    from xrd_workbench.ui_qt.smoothing_dialog import SmoothingDialog
    dlg = SmoothingDialog(np.arange(1024.), None, "fourier", "Spectrum",
                          detector=DetectorNoise(8., 7.97, 5))
    before = dlg.settings()
    assert [g.value() for g in dlg.guide_lines] == [256, 512, 768, 1024]
    dlg.guide_toggle.click()
    assert not any(g.isVisible() for g in dlg.guide_lines)
    assert dlg.settings() == before
    dlg.close()
