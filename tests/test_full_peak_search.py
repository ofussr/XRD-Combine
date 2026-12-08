"""Full-range search is separate from the regional fit and from Do Fit."""

import numpy as np
import pytest
from scipy.special import ndtr

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui
from xrd_workbench.models.project import VIEWER
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.analysis import BackgroundSettings
from xrd_workbench.services.full_peak_search import search_full_scan


def stepped_scan():
    x = np.linspace(10., 50., 8001)
    centers = np.array([10.25, 13.75, 17.50, 20.25, 25.0, 29.5, 35., 42., 49.75])
    y = 500. + 2. * x + 1200. * ndtr((x - 30.) / .025)
    peaks = np.array([height * np.exp(-.5 * ((x - center) / .025) ** 2)
                      for height, center in zip([400] * 5 + [650, 40000, 700, 500], centers)])
    return x, y, peaks, centers


def test_finds_more_than_six_peaks_with_a_known_step_and_without_tile_duplicates():
    x, y, peaks, centers = stepped_scan()
    measured = np.random.default_rng(42).poisson(y + peaks.sum(axis=0))
    found = search_full_scan(
        x[::-1], measured[::-1], axis_name="2Theta",
        settings=BackgroundSettings(3., steps=((30., .025),)),
    )
    assert np.array([p.center for p in found]) == pytest.approx(centers, abs=.015)
    assert all(.035 < p.fwhm < .085 for p in found)


def test_does_not_repeat_an_accepted_component_or_search_ignored_intervals():
    x, y, peaks, centers = stepped_scan()
    found = search_full_scan(
        x, y + peaks.sum(axis=0), axis_name="2Theta",
        settings=BackgroundSettings(3., steps=((30., .025),), ignored=((41., 43.),)),
        existing_profiles=peaks[2], existing_centers=(centers[2],),
    )
    assert np.array([p.center for p in found]) == pytest.approx(
        centers[[0, 1, 3, 4, 5, 6, 8]], abs=.01,
    )


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
@pytest.mark.parametrize("renderer", ["matplotlib", "pyqtgraph"])
def test_full_scan_previews_checked_peaks_and_only_adds_confirmed_peaks(ui, renderer):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QCheckBox
    from xrd_workbench.ui_qt.full_peak_search_dialog import FullPeakSearchDialog

    x, y, peaks, centers = stepped_scan()
    measurement = Scan1D("whole scan", x, 500. + peaks.sum(axis=0), ui.root / "scan.xy")
    doc = ui.store.add_scan(measurement)
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    viewer.set_plot_renderer(renderer)
    viewer.scale_combo.setCurrentIndex(viewer.scale_combo.findData("log"))
    viewer._set_limits((24., 26.), (100., 1300.))
    button = viewer.full_peak_search_button
    assert button.isEnabled()

    def marks():
        if renderer == "pyqtgraph":
            marker = viewer.pyqtgraph_plot._temporary_scan_items[-1]
            return np.column_stack(marker.getData())
        return np.asarray(viewer._fit_artists[-1].get_offsets())

    def has_no_marks():
        assert not viewer._fit_artists
        if viewer.pyqtgraph_plot is not None:
            assert not viewer.pyqtgraph_plot._temporary_scan_items

    button.click()
    dialog = viewer.findChild(FullPeakSearchDialog)
    assert dialog.isVisible() and not dialog.isModal()
    assert dialog.table.rowCount() == len(centers)
    assert marks()[:, 0] == pytest.approx(centers, abs=.01)
    apex = measurement.y[np.searchsorted(x, 25.)]
    assert marks()[4, 1] == pytest.approx(np.log10(apex) if renderer == "pyqtgraph" else apex)
    assert viewer._active_scan_limits()[0] == pytest.approx((24., 26.))
    assert not viewer.analysis.peaks_for(doc.uid, "2Theta")

    dialog.table.setCurrentCell(4, 1)
    if renderer == "pyqtgraph":
        assert viewer.pyqtgraph_plot._temporary_scan_items[0].value() == pytest.approx(25.)
    else:
        assert viewer._fit_artists[0].get_xdata() == pytest.approx([25., 25.])
    dialog.table.item(4, 0).setCheckState(Qt.CheckState.Unchecked)
    assert marks()[:, 0] == pytest.approx(np.delete(centers, 4), abs=.01)
    dialog.table.item(4, 0).setCheckState(Qt.CheckState.Checked)
    assert marks()[:, 0] == pytest.approx(centers, abs=.01)

    dialog.findChild(QCheckBox).click()
    has_no_marks()
    dialog.findChild(QCheckBox).click()
    assert marks()[:, 0] == pytest.approx(centers, abs=.01)
    viewer._set_limits((29., 30.), (100., 1600.))
    viewer._draw(preserve_view=True)
    assert marks()[:, 0] == pytest.approx(centers, abs=.01)
    assert viewer._active_scan_limits()[0] == pytest.approx((29., 30.))

    dialog.reject()
    has_no_marks()
    assert not viewer.analysis.peaks_for(doc.uid, "2Theta")

    button.click()
    dialog = viewer._full_peak_review.dialog
    for row in range(1, dialog.table.rowCount() - 1):
        dialog.table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
    assert marks()[:, 0] == pytest.approx(centers[[0, -1]], abs=.01)
    assert not viewer.analysis.peaks_for(doc.uid, "2Theta")
    dialog.accept()
    has_no_marks()
    accepted = viewer.analysis.peaks_for(doc.uid, "2Theta")
    assert [p.source_center for p in accepted] == pytest.approx(centers[[0, -1]], abs=.01)
    assert all(not p.refined for p in accepted)
    assert viewer.analysis.background_for(doc.uid, "2Theta") is None
    assert viewer.peak_do_fit_button.isEnabled()


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
def test_switching_scan_axis_dismisses_the_pending_plot_review(ui):
    x, _, peaks, _ = stepped_scan()
    scan = Scan1D("two axes", x, 500. + peaks.sum(axis=0), ui.root / "axes.xy",
                  metadata={"axes": {"2Theta": x, "Omega": x / 2.}})
    doc = ui.store.add_scan(scan)
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    viewer.full_peak_search_button.click()
    dialog = viewer._full_peak_review.dialog
    assert dialog.isVisible()

    viewer.axis_combo.setCurrentIndex(viewer.axis_combo.findData("Omega"))
    assert not dialog.isVisible()
    assert viewer._full_peak_review is None
    assert not viewer._fit_artists
    assert not viewer.analysis.peaks_for(doc.uid, "2Theta")
    assert not viewer.analysis.peaks_for(doc.uid, "Omega")
