"""Whole-scan detection, local refinement, and review of prepared peaks."""

import numpy as np
import pytest
from scipy.special import ndtr, voigt_profile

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


@pytest.mark.parametrize("use_accepted_background", [False, True])
def test_refines_wings_of_a_strong_nearly_gaussian_peak(use_accepted_background):
    x = np.linspace(20., 26., 3001)
    background = np.full_like(x, 35.)
    center, sigma, gamma, height = 23.59, .019, .00065, 900_000.
    profile = height / voigt_profile(0., sigma, gamma) * voigt_profile(x - center, sigma, gamma)
    found = search_full_scan(
        x, background + profile, axis_name="2Theta", settings=BackgroundSettings(.75),
        background=background if use_accepted_background else None,
    )
    assert len(found) == 1
    peak = found[0]
    assert peak.center == pytest.approx(center, abs=.002)
    assert peak.area == pytest.approx(height / voigt_profile(0., sigma, gamma), rel=.02)
    wing = center + .15
    predicted = (peak.height / voigt_profile(0., peak.sigma, peak.gamma)
                 * voigt_profile(wing - peak.center, peak.sigma, peak.gamma))
    if use_accepted_background:
        assert predicted == pytest.approx(np.interp(wing, x, profile), rel=.25)
    else:
        # A temporary background may include part of the wing. Even then the
        # combined preview must avoid the very long tails of the seed profile.
        predicted += np.interp(wing, peak.x, peak.background)
        measured = np.interp(wing, x, background + profile)
        assert .5 * measured <= predicted <= 2. * measured


def test_resolved_neighbours_keep_their_centres_and_areas():
    x = np.linspace(20., 26., 3001)
    background = 45. + 2. * (x - 20.)
    centers = (23.93, 24.00)
    areas = (120., 60.)
    y = background + sum(a * voigt_profile(x - c, .014, .004)
                         for a, c in zip(areas, centers))
    found = search_full_scan(x, y, axis_name="2Theta", settings=BackgroundSettings(.75),
                             background=background)
    assert [p.center for p in found] == pytest.approx(centers, abs=.002)
    assert [p.area for p in found] == pytest.approx(areas, rel=.05)


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
def test_full_scan_previews_checked_peaks_and_only_adds_confirmed_peaks(ui):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QCheckBox
    from xrd_workbench.ui_qt.full_peak_search_dialog import FullPeakSearchDialog

    x, y, peaks, centers = stepped_scan()
    measurement = Scan1D("whole scan", x, 500. + peaks.sum(axis=0), ui.root / "scan.xy")
    doc = ui.store.add_scan(measurement)
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    viewer.scale_combo.setCurrentIndex(viewer.scale_combo.findData("log"))
    viewer._set_limits((24., 26.), (100., 1300.))
    button = viewer.full_peak_search_button
    assert button.isEnabled()

    def marks():
        marker = viewer.pyqtgraph_plot._temporary_scan_items[-1]
        return np.column_stack(marker.getData())

    def has_no_marks():
        assert not viewer.pyqtgraph_plot._temporary_scan_items

    button.click()
    dialog = viewer.findChild(FullPeakSearchDialog)
    assert dialog.isVisible() and not dialog.isModal()
    assert dialog.table.rowCount() == len(centers)
    assert marks()[:, 0] == pytest.approx(centers, abs=.01)
    apex = measurement.y[np.searchsorted(x, 25.)]
    assert marks()[4, 1] == pytest.approx(np.log10(apex))
    assert viewer._active_scan_limits()[0] == pytest.approx((24., 26.))
    assert not viewer.analysis.peaks_for(doc.uid, "2Theta")

    dialog.table.setCurrentCell(4, 1)
    assert viewer.pyqtgraph_plot._temporary_scan_items[0].value() == pytest.approx(25.)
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
    assert not viewer.pyqtgraph_plot._temporary_scan_items
    assert not viewer.analysis.peaks_for(doc.uid, "2Theta")
    assert not viewer.analysis.peaks_for(doc.uid, "Omega")


def test_line_controls_store_measurement_settings_and_drive_the_search(ui):
    from test_spectral_lines import pattern
    from xrd_workbench.models.analysis import LineSettings
    x, y = pattern([(28.0, 3000.0, 0.11), (118.0, 3000.0, 0.16)])
    doc = ui.store.add_scan(Scan1D("doublets", x, y, ui.root / "d.xy"))
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    viewer.store.viewer.selected_uid = doc.uid
    viewer._refresh_tree()
    viewer._update_buttons()
    assert not viewer.alpha2_check.isChecked() and not viewer.beta_check.isChecked()
    assert viewer.alpha2_ratio_spin.value() == pytest.approx(0.5)
    viewer.alpha2_check.setChecked(True)
    viewer.alpha2_ratio_spin.setValue(0.48)
    assert viewer.analysis.line_settings_for(doc.uid, "2Theta") == LineSettings(True, 0.48, False)
    assert viewer._fit_companion(viewer.items[doc.uid]).intensity_ratio == pytest.approx(0.48)


def test_assigning_two_theta_to_an_xy_scan_shows_cif_reflections(ui):
    from qt_workbench_harness import add_phase
    from xrd_workbench.models.scan import Scan1D as Scan
    x = np.linspace(20, 80, 601)
    doc = ui.store.add_scan(Scan("plain", x, np.ones_like(x), ui.root / "plain.xy", axis_name="X",
                                 metadata={"format": "XY", "axes": {"X": x}}))
    ui.store.assign(doc.uid, VIEWER, True)
    add_phase(ui)
    viewer = ui.viewer
    viewer.store.viewer.selected_uid = doc.uid
    viewer._update_buttons()
    assert not viewer._phase_plot_items()
    assert viewer.assign_axis_button.isEnabled()
    viewer.assign_axis(doc.uid, "2Theta")
    assert viewer.items[doc.uid].scan.axis_name == "2Theta"
    assert viewer._phase_plot_items()


def test_accepting_doublets_adds_linked_alpha2_rows_and_marks_kbeta(ui):
    from test_spectral_lines import KA2, KA1, KB, pattern
    from xrd_workbench.models.analysis import LineSettings
    from xrd_workbench.services.spectral_lines import companion_center
    x, y = pattern([(38.0, 6000.0, 0.11), (65.0, 5000.0, 0.12)], low=30, high=70, kbeta=0.15)
    doc = ui.store.add_scan(Scan1D("doublets", x, y, ui.root / "kb.xy"))
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    assert viewer.radiation_settings.profile_key.startswith("cu_")
    viewer.store.viewer.selected_uid = doc.uid
    viewer._refresh_tree()
    viewer.analysis.set_line_settings(doc.uid, "2Theta", LineSettings(True, 0.5, True))
    viewer.full_peak_search_button.click()
    dialog = viewer._full_peak_review.dialog
    assert dialog.table.columnCount() == 4
    dialog.accept()
    peaks = viewer.analysis.peaks_for(doc.uid, "2Theta")
    linked = [p for p in peaks if p.linked]
    betas = [p for p in peaks if p.kind == "kb"]
    strong = [p for p in peaks if p.kind == "primary" and p.source_area > 2000]
    assert len(strong) == 2 and len(betas) == 2
    assert {p.parent_number for p in linked} >= {p.number for p in strong}
    for child in linked:
        parent = viewer.analysis.peak(child.parent_number)
        assert child.source_center == pytest.approx(
            companion_center(parent.source_center, KA2 / KA1))
    for beta in betas:
        parent = viewer.analysis.peak(beta.parent_number)
        assert beta.source_center == pytest.approx(
            companion_center(parent.source_center, KB / KA1), abs=0.03)
