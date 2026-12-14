"""Giving a two-column measurement its physical abscissa."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from xrd_workbench.models.analysis import MeasurementAnalysis
from xrd_workbench.models.background import BackgroundAnchors
from xrd_workbench.models.data_errors import XRDDataError
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.scan_axes import ASSIGNABLE_AXES, assign_measurement_axis


def xy(x, name="m"):
    x = np.asarray(x, dtype=float)
    return Scan1D(name, x, np.linspace(1, 2, x.size), Path(f"{name}.xy"), axis_name="X",
                  metadata={"format": "XY", "axes": {"X": x}})


def test_assignable_axes():
    assert ASSIGNABLE_AXES == ("2Theta", "Theta", "Omega", "Phi", "Chi", "d")


def test_angular_assignment_moves_peaks_and_background_to_the_new_axis():
    scan, analysis = xy(np.linspace(20, 60, 201)), MeasurementAnalysis()
    window = np.linspace(29, 31, 5)
    peak = analysis.add_peak("m", "X", source_center=30.0, source_x=window,
                             source_background=window * 0, source_profile=window * 0 + 1,
                             source_height=1.0, source_area=1.0, source_fwhm=0.1)
    analysis.set_background("m", BackgroundAnchors("X", 1.0, window, window * 0))
    assign_measurement_axis(analysis, "m", scan, "2Theta")
    assert scan.axis_name == "2Theta" and scan.available_axes == ("2Theta",)
    assert not scan.metadata["axis_assumed"]
    moved = analysis.peak(peak.number)
    assert moved.axis_name == "2Theta" and moved.source_center == 30.0
    assert analysis.background_for("m", "2Theta").axis_name == "2Theta"
    assert analysis.background_for("m", "X") is None


def test_d_axis_gains_a_two_theta_axis_for_the_given_wavelength():
    d = np.linspace(4.0, 1.2, 50)
    scan = xy(d)
    assign_measurement_axis(MeasurementAnalysis(), "m", scan, "d", wavelength=1.54056)
    assert scan.axis_name == "2Theta"
    order = np.argsort(scan.metadata["axes"]["d"])
    two_theta = 2 * np.degrees(np.arcsin(1.54056 / (2 * scan.metadata["axes"]["d"])))
    np.testing.assert_allclose(np.sort(scan.metadata["axes"]["2Theta"]), np.sort(two_theta))
    assert scan.metadata["d_wavelength"] == 1.54056
    assert np.all(np.diff(scan.x) > 0)


def test_theta_axis_gains_twice_its_value_as_two_theta():
    scan = xy(np.linspace(10, 40, 31))
    assign_measurement_axis(MeasurementAnalysis(), "m", scan, "Theta")
    assert scan.axis_name == "2Theta"
    np.testing.assert_allclose(scan.x, np.linspace(20, 80, 31))
    np.testing.assert_allclose(scan.metadata["axes"]["Theta"], np.linspace(10, 40, 31))


def test_axis_can_be_reassigned_from_the_original_column():
    scan, analysis = xy(np.linspace(10, 40, 31)), MeasurementAnalysis()
    assign_measurement_axis(analysis, "m", scan, "Theta")
    window = np.linspace(39, 41, 5)
    analysis.add_peak("m", "2Theta", source_center=40.0, source_x=window,
                      source_background=window * 0, source_profile=window * 0,
                      source_height=1.0, source_area=1.0, source_fwhm=0.1)
    assign_measurement_axis(analysis, "m", scan, "Omega")
    assert not analysis.peaks              # 2θ positions are not ω positions
    assert scan.axis_name == "Omega" and scan.available_axes == ("Omega",)
    np.testing.assert_allclose(scan.x, np.linspace(10, 40, 31))


def test_d_axis_needs_a_wavelength_that_reaches_every_spacing():
    with pytest.raises(XRDDataError):
        assign_measurement_axis(MeasurementAnalysis(), "m", xy([4.0, 2.0, 0.5]), "d",
                                wavelength=1.54056)
    with pytest.raises(XRDDataError):
        assign_measurement_axis(MeasurementAnalysis(), "m", xy([4.0, 2.0, 1.5]), "d")


def test_d_assignment_clears_results_measured_on_the_old_axis():
    scan, analysis = xy(np.linspace(4.0, 1.2, 50)), MeasurementAnalysis()
    window = np.linspace(2, 2.1, 5)
    analysis.add_peak("m", "X", source_center=2.05, source_x=window, source_background=window * 0,
                      source_profile=window * 0, source_height=1.0, source_area=1.0,
                      source_fwhm=0.01)
    assign_measurement_axis(analysis, "m", scan, "d", wavelength=1.54056)
    assert not analysis.peaks


def test_only_text_measurements_and_known_axes_can_be_assigned():
    scan = Scan1D("r", np.linspace(20, 60, 50), np.ones(50), Path("r.raw"), axis_name="2Theta")
    with pytest.raises(XRDDataError):
        assign_measurement_axis(MeasurementAnalysis(), "r", scan, "Omega")
    with pytest.raises(ValueError):
        assign_measurement_axis(MeasurementAnalysis(), "m", xy(np.linspace(1, 2, 20)), "Banana")
