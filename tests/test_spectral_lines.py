"""Kα1/Kα2 doublets and Kβ marks in peak search and Do Fit."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from xrd_workbench.models.analysis import LineSettings, MeasurementAnalysis
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.analysis import (
    AnalysisFitError, BackgroundSettings, find_companion_pairs, refit_analysis)
from xrd_workbench.services.full_peak_search import search_full_scan
from xrd_workbench.services.joint_fit import (
    ComponentSeed, joint_fit, line_shape, shape, voigt_area, widths_for_fwhm)
from xrd_workbench.services.spectral_lines import (
    Companion, companion_center, companion_slope, companion_wavelengths, pair_by_position)

KA1, KA2, KB = 1.54056, 1.54443, 1.39222
ALPHA2 = Companion(KA2 / KA1, 0.5)


def pattern(peaks, *, low=20.0, high=130.0, step=0.01, background=80.0, kbeta=0.0, seed=3):
    """Counts of Kα1 peaks (centre, area, fwhm) with Kα2 (ratio 0.5) and optional Kβ."""
    x = np.arange(low, high, step)
    y = np.full_like(x, background)
    for center, area, fwhm in peaks:
        sigma, gamma = widths_for_fwhm(fwhm)
        height = area / voigt_area(1.0, sigma, gamma)
        y += line_shape(x, center, sigma, gamma, 1.0, ALPHA2) * height
        if kbeta:
            y += kbeta * height * shape(x, companion_center(center, KB / KA1), sigma, gamma)
    return x, np.random.default_rng(seed).poisson(y).astype(float)


# ------------------------------------------------------------ geometry

def test_companion_position_and_slope():
    c2 = companion_center(40.0, KA2 / KA1)
    expected = math.degrees(2 * math.asin(KA2 / KA1 * math.sin(math.radians(20.0))))
    assert c2 == pytest.approx(expected)
    h = 1e-6
    numeric = (companion_center(40.0 + h, KA2 / KA1) - companion_center(40.0 - h, KA2 / KA1)) / (2 * h)
    assert companion_slope(40.0, KA2 / KA1) == pytest.approx(numeric, rel=1e-6)
    assert math.isnan(companion_center(170.0, 1.2))


def test_companion_wavelengths_follow_the_element_of_the_radiation():
    assert companion_wavelengths("cu_ka1") == (KA1, KA2, KB)
    assert companion_wavelengths("cu_ka12_kb") == (KA1, KA2, KB)
    assert companion_wavelengths("co_ka12")[:2] == (1.78897, 1.79285)
    assert companion_wavelengths("other") is None


def test_line_shape_is_the_sum_of_both_lines():
    x = np.linspace(30, 34, 801)
    sigma, gamma = widths_for_fwhm(0.1)
    expected = shape(x, 32.0, sigma, gamma) + 0.5 * shape(x, companion_center(32.0, KA2 / KA1),
                                                          sigma, gamma)
    np.testing.assert_allclose(line_shape(x, 32.0, sigma, gamma, 1.0, ALPHA2), expected)
    np.testing.assert_allclose(line_shape(x, 32.0, sigma, gamma, 1.0, None), shape(x, 32.0, sigma, gamma))


@pytest.mark.parametrize("asymmetric", [False, True])
def test_doublet_derivatives_match_numeric_ones(asymmetric):
    from xrd_workbench.services import joint_fit as jf
    x = np.linspace(39.4, 40.8, 701)
    c, sigma, gamma = 40.0, 0.03, 0.04
    ratio = 1.4 if asymmetric else 1.0
    columns = jf._line_derivatives(x, c, sigma, gamma, ratio, ALPHA2, asymmetric=asymmetric)
    params = [c, sigma, gamma] + ([math.log(ratio)] if asymmetric else [])

    def value(p):
        return line_shape(x, p[0], p[1], p[2], math.exp(p[3]) if asymmetric else 1.0, ALPHA2)

    for j, column in enumerate(columns):
        h = 1e-6
        up, down = list(params), list(params)
        up[j] += h
        down[j] -= h
        numeric = (value(up) - value(down)) / (2 * h)
        np.testing.assert_allclose(column, numeric, atol=2e-5 * np.max(np.abs(numeric)))


def test_pairing_by_position_matches_the_table_search():
    items = [(1, 40.0, 0.1), (2, companion_center(40.0, KA2 / KA1), 0.1), (3, 60.0, 0.1),
             (4, 60.31, 0.1)]
    pairs = pair_by_position(items, KA2 / KA1)
    assert [(p.parent, p.child) for p in pairs] == [(1, 2)]


# ------------------------------------------------------------ joint fit

@pytest.mark.parametrize("center", [25.0, 120.0])
def test_doublet_component_recovers_the_alpha1_line(center):
    x, y = pattern([(center, 4000.0, 0.12)], low=center - 3, high=center + 3)
    sigma, gamma = widths_for_fwhm(0.15)
    seed = ComponentSeed(center + 0.03, float(y.max() - 80), sigma, gamma, key=1,
                         companion=ALPHA2)
    result = joint_fit(x, y, [seed], spacing=3.0)
    (component,) = result.components
    assert result.converged
    assert component.center == pytest.approx(center, abs=0.004)
    assert component.area == pytest.approx(4000.0, rel=0.05)
    assert component.fwhm == pytest.approx(0.12, rel=0.08)
    assert component.companion == ALPHA2
    assert component.companion_center == pytest.approx(companion_center(component.center, KA2 / KA1))
    assert component.companion_area == pytest.approx(0.5 * component.area)
    assert component.errors["area"] > 0


def test_single_line_fit_of_a_merged_doublet_is_biased():
    """Why the doublet is needed: one free Voigt sits between the lines and is too wide."""
    x, y = pattern([(25.0, 4000.0, 0.12)], low=22, high=28)
    sigma, gamma = widths_for_fwhm(0.15)
    result = joint_fit(x, y, [ComponentSeed(25.03, float(y.max() - 80), sigma, gamma, 1)], spacing=3.0)
    (component,) = result.components
    assert component.center - 25.0 > 0.01 or component.fwhm > 0.13


# ------------------------------------------------------------ peak search

def test_search_returns_one_candidate_per_doublet_at_low_and_high_angles():
    lines = [(28.0, 3000.0, 0.11), (47.0, 2500.0, 0.12), (118.0, 3000.0, 0.16)]
    x, y = pattern(lines)
    plain = search_full_scan(x, y, axis_name="2Theta", settings=BackgroundSettings(3.0))
    doublets = search_full_scan(x, y, axis_name="2Theta", settings=BackgroundSettings(3.0),
                                companion=ALPHA2)
    plain = [c for c in plain if c.area > 100]          # leave out noise maxima
    doublets = [c for c in doublets if c.area > 100]
    assert len(plain) > len(lines)                 # the resolved Kα2 is found as a peak
    assert len(doublets) == len(lines)
    for candidate, (center, area, fwhm) in zip(doublets, lines):
        assert candidate.companion == ALPHA2
        assert candidate.center == pytest.approx(center, abs=0.01)
        assert candidate.area == pytest.approx(area, rel=0.15)


def test_search_marks_possible_kbeta_peaks_without_an_intensity_ratio():
    lines = [(38.0, 6000.0, 0.11), (65.0, 5000.0, 0.12)]
    x, y = pattern(lines, kbeta=0.15)
    found = search_full_scan(x, y, axis_name="2Theta", settings=BackgroundSettings(3.0),
                             companion=ALPHA2, beta_ratio=KB / KA1)
    betas = [c for c in found if c.beta_parent is not None]
    assert len(betas) == 2
    for candidate in betas:
        parent = found[candidate.beta_parent]
        assert candidate.center == pytest.approx(companion_center(parent.center, KB / KA1), abs=0.03)
        assert candidate.companion is None


@pytest.mark.parametrize("center", [30.0, 110.0])
def test_region_search_fits_one_doublet(center):
    from xrd_workbench.services.peak_fitting import fit_voigt_region
    x, y = pattern([(center, 3000.0, 0.12)], low=center - 1.5, high=center + 2.0)
    single = fit_voigt_region(x, y, np.full_like(x, 80.0))
    doublet = fit_voigt_region(x, y, np.full_like(x, 80.0), companion=ALPHA2)
    (peak,) = doublet.peaks
    assert doublet.companion == ALPHA2
    assert peak.center == pytest.approx(center, abs=0.01)
    assert peak.area == pytest.approx(3000.0, rel=0.1)
    if center > 100:
        assert len(single.peaks) == 2          # resolved Kα2 found as its own peak


def test_search_ignores_companion_settings_off_the_two_theta_axis():
    x, y = pattern([(30.0, 3000.0, 0.11)], low=25, high=35)
    found = search_full_scan(x, y, axis_name="Omega", settings=BackgroundSettings(3.0),
                             companion=ALPHA2, beta_ratio=KB / KA1)
    assert all(c.companion is None and c.beta_parent is None for c in found)


# ------------------------------------------------------------ Do Fit and stored peaks

def _accepted(analysis, uid, x, y, peaks, *, companion=None):
    for center, height, fwhm in peaks:
        sigma, gamma = widths_for_fwhm(fwhm)
        window = x[np.abs(x - center) < 1.0]
        analysis.add_peak(uid, "2Theta", source_center=center, source_x=window,
                          source_background=np.full_like(window, 80.0),
                          source_profile=height * shape(window, center, sigma, gamma),
                          source_height=height, source_area=voigt_area(height, sigma, gamma),
                          source_fwhm=fwhm, source_sigma=sigma, source_gamma=gamma,
                          refined=False, filled=False, max_fwhm=5 * fwhm)


def _scan(x, y):
    return Scan1D("s", x, y, Path("s.xy"), axis_name="2Theta")


def test_do_fit_with_alpha2_adds_linked_companions_and_without_keeps_old_behaviour():
    x, y = pattern([(32.0, 3000.0, 0.11), (95.0, 3000.0, 0.14)], low=28, high=100)
    analysis = MeasurementAnalysis()
    _accepted(analysis, "s", x, y, [(32.02, 1500.0, 0.13), (95.1, 1500.0, 0.15)])
    before = {p.number for p in analysis.peaks}
    analysis.set_line_settings("s", "2Theta", LineSettings(alpha2=True))
    refit_analysis(analysis, "s", _scan(x, y), spacing=3.0, companion=ALPHA2)
    primaries = [p for p in analysis.peaks if p.kind == "primary"]
    linked = [p for p in analysis.peaks if p.linked]
    assert {p.number for p in primaries} == before
    assert len(linked) == 2 and all(p.kind == "ka2" for p in linked)
    for child in linked:
        parent = analysis.peak(child.parent_number)
        assert child.source_center == pytest.approx(companion_center(parent.source_center, KA2 / KA1))
        assert child.source_area == pytest.approx(0.5 * parent.source_area)
        assert child.source_fwhm == pytest.approx(parent.source_fwhm)
        assert parent.source_area == pytest.approx(3000.0, rel=0.06)

    # Switching the doublet off: Do Fit removes the derived companions.
    refit_analysis(analysis, "s", _scan(x, y), spacing=3.0, companion=None)
    assert not [p for p in analysis.peaks if p.linked]
    assert {p.number for p in analysis.peaks} == before


def test_do_fit_turns_a_free_alpha2_row_into_its_linked_companion():
    x, y = pattern([(100.0, 3000.0, 0.14)], low=96, high=104)
    analysis = MeasurementAnalysis()
    c2 = companion_center(100.0, KA2 / KA1)
    _accepted(analysis, "s", x, y, [(100.0, 1500.0, 0.14), (c2, 750.0, 0.14)])
    parent, child = sorted(analysis.peaks, key=lambda p: p.source_center)
    analysis.classify_companions("s", "ka2", {child.number: parent.number})
    untouched = analysis.peak(child.number)
    assert not untouched.linked                       # nothing changes before Do Fit
    refit_analysis(analysis, "s", _scan(x, y), spacing=3.0, companion=ALPHA2)
    converted = analysis.peak(child.number)
    assert converted.linked and converted.parent_number == parent.number
    assert len(analysis.peaks) == 2


def test_free_kbeta_rows_stay_free_components():
    x, y = pattern([(60.0, 6000.0, 0.12)], low=50, high=64, kbeta=0.15)
    analysis = MeasurementAnalysis()
    cb = companion_center(60.0, KB / KA1)
    _accepted(analysis, "s", x, y, [(60.0, 3000.0, 0.12), (cb, 400.0, 0.12)])
    parent, child = sorted(analysis.peaks, key=lambda p: -p.source_center)
    analysis.classify_companions("s", "kb", {child.number: parent.number})
    refit_analysis(analysis, "s", _scan(x, y), spacing=3.0, companion=ALPHA2)
    beta = analysis.peak(child.number)
    assert beta.kind == "kb" and not beta.linked and beta.refined
    assert beta.source_center == pytest.approx(cb, abs=0.02)


def test_line_settings_default_off_and_validate():
    analysis = MeasurementAnalysis()
    assert analysis.line_settings_for("s", "2Theta") == LineSettings()
    assert LineSettings() == LineSettings(alpha2=False, alpha2_ratio=0.5, beta=False)
    with pytest.raises(ValueError):
        LineSettings(alpha2=True, alpha2_ratio=0.0)
    with pytest.raises(ValueError):
        LineSettings(alpha2=True, alpha2_ratio=float("nan"))


def test_table_companion_search_is_unchanged():
    analysis = MeasurementAnalysis()
    x = np.linspace(30, 110, 100)
    for center in (40.0, companion_center(40.0, KA2 / KA1), 100.0):
        analysis.add_peak("s", "2Theta", source_center=center, source_x=x[:3],
                          source_background=np.zeros(3), source_profile=np.zeros(3),
                          source_height=1.0, source_area=1.0, source_fwhm=0.1)
    proposals = find_companion_pairs(analysis.peaks_for("s"), "ka2",
                                     primary_wavelength=KA1, wavelength=KA2)
    assert [(p.parent_number, p.existing_number) for p in proposals] == [(1, 2)]
