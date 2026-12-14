"""Smoothing and Fourier filtering of a measurement, and their use in search and Do Fit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import savgol_filter

from xrd_workbench.models.analysis import MeasurementAnalysis, SmoothingSettings
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.analysis import BackgroundSettings, refit_analysis
from xrd_workbench.services.full_peak_search import search_full_scan
from xrd_workbench.services.joint_fit import shape, voigt_area, widths_for_fwhm
from xrd_workbench.services.smoothing import (
    fourier_filter, noise_level, power_spectrum, savitzky_golay, smooth, whittaker,
    whittaker_range,
)


def noisy(n=4001, seed=1, background=40.0, peaks=((40.0, 400.0, 0.2), (60.0, 250.0, 0.3))):
    x = np.linspace(20, 80, n)
    clean = np.full_like(x, background)
    for center, height, fwhm in peaks:
        sigma, gamma = widths_for_fwhm(fwhm)
        clean += height * shape(x, center, sigma, gamma)
    return x, clean, np.random.default_rng(seed).poisson(clean).astype(float)


# ------------------------------------------------------------ filters

def test_whittaker_reduces_noise_and_keeps_the_peak_area():
    x, clean, y = noisy()
    z = whittaker(y, 10.0)
    assert np.std(z - clean) < 0.6 * np.std(y - clean)
    window = np.abs(x - 40.0) < 2.0
    assert np.trapezoid(z[window] - 40, x[window]) == pytest.approx(
        np.trapezoid(y[window] - 40, x[window]), rel=0.01)
    np.testing.assert_allclose(whittaker(y, 1e-9), y, atol=1e-5)


def test_default_whittaker_strength_removes_noise_but_keeps_peaks():
    x, clean, y = noisy()
    low, default, high = whittaker_range(y)
    assert low < default < high
    z = whittaker(y, 10 ** default)
    assert np.std(z - clean) < 0.5 * np.std(y - clean)
    assert np.std(y - z) < noise_level(y)          # less than the noise: peaks are kept
    top = np.argmin(np.abs(x - 40.0))
    assert z[top] == pytest.approx(clean[top], rel=0.08)   # a 20-point peak loses ~5 %


def test_savitzky_golay_matches_scipy_and_validates_the_window():
    _x, _clean, y = noisy()
    np.testing.assert_allclose(savitzky_golay(y, 11, 2), savgol_filter(y, 11, 2, mode="interp"))
    with pytest.raises(ValueError):
        savitzky_golay(y, 4, 2)
    with pytest.raises(ValueError):
        savitzky_golay(y, 5, 5)


def test_fourier_full_band_is_identity_and_the_mean_is_always_kept():
    _x, _clean, y = noisy()
    np.testing.assert_allclose(fourier_filter(y, (0.0, 1.0)), y, atol=1e-8)
    band = fourier_filter(y, (0.2, 0.6))
    assert np.mean(band) == pytest.approx(np.mean(y), rel=1e-9)


def test_fourier_low_pass_and_cut_out():
    n = 2000
    i = np.arange(n)
    slow = np.sin(2 * np.pi * i * 5 / (2 * n))           # fraction 0.005 of Nyquist
    fast = 0.5 * np.sin(2 * np.pi * i * 1200 / (2 * n))  # fraction 0.6
    middle = 0.3 * np.sin(2 * np.pi * i * 600 / (2 * n))  # fraction 0.3
    y = 10 + slow + fast + middle
    low_pass = fourier_filter(y, (0.0, 0.45))
    core = slice(100, -100)
    np.testing.assert_allclose(low_pass[core], (10 + slow + middle)[core], atol=0.03)
    cut = fourier_filter(y, (0.0, 1.0), cuts=((0.28, 0.32),))
    np.testing.assert_allclose(cut[core], (10 + slow + fast)[core], atol=0.03)


def test_power_spectrum_has_one_bin_per_frequency_and_shows_a_sine():
    n = 1000
    i = np.arange(n)
    y = np.sin(2 * np.pi * i * 300 / (2 * n))
    index, power = power_spectrum(y)
    assert index.size == power.size == n + 1
    assert abs(int(index[np.argmax(power[5:]) + 5]) - 300) <= 2


def test_smooth_dispatches_on_the_method():
    _x, _clean, y = noisy()
    np.testing.assert_allclose(smooth(y, SmoothingSettings("whittaker", strength=1.0)),
                               whittaker(y, 10.0))
    np.testing.assert_allclose(smooth(y, SmoothingSettings("savgol", window=9, order=2)),
                               savitzky_golay(y, 9, 2))
    np.testing.assert_allclose(smooth(y, SmoothingSettings("fourier", band=(0.0, 0.3))),
                               fourier_filter(y, (0.0, 0.3)))


# ------------------------------------------------------------ settings

def test_settings_defaults_and_validation():
    settings = SmoothingSettings()
    assert settings.search and not settings.fit
    for bad in (dict(method="median"), dict(method="savgol", window=4),
                dict(method="savgol", window=5, order=5), dict(method="fourier", band=(0.5, 0.2)),
                dict(method="fourier", cuts=((0.3, 0.1),)), dict(method="fourier", band=(0, 1.5))):
        with pytest.raises(ValueError):
            SmoothingSettings(**bad)


def test_measurement_keeps_one_smoothing_per_axis():
    analysis = MeasurementAnalysis()
    assert analysis.smoothing_for("s", "2Theta") is None
    settings = SmoothingSettings("savgol", window=9)
    analysis.set_smoothing("s", "2Theta", settings)
    assert analysis.smoothing_for("s", "2Theta") == settings
    assert analysis.smoothings == (("s", "2Theta", settings),)
    analysis.rename_axis("s", "2Theta", "Omega")
    assert analysis.smoothing_for("s", "Omega") == settings
    analysis.set_smoothing("s", "Omega", None)
    assert analysis.smoothing_for("s", "Omega") is None
    analysis.set_smoothing("s", "Omega", settings)
    analysis.invalidate_measurement("s")
    assert analysis.smoothings == ()


# ------------------------------------------------------------ search and Do Fit

def test_search_on_the_smoothed_curve_finds_more_weak_peaks():
    """Twelve noise draws: weak peaks (height ≈ 3 × point noise)."""
    peaks = ((30.0, 25.0, 0.3), (45.0, 20.0, 0.35), (65.0, 22.0, 0.4))
    counts = {"plain": [0, 0], "smoothed": [0, 0]}
    for seed in range(4, 16):
        x, _clean, y = noisy(n=6001, seed=seed, background=60.0, peaks=peaks)
        smoothed = whittaker(y, 10 ** whittaker_range(y)[1])
        for name, options in (("plain", {}), ("smoothed", {"smoothed": smoothed})):
            found = search_full_scan(x, y, axis_name="2Theta",
                                     settings=BackgroundSettings(3.0), **options)
            true = sum(any(abs(c.center - p[0]) < 0.1 for c in found) for p in peaks)
            counts[name][0] += true
            counts[name][1] += len(found) - true
    assert counts["smoothed"][0] >= 34 and counts["smoothed"][0] > counts["plain"][0]
    assert counts["smoothed"][1] <= 12          # about one false candidate per scan at most


def _accepted(analysis, uid, x, peaks):
    for center, height, fwhm in peaks:
        sigma, gamma = widths_for_fwhm(fwhm)
        window = x[np.abs(x - center) < 1.5]
        analysis.add_peak(uid, "2Theta", source_center=center, source_x=window,
                          source_background=np.full_like(window, 40.0),
                          source_profile=height * shape(window, center, sigma, gamma),
                          source_height=height, source_area=voigt_area(height, sigma, gamma),
                          source_fwhm=fwhm, source_sigma=sigma, source_gamma=gamma,
                          refined=False, filled=False, max_fwhm=5 * fwhm)


def test_do_fit_on_the_smoothed_curve_is_opt_in_and_marked():
    x, _clean, y = noisy()
    scan = Scan1D("s", x, y, Path("s.xy"))
    analysis = MeasurementAnalysis()
    _accepted(analysis, "s", x, ((40.0, 400.0, 0.2), (60.0, 250.0, 0.3)))
    analysis.set_smoothing("s", "2Theta", SmoothingSettings("whittaker", strength=1.0))
    refit_analysis(analysis, "s", scan, spacing=3.0)
    raw = {p.number: p for p in analysis.peaks}
    assert not any(p.smoothed for p in raw.values())

    analysis.set_smoothing("s", "2Theta", SmoothingSettings("whittaker", strength=1.0, fit=True))
    refit_analysis(analysis, "s", scan, spacing=3.0)
    fitted = {p.number: p for p in analysis.peaks}
    assert all(p.smoothed for p in fitted.values())
    for number, peak in fitted.items():
        assert peak.source_area == pytest.approx(raw[number].source_area, rel=0.05)
        assert peak.errors["area"] < raw[number].errors["area"]   # understated, hence marked
