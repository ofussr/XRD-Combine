"""Synthetic scans only. No detector files or phase catalogues are needed."""
import numpy as np
import pytest

from xrd_workbench.services.detector_noise import (
    detector_noise, supported, search_signal, locate_signal, resolution_limit,
)
from xrd_workbench.services.analysis import BackgroundSettings
from xrd_workbench.services.powder_model import Instrument
from xrd_workbench.io.xrdml import _powder_metadata

OPTICS = dict(active_length_deg=8., equatorial_channels=100)
X = 12.+np.arange(4096)*.01
Y = 500.+150.*np.sin(np.arange(len(X))*np.pi/4)


def test_period_needs_geometry_and_consistent_spectral_evidence():
    signal = detector_noise(X, Y, OPTICS)
    assert signal.period == pytest.approx(8.) and signal.votes == 6
    assert signal.markers(len(X)) == pytest.approx([1024, 2048, 3072, 4096])
    one = Y.copy()
    one[600:] = 500.
    assert detector_noise(X, one, OPTICS).period is None
    assert detector_noise(X, np.full_like(X, 150.), OPTICS).period is None
    assert detector_noise(X, Y, {"active_length_deg": 8.}) is None
    assert detector_noise(X, Y, OPTICS, "Omega") is None
    assert detector_noise(X**2, Y, OPTICS) is None
    assert detector_noise(X, Y, dict(OPTICS, detector_mode="Stationary")) is None


def test_cycle_mean_is_zero_phase_and_does_not_mix_step_levels():
    original = Y.copy()
    assert np.allclose(search_signal(Y, 8.)[8:-8], 500.)
    np.testing.assert_array_equal(Y, original)
    step = np.where(X >= X[512], 310., 45.)
    settings = BackgroundSettings(.75, steps=((X[512], .01),))
    assert np.allclose(locate_signal(X, step, 7.95, settings), step)


def test_raw_confirmation_vetoes_periodic_maximum_and_keeps_real_peak():
    assert not supported(X, Y, X[210], .047, period=8.)
    real = Y + 260*np.exp(-.5*((X-X[210])/.02)**2)
    assert supported(X, real, X[210], .047, period=8.)
    assert not supported(X, real, X[210], .011, period=8.)


def test_only_calibrated_width_sets_resolution():
    profile = Instrument(U=0., W=.04, X=0., Y=0.)
    assert resolution_limit(30., profile, 1.54056) == pytest.approx(.2, abs=.0001)
    assert not supported(X, Y, 30., .18, instrument=profile)
    assert supported(X, Y, 30., .191, instrument=profile)
    assert supported(X, Y, 30., .18)


def test_xrdml_uses_diffracted_radius_and_equatorial_pitch_only():
    from xml.etree import ElementTree as ET
    measurement = ET.fromstring("""
    <measurement><incidentBeamPath><radius unit="mm">180</radius></incidentBeamPath>
    <diffractedBeamPath><radius unit="mm">145</radius><detector>
    <mode>Scanning</mode><pitchAxial unit="mm">0.11</pitchAxial>
    <pitchEquatorial unit="mm">0.055</pitchEquatorial>
    <activeChannelsEquatorial>255</activeChannelsEquatorial>
    </detector></diffractedBeamPath></measurement>""")
    info = _powder_metadata(measurement)
    assert info["detector_radius_mm"] == 145.
    assert info["equatorial_channels"] == 255 and info["pitch_mm"] == .055
    assert detector_noise(X, Y, info).expected == pytest.approx(np.degrees(np.arctan(.055/145))/.01)
