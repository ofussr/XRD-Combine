"""Known spectra computed independently of peak-search and Do Fit helpers."""
import numpy as np
import pytest
from scipy.special import voigt_profile

from xrd_workbench.services.analysis import BackgroundSettings
from xrd_workbench.services.background import estimate_background
from xrd_workbench.services.full_peak_search import search_full_scan
from xrd_workbench.services.joint_fit import ComponentSeed, joint_fit
from xrd_workbench.services.spectral_lines import Companion, pair_by_position


@pytest.mark.parametrize('step', [.01, .04])
@pytest.mark.parametrize('beta', [0., .15])
def test_counts_to_refined_areas(step, beta):
    x = np.arange(10., 100., step)
    background = 130 + 2*x + 90*np.exp(-((x-60)/10)**2)
    centers = np.array([20.35, 27.23, 31.25, 45.21, 52.21, 64.14, 73.11, 86.76])
    total = background.copy()
    for c in centers:
        for wave, weight in [(1.54056, 1), (1.54443, .5), (1.39222, beta)]:
            angle = 2*np.rad2deg(np.arcsin(wave*np.sin(np.deg2rad(c/2))/1.54056))
            total += weight*900*voigt_profile(x-angle, .065, .028)
    y = np.random.default_rng(128).poisson(total)
    initial = estimate_background(x, y, axis_name='2Theta', spacing=.3).values(x)
    assert np.mean(abs(initial-background)) < 6
    found = search_full_scan(x, y, axis_name='2Theta', settings=BackgroundSettings(.3),
                             companion=Companion(1.54443/1.54056, .5), beta_ratio=1.39222/1.54056)
    primary = [p for p in found if p.beta_parent is None]
    assert [p.center for p in primary] == pytest.approx(centers, abs=.005)
    assert len(found)-len(primary) == (8 if beta else 0)
    seeds = [ComponentSeed(p.center, p.height, p.sigma, p.gamma, companion=p.companion)
             for p in found]
    fit = joint_fit(x, y, seeds, spacing=3.)
    assert fit.converged
    assert np.mean(abs(fit.background(x)-background)) < 2
    areas = np.array([p.area for p in fit.components if p.companion])
    assert np.max(abs(areas/900-1)) < .025


def test_rejected_companion_does_not_consume_a_real_parent():
    # A weaker primary is exactly one splitting before a stronger reflection.
    # Its positional match must not prevent the latter's true doublet.
    ratio = 1.54443/1.54056
    pos = lambda i: 2*np.degrees(np.arcsin(.6 * ratio**i))
    items = [(1, pos(0), .09), (2, pos(1), .09), (3, pos(2)+.002, .09)]
    pairs = pair_by_position(items, ratio, heights={1: 30., 2: 100., 3: 50.})
    assert [(p.parent, p.child) for p in pairs] == [(2, 3)]


def test_identical_wavelength_never_pairs_coincident_peaks():
    assert pair_by_position([(1, 23., .1), (2, 23., .1)], 1.) == []


def test_xrdml_optics_are_local_and_optional(tmp_path):
    from xrd_workbench.io.xrdml import read_xrdml
    path = tmp_path / "angles.xrdml"
    data = """<scan><dataPoints><positions axis="2Theta"><startPosition>20</startPosition>
            <endPosition>21</endPosition></positions><counts>1 2 3</counts></dataPoints></scan>"""
    incident = """<incidentBeamPath><radius unit="mm">145</radius>
             <divergenceSlit name="Divergence slit 1/4°" xsi:type="fixedDivergenceSlitType"/>
             <mask name="Mask 15 mm"/></incidentBeamPath>"""
    variable = incident.replace("fixedDivergenceSlitType", "variableDivergenceSlitType")
    path.write_text(f"""<xrdMeasurements xmlns="urn:test" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
        <xrdMeasurement><usedWavelength><kAlpha1 unit="Angstrom">1.540598</kAlpha1>
        <kBeta unit="Angstrom">NaN</kBeta></usedWavelength>{incident}{data}{data}</xrdMeasurement>
        <xrdMeasurement>{variable}{data}</xrdMeasurement>
        <xrdMeasurement>{data}</xrdMeasurement></xrdMeasurements>""", encoding="utf-8")
    a, b, c, d = read_xrdml(path)
    assert a.metadata["powder_optics"] == dict(radius_mm=145., fixed_slit_deg=.25, kAlpha1=1.540598)
    a.metadata["powder_optics"].clear()
    assert b.metadata["powder_optics"]["fixed_slit_deg"] == .25
    assert c.metadata["powder_optics"] == {"radius_mm": 145.}
    assert "powder_optics" not in d.metadata
