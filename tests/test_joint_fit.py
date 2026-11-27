"""Behaviour required by FITTING_SPEC.md for the joint background/peak fit."""

from __future__ import annotations

import numpy as np
import pytest

from fit_scenarios import (
    broad_under_narrow, narrow_on_slope, subtracted, unseeded_neighbour,
)
from xrd_workbench.services.joint_fit import (
    ComponentSeed, JointFitError, joint_fit, seed_from_gesture, voigt,
)
import xrd_workbench.services.joint_fit as jf


def fit(scenario, **options):
    return joint_fit(scenario.x, scenario.y, scenario.seeds,
                     spacing=options.pop("spacing", scenario.spacing),
                     hints=scenario.hints, **options)


def matched(result, scenario):
    """Pair each true peak with the fitted component carrying the same seed key."""
    by_key = {component.key: component for component in result.components}
    return [(peak, by_key[seed.key]) for peak, seed in zip(
        sorted(scenario.peaks, key=lambda p: p.center),
        sorted(scenario.seeds, key=lambda s: s.center))]


def assert_recovered(result, scenario, *, sigmas=4.0, slack=0.02):
    """Each parameter agrees with the truth within its error (plus a small slack)."""
    assert result.converged
    for peak, component in matched(result, scenario):
        errors = component.errors
        assert abs(component.center - peak.center) <= sigmas * errors["center"] + 1e-3
        for name, true in (("area", peak.area), ("fwhm", peak.fwhm), ("height", peak.height)):
            value = getattr(component, name)
            assert abs(value - true) <= sigmas * errors[name] + slack * abs(true), (
                f"{scenario.name}: {name} {value:.4g} vs {true:.4g} ± {errors[name]:.2g}")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_narrow_peaks_on_a_slope_are_recovered(seed):
    scenario = narrow_on_slope(seed)
    assert_recovered(fit(scenario), scenario)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_drawn_broad_peak_is_not_absorbed_by_the_background(seed):
    scenario = broad_under_narrow(seed)
    result = fit(scenario)
    assert_recovered(result, scenario)
    background_error = result.background(scenario.x) - scenario.background
    assert np.max(np.abs(background_error)) < 0.1 * scenario.peaks[0].height


def test_scaled_counts_agree_with_raw_counts_within_errors():
    """Raw integer counts use Poisson noise; scaled counts estimate the noise law."""
    raw, scaled = broad_under_narrow(0), broad_under_narrow(0, scale=1 / 4000.0)
    factor = scaled.peaks[0].height / raw.peaks[0].height
    first, second = fit(raw), fit(scaled)
    assert second.converged
    for a, b in zip(first.components, second.components):
        for name in ("center", "fwhm"):
            assert abs(getattr(b, name) - getattr(a, name)) <= 0.5 * a.errors[name]
        assert abs(b.area / factor - a.area) <= 0.5 * a.errors["area"]
        assert b.errors["area"] / factor == pytest.approx(a.errors["area"], rel=0.3)


@pytest.mark.parametrize("seed", [0, 1])
def test_negative_points_after_subtraction_are_handled(seed):
    scenario = subtracted(seed)
    assert np.any(scenario.y < 0)
    assert_recovered(fit(scenario), scenario)


def test_repeated_fit_is_stable():
    scenario = broad_under_narrow(0)
    first = fit(scenario)
    again = joint_fit(scenario.x, scenario.y, [c.seed() for c in first.components],
                      spacing=scenario.spacing, hints=scenario.hints,
                      background=first.background(scenario.x))
    for a, b in zip(first.components, again.components):
        for name in ("center", "height", "fwhm", "area"):
            assert abs(getattr(b, name) - getattr(a, name)) <= 0.1 * a.errors[name], name


def test_spacing_change_keeps_components_within_their_errors():
    scenario = broad_under_narrow(0)
    first = fit(scenario)
    coarse = joint_fit(scenario.x, scenario.y, [c.seed() for c in first.components],
                       spacing=0.5, hints=scenario.hints)
    for a, b in zip(first.components, coarse.components):
        for name in ("center", "fwhm", "area"):
            assert abs(getattr(b, name) - getattr(a, name)) <= 1.5 * a.errors[name], name


def test_unaccepted_peak_does_not_lift_the_background():
    scenario = unseeded_neighbour(0)
    result = fit(scenario)
    assert_recovered(result, scenario)
    near = (scenario.x > 39.0) & (scenario.x < 40.2)
    lift = result.background(scenario.x[near]) - scenario.background[near]
    assert np.max(np.abs(lift)) < 0.08 * 1500.0


def test_excluded_interval_bridges_the_background_straight():
    scenario = narrow_on_slope(0)
    result = fit(scenario, excluded=((35.0, 40.0),))
    xs = np.linspace(35.0, 40.0, 60)
    values = result.background(xs)
    straight = np.interp(xs, [xs[0], xs[-1]], [values[0], values[-1]])
    assert np.max(np.abs(values - straight)) < 1e-3 * np.ptp(scenario.y)


def test_iteration_limit_is_reported_not_hidden():
    scenario = narrow_on_slope(0)
    result = fit(scenario, max_nfev=1)
    assert result.status == "limit"
    assert not result.converged


@pytest.mark.parametrize("with_components", [True, False])
def test_unfinished_reweighting_is_a_limit_not_convergence(monkeypatch, with_components):
    # Robust weights and the noise model need several passes on a scan with
    # unaccepted reflections; stopping early must not be reported as converged.
    scenario = unseeded_neighbour(0)
    seeds = scenario.seeds if with_components else ()
    monkeypatch.setattr(jf, "OUTER_PASSES", 2)
    early = joint_fit(scenario.x, scenario.y, seeds, spacing=0.25, hints=scenario.hints)
    assert early.status == "limit" and not early.converged
    assert "reweighting" in early.message
    monkeypatch.undo()
    finished = joint_fit(scenario.x, scenario.y, seeds, spacing=0.25, hints=scenario.hints)
    assert finished.converged


def test_converged_background_no_longer_moves():
    scenario = unseeded_neighbour(1)
    result = joint_fit(scenario.x, scenario.y, (), spacing=0.25)
    assert result.converged
    again = joint_fit(scenario.x, scenario.y, (), spacing=0.25,
                      background=result.background(scenario.x))
    sigma = np.sqrt(result.noise[0] + result.noise[1] * np.maximum(result.model(scenario.x), 0))
    assert np.max(np.abs(again.background(scenario.x) - result.background(scenario.x)) / sigma) < 0.1


def test_gesture_does_not_count_accepted_components_twice():
    seed, hint = seed_from_gesture(25.0, 2.0, top=1000.0, level=300.0, existing=150.0, key=7)
    assert seed.height == pytest.approx(550.0)
    assert seed.key == 7
    assert hint.level == 300.0 and hint.center == 25.0
    shape = voigt(np.array([25.0 + 2.0]), 1.0, 25.0, seed.sigma, seed.gamma)[0]
    assert shape == pytest.approx(0.5, rel=1e-3)


@pytest.mark.parametrize("top, level, half_width", [(300.0, 300.0, 1.0), (500.0, 300.0, 0.0)])
def test_gesture_without_height_or_width_is_rejected(top, level, half_width):
    with pytest.raises(JointFitError):
        seed_from_gesture(25.0, half_width, top, level)


def test_invalid_input_is_rejected():
    x = np.linspace(0, 10, 100)
    background_only = joint_fit(x, np.ones_like(x), (), spacing=0.5)
    assert background_only.converged and background_only.components == ()
    with pytest.raises(JointFitError):
        joint_fit(x, np.ones_like(x), (ComponentSeed(20.0, 1.0, .1, .1),), spacing=0.5)
    with pytest.raises(JointFitError):
        joint_fit(x[::-1], np.ones_like(x), (ComponentSeed(5.0, 1.0, .1, .1),), spacing=0.5)


@pytest.mark.parametrize("seed", [0, 1])
def test_ambiguous_halo_reports_an_honest_uncertainty(seed):
    """On a steep low-angle rise the halo and background are not separable.

    The fit cannot know the true split, but its reported error must cover it.
    """
    scenario = broad_under_narrow(seed, background_kind="steep")
    result = fit(scenario)
    halo = next(c for c in result.components if c.key == 1)
    truth = scenario.peaks[0]
    assert abs(halo.area - truth.area) <= 3.0 * halo.errors["area"]
    assert halo.errors["area"] > 0.04 * truth.area


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_weak_peak_at_low_counts_is_recovered_with_honest_errors(seed):
    from fit_scenarios import weak_low_counts
    scenario = weak_low_counts(seed)
    result = fit(scenario)
    assert_recovered(result, scenario, sigmas=3.0, slack=0.0)
    assert 0.7 < result.reduced_chi2 < 1.5


def test_background_step_is_fitted_at_its_position():
    from fit_scenarios import edge_step
    scenario = edge_step(0)
    ignored = ((31.5, 34.5),)
    with_step = fit(scenario, steps=(17.0,), ignored=ignored)
    assert_recovered(with_step, scenario, sigmas=3.0, slack=0.0)
    (position, _width, height), = with_step.steps
    assert position == 17.0 and height == pytest.approx(500.0, rel=0.1)
    outside = (np.abs(scenario.x - 17.0) > 0.05) & (scenario.x < 28.0)
    error = with_step.background(scenario.x[outside]) - scenario.background[outside]
    assert np.max(np.abs(error)) < 30.0


def test_located_step_matches_the_true_edge():
    from fit_scenarios import edge_step
    from xrd_workbench.services.joint_fit import locate_step
    scenario = edge_step(0)
    assert locate_step(scenario.x, scenario.y, 17.15) == pytest.approx(17.0, abs=0.02)


def test_filter_edge_angle_for_a_substrate_reflection():
    from xrd_workbench.services.joint_fit import filter_edge_angle
    # LiNbO3 (104) with Cu Kα1: the Ni K edge cuts its streak near 31.67°.
    assert filter_edge_angle(32.819) == pytest.approx(31.67, abs=0.02)


def test_ignored_saturated_reflection_does_not_move_the_background():
    from fit_scenarios import edge_step
    scenario = edge_step(0)
    result = fit(scenario, steps=(17.0,), ignored=((31.5, 34.5),))
    from fit_scenarios import TruePeak
    # Outside the ignored interval the substrate's long tails are part of
    # what the user sees as background; the fit must follow them, not jump.
    tails = TruePeak(32.8, 2.0e6, 0.03).values(scenario.x)
    near = (np.abs(scenario.x - 32.8) > 2.0) & (scenario.x > 25.0)
    error = result.background(scenario.x[near]) - (scenario.background + tails)[near]
    assert np.max(np.abs(error)) < 40.0


# ------------------------------------------------------------- background steps

def test_detector_finds_a_data_step():
    from fit_scenarios import edge_step
    from xrd_workbench.services.background_steps import detect_steps
    scenario = edge_step(0)
    found = detect_steps(scenario.x, scenario.y, ignored=((31.5, 34.5),))
    data_steps = [c for c in found if c.source == "data"]
    assert len(data_steps) == 1
    assert data_steps[0].position == pytest.approx(17.0, abs=0.02)
    assert data_steps[0].height == pytest.approx(500.0, rel=0.15)


def test_detector_finds_the_filter_edge_of_a_strong_reflection():
    from xrd_workbench.services.background_steps import detect_steps, filter_edge_angle
    rng = np.random.default_rng(3)
    x = np.arange(20.0, 40.0, 0.005)
    edge = filter_edge_angle(32.82)
    background = 800 + 300 * (x > edge) * np.exp(-(x - edge) / 3.0)
    from fit_scenarios import TruePeak
    y = rng.poisson(background + TruePeak(32.82, 1.0e6, 0.03).values(x)).astype(float)
    found = detect_steps(x, y)
    edges = [c for c in found if c.source == "edge"]
    assert len(edges) == 1 and edges[0].position == pytest.approx(edge, abs=0.02)
    assert edges[0].parent == pytest.approx(32.82, abs=0.02)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_detector_does_not_mistake_peak_flanks_for_steps(seed):
    from fit_scenarios import (
        broad_under_narrow, flanks_without_steps, narrow_on_slope, subtracted,
        unseeded_neighbour, weak_low_counts,
    )
    from xrd_workbench.services.background_steps import detect_steps
    for scenario in (flanks_without_steps(seed), broad_under_narrow(seed), narrow_on_slope(seed),
                     unseeded_neighbour(seed), weak_low_counts(seed), subtracted(seed)):
        found = detect_steps(scenario.x, scenario.y)
        assert found == [], (scenario.name, found)


def test_initial_background_keeps_a_step_sharp():
    from fit_scenarios import edge_step
    from xrd_workbench.services.background import estimate_background
    scenario = edge_step(0)
    plain = estimate_background(scenario.x, scenario.y, axis_name="2Theta", spacing=0.25)
    split = estimate_background(scenario.x, scenario.y, axis_name="2Theta", spacing=0.25,
                                steps=(17.0,))
    left, right = np.array([16.9]), np.array([17.1])
    assert float((split.values(right) - split.values(left))[0]) > 350.0
    assert float((plain.values(right) - plain.values(left))[0]) < 100.0


# ------------------------------------------------------------- asymmetric profile

@pytest.mark.parametrize("seed", [0, 1])
def test_split_voigt_recovers_an_asymmetric_peak(seed):
    from fit_scenarios import asymmetric_peak
    from xrd_workbench.services.joint_fit import split_area, split_fwhm, widths_for_fwhm
    scenario = asymmetric_peak(seed)
    sigma, gamma = widths_for_fwhm(0.6)
    result = fit(scenario)
    peak = result.components[0]
    assert result.converged
    assert abs(peak.center - 15.0) <= 3 * peak.errors["center"] + 1e-3
    assert abs(peak.asymmetry - 0.35) <= 3 * peak.errors["asymmetry"]
    assert abs(peak.area - split_area(1200, sigma, gamma, 0.35)) <= 3 * peak.errors["area"]
    assert abs(peak.fwhm - split_fwhm(sigma, gamma, 0.35)) <= 3 * peak.errors["fwhm"]


def test_symmetric_seed_stays_symmetric():
    scenario = narrow_on_slope(0)
    result = fit(scenario)
    assert all(c.asymmetry is None and "asymmetry" not in c.errors for c in result.components)
    assert all(c.seed().asymmetry is None for c in result.components)


def test_starting_background_on_the_full_axis_works_with_ignored_intervals():
    from fit_scenarios import edge_step
    scenario = edge_step(0)
    options = dict(spacing=scenario.spacing, steps=(17.0,), ignored=((31.5, 34.5),))
    first = joint_fit(scenario.x, scenario.y, scenario.seeds, **options)
    again = joint_fit(scenario.x, scenario.y, [c.seed() for c in first.components],
                      background=first.background(scenario.x), **options)
    assert again.converged
    assert abs(again.components[0].area - first.components[0].area) <= .1 * first.components[0].errors["area"]


def test_noiseless_pattern_converges():
    # A calculated pattern has no counting noise; the reweighting must still
    # settle instead of chasing an ever smaller noise estimate.
    x = np.linspace(20.0, 60.0, 801)
    truth = 30.0 + 0.2 * (x - 20.0) + voigt(x, 400.0, 40.0, 0.05, 0.05)
    result = joint_fit(x, truth, [ComponentSeed(40.02, 350.0, 0.06, 0.04, key=1)], spacing=0.5)
    assert result.converged
    assert result.components[0].center == pytest.approx(40.0, abs=1e-3)


def test_noise_law_does_not_oscillate_beside_an_unaccepted_reflection():
    # Smooth (non-count) data with a strong reflection that is not accepted:
    # undamped re-estimates of the noise law alternated between two values.
    x = np.linspace(20.0, 24.0, 501)
    y = (5.0 + 0.1 * (x - 22.0) + voigt(x, 120.0, 21.0, 0.05, 0.025)
         + voigt(x, 60.0, 21.42, 0.05, 0.025))
    result = joint_fit(x, y, [ComponentSeed(21.42, 60.0, 0.05, 0.03, key=1)], spacing=0.75)
    assert result.converged
