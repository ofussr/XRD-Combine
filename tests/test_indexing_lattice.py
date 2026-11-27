"""Shared indexing tools: calculated lines, figures of merit, lattice
comparison and the a-priori zero-shift estimate."""

import math

import numpy as np
import pytest

from xrd_workbench.indexing.lattice import (figures_of_merit, lattice_lines, match_lines,
                                            same_lattice)
from xrd_workbench.indexing.zero_shift import estimate_zero_shift, pair_shift
from indexing_fixtures import reciprocal


def test_index_range_follows_the_cell_not_a_fixed_limit():
    # A 30 Å axis needs l up to 12 for d = 2.5 Å; a fixed |l| <= 5 would miss them.
    lines = lattice_lines(reciprocal((4, 4, 30, 90, 90, 90)), 1 / 2.5 ** 2)
    assert (0, 0, 12) in [hkl for j in range(len(lines)) for hkl in lines.group(j)]
    assert np.all(np.diff(lines.q) > 0)


def test_symmetry_equivalent_reflections_form_one_line():
    lines = lattice_lines(reciprocal((4, 4, 4, 90, 90, 90)), 3 / 16 + 1e-9)
    assert lines.q.tolist() == pytest.approx([1 / 16, 2 / 16, 3 / 16])
    assert set(lines.group(0)) == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


def test_matching_is_one_to_one_and_closest_first():
    lines = lattice_lines(reciprocal((4, 4, 4, 90, 90, 90)), 0.3)
    observed = np.array([1 / 16 + 1e-6, 1 / 16 - 2e-6, 2 / 16])
    match = match_lines(observed, np.full(3, 1e-5), lines)
    assert match == {0: 0, 2: 1}       # line 1 is farther from Q(100) than line 0


def test_de_wolff_and_smith_snyder_definitions():
    # Q_N = 0.5, mean |ΔQ| = 1e-4 over N = 5 lines, N_calc = 10 below Q_N.
    q = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    delta = {i: (-1) ** i * 1e-4 for i in range(5)}
    calc = np.linspace(0.05, 0.5, 10)
    merit = figures_of_merit(q, delta, calc, delta_two_theta={i: 0.01 for i in range(5)})
    assert merit.m == pytest.approx(0.5 / (2 * 1e-4 * 10))
    assert merit.f == pytest.approx((1 / 0.01) * (5 / 10))
    assert (merit.lines, merit.n_calc) == (5, 10)


def test_merit_counts_only_indexed_lines_among_the_first_twenty():
    q = np.linspace(0.01, 0.3, 25)
    delta = {i: 1e-5 for i in range(25) if i != 3}
    merit = figures_of_merit(q, delta, q)
    assert merit.lines == 19
    assert merit.q_n == pytest.approx(q[19])


def test_same_lattice_in_another_basis_and_a_different_lattice():
    g = reciprocal((5.2, 7.3, 9.1, 95, 103, 88))
    direct = np.linalg.inv(g)
    basis = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]])
    assert same_lattice(g, np.linalg.inv(basis @ direct @ basis.T))
    assert not same_lattice(g, reciprocal((5.2, 7.3, 9.2, 95, 103, 88)))


def test_reflection_pair_shift_is_exact_for_a_known_offset():
    wavelength, d = 1.540598, 6.0
    true = [math.degrees(2 * math.asin(wavelength / (2 * d / m))) for m in (1, 2)]
    observed = [angle - 0.08 for angle in true]
    assert pair_shift(observed[0], observed[1], 2) == pytest.approx(0.08, abs=1e-9)


def test_dong_bi2201_example():
    # Dong, Wu & Chen (1999), Table 1: twelve 00l lines; Table 2: twelve
    # reflection pairs, average zero shift −0.0334°.
    observed = [14.418, 21.682, 29.032, 36.512, 44.153, 52.008, 60.136, 68.614,
                77.542, 87.068, 97.417, 108.970]
    estimate = estimate_zero_shift(observed)
    assert len(estimate.pairs) == 12
    assert estimate.decision == "one_category"
    assert estimate.corrections[0] == pytest.approx(-0.0334, abs=5e-4)
    orders = sorted((p.low_two_theta, p.high_two_theta, p.order) for p in estimate.pairs)
    assert (14.418, 97.417, 6) in orders and (44.153, 97.417, 2) in orders


def test_lines_below_ten_degrees_are_excluded_and_too_few_pairs_reported():
    estimate = estimate_zero_shift([7.228, 14.418, 30.0, 47.5])
    assert all(p.low_two_theta >= 10 for p in estimate.pairs)
    assert estimate.corrections == ()
    assert estimate.decision == "too_few_pairs"


# ---------------------------------------------------------------- matching

import itertools
import json
from pathlib import Path

from xrd_workbench.indexing.lattice import CalculatedLines

REGRESSION = Path(__file__).parent / "fixtures" / "matching_regression"


def calculated(values):
    values = np.asarray(values, dtype=float)
    return CalculatedLines(values, np.arange(values.size), np.zeros((values.size, 3), dtype=int))


def brute_force(q, tol, calc):
    """Every one-to-one assignment: most matches, then least Σ(ΔQ/tol)²."""
    options = [[None] + [j for j in range(calc.size) if abs(calc[j] - q[i]) <= tol[i]]
               for i in range(q.size)]
    best = None
    for choice in itertools.product(*options):
        used = [j for j in choice if j is not None]
        if len(used) != len(set(used)):
            continue
        cost = sum(((calc[j] - q[i]) / tol[i]) ** 2 for i, j in enumerate(choice) if j is not None)
        key = (-len(used), cost)
        if best is None or key < best[0]:
            best = (key, choice)
    return best[0]


def test_conflict_is_resolved_for_the_most_matches():
    # Line A fits only reflection 1; line B fits 1 (closer) and 2.
    calc = calculated([1.000, 1.010])
    match = match_lines(np.array([0.994, 1.003]), np.array([0.008, 0.008]), calc)
    assert match == {0: 0, 1: 1}


def test_extra_line_stays_unindexed_and_tolerances_hold():
    calc = calculated([1.0, 2.0, 3.0])
    q = np.array([1.001, 1.002, 2.0, 2.5, 3.0])
    tol = np.full(q.size, 0.01)
    match = match_lines(q, tol, calc)
    assert len(match) == 3 and 3 not in match
    assert match[0] == 0 and 1 not in match            # the closer of two lines takes Q = 1
    assert all(abs(calc.q[j] - q[i]) <= tol[i] for i, j in match.items())


def test_permutation_of_input_lines_keeps_a_unique_assignment():
    calc = calculated([1.0, 1.01, 1.02, 2.0, 2.02])
    q = np.array([0.995, 1.004, 1.018, 2.009, 2.021])
    tol = np.array([0.008, 0.008, 0.008, 0.012, 0.012])
    reference = {float(q[i]): float(calc.q[j]) for i, j in match_lines(q, tol, calc).items()}
    rng = np.random.default_rng(5)
    for _ in range(20):
        order = rng.permutation(q.size)
        match = match_lines(q[order], tol[order], calc)
        assert {float(q[order][i]): float(calc.q[j]) for i, j in match.items()} == reference


def test_matching_equals_brute_force_on_random_conflicts():
    rng = np.random.default_rng(11)
    for _ in range(300):
        calc = calculated(np.sort(rng.uniform(0, 1, rng.integers(2, 8))))
        q = np.sort(rng.uniform(0, 1, rng.integers(2, 7)))
        tol = rng.uniform(0.02, 0.15, q.size)
        match = match_lines(q, tol, calc)
        assert len(set(match.values())) == len(match)
        assert all(abs(calc.q[j] - q[i]) <= tol[i] for i, j in match.items())
        cost = sum(((calc.q[j] - q[i]) / tol[i]) ** 2 for i, j in match.items())
        expected_count, expected_cost = brute_force(q, tol, calc.q)
        assert len(match) == -expected_count
        assert cost == pytest.approx(expected_cost, abs=1e-9)


def test_review_regression_matches_all_twenty_lines_at_the_true_cell():
    case = json.loads((REGRESSION / "case.json").read_text(encoding="utf-8"))
    rows = np.genfromtxt(REGRESSION / "peaks.csv", delimiter=",", names=True)
    q = (2 * np.sin(np.radians(rows["observed_two_theta_deg"] / 2)) / case["wavelength_angstrom"]) ** 2
    angle = rows["observed_two_theta_deg"]
    tol = np.maximum(
        np.abs((2 * np.sin(np.radians((angle + rows["tolerance_deg"]) / 2)) / case["wavelength_angstrom"]) ** 2 - q),
        np.abs(q - (2 * np.sin(np.radians((angle - rows["tolerance_deg"]) / 2)) / case["wavelength_angstrom"]) ** 2))
    lines = lattice_lines(reciprocal(case["true_cell"]), float(q[-1] + 2 * tol[-1]))
    assert len(match_lines(q, tol, lines)) == 20


def test_factor_widens_the_windows_and_keeps_the_optimum():
    # factor × tol is the window; the costs are normalised by it as well.
    rng = np.random.default_rng(23)
    for _ in range(100):
        calc = calculated(np.sort(rng.uniform(0, 1, rng.integers(2, 7))))
        q = np.sort(rng.uniform(0, 1, rng.integers(2, 6)))
        tol = rng.uniform(0.01, 0.06, q.size)
        match = match_lines(q, tol, calc, factor=2.5)
        assert all(abs(calc.q[j] - q[i]) <= 2.5 * tol[i] for i, j in match.items())
        expected_count, _ = brute_force(q, 2.5 * tol, calc.q)
        assert len(match) == -expected_count
        assert len(match) >= len(match_lines(q, tol, calc))


def test_a_line_with_an_allowed_reflection_can_stay_unindexed():
    # Both lines allow only Q = 1; one reflection serves one line.
    calc = calculated([1.0])
    match = match_lines(np.array([0.998, 1.001]), np.array([0.01, 0.01]), calc)
    assert match == {1: 0}
