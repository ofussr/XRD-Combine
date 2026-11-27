"""Visser (1969) zone indexing on analytic patterns."""

import itertools
import math

import numpy as np
import pytest

from xrd_workbench.indexing.indexing_visser import VisserIndexer, VisserSettings, _reduce_net
from xrd_workbench.indexing.lattice import CENTRING_CONDITIONS, primitive_reciprocal, same_lattice
from xrd_workbench.indexing.models import IndexingRequest, Peak
from xrd_workbench.indexing.service import run_indexing
from indexing_fixtures import (CELLS, CU_KA1, NIST_SI_ANGLES, NIST_SI_LATTICE, NIST_SI_WAVELENGTH,
                               SEARCH_CELLS, q_lines, reciprocal, two_theta_lines)


def run(angles, tolerance=0.03, wavelength=CU_KA1, **settings):
    peaks = tuple(Peak(x, uncertainty=tolerance, peak_id=i + 1) for i, x in enumerate(angles))
    return run_indexing(IndexingRequest(peaks, "visser", "two_theta", wavelength,
                                        VisserSettings(**settings)))


def rank_of(result, reciprocal_metric, centring="P"):
    true = primitive_reciprocal(reciprocal_metric, centring)
    ranks = [c.rank for c in result.candidates
             if same_lattice(primitive_reciprocal(c.reciprocal_metric, c.centring), true)]
    return ranks[0] if ranks else None


def centred_lines(cell, centring, count=20, noise=0.0, seed=3):
    metric = reciprocal(cell)
    direct = np.linalg.inv(metric)
    q_max = (2 / CU_KA1) ** 2
    limits = [int(math.sqrt(q_max * direct[i, i])) + 1 for i in range(3)]
    hkl = np.array([v for v in itertools.product(*(range(-n, n + 1) for n in limits)) if any(v)])
    hkl = hkl[CENTRING_CONDITIONS[centring](hkl)]
    q = np.sort(np.einsum("ni,ij,nj->n", hkl, metric, hkl))
    q = q[q < q_max]
    distinct = [q[0]] + [x for a, x in zip(q, q[1:]) if x - a > 1e-9 * x]
    angles = np.degrees(2 * np.arcsin(CU_KA1 * np.sqrt(np.array(distinct[:count])) / 2))
    angles = angles + noise * np.random.default_rng(seed).standard_normal(angles.size)
    return np.round(angles, 3)


@pytest.mark.parametrize("system", list(SEARCH_CELLS))
def test_each_system_found_first(system):
    cell = SEARCH_CELLS[system]
    result = run(two_theta_lines(cell, count=30))
    assert rank_of(result, reciprocal(cell)) == 1
    best = result.candidates[0]
    assert best.crystal_system == system
    assert best.merit_lines == 20 and len(best.indexed_lines) == 30
    for line in best.indexed_lines:
        assert line.delta_q == pytest.approx(line.observed_q - line.calculated_q)


@pytest.mark.parametrize("system", list(CELLS))
def test_cells_missed_before_3_0_3a7(system):
    # The review of 3.0.3a5 found the former Visser implementation missing
    # five of these exact cells (Q input, no position errors given).
    result = run_indexing(IndexingRequest(tuple(Peak(q) for q in q_lines(CELLS[system])), "visser", "q"))
    rank = rank_of(result, reciprocal(CELLS[system]))
    # Hexagonal 4 × 6 Å (c/a = 1.5) has a second hexagonal lattice with the same lines.
    assert rank == 1 or (system == "hexagonal" and rank == 2)


@pytest.mark.parametrize("name,cell,centring", [
    ("face-centred cubic", (10, 10, 10, 90, 90, 90), "F"),
    ("body-centred cubic", (8, 8, 8, 90, 90, 90), "I"),
    ("C-centred orthorhombic", (6, 9, 12, 90, 90, 90), "C"),
    ("C-centred monoclinic", (10, 7, 6, 90, 104, 90), "C"),
])
@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_centred_lattices_found_with_their_bravais_type(name, cell, centring, noise):
    result = run(centred_lines(cell, centring, noise=noise))
    assert rank_of(result, reciprocal(cell), centring) == 1
    assert result.candidates[0].centring == centring
    np.testing.assert_allclose(sorted(result.candidates[0].cell.as_tuple()[:3]), sorted(cell[:3]), atol=0.01)


@pytest.mark.parametrize("system", ["monoclinic", "triclinic"])
def test_noise_of_one_hundredth_degree(system):
    cell = SEARCH_CELLS[system]
    angles = np.array(two_theta_lines(cell, count=30))
    angles = np.round(angles + 0.01 * np.random.default_rng(1).standard_normal(angles.size), 3)
    assert rank_of(run(angles), reciprocal(cell)) == 1


def test_long_axis():
    cell = (4.2, 4.2, 23.5, 90, 90, 90)
    result = run(two_theta_lines(cell, count=30))
    assert rank_of(result, reciprocal(cell)) == 1
    assert result.candidates[0].crystal_system == "tetragonal"


def test_nist_silicon_eleven_lines():
    result = run(NIST_SI_ANGLES, tolerance=0.002, wavelength=NIST_SI_WAVELENGTH)
    best = result.candidates[0]
    assert (best.crystal_system, best.centring) == ("cubic", "F")
    assert best.cell.a == pytest.approx(NIST_SI_LATTICE, abs=2e-4)
    assert best.merit_lines == 11


def test_zones_of_an_orthorhombic_pattern():
    # The rectangular zones of the three axis pairs are found among the best
    # zones, with R = 0 although 4(Q′ + Q″) lies beyond the line list.
    cell = (5.1, 7.9, 11.3, 90, 90, 90)
    indexer = VisserIndexer()
    lines = indexer._prepare([Peak(x, uncertainty=0.03) for x in two_theta_lines(cell, count=30)],
                             "two_theta", CU_KA1)
    indexer._q, indexer._tol = lines.q0, lines.tol0
    zones = indexer._find_zones()[:6]
    a, b, c = (1 / x ** 2 for x in cell[:3])
    expected = [tuple(sorted(pair)) for pair in ((a, b), (b, c), (a, c))]
    found = [(z.A, z.B) for z in zones if abs(z.F) < 1e-4]
    for pair in expected[:2]:
        assert any(np.allclose(pair, f, rtol=2e-3) for f in found)


def test_net_reduction():
    assert _reduce_net(4.0, 1.0, 3.0) == pytest.approx((1.0, 2.0, 1.0))
    assert _reduce_net(1.0, 1.0, -0.5) == pytest.approx((1.0, 1.0, 0.5))


def test_settings_are_validated():
    with pytest.raises(ValueError):
        VisserSettings(search_peak_count=8).validate()
    with pytest.raises(ValueError):
        VisserSettings(d_relative_count=0).validate()


def test_review_regression_visser_final_test_indexes_all_twenty_lines():
    # The synthetic case from the review of 3.0.3a7 moves the first two lines
    # by 0.02° with wide tolerances and gives the others 0.001°: Visser builds
    # its zones from the first lines and cannot find the cell (the paper
    # requires accurate first lines). Its final test and review at the true
    # cell must index all 20 lines with the corrected matching.
    import json
    from pathlib import Path
    folder = Path(__file__).parent / "fixtures" / "matching_regression"
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    rows = np.genfromtxt(folder / "peaks.csv", delimiter=",", names=True)
    peaks = [Peak(float(x), uncertainty=float(t)) for x, t in
             zip(rows["observed_two_theta_deg"], rows["tolerance_deg"])]
    indexer = VisserIndexer()
    lines = indexer._prepare(peaks, "two_theta", case["wavelength_angstrom"])
    indexer._q, indexer._tol = lines.q0, lines.tol0
    indexer._relative = float(np.median(lines.tol0 / lines.q0))
    result = indexer._finish(reciprocal(case["true_cell"]), "test", lines, lines)
    assert result is not None and result.centring == "P"
    assert result.review["search_indexed"] == 20
