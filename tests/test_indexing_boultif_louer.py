"""Boultif–Louër exhaustive dichotomy (strategy of the 1991 and 2004 papers) on analytic patterns."""

from threading import Event

import numpy as np
import pytest

from xrd_workbench.indexing.indexing_boultif_louer import BoultifLouerSettings
from xrd_workbench.indexing.lattice import same_lattice
from xrd_workbench.indexing.models import IndexingCancelled, IndexingRequest, Peak
from xrd_workbench.indexing.service import run_indexing
from indexing_fixtures import (CU_KA1, NIST_SI_ANGLES, NIST_SI_LATTICE, NIST_SI_WAVELENGTH,
                               SEARCH_CELLS, reciprocal, two_theta_lines)


def run(angles, wavelength=CU_KA1, tolerance=0.03, progress=None, cancel=None, **settings):
    peaks = tuple(Peak(x, uncertainty=tolerance, peak_id=i + 1) for i, x in enumerate(angles))
    request = IndexingRequest(peaks, "boultif_louer", "two_theta", wavelength,
                              BoultifLouerSettings(**settings))
    return run_indexing(request, cancel, progress)


def find(result, cell):
    return [c for c in result.candidates if same_lattice(c.reciprocal_metric, reciprocal(cell))]


@pytest.mark.parametrize("system", [s for s in SEARCH_CELLS if s != "triclinic"])
def test_each_system_is_found_first_and_fully_indexed(system):
    cell = SEARCH_CELLS[system]
    result = run(two_theta_lines(cell), systems=(system,))
    best = result.candidates[0]
    assert same_lattice(best.reciprocal_metric, reciprocal(cell))
    assert best.crystal_system == system
    assert len(best.indexed_lines) == 20 and best.merit_lines == 20
    assert best.m20 > 100
    # By default the search stops after the first credible shell; that is not
    # a completed plan unless the stop was in the last shell.
    run_info = result.diagnostics["system_runs"][0]
    if run_info["complete_up_to_volume"] < run_info["volume_limit"]:
        assert result.diagnostics["search_status"] == "stopped_after_solution"
        assert result.diagnostics["exhaustive_search"] is False
    else:
        assert result.diagnostics["search_status"] == "completed"


def test_triclinic_cell_is_found_and_reported_reduced():
    cell = SEARCH_CELLS["triclinic"]
    result = run(two_theta_lines(cell), systems=("triclinic",))
    best = result.candidates[0]
    assert same_lattice(best.reciprocal_metric, reciprocal(cell))
    np.testing.assert_allclose(best.reduced.direct_metric,
                               np.linalg.inv(np.array(best.reciprocal_metric)), atol=1e-6)


def test_long_axis_beyond_a_fixed_index_limit():
    # c = 23.5 Å: the first twenty lines already need l = 8, beyond the
    # former fixed limit |l| <= 5; the review of 30 lines goes further.
    cell = (4.2, 4.2, 23.5, 90, 90, 90)
    result = run(two_theta_lines(cell, count=30), systems=("tetragonal",))
    best = result.candidates[0]
    assert same_lattice(best.reciprocal_metric, reciprocal(cell))
    assert len(best.indexed_lines) == 30
    assert max(abs(line.l) for line in best.indexed_lines) >= 10


def test_lattice_metric_singularity_listed_in_decreasing_symmetry():
    # A hexagonal pattern is also indexed by an orthorhombic cell of half
    # the volume (Boultif & Louër 2004, section 4.2).
    cell = SEARCH_CELLS["hexagonal"]
    result = run(two_theta_lines(cell), systems=("hexagonal", "orthorhombic"))
    systems = [c.crystal_system for c in result.candidates]
    assert systems[0] == "hexagonal"
    sub = [c for c in result.candidates if c.crystal_system == "orthorhombic"]
    assert sub and sub[0].volume == pytest.approx(result.candidates[0].volume / 2, rel=1e-3)
    runs = {run["crystal_system"]: run for run in result.diagnostics["system_runs"]}
    # The orthorhombic search was limited to volumes below the hexagonal cell.
    assert runs["orthorhombic"]["volume_limit"] < result.candidates[0].volume


def test_candidates_are_distinct_lattices():
    result = run(two_theta_lines(SEARCH_CELLS["cubic"]),
                 systems=("cubic", "tetragonal", "hexagonal", "orthorhombic"))
    metrics = [c.reciprocal_metric for c in result.candidates]
    for i, a in enumerate(metrics):
        for b in metrics[i + 1:]:
            assert not same_lattice(a, b)
    assert result.candidates[0].crystal_system == "cubic"


def test_spurious_line_tolerated_only_when_allowed():
    cell = SEARCH_CELLS["monoclinic"]
    angles = two_theta_lines(cell, count=21)
    angles.insert(3, round((angles[2] + angles[3]) / 2, 3))   # impurity line
    angles = angles[:21]
    strict = run(angles, systems=("monoclinic",), search_peak_count=21)
    assert not find(strict, cell)
    tolerant = run(angles, systems=("monoclinic",), search_peak_count=21,
                   max_spurious_search_lines=1)
    best = find(tolerant, cell)[0]
    assert [line.observed_index for line in best.unindexed_lines] == [3]
    assert best.merit_lines == 19          # M(N) over the indexed lines among the first 20


def test_zero_shift_estimate_and_refinement():
    cell = SEARCH_CELLS["orthorhombic"]
    angles = two_theta_lines(cell, count=30, offset=-0.10)
    assert not find(run(angles, systems=("orthorhombic",)), cell)
    result = run(angles, systems=("orthorhombic",), estimate_zero_shift=True,
                 refine_zero_shift=True)
    estimate = result.diagnostics["zero_shift_estimate"]
    assert estimate["corrections"][0] == pytest.approx(0.10, abs=0.02)
    best = find(result, cell)[0]
    assert best.zero_shift_deg == pytest.approx(0.10, abs=0.002)
    assert best.cell.c == pytest.approx(15, abs=2e-3)
    for line in best.indexed_lines:          # Δ2θ uses the corrected position
        assert line.delta_two_theta == pytest.approx(
            line.observed_position + best.zero_shift_deg - line.calculated_two_theta, abs=1e-9)
        assert line.delta_q == pytest.approx(line.observed_q - line.calculated_q)


def test_nist_silicon_published_positions():
    result = run(NIST_SI_ANGLES, wavelength=NIST_SI_WAVELENGTH, tolerance=0.002, systems=("cubic",))
    best = result.candidates[0]
    assert best.cell.a == pytest.approx(NIST_SI_LATTICE, abs=2e-4)
    assert len(best.indexed_lines) == 11 and best.merit_lines == 11
    assert max(abs(line.delta_two_theta) for line in best.indexed_lines) < 0.002


def test_centred_cubic_listed_before_its_derived_tetragonal_cell():
    # Silicon (F-centred): a tetragonal cell of half the volume indexes the same
    # lines with a higher M because the cubic cell counts absent reflections.
    result = run(NIST_SI_ANGLES, wavelength=NIST_SI_WAVELENGTH, tolerance=0.002,
                 systems=("cubic", "tetragonal"))
    assert result.candidates[0].crystal_system == "cubic"
    derived = [c for c in result.candidates if c.volume == pytest.approx(result.candidates[0].volume / 2,
                                                                          rel=1e-3)]
    assert derived and derived[0].m20 > result.candidates[0].m20


def test_domain_limit_is_reported_as_incomplete():
    result = run(two_theta_lines(SEARCH_CELLS["triclinic"]), systems=("triclinic",),
                 max_domains_per_system=1000, max_cell_volume=800)
    assert result.diagnostics["search_status"] == "domain_limit"
    run_info = result.diagnostics["system_runs"][0]
    assert run_info["status"] == "domain_limit"
    assert run_info["complete_up_to_volume"] < 800
    assert result.diagnostics["exhaustive_search"] is False
    assert any("not exhaustive" in w for w in result.diagnostics["warnings"])
    assert "complete only up to" in result.diagnostics["coverage"][0]


# ------------------------------------------------- completeness of the search

CUBIC = SEARCH_CELLS["cubic"]          # 7 Å, 343 Å^3: found in the first shell


def test_early_stop_below_a_larger_volume_limit_is_not_a_completed_search():
    result = run(two_theta_lines(CUBIC), systems=("cubic",), max_cell_volume=2500)
    d = result.diagnostics
    assert result.candidates
    assert d["search_status"] == "stopped_after_solution"
    assert d["exhaustive_search"] is False
    run_info = d["system_runs"][0]
    assert run_info["status"] == "stopped_after_solution"
    assert run_info["complete_up_to_volume"] < run_info["volume_limit"] == 2500
    assert "larger volumes not searched" in d["coverage"][0]


def test_full_volume_scan_completes_the_plan():
    result = run(two_theta_lines(CUBIC), systems=("cubic",), max_cell_volume=2500,
                 full_volume_scan=True)
    d = result.diagnostics
    assert d["search_status"] == "completed" and d["exhaustive_search"] is True
    assert d["system_runs"][0]["complete_up_to_volume"] == 2500
    assert d["coverage"][0].endswith("searched up to 2500 Å^3")


def test_completed_plan_without_candidates_states_its_limit():
    # The true cell (343 Å^3) lies above the limit: nothing is found, and the
    # report says only that volumes up to 300 Å^3 were searched.
    result = run(two_theta_lines(CUBIC), systems=("cubic",), max_cell_volume=300)
    d = result.diagnostics
    assert not result.candidates
    assert d["search_status"] == "completed"
    assert "300" in d["coverage"][0]


def test_mixed_runs_report_the_least_complete_state():
    result = run(two_theta_lines(CUBIC), systems=("cubic", "triclinic"), max_domains_per_system=1000)
    d = result.diagnostics
    assert d["search_status"] == "domain_limit" and d["exhaustive_search"] is False
    assert d["status_counts"] == {"completed": 0, "stopped_after_solution": 1, "domain_limit": 1}
    cubic, triclinic = d["system_runs"]
    assert cubic["status"] == "stopped_after_solution"
    assert triclinic["status"] == "domain_limit"
    # The lower-symmetry search was capped below the cubic solution.
    assert triclinic["volume_limit_source"] == "higher_symmetry_solution"
    assert triclinic["volume_limit"] < 343
    assert len(d["coverage"]) == 2


def test_lower_system_below_a_higher_symmetry_solution_is_completed():
    result = run(two_theta_lines(SEARCH_CELLS["orthorhombic"]), systems=("orthorhombic", "monoclinic"))
    d = result.diagnostics
    assert d["status_counts"]["completed"] == 1 and d["status_counts"]["stopped_after_solution"] == 1
    assert d["search_status"] == "stopped_after_solution"
    assert "below a credible higher-symmetry solution" in d["coverage"][1]


def test_visser_never_claims_completeness():
    peaks = tuple(Peak(x, uncertainty=0.03, peak_id=i + 1) for i, x in enumerate(two_theta_lines(CUBIC)))
    from xrd_workbench.indexing.indexing_visser import VisserSettings
    result = run_indexing(IndexingRequest(peaks, "visser", "two_theta", CU_KA1, VisserSettings()))
    assert result.diagnostics["search_status"] == "zone_search"
    assert result.diagnostics["exhaustive_search"] is False


def test_progress_reports_and_cancellation():
    seen = []
    event = Event()

    def progress(info):
        seen.append(info)
        if len(seen) > 3:
            event.set()

    with pytest.raises(IndexingCancelled):
        run(two_theta_lines(SEARCH_CELLS["monoclinic"]), systems=("monoclinic",),
            progress=progress, cancel=event)
    assert seen[0]["stage"] == "search" and seen[0]["system"] == "monoclinic"
    assert len(seen[0]["volume"]) == 2


def test_review_regression_keeps_the_true_cell_with_all_twenty_lines():
    # Synthetic case from the review of 3.0.3a7: greedy matching left the
    # first line unindexed at the true cell and the search lost the cell.
    import json
    from pathlib import Path
    folder = Path(__file__).parent / "fixtures" / "matching_regression"
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    rows = np.genfromtxt(folder / "peaks.csv", delimiter=",", names=True)
    peaks = tuple(Peak(float(x), uncertainty=float(t), peak_id=int(i)) for x, t, i in
                  zip(rows["observed_two_theta_deg"], rows["tolerance_deg"], rows["peak_id"]))
    result = run_indexing(IndexingRequest(peaks, "boultif_louer", "two_theta", case["wavelength_angstrom"],
                                          BoultifLouerSettings(**case["search_settings"])))
    true = [c for c in result.candidates if same_lattice(c.reciprocal_metric, reciprocal(case["true_cell"]))]
    assert true and true[0].rank == 1
    assert len(true[0].indexed_lines) == 20
    for line in true[0].indexed_lines:
        tolerance = rows["tolerance_deg"][int(line.peak_id) - 1]
        assert abs(line.delta_two_theta) <= tolerance + 1e-9
