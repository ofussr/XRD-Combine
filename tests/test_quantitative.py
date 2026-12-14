"""Cell masses and Hill–Howard weight fractions (no GUI)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.models.atomic_masses import (
    ESTIMATED,
    NUCLIDE_MASSES,
    STANDARD_ATOMIC_WEIGHTS,
)
from xrd_workbench.models.crystal import CrystalAtom, direct_basis
from xrd_workbench.services.quantitative import (
    CellMass,
    cell_mass,
    crystal_cell_mass,
    element_mass,
    hill_howard_fractions,
)

ZNO = """data_zno
_chemical_formula_sum 'O Zn'
_cell_formula_units_Z 2
_cell_length_a 3.2498
_cell_length_b 3.2498
_cell_length_c 5.2066
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_space_group_name_H-M_alt 'P 63 m c'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Zn1 Zn 0.3333 0.6667 0
O1 O 0.3333 0.6667 0.3819
"""


def given(mass_times_volume: float) -> CellMass:
    return CellMass(mass_times_volume, 1.0, {}, {})


def atom(element: str, occupancy: float = 1.0) -> CrystalAtom:
    return CrystalAtom(element, element, np.zeros(3), occupancy)


def test_tables_hold_reference_values():
    assert STANDARD_ATOMIC_WEIGHTS["C"] == (12.011, 0.002)
    assert STANDARD_ATOMIC_WEIGHTS["Zn"] == (65.38, 0.02)
    assert STANDARD_ATOMIC_WEIGHTS["U"] == (238.03, 0.01)
    assert len(STANDARD_ATOMIC_WEIGHTS) == 84
    assert "Tc" not in STANDARD_ATOMIC_WEIGHTS and "Pu" not in STANDARD_ATOMIC_WEIGHTS
    assert NUCLIDE_MASSES["H"][1] == pytest.approx(1.00782503191, abs=1e-11)
    assert NUCLIDE_MASSES["C"][12] == 12.0
    assert NUCLIDE_MASSES["Tc"][99] == pytest.approx(98.906248114, abs=1e-9)
    assert ("Tc", 99) not in ESTIMATED and ("Tc", 83) in ESTIMATED


def test_published_rutile_corundum_example():
    # Hill & Howard (1987): rutile S = 1.165, mV = 9985; corundum S = 0.1708, mV = 156034.
    result = hill_howard_fractions([1.165, 0.1708], [given(9985), given(156034)])
    assert result.problems == ()
    assert result.q == pytest.approx((1.165 * 9985, 0.1708 * 156034))
    assert [round(100 * w, 4) for w in result.fractions] == [30.3855, 69.6145]


def test_common_factor_of_all_scales_does_not_change_fractions():
    cells = [given(9985), given(156034), given(4321)]
    scales = [1.165, 0.1708, 0.42]
    reference = hill_howard_fractions(scales, cells).fractions
    for factor in (1e-6, 3.7, 1e5):
        scaled = hill_howard_fractions([factor * s for s in scales], cells).fractions
        assert scaled == pytest.approx(reference, rel=1e-12)
    assert math.fsum(reference) == pytest.approx(1.0)


def test_zno_cell_mass_uses_the_expanded_atoms(tmp_path):
    path = tmp_path / "zno.cif"
    path.write_text(ZNO, encoding="utf-8")
    crystal = load_cif_document(path).crystal
    cell = crystal_cell_mass(crystal)
    assert cell.usable
    assert cell.content == {"Zn": 2.0, "O": 2.0}
    assert cell.mass == pytest.approx(2 * 65.38 + 2 * 15.999)
    a, c = 3.2498, 5.2066
    assert cell.volume == pytest.approx(math.sqrt(3) / 2 * a * a * c)


def test_occupancies_are_counted_and_z_is_not_applied_again():
    direct = direct_basis(4, 4, 4, 90, 90, 90)
    cell = cell_mass([atom("Ba", 0.5), atom("Sr", 0.5), atom("Ti"), atom("O"), atom("O"),
                      atom("O")], direct)
    expected = 0.5 * 137.33 + 0.5 * 87.62 + 47.867 + 3 * 15.999
    assert cell.mass == pytest.approx(expected)
    assert cell.volume == pytest.approx(64.0)


def test_element_without_standard_weight_needs_a_nuclide():
    direct = direct_basis(5, 5, 5, 90, 90, 90)
    missing = cell_mass([atom("Tc"), atom("O")], direct)
    assert not missing.usable and missing.mass is None
    assert [(p.code, p.context) for p in missing.problems] == \
        [("mass_number_needed", {"element": "Tc"})]
    tc99 = cell_mass([atom("Tc"), atom("O")], direct, mass_numbers={"Tc": 99})
    assert tc99.masses["Tc"].source == "nuclide" and tc99.masses["Tc"].mass_number == 99
    assert tc99.mass == pytest.approx(98.906248114 + 15.999)
    given_mass = cell_mass([atom("Tc")], direct, atomic_masses={"Tc": 98.9})
    assert given_mass.mass == pytest.approx(98.9) and given_mass.masses["Tc"].source == "given"


@pytest.mark.parametrize("kwargs, code", [
    ({"mass_numbers": {"Tc": 400}}, "unknown_nuclide"),
    ({"mass_numbers": {"Tc": 99.0}}, "invalid_mass_number"),
    ({"atomic_masses": {"Tc": -1.0}}, "invalid_atomic_mass"),
    ({"atomic_masses": {"Tc": 99.0}, "mass_numbers": {"Tc": 99}}, "mass_twice_given"),
])
def test_invalid_isotope_input_is_explained(kwargs, code):
    found = element_mass("Tc", **kwargs)
    assert found.code == code


def test_explicit_nuclide_overrides_the_standard_weight_and_d_is_deuterium():
    assert element_mass("Li", mass_numbers={"Li": 6}).mass == pytest.approx(NUCLIDE_MASSES["Li"][6])
    assert element_mass("Li").mass == 6.94
    deuterium = element_mass("D")
    assert deuterium.source == "nuclide" and deuterium.mass == pytest.approx(2.01410177784)
    assert element_mass("X").code == "unknown_element"


def test_estimated_nuclide_masses_are_marked():
    assert element_mass("Tc", mass_numbers={"Tc": 83}).estimated
    assert not element_mass("Tc", mass_numbers={"Tc": 99}).estimated


def test_unusable_models_explain_why_no_fractions():
    direct = direct_basis(5, 5, 5, 90, 90, 90)
    good = cell_mass([atom("Si")], direct)
    cell_phase = crystal_cell_mass(None)
    wrong_model = cell_mass([atom("Si")], direct, model_issues=[{"code": "composition"}])
    result = hill_howard_fractions([1.0, 1.0, 1.0], [good, cell_phase, wrong_model])
    assert result.fractions is None
    assert [(p.code, p.phase) for p in result.problems] == [("no_atoms", 1), ("atomic_model", 2)]


def test_zero_total_and_invalid_scales_are_explained():
    zero = hill_howard_fractions([0.0, 0.0], [given(10), given(20)])
    assert zero.fractions is None and [p.code for p in zero.problems] == ["zero_total"]
    bad = hill_howard_fractions([float("nan"), -1.0], [given(10), given(20)])
    assert [(p.code, p.phase) for p in bad.problems] == [("invalid_scale", 0), ("invalid_scale", 1)]
    assert hill_howard_fractions([], []).problems[0].code == "no_phases"
    with pytest.raises(ValueError):
        hill_howard_fractions([1.0], [])


# ---------------------------------------------------------------- scales
from types import SimpleNamespace

from xrd_workbench.models.diffraction import ReflectionRow
from xrd_workbench.services.quantitative import PhaseIntensities, estimate_scales

LINE = "Cu Kα1"
CUBIC = (4.0, 4.0, 4.0, 90.0, 90.0, 90.0)


def row(hkl, two_theta, intensity, radiation=LINE, cell=CUBIC):
    h, k, l = hkl
    d = cell[0] / math.sqrt(h * h + k * k + l * l)
    return ReflectionRow(f"({h} {k} {l})", d, two_theta, radiation, 1.54056, 1.0, 6, 1.0,
                         intensity, (hkl,))


def phase(phase_id, rows, mass=100.0, volume=64.0, cell=CUBIC):
    return PhaseIntensities(phase_id, cell, tuple(rows), CellMass(mass, volume, {}, {}))


def peak(number, phase_id, hkl, center, area, sigma=None, **extra):
    values = dict(number=number, hkl_assignments=((phase_id, *hkl),), kind="primary",
                  refined=True, axis_name="2Theta", source_area=area, source_center=center,
                  source_fwhm=0.1, errors={"area": sigma} if sigma else {})
    values.update(extra)
    return SimpleNamespace(**values)


A_ROWS = [row((1, 0, 0), 22.2, 100.0), row((1, 1, 0), 31.6, 50.0), row((1, 1, 1), 39.0, 25.0)]
B_CELL = (3.56, 3.56, 3.56, 90.0, 90.0, 90.0)
B_ROWS = [row((1, 0, 0), 25.0, 80.0, cell=B_CELL), row((1, 1, 0), 35.7, 40.0, cell=B_CELL)]


def test_scale_is_the_weighted_fit_through_the_origin():
    a = phase("a", A_ROWS)
    peaks = [peak(1, "a", (1, 0, 0), 22.2, 210.0, 10.0), peak(2, "a", (1, 1, 0), 31.6, 95.0, 5.0),
             peak(3, "a", (1, 1, 1), 39.0, 52.0, 4.0)]
    result = estimate_scales(peaks, [a], line=LINE)
    s, = result.phases
    w = [1 / 100, 1 / 25, 1 / 16]
    i, area = [100, 50, 25], [210, 95, 52]
    expected = sum(wi * ii * ai for wi, ii, ai in zip(w, i, area)) / \
        sum(wi * ii * ii for wi, ii in zip(w, i))
    assert s.weighting == "sigma" and s.scale == pytest.approx(expected)
    assert s.scale_esd == pytest.approx(1 / math.sqrt(sum(wi * ii * ii for wi, ii in zip(w, i))))
    assert [u.residual for u in s.used] == pytest.approx([a_ - expected * i_ for a_, i_ in zip(area, i)])
    assert s.used[0].normalized_residual == pytest.approx((210 - expected * 100) / 10)
    assert result.fractions.fractions == (1.0,)


def test_equal_weights_when_a_sigma_is_missing():
    a = phase("a", A_ROWS)
    peaks = [peak(1, "a", (1, 0, 0), 22.2, 200.0, 10.0), peak(2, "a", (1, 1, 0), 31.6, 110.0)]
    s, = estimate_scales(peaks, [a], line=LINE).phases
    assert s.weighting == "equal" and s.reduced_chi2 is None
    assert s.scale == pytest.approx((100 * 200 + 50 * 110) / (100 ** 2 + 50 ** 2))


def test_fractions_follow_hill_howard_and_ignore_a_common_factor():
    a, b = phase("a", A_ROWS, 100.0, 64.0), phase("b", B_ROWS, 50.0, 45.1, cell=B_CELL)
    def peaks(k):
        return [peak(1, "a", (1, 0, 0), 22.2, k * 200.0), peak(2, "a", (1, 1, 0), 31.6, k * 100.0),
                peak(3, "b", (1, 0, 0), 25.0, k * 240.0), peak(4, "b", (1, 1, 0), 35.7, k * 120.0)]
    result = estimate_scales(peaks(1.0), [a, b], line=LINE)
    qa, qb = 2.0 * 100 * 64, 3.0 * 50 * 45.1
    assert result.fractions.fractions == pytest.approx((qa / (qa + qb), qb / (qa + qb)))
    assert estimate_scales(peaks(7.5), [a, b], line=LINE).fractions.fractions == \
        pytest.approx(result.fractions.fractions)


def test_overlaps_and_unusable_peaks_are_excluded_with_a_reason():
    a, b = phase("a", A_ROWS), phase("b", B_ROWS + [row((1, 1, 1), 39.03, 30.0, cell=B_CELL)], cell=B_CELL)
    two_phases = peak(5, "a", (1, 1, 1), 39.0, 80.0)
    two_phases.hkl_assignments = (("a", 1, 1, 1), ("b", 1, 1, 1))
    peaks = [
        peak(1, "a", (1, 0, 0), 22.2, 200.0), peak(2, "a", (1, 1, 0), 31.6, 100.0),
        peak(3, "b", (1, 0, 0), 25.0, 240.0), peak(4, "b", (1, 1, 0), 35.7, 120.0),
        two_phases,
        peak(6, "a", (1, 1, 1), 39.0, 60.0),                 # b (111) 0.03° away
        peak(7, "a", (1, 0, 0), 22.2, 1.0, refined=False),
        peak(8, "a", (1, 0, 0), 22.2, 1.0, axis_name="d"),
        peak(9, "c", (1, 0, 0), 22.2, 1.0),
        peak(10, "a", (5, 5, 5), 80.0, 1.0),
        peak(11, "a", (1, 0, 0), 22.2, 1.0, kind="ka2"),     # companions are not used
    ]
    result = estimate_scales(peaks, [a, b], line=LINE)
    reasons = {e.peak: e.code for e in result.excluded}
    assert reasons == {5: "phase_overlap", 6: "unresolved_overlap", 7: "not_refined",
                       8: "not_two_theta", 9: "phase_not_analysed",
                       10: "no_calculated_reflection"}
    assert result.fractions.fractions is not None


def test_other_lines_are_interference_too():
    a = phase("a", A_ROWS + [row((1, 0, 0), 22.23, 50.0, radiation="Cu Kα2")])
    b = phase("b", B_ROWS + [row((1, 0, 0), 31.62, 40.0, radiation="Cu Kα2", cell=B_CELL)],
              cell=B_CELL)
    peaks = [peak(1, "a", (1, 0, 0), 22.2, 200.0), peak(2, "a", (1, 1, 0), 31.6, 100.0)]
    result = estimate_scales(peaks, [a, b], line=LINE)
    reasons = {e.peak: (e.code, e.context["with"][0][:3]) for e in result.excluded}
    assert reasons == {1: ("unresolved_own_line", ("a", "(1 0 0)", "Cu Kα2")),
                       2: ("unresolved_overlap", ("b", "(1 0 0)", "Cu Kα2"))}


def test_a_phase_without_enough_reflections_gives_no_fractions():
    a, b = phase("a", A_ROWS), phase("b", B_ROWS, cell=B_CELL)
    peaks = [peak(1, "a", (1, 0, 0), 22.2, 200.0), peak(2, "a", (1, 1, 0), 31.6, 100.0),
             peak(3, "b", (1, 0, 0), 25.0, 240.0)]
    result = estimate_scales(peaks, [a, b], line=LINE)
    assert result.fractions.fractions is None
    assert [(p.code, p.phase, p.context) for p in result.fractions.problems] == \
        [("too_few_reflections", 1, {"found": 1, "needed": 2})]
    assert result.phases[0].scale == pytest.approx(2.0)
    assert result.phases[1].scale == pytest.approx(3.0)     # shown, but not a composition
    alone = estimate_scales(peaks[:2], [a, b], line=LINE)
    assert alone.phases[1].scale is None and alone.fractions.fractions is None


def test_reflections_of_one_phase_in_one_peak_are_added():
    rows = A_ROWS + [row((2, 2, 1), 72.0, 10.0), row((3, 0, 0), 72.0, 6.0)]
    rows[-1] = ReflectionRow("(3 0 0)", 4 / 3, 72.0, LINE, 1.54056, 1.0, 6, 1.0, 6.0, ((3, 0, 0),))
    rows[-2] = ReflectionRow("(2 2 1)", 4 / 3, 72.0, LINE, 1.54056, 1.0, 24, 1.0, 10.0, ((2, 2, 1),))
    a = phase("a", rows)
    both = peak(1, "a", (2, 2, 1), 72.0, 32.0)
    # Same d: one calculated family, intensity counted once.
    result = estimate_scales([both, peak(2, "a", (1, 0, 0), 22.2, 200.0)], [a], line=LINE,
                             min_reflections=1)
    assert result.phases[0].used[0].intensity == pytest.approx(10.0)


# ------------------------------------------------- integrated intensities
from xrd_workbench.io.reflections import read_scattering_factors, scattering_factor_path
from xrd_workbench.models.data_errors import XRDDataError
from xrd_workbench.models.diffraction import DiffractionAtom, DiffractionStructure
from xrd_workbench.models.structure_factors import dispersion_for, structure_factor_squared
from xrd_workbench.services.diffraction import calculate_reflections, integrated_intensities

FACTORS = read_scattering_factors(scattering_factor_path())
LINES = (("Cu Kα1", 1.54056, 1.0), ("Cu Kα2", 1.54443, 0.5))
P1_SI = DiffractionStructure("Si P1", (5.431, 5.431, 5.431, 90.0, 90.0, 90.0),
                             [DiffractionAtom("Si", 0.0, 0.0, 0.0, 1.0, 0.4)], ["x,y,z"])


def test_integrated_intensities_are_the_unnormalised_displayed_values():
    raw = integrated_intensities(P1_SI, FACTORS, LINES, 10, 120)
    shown = calculate_reflections(P1_SI, FACTORS, LINES, 10, 120, 0.0)
    assert [(r.hkl, r.radiation) for r in raw] == [(r.hkl, r.radiation) for r in shown]
    top = max(r.intensity for r in raw)
    assert [100 * r.intensity / top for r in raw] == pytest.approx([r.intensity for r in shown])
    weak = [r for r in raw if 100 * r.intensity / top < 5]
    assert weak and len(calculate_reflections(P1_SI, FACTORS, LINES, 10, 120, 5.0)) == \
        len(raw) - len(weak)


def test_multiplicity_is_included_once():
    rows = integrated_intensities(P1_SI, FACTORS, LINES[:1], 10, 120)
    family = next(r for r in rows if abs(r.d - 5.431 / math.sqrt(2)) < 1e-9)
    f2 = structure_factor_squared(1, 1, 0, family.d, P1_SI.atoms, FACTORS,
                                  dispersion_for(LINES[0][1]))
    assert family.multiplicity == 12
    assert family.f2_sum == pytest.approx(12 * f2)
    theta = math.radians(family.two_theta / 2)
    lp = (1 + math.cos(2 * theta) ** 2) / (math.sin(theta) ** 2 * math.cos(theta))
    assert family.intensity == pytest.approx(12 * f2 * lp)


def test_monochromator_changes_only_the_polarisation():
    plain = integrated_intensities(P1_SI, FACTORS, LINES[:1], 10, 120)
    mono = integrated_intensities(P1_SI, FACTORS, LINES[:1], 10, 120,
                                  monochromator_two_theta=26.6)
    k = math.cos(math.radians(26.6)) ** 2
    for a, b in zip(plain, mono):
        c2 = math.cos(math.radians(a.two_theta)) ** 2
        assert b.intensity / a.intensity == pytest.approx((1 + k * c2) / (1 + c2))


def test_integrated_intensities_need_atoms_and_a_valid_angle():
    cell_only = DiffractionStructure("cell", P1_SI.cell, [], ["x,y,z"], cell_only=True)
    with pytest.raises(XRDDataError) as error:
        integrated_intensities(cell_only, FACTORS, LINES, 10, 120)
    assert error.value.code == "diffraction_needs_atoms"
    with pytest.raises(XRDDataError) as error:
        integrated_intensities(P1_SI, FACTORS, LINES, 10, 120, monochromator_two_theta=200.0)
    assert error.value.code == "diffraction_monochromator_angle"


# ------------------------------------------------- synthetic mixture via Do Fit
def test_synthetic_mixture_through_do_fit(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from qpa_pipeline import analyse, load_phases, synthetic_pattern

    weighed = (0.3137, 0.3442, 0.3421)           # proportions of IUCr sample 1g
    phases = load_phases(tmp_path, 23.0, 71.0)
    x = np.arange(24.0, 70.0 + 1e-9, 0.02)
    y, _ = synthetic_pattern(phases, weighed, x)
    result, _peaks, skipped = analyse(x, y, phases)
    assert skipped == ()
    assert result.fractions.problems == ()
    for scale, found, esd, true in zip(result.phases, result.fractions.fractions,
                                       result.fraction_esd, weighed):
        assert len(scale.used) >= 4 and scale.weighting == "sigma"
        assert abs(found - true) < max(3 * esd, 0.005), (scale.phase_id, found, true, esd)
