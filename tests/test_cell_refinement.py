"""Cell refinement from indexed peak positions (no GUI)."""

from __future__ import annotations

import math

import pytest

from xrd_workbench.cell_phase import create_cell_phase_document
from xrd_workbench.io.cif import read_cif_data
from xrd_workbench.models.crystal import CrystalStructure
from xrd_workbench.services.cell_refinement import (
    CONSTRAINED, FIXED, REFINED, UNDETERMINED, CellRefinementError, Observation,
    format_with_esd, refine_cell, rewrite_cif_cell, rules_for, rules_from_metric,
    setting_for_operations, two_theta, volume,
)
from xrd_workbench.space_groups import setting_from_user_text

LAMBDA = 1.5406
SI_HKL = [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1), (4, 2, 2)]


def observations(cell, hkls, *, shift=0.0, sigma=0.002):
    return [Observation(i + 1, hkl, two_theta(cell, hkl, LAMBDA) + shift, sigma)
            for i, hkl in enumerate(hkls)]


def test_cubic_cell_is_recovered_with_constraints():
    start = (5.431, 5.431, 5.431, 90.0, 90.0, 90.0)
    true = (5.445, 5.445, 5.445, 90.0, 90.0, 90.0)
    rules = rules_for(setting_from_user_text("Fd-3m"), start)
    result = refine_cell(start, rules, observations(true, SI_HKL), LAMBDA)
    assert result.cell == pytest.approx(true, abs=1e-8)
    assert result.status == (REFINED, CONSTRAINED, CONSTRAINED, FIXED, FIXED, FIXED)
    assert result.esd[0] is not None and result.esd[1] == result.esd[0]
    assert result.esd[3] is None
    assert result.dof == len(SI_HKL) - 1
    assert result.change_percent(0) == pytest.approx(100 * (5.445 - 5.431) / 5.431)
    assert result.volume == pytest.approx(5.445 ** 3)
    assert max(abs(r) for r in result.residuals) < 1e-6


def test_zero_shift_is_refined_only_on_request():
    start = (5.431, 5.431, 5.431, 90.0, 90.0, 90.0)
    true = (5.440, 5.440, 5.440, 90.0, 90.0, 90.0)
    rules = rules_for(setting_from_user_text("Fd-3m"), start)
    data = observations(true, SI_HKL, shift=0.03)
    without = refine_cell(start, rules, data, LAMBDA)
    assert not without.zero_refined and without.zero == 0.0
    assert without.reduced_chi2 > 10           # the shift shows up as misfit
    with_zero = refine_cell(start, rules, data, LAMBDA, refine_zero=True)
    assert with_zero.zero_refined
    assert with_zero.zero == pytest.approx(0.03, abs=1e-8)
    assert with_zero.cell[0] == pytest.approx(5.440, abs=1e-8)
    assert with_zero.zero_esd is not None and with_zero.zero_correlation is not None


def test_single_family_leaves_in_plane_parameters_from_the_cif():
    start = (3.905, 3.905, 4.0, 90.0, 90.0, 90.0)
    true = (3.905, 3.905, 4.05, 90.0, 90.0, 90.0)
    rules = rules_for(setting_from_user_text("P4mm"), start)
    result = refine_cell(start, rules, observations(true, [(0, 0, 1), (0, 0, 2), (0, 0, 3)]), LAMBDA)
    assert result.status[:3] == (UNDETERMINED, UNDETERMINED, REFINED)
    assert result.cell[:2] == start[:2]
    assert result.cell[2] == pytest.approx(4.05, abs=1e-8)
    assert "undetermined_parameters" in result.warnings


def test_zero_needs_more_than_one_reflection():
    start = (5.431,) * 3 + (90.0,) * 3
    rules = rules_for(setting_from_user_text("Fd-3m"), start)
    result = refine_cell(start, rules, observations(start, [(1, 1, 1)]), LAMBDA, refine_zero=True)
    assert not result.zero_refined
    assert "zero_undetermined" in result.warnings


def test_no_refinable_parameter_is_an_error():
    start = (5.431,) * 3 + (90.0,) * 3
    with pytest.raises(CellRefinementError) as error:
        refine_cell(start, rules_from_metric(start), [], LAMBDA)
    assert error.value.code == "no_reflections"


def test_monoclinic_angle_is_refined():
    start = (5.0, 6.0, 7.0, 90.0, 100.0, 90.0)
    true = (5.02, 6.01, 7.03, 90.0, 100.4, 90.0)
    rules = rules_for(setting_from_user_text("P2/m"), start)
    hkls = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (-1, 0, 1), (1, 1, 0), (0, 1, 1),
            (1, 1, 1), (-1, 1, 1), (2, 0, 0)]
    result = refine_cell(start, rules, observations(true, hkls), LAMBDA)
    assert result.status == (REFINED, REFINED, REFINED, FIXED, REFINED, FIXED)
    assert result.cell == pytest.approx(true, abs=1e-7)


def test_setting_is_recognised_from_operations():
    setting = setting_from_user_text("Fd-3m")
    document = create_cell_phase_document("Si", setting, (5.431,) * 3 + (90.0,) * 3)
    assert setting_for_operations(document.crystal.symmetry) == setting


def test_rules_from_metric_follow_the_cell():
    assert rules_from_metric((4, 4, 4, 90, 90, 90)) == (0, 0, 0, 90., 90., 90.)
    assert rules_from_metric((3, 3, 5, 90, 90, 120)) == (0, 0, 2, 90., 90., 120.)
    assert rules_from_metric((3, 4, 5, 90, 95, 90)) == (0, 1, 2, 90., 4, 90.)


def test_numbers_are_written_with_uncertainties():
    assert format_with_esd(5.43123, 0.00031) == "5.4312(3)"
    assert format_with_esd(5.43123, 0.00012) == "5.43123(12)"
    assert format_with_esd(90.0, None) == "90.000000"


CIF = """#\\#CIF_1.1
data_si
_chemical_name_mineral 'Silicon'
_cell_length_a   5.4310
_cell_length_b   5.4310
_cell_length_c   5.4310
_cell_angle_alpha 90
_cell_angle_beta  90
_cell_angle_gamma 90
_cell_volume 160.19
_space_group_name_H-M_alt 'F d -3 m'
_space_group_IT_coordinate_system_code 2
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 0.125 0.125 0.125
"""


def test_cif_cell_is_rewritten_and_still_parses(tmp_path):
    start = (5.431,) * 3 + (90.0,) * 3
    true = (5.445,) * 3 + (90.0,) * 3
    rules = rules_for(setting_from_user_text("Fd-3m"), start)
    result = refine_cell(start, rules, observations(true, SI_HKL, sigma=0.001), LAMBDA)
    text = rewrite_cif_cell(CIF, result, "Cell refined by XRD Combine\nAtoms unchanged")
    assert text.startswith("#\\#CIF_1.1\n# Cell refined by XRD Combine\n# Atoms unchanged\n")
    assert "_cell_angle_alpha 90\n" in text                     # fixed: untouched
    path = tmp_path / "refined.cif"
    path.write_text(text, encoding="utf-8")
    crystal = CrystalStructure.from_cif(read_cif_data(path))
    assert crystal.a == pytest.approx(5.445, abs=1e-5)
    assert crystal.c == pytest.approx(5.445, abs=1e-5)
    assert len(crystal.atoms) == 8
    assert math.isclose(volume((crystal.a, crystal.b, crystal.c, 90, 90, 90)), 5.445 ** 3, rel_tol=1e-5)


def _si_refinement():
    start = (5.431,) * 3 + (90.0,) * 3
    true = (5.445,) * 3 + (90.0,) * 3
    rules = rules_for(setting_from_user_text("Fd-3m"), start)
    return refine_cell(start, rules, observations(true, SI_HKL, sigma=0.001), LAMBDA)


def test_unconverged_refinement_is_not_a_result(monkeypatch):
    import xrd_workbench.services.cell_refinement as module
    original = module.least_squares

    def limited(*args, **kwargs):
        kwargs["max_nfev"] = 1
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "least_squares", limited)
    start = (5.431,) * 3 + (90.0,) * 3
    rules = rules_for(setting_from_user_text("Fd-3m"), start)
    with pytest.raises(CellRefinementError) as error:
        refine_cell(start, rules, observations((5.445,) * 3 + (90.0,) * 3, SI_HKL), LAMBDA)
    assert error.value.code == "not_converged"


LAYOUTS = {
    "next line": "_cell_length_a\n  5.4310\n",
    "comment between": "_cell_length_a   # from the reference\n# second comment\n5.4310\n",
    "single quotes": "_cell_length_a '5.4310'\n",
    "double quotes": '_cell_length_a "5.4310"\n',
    "with uncertainty": "_cell_length_a 5.4310(2)\n",
    "upper case tag": "_CELL_LENGTH_A 5.4310\n",
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_cell_values_are_rewritten_in_any_cif_layout(tmp_path, layout):
    text = CIF.replace("_cell_length_a   5.4310\n", LAYOUTS[layout])
    assert text != CIF
    source = tmp_path / "source.cif"
    source.write_text(text, encoding="utf-8")
    CrystalStructure.from_cif(read_cif_data(source))          # the source imports
    result = _si_refinement()
    path = tmp_path / "refined.cif"
    path.write_text(rewrite_cif_cell(text, result, "refined"), encoding="utf-8")
    crystal = CrystalStructure.from_cif(read_cif_data(path))
    assert (crystal.a, crystal.b, crystal.c) == pytest.approx((5.445,) * 3, abs=1e-5)


def test_tags_inside_text_fields_are_not_rewritten():
    text = CIF.replace("data_si\n", "data_si\n_publ_section_comment\n;\n"
                                    "_cell_length_a 9.9999 was a typo\n;\n")
    written = rewrite_cif_cell(text, _si_refinement(), "refined")
    assert "_cell_length_a 9.9999 was a typo" in written
    assert "_cell_length_a   5.4450" in written


def test_missing_cell_value_is_reported():
    text = CIF.replace("_cell_length_a   5.4310\n", "")
    with pytest.raises(CellRefinementError) as error:
        rewrite_cif_cell(text, _si_refinement(), "refined")
    assert error.value.code == "cif_cell_tag"
