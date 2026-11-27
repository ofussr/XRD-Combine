"""CIF setting recovery must agree across structure, diffraction and poles."""
from pathlib import Path

import pytest

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.io.cif import read_cif_data
from xrd_workbench.models.crystal import Crystal
from xrd_workbench.models.data_errors import XRDDataError
from xrd_workbench.services.diffraction import calculate_reflections
from xrd_workbench.services.pole_figure import available_reflections
from xrd_workbench.space_groups import BY_HALL_NUMBER


def make_cif(path: Path, metadata: str, *, cell=(5, 5, 5, 90, 90, 90), atoms="", operations=()):
    parameters = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    text = ["data_test", *(f"_cell_{key} {value}" for key, value in zip(parameters, cell)), metadata]
    if operations:
        text.extend(("loop_", "_space_group_symop.operation_xyz", *(f"'{op}'" for op in operations)))
    if atoms:
        text.extend(("loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
                     "_atom_site_fract_y", "_atom_site_fract_z", atoms))
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("metadata", [
    '_space_group.name_H-M_alt "R 3 c"',
    """_space_group.name_Hall 'R 3 -2"c'""",
    """_symmetry_space_group_name_Hall 'R_3_-2"c'""",
])
def test_r3c_hex_setting_is_shared_by_diffraction_and_poles(tmp_path, metadata):
    metric = (5.15, 5.15, 13.86, 90, 90, 120)
    operations = BY_HALL_NUMBER[452].operations
    resolved = load_cif_document(make_cif(tmp_path / "resolved.cif", metadata, cell=metric))
    explicit = load_cif_document(make_cif(tmp_path / "explicit.cif", "", cell=metric, operations=operations))
    assert len(resolved.crystal.symmetry) == 18
    assert set(resolved.diffraction.symmetry_operations) == set(operations)
    assert resolved.crystal.is_systematically_absent((0, 0, 3))
    assert not resolved.crystal.is_systematically_absent((0, 0, 6))
    radiations = [("Cu Kα1", 1.54056, 1)]
    assert (calculate_reflections(resolved.diffraction, {}, radiations, max_two_theta=45)
            == calculate_reflections(explicit.diffraction, {}, radiations, max_two_theta=45))
    assert (available_reflections(resolved.crystal, 2, 5, 1.54056)
            == available_reflections(explicit.crystal, 2, 5, 1.54056))
    with_atom = load_cif_document(make_cif(tmp_path / "atom.cif", metadata, cell=metric,
                                          atoms="Si1 Si 0.13 0.27 0.36"))
    assert len(with_atom.crystal.atoms) == len(with_atom.diffraction.atoms) == 18


def test_cubic_f_diamond_requires_an_origin_and_keeps_explicit_priority(tmp_path):
    metadata = "_space_group_name_H-M_alt 'F d -3 m'\n_space_group_IT_number 227"
    path = tmp_path / "cubic.cif"
    with pytest.raises(XRDDataError) as error:
        Crystal.from_cif(read_cif_data(make_cif(path, metadata)))
    assert error.value.code == "crystal_symmetry_ambiguous"
    result = load_cif_document(make_cif(path, metadata + "\n_space_group.it_coordinate_system_code 2"))
    assert len(result.crystal.symmetry) == 192
    assert result.diffraction.symmetry_operations == list(BY_HALL_NUMBER[526].operations)
    conflicting = metadata.replace("F d -3 m", "F d -3 m:2") + "\n_space_group_name_Hall 'P 1'"
    with pytest.raises(XRDDataError) as error:
        Crystal.from_cif(read_cif_data(make_cif(path, conflicting)))
    assert error.value.code == "crystal_symmetry_conflict"
    assert len(load_cif_document(make_cif(path, conflicting, operations=("x,y,z",))).crystal.symmetry) == 1
    with pytest.raises(XRDDataError) as error:
        Crystal.from_cif(read_cif_data(make_cif(path, metadata, operations=("bad",))))
    assert error.value.code == "crystal_symmetry"


def test_symmetry_errors_and_legacy_identity_do_not_guess_a_setting(tmp_path):
    path = tmp_path / "input.cif"
    cases = (
        ("_space_group.name_Hall 'P unknown'", "crystal_symmetry_unsupported"),
        ("_space_group.name_Hall 'R 3 -2\"c'", "crystal_symmetry_metric"),
        ("_space_group_it_number 221\n_symmetry_Int_Tables_number 1", "crystal_symmetry_conflict"),
    )
    for metadata, code in cases:
        with pytest.raises(XRDDataError) as error:
            Crystal.from_cif(read_cif_data(make_cif(path, metadata)))
        assert error.value.code == code
    absent = "_space_group_name_H-M_alt .\n_space_group_name_Hall ?\n_space_group_it_number ."
    assert load_cif_document(make_cif(path, absent)).diffraction.symmetry_operations == ["x,y,z"]
    p = load_cif_document(make_cif(path, "_space_group_name_H-M_alt 'P m -3 m'\n_space_group_it_number 221"))
    assert len(p.crystal.symmetry) == 48
