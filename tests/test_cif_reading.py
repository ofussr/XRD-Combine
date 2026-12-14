"""Atoms read from real-world CIF variants (no GUI)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from xrd_workbench.cif_document import cif_issue_messages, load_cif_document
from xrd_workbench.models.crystal import direct_basis


def write_cif(tmp_path, atoms: str, *, cell=(4.0, 4.0, 4.0, 90, 90, 90), group="P m -3 m",
              code=None, formula=None, z=None, extra="") -> str:
    a, b, c, alpha, beta, gamma = cell
    text = "data_test\n"
    if formula:
        text += f"_chemical_formula_sum '{formula}'\n"
    if z:
        text += f"_cell_formula_units_Z {z}\n"
    text += (f"_cell_length_a {a}\n_cell_length_b {b}\n_cell_length_c {c}\n"
             f"_cell_angle_alpha {alpha}\n_cell_angle_beta {beta}\n_cell_angle_gamma {gamma}\n"
             f"_space_group_name_H-M_alt '{group}'\n")
    if code:
        text += f"_space_group_IT_coordinate_system_code {code}\n"
    path = tmp_path / "test.cif"
    path.write_text(text + atoms + extra, encoding="utf-8")
    return str(path)


SITES = "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n" \
        "_atom_site_fract_y\n_atom_site_fract_z\n"
ZNO = dict(cell=(3.2498, 3.2498, 5.2066, 90, 90, 120), group="P 63 m c", formula="O Zn", z=2)


def counts(document) -> dict[str, int]:
    result: dict[str, int] = {}
    for atom in document.diffraction.atoms:
        result[atom.element] = result.get(atom.element, 0) + 1
    return result


@pytest.mark.parametrize("x, y", [("0.3333", "0.6667"), ("0.33333", "0.66667"),
                                  ("0.333", "0.667"), ("1/3", "2/3")])
def test_rounded_special_positions_are_not_multiplied(tmp_path, x, y):
    atoms = SITES + f"Zn1 Zn {x} {y} 0\nO1 O {x} {y} 0.3819\n"
    document = load_cif_document(write_cif(tmp_path, atoms, **ZNO))
    assert counts(document) == {"Zn": 2, "O": 2}
    assert document.crystal.issues == ()


def test_split_site_close_to_a_special_position_is_kept(tmp_path):
    # 0.05 in z of a 4 Å cell is 0.2 Å: two real half-occupied positions.
    atoms = SITES + "_atom_site_occupancy\nSr1 Sr 0 0 0.05 0.5\n"
    document = load_cif_document(write_cif(tmp_path, atoms, group="P 4/m m m"))
    assert counts(document) == {"Sr": 2}


def test_anisotropic_displacements_give_equivalent_b(tmp_path):
    cell = (5.0, 6.0, 7.0, 90, 105, 90)
    u = dict(u11=0.010, u22=0.020, u33=0.015, u12=0.0, u13=0.004, u23=0.0)
    aniso = ("loop_\n_atom_site_aniso_label\n_atom_site_aniso_U_11\n_atom_site_aniso_U_22\n"
             "_atom_site_aniso_U_33\n_atom_site_aniso_U_12\n_atom_site_aniso_U_13\n"
             "_atom_site_aniso_U_23\n"
             f"Fe1 {u['u11']} {u['u22']} {u['u33']} {u['u12']} {u['u13']} {u['u23']}\n")
    atoms = SITES + "Fe1 Fe 0.1 0.2 0.3\n"
    document = load_cif_document(write_cif(tmp_path, atoms, cell=cell, group="P 1", extra=aniso))
    # Independent value: Ueq = trace(U_cart) / 3, U_cart = A N U N Aᵀ.
    direct = direct_basis(*cell)
    n = np.diag(np.linalg.norm(np.linalg.inv(direct), axis=1))
    tensor = np.array([[u["u11"], u["u12"], u["u13"]], [u["u12"], u["u22"], u["u23"]],
                       [u["u13"], u["u23"], u["u33"]]])
    expected = 8 * math.pi ** 2 * np.trace(direct @ n @ tensor @ n @ direct.T) / 3
    assert document.diffraction.atoms[0].b_iso == pytest.approx(expected, rel=1e-9)


def test_anisotropic_b_tensor_is_read_too(tmp_path):
    aniso = ("loop_\n_atom_site_aniso_label\n_atom_site_aniso_B_11\n_atom_site_aniso_B_22\n"
             "_atom_site_aniso_B_33\nSr1 0.6 0.6 0.6\n")
    document = load_cif_document(write_cif(tmp_path, SITES + "Sr1 Sr 0 0 0\n", extra=aniso))
    assert document.diffraction.atoms[0].b_iso == pytest.approx(0.6)


def test_undefined_b_falls_back_to_u(tmp_path):
    atoms = (SITES + "_atom_site_B_iso_or_equiv\n_atom_site_U_iso_or_equiv\n"
             "Sr1 Sr 0 0 0 ? 0.0127\n")
    document = load_cif_document(write_cif(tmp_path, atoms))
    assert document.diffraction.atoms[0].b_iso == pytest.approx(8 * math.pi ** 2 * 0.0127)


def test_isotropic_value_wins_over_anisotropic(tmp_path):
    aniso = "loop_\n_atom_site_aniso_label\n_atom_site_aniso_U_11\n_atom_site_aniso_U_22\n" \
            "_atom_site_aniso_U_33\nSr1 0.05 0.05 0.05\n"
    atoms = SITES + "_atom_site_B_iso_or_equiv\nSr1 Sr 0 0 0 0.5\n"
    document = load_cif_document(write_cif(tmp_path, atoms, extra=aniso))
    assert document.diffraction.atoms[0].b_iso == pytest.approx(0.5)


def test_dummy_sites_are_skipped(tmp_path):
    atoms = SITES + "_atom_site_calc_flag\nSr1 Sr 0 0 0 d\nQ1 Q 0.5 0.5 0.5 dum\n"
    document = load_cif_document(write_cif(tmp_path, atoms))
    assert counts(document) == {"Sr": 1}


@pytest.mark.parametrize("formula, element", [(None, "Ca"), ("C O2", "C"), ("Ca O", "Ca")])
def test_upper_case_labels_use_the_formula(tmp_path, formula, element):
    atoms = ("loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n"
             "_atom_site_fract_z\nCA1 0 0 0\n")
    document = load_cif_document(write_cif(tmp_path, atoms, formula=formula))
    assert document.diffraction.atoms[0].element == element


@pytest.mark.parametrize("symbol, element", [("Fe3+", "Fe"), ("O2-", "O"), ("Ow1", "O"),
                                             ("Ca1", "Ca"), ("Cl", "Cl")])
def test_type_symbols_and_labels(tmp_path, symbol, element):
    document = load_cif_document(write_cif(tmp_path, SITES + f"A1 {symbol} 0 0 0\n"))
    assert document.diffraction.atoms[0].element == element


def test_composition_is_checked_against_formula_and_z(tmp_path):
    fine = load_cif_document(write_cif(
        tmp_path, SITES + "Si1 Si 0.125 0.125 0.125\n", cell=(5.431,) * 3 + (90,) * 3,
        group="F d -3 m", code=2, formula="Si", z=8))
    assert fine.crystal.issues == ()
    wrong_z = load_cif_document(write_cif(
        tmp_path, SITES + "Si1 Si 0.125 0.125 0.125\n", cell=(5.431,) * 3 + (90,) * 3,
        group="F d -3 m", code=2, formula="Si", z=4))
    issue, = wrong_z.crystal.issues
    assert issue["found"] == {"Si": 8} and issue["expected"] == {"Si": 4}
    text = cif_issue_messages("si.cif", wrong_z.crystal.issues)[0]
    assert "si.cif" in text and "Si 8" in text and "Si 4" in text


def test_without_z_only_proportions_are_compared(tmp_path):
    atoms = SITES + "Ca1 Ca 0 0 0\nF1 F 0.25 0.25 0.25\n"
    fine = load_cif_document(write_cif(tmp_path, atoms, cell=(5.463,) * 3 + (90,) * 3,
                                       group="F m -3 m", formula="Ca F2"))
    assert fine.crystal.issues == ()
    missing_h = load_cif_document(write_cif(tmp_path, SITES + "O1 O 0 0 0\n",
                                            group="P 1", formula="H2 O"))
    assert missing_h.crystal.issues


def test_mixed_site_occupancies_match_the_formula(tmp_path):
    atoms = (SITES + "_atom_site_occupancy\nBa1 Ba 0 0 0 0.5\nSr1 Sr 0 0 0 0.5\n"
             "Ti1 Ti 0.5 0.5 0.5 1\nO1 O 0.5 0.5 0 1\n")
    document = load_cif_document(write_cif(tmp_path, atoms, cell=(3.95,) * 3 + (90,) * 3,
                                           formula="Ba0.5 O3 Sr0.5 Ti", z=1))
    assert counts(document) == {"Ba": 1, "Sr": 1, "Ti": 1, "O": 3}
    assert document.crystal.issues == ()
