"""Anomalous scattering f′, f″ in |F|² and the powder calculation."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from xrd_workbench.io.reflections import read_scattering_factors, scattering_factor_path
from xrd_workbench.models.anomalous_dispersion import DISPERSION
from xrd_workbench.models.diffraction import DiffractionAtom, DiffractionStructure
from xrd_workbench.models.elements import SYMBOLS
from xrd_workbench.models.radiation import PRESETS
from xrd_workbench.models.structure_factors import dispersion_for, structure_factors_squared
from xrd_workbench.services.diffraction import calculate_reflections, integrated_intensities

ROOT = Path(__file__).resolve().parents[1]
FACTORS = read_scattering_factors(scattering_factor_path())
CU_KA1 = ("Cu Kα1", 1.54056, 1.0)
CU_KA2 = ("Cu Kα2", 1.54443, 0.5)

# xraylib 4.3.0: Fi(Z, E) and −Fii(Z, E) at E = hc/λ.
XRAYLIB = {
    (1.54056, "Zn"): (-1.5534, 0.6967),
    (1.54056, "Ca"): (0.3478, 1.2921),
    (1.54056, "Fe"): (-1.1056, 3.1915),
    (1.54056, "Al"): (0.2154, 0.2506),
    (1.78897, "Fe"): (-3.5929, 0.5349),
}


def zincite() -> DiffractionStructure:
    u = 0.3825
    atoms = [DiffractionAtom("Zn", 1 / 3, 2 / 3, 0.0, 1.0, 0.6),
             DiffractionAtom("Zn", 2 / 3, 1 / 3, 0.5, 1.0, 0.6),
             DiffractionAtom("O", 1 / 3, 2 / 3, u, 1.0, 0.8),
             DiffractionAtom("O", 2 / 3, 1 / 3, 0.5 + u, 1.0, 0.8)]
    return DiffractionStructure("ZnO", (3.2498, 3.2498, 5.2066, 90.0, 90.0, 120.0),
                                atoms, ["x,y,z"])


def f0(element: str, d: float) -> float:
    a, c, b = FACTORS[element]
    s2 = (1.0 / (2.0 * d)) ** 2
    return c + sum(ai * math.exp(-bi * s2) for ai, bi in zip(a, b))


def test_table_covers_every_preset_line_and_element():
    wavelengths = {round(w, 6) for preset in PRESETS for _n, w, _weight in preset.lines}
    assert set(DISPERSION) == wavelengths
    for table in DISPERSION.values():
        assert set(table) == set(SYMBOLS[:100])
        assert all(f2 >= 0.0 for _f1, f2 in table.values())


@pytest.mark.parametrize(("key", "expected"), XRAYLIB.items())
def test_values_match_xraylib(key, expected):
    wavelength, element = key
    assert DISPERSION[wavelength][element] == pytest.approx(expected, abs=1e-4)


def test_dispersion_lookup_is_limited_to_tabulated_lines():
    assert dispersion_for(1.54056) is DISPERSION[1.54056]
    assert dispersion_for(1.5405600000001) is DISPERSION[1.54056]
    assert dispersion_for(1.5) is None
    assert dispersion_for("bad") is None


def test_kernel_matches_complex_sum():
    structure = zincite()
    table = DISPERSION[1.54056]
    hkl = np.array([[1, 0, 0], [0, 0, 2], [1, 0, 1], [1, 0, 3], [2, 0, 3]], dtype=float)
    a, b, c = 3.2498, 3.2498, 5.2066
    d = 1.0 / np.sqrt(4.0 / 3.0 * (hkl[:, 0] ** 2 + hkl[:, 0] * hkl[:, 1] + hkl[:, 1] ** 2)
                      / a ** 2 + hkl[:, 2] ** 2 / c ** 2)
    ours = structure_factors_squared(hkl, d, structure.atoms, FACTORS, table)
    for row, spacing, value in zip(hkl, d, ours):
        s2 = (1.0 / (2.0 * spacing)) ** 2
        total = 0j
        for atom in structure.atoms:
            f_prime, f_double = table[atom.element]
            scattering = f0(atom.element, spacing) + f_prime + 1j * f_double
            phase = 2j * math.pi * (row[0] * atom.x + row[1] * atom.y + row[2] * atom.z)
            total += atom.occupancy * scattering * math.exp(-atom.b_iso * s2) * np.exp(phase)
        assert value == pytest.approx(abs(total) ** 2, rel=1e-10)


def test_single_atom_gets_real_shift_and_imaginary_part():
    atoms = [DiffractionAtom("Fe", 0.0, 0.0, 0.0)]
    hkl = np.array([[1.0, 1.0, 0.0]])
    d = np.array([2.0])
    f_prime, f_double = DISPERSION[1.54056]["Fe"]
    value = structure_factors_squared(hkl, d, atoms, FACTORS, DISPERSION[1.54056])[0]
    assert value == pytest.approx((f0("Fe", 2.0) + f_prime) ** 2 + f_double ** 2, rel=1e-12)
    plain = structure_factors_squared(hkl, d, atoms, FACTORS)[0]
    assert plain == pytest.approx(f0("Fe", 2.0) ** 2, rel=1e-12)


def test_deuterium_uses_hydrogen_dispersion():
    hkl, d = np.array([[1.0, 0.0, 0.0]]), np.array([3.0])
    table = {"H": (0.5, 0.25)}
    factors = {**FACTORS, "D": FACTORS["H"]}
    hydrogen = structure_factors_squared(hkl, d, [DiffractionAtom("H", 0, 0, 0)], factors, table)
    deuterium = structure_factors_squared(hkl, d, [DiffractionAtom("D", 0, 0, 0)], factors, table)
    assert deuterium == pytest.approx(hydrogen)


def test_each_line_uses_its_own_dispersion():
    rows = integrated_intensities(zincite(), FACTORS, (CU_KA1, CU_KA2), 30.0, 40.0)
    plain = integrated_intensities(zincite(), FACTORS, (CU_KA1, CU_KA2), 30.0, 40.0,
                                   anomalous=False)
    by_line = {(row.hkl, row.radiation): row.f2_sum for row in rows}
    hkl = rows[0].hkl
    assert by_line[(hkl, "Cu Kα1")] != by_line[(hkl, "Cu Kα2")]
    for row, old in zip(rows, plain):
        assert row.f2_sum < old.f2_sum  # Zn f′ < 0 dominates at Cu Kα


def test_custom_wavelength_and_switch_off_keep_f0_results():
    structure = zincite()
    custom = [("Custom", 1.5, 1.0)]
    assert calculate_reflections(structure, FACTORS, custom, 20, 90) == \
        calculate_reflections(structure, FACTORS, custom, 20, 90, anomalous=False)
    on = calculate_reflections(structure, FACTORS, [CU_KA1], 20, 90)
    off = calculate_reflections(structure, FACTORS, [CU_KA1], 20, 90, anomalous=False)
    assert [row.two_theta for row in on] == [row.two_theta for row in off]
    assert any(abs(a.intensity - b.intensity) > 0.5 for a, b in zip(on, off))


@pytest.mark.skipif("XRD_XRAYLIB_DIR" not in os.environ,
                    reason="set XRD_XRAYLIB_DIR to the folder with xraylib-4.3.0 fi.dat and fii.dat")
def test_generator_reproduces_module(tmp_path):
    out = tmp_path / "anomalous_dispersion.py"
    subprocess.run([sys.executable, str(ROOT / "tools" / "generate_anomalous_dispersion.py"),
                    os.environ["XRD_XRAYLIB_DIR"], str(out)], check=True, cwd=ROOT)
    assert out.read_bytes() == (ROOT / "xrd_workbench/models/anomalous_dispersion.py").read_bytes()
