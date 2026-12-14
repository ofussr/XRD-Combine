"""Systematic absences and structure factors, vectorised over hkl (no GUI).

One implementation for every consumer: powder reflections, Cell Phases,
phase scans, pole figures and reciprocal-space maps. Scalar helpers wrap the
array functions for callers that test one hkl at a time.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .data_errors import XRDDataError
from .diffraction import DiffractionAtom, ScatteringFactors

Symmetry = Sequence[tuple[np.ndarray, np.ndarray]]

# Rows per block: bounds the temporary (rows × operations or atoms) arrays.
ABSENCE_CHUNK = 4096
FACTOR_CHUNK = 2048
# |sum of phase factors| below which a reflection is extinct by symmetry.
ABSENCE_TOLERANCE = 1e-7


def absent_mask(hkl: np.ndarray, symmetry: Symmetry) -> np.ndarray:
    """True for rows of integer hkl that the operations extinguish.

    For each hkl the phase factors exp(2πi h·t) of operations mapping it to
    the same index Mᵀh are summed; the reflection is absent when every sum
    vanishes (no operations: never absent).
    """
    hkl = np.asarray(hkl, dtype=float).reshape(-1, 3)
    result = np.zeros(len(hkl), dtype=bool)
    if not len(symmetry) or not len(hkl):
        return result
    matrices = np.array([matrix for matrix, _ in symmetry], dtype=float)
    translations = np.array([translation for _, translation in symmetry], dtype=float)
    count = len(symmetry)
    for begin in range(0, len(hkl), ABSENCE_CHUNK):
        block = hkl[begin:begin + ABSENCE_CHUNK]
        rows = len(block)
        q = np.rint(np.einsum("oji,rj->roi", matrices, block)).astype(np.int64)
        phase = np.exp(2j * np.pi * (block @ translations.T))
        span = int(np.abs(q).max()) + 1
        base = 2 * span + 1
        key = ((q[..., 0] + span) * base + (q[..., 1] + span)) * base + (q[..., 2] + span)
        order = np.argsort(key, axis=1, kind="stable")
        key = np.take_along_axis(key, order, axis=1)
        phase = np.take_along_axis(phase, order, axis=1)
        new = np.concatenate(
            [np.zeros((rows, 1), dtype=np.int64),
             (key[:, 1:] != key[:, :-1]).astype(np.int64)], axis=1)
        segment = (np.cumsum(new, axis=1) + np.arange(rows)[:, None] * count).ravel()
        size = rows * count
        sums = (np.bincount(segment, phase.real.ravel(), minlength=size)
                + 1j * np.bincount(segment, phase.imag.ravel(), minlength=size))
        result[begin:begin + rows] = np.all(
            np.abs(sums.reshape(rows, count)) < ABSENCE_TOLERANCE, axis=1)
    return result


def is_absent(hkl: Sequence[int], symmetry: Symmetry) -> bool:
    return bool(absent_mask(np.asarray([hkl]), symmetry)[0])


# Symbols whose dispersion is that of another element.
_DISPERSION_ALIASES = {"D": "H"}


def dispersion_for(wavelength: float) -> Mapping[str, tuple[float, float]] | None:
    """f′ and f″ of every element at a tabulated spectral line, else None.

    Only the lines of the radiation presets are tabulated (EPDL97 via
    xraylib, see models.anomalous_dispersion); a custom wavelength gets
    no anomalous correction.
    """
    from .anomalous_dispersion import DISPERSION
    try:
        key = round(float(wavelength), 6)
    except (TypeError, ValueError):
        return None
    return DISPERSION.get(key)


def structure_factors_squared(hkl: np.ndarray, d: np.ndarray,
                              atoms: Sequence[DiffractionAtom],
                              factors: ScatteringFactors,
                              dispersion: Mapping[str, tuple[float, float]] | None = None,
                              ) -> np.ndarray:
    """|F|² for rows of hkl with spacings d: Waasmaier–Kirfel f₀, occupancy
    and exp(−B s²) or exp(−2π² hᵀ U* h), s = 1/(2d).

    With ``dispersion`` (element → (f′, f″)) each atom scatters with
    f₀ + f′ + i f″; elements absent from it keep f₀."""
    hkl = np.asarray(hkl, dtype=float).reshape(-1, 3)
    d = np.asarray(d, dtype=float).reshape(-1)
    result = np.zeros(len(hkl), dtype=float)
    atoms = list(atoms)
    if not len(hkl) or not atoms:
        return result
    elements = sorted({atom.element for atom in atoms})
    coefficients = []
    for element in elements:
        try:
            a, c, b = factors[element]
        except KeyError as exc:
            raise XRDDataError("diffraction_factor_missing", element=element) from exc
        coefficients.append((np.asarray(a, dtype=float), float(c), np.asarray(b, dtype=float)))
    column = {element: index for index, element in enumerate(elements)}
    kinds = np.array([column[atom.element] for atom in atoms])
    positions = np.array([[atom.x, atom.y, atom.z] for atom in atoms], dtype=float)
    occupancy = np.array([atom.occupancy for atom in atoms], dtype=float)
    b_iso = np.array([max(0.0, atom.b_iso) for atom in atoms], dtype=float)
    tensor_ids = [i for i, atom in enumerate(atoms) if getattr(atom, "u_star", None) is not None]
    if tensor_ids:
        from .displacement import check_tensor, matrix
        tensors = np.array([atoms[i].u_star for i in tensor_ids])
        for row in tensors:
            check_tensor(matrix(row))
    real_shift = np.zeros(len(elements))
    imaginary_f = np.zeros(len(elements))
    if dispersion:
        for index, element in enumerate(elements):
            f_prime, f_double = dispersion.get(
                element, dispersion.get(_DISPERSION_ALIASES.get(element, ""), (0.0, 0.0)))
            real_shift[index], imaginary_f[index] = f_prime, f_double
    anomalous = bool(np.any(imaginary_f))
    for begin in range(0, len(hkl), FACTOR_CHUNK):
        block = hkl[begin:begin + FACTOR_CHUNK]
        s2 = (1.0 / (2.0 * d[begin:begin + FACTOR_CHUNK])) ** 2
        f0 = np.empty((len(block), len(elements)))
        for index, (a, c, b) in enumerate(coefficients):
            f0[:, index] = c + np.exp(-np.outer(s2, b)) @ a + real_shift[index]
        damping = occupancy * np.exp(-np.outer(s2, b_iso))
        if tensor_ids:
            h, k, l = block.T
            forms = np.column_stack((h*h, k*k, l*l, 2*h*k, 2*h*l, 2*k*l))
            damping[:, tensor_ids] = occupancy[tensor_ids]*np.exp(-2*np.pi**2*(forms @ tensors.T))
        weight = f0[:, kinds] * damping
        phase = 2.0 * np.pi * (block @ positions.T)
        cosine, sine = np.cos(phase), np.sin(phase)
        real = np.sum(weight * cosine, axis=1)
        imaginary = np.sum(weight * sine, axis=1)
        if anomalous:
            absorbing = imaginary_f[kinds] * damping
            real -= np.sum(absorbing * sine, axis=1)
            imaginary += np.sum(absorbing * cosine, axis=1)
        result[begin:begin + len(block)] = real * real + imaginary * imaginary
    return result


def structure_factor_squared(h: int, k: int, l: int, d: float,
                             atoms: Sequence[DiffractionAtom],
                             factors: ScatteringFactors,
                             dispersion: Mapping[str, tuple[float, float]] | None = None) -> float:
    return float(structure_factors_squared(np.asarray([[h, k, l]]), np.asarray([d]),
                                           atoms, factors, dispersion)[0])


__all__ = ["absent_mask", "dispersion_for", "is_absent", "structure_factor_squared",
           "structure_factors_squared"]
