"""Toolkit-independent powder-diffraction and profile calculations."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from ..models.crystal import direct_basis, parse_symmetry_operation
from ..models.data_errors import XRDDataError
from ..models.structure_factors import (
    absent_mask, dispersion_for, structure_factor_squared, structure_factors_squared,
)
from ..models.diffraction import (
    DiffractionAtom,
    DiffractionStructure,
    PowderProfile,
    RadiationLine,
    ReflectionRow,
    ScatteringFactors,
    validate_intensity_threshold,
)


def d_spacing_from_two_theta(
    two_theta: float,
    wavelength: float,
) -> float | None:
    """Return first-order Bragg spacing for a physical 2theta coordinate.

    ``None`` is returned for non-finite values, non-positive wavelengths, or
    coordinates outside the physical 0 < 2theta <= 180 degree interval.
    """

    try:
        two_theta = float(two_theta)
        wavelength = float(wavelength)
    except (TypeError, ValueError):
        return None
    if (
        not math.isfinite(two_theta)
        or not math.isfinite(wavelength)
        or wavelength <= 0.0
        or two_theta <= 0.0
        or two_theta > 180.0
    ):
        return None
    sine = math.sin(math.radians(two_theta / 2.0))
    if sine <= 0.0:
        return None
    return wavelength / (2.0 * sine)


def _inverse_3x3(matrix: list[list[float]]) -> list[list[float]]:
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    determinant = (
        a * (e * i - f * h)
        - b * (d * i - f * g)
        + c * (d * h - e * g)
    )
    if abs(determinant) < 1e-15:
        raise XRDDataError("diffraction_singular_metric")
    return [
        [
            (e * i - f * h) / determinant,
            (c * h - b * i) / determinant,
            (b * f - c * e) / determinant,
        ],
        [
            (f * g - d * i) / determinant,
            (a * i - c * g) / determinant,
            (c * d - a * f) / determinant,
        ],
        [
            (d * h - e * g) / determinant,
            (b * g - a * h) / determinant,
            (a * e - b * d) / determinant,
        ],
    ]


def _reciprocal_metric(
    cell: tuple[float, float, float, float, float, float],
) -> list[list[float]]:
    a, b, c, alpha, beta, gamma = cell
    ca, cb, cg = (
        math.cos(math.radians(value)) for value in (alpha, beta, gamma)
    )
    direct = [
        [a * a, a * b * cg, a * c * cb],
        [a * b * cg, b * b, b * c * ca],
        [a * c * cb, b * c * ca, c * c],
    ]
    return _inverse_3x3(direct)


def _q2(h: int, k: int, l: int, reciprocal: list[list[float]]) -> float:
    vector = (h, k, l)
    return sum(
        vector[i] * reciprocal[i][j] * vector[j]
        for i in range(3)
        for j in range(3)
    )


def _structure_factor_squared(h: int, k: int, l: int, d: float,
                              atoms: Iterable[DiffractionAtom],
                              factors: ScatteringFactors) -> float:
    """|F|² of one reflection (shared implementation)."""
    return structure_factor_squared(h, k, l, d, list(atoms), factors)


def _box_inside_sphere(limits, reciprocal, d_min: float) -> list[tuple[int, int, int]]:
    """hkl of the search box, in loop order, that may lie inside the d limit
    (loose bound; the caller applies the exact one)."""
    axes = [np.arange(-limit, limit + 1) for limit in limits]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.any(grid != 0, axis=1)]
    values = grid.astype(float)
    q2 = np.einsum("ri,ij,rj->r", values, np.asarray(reciprocal, dtype=float), values)
    grid = grid[q2 <= (1.0 / (d_min * (1.0 - 1e-6))) ** 2]
    return [tuple(int(v) for v in row) for row in grid]


def _lorentz_polarization(two_theta: float, monochromator_two_theta: float | None = None) -> float:
    """Lorentz–polarisation factor for Bragg–Brentano powder diffraction.

    Without a monochromator: (1 + cos²2θ) / (sin²θ cosθ). With a crystal
    monochromator at Bragg angle 2θ_M: (1 + cos²2θ_M cos²2θ) / (sin²θ cosθ),
    the constant (1 + cos²2θ_M) being dropped because only ratios matter.
    """
    theta = math.radians(two_theta / 2.0)
    k = 1.0 if monochromator_two_theta is None else \
        math.cos(math.radians(monochromator_two_theta)) ** 2
    return (1.0 + k * math.cos(2.0 * theta) ** 2) / (
        math.sin(theta) ** 2 * max(math.cos(theta), 1e-12)
    )


def _hkl_sort_key(hkl: tuple[int, int, int]) -> tuple:
    return sum(abs(value) for value in hkl), tuple(abs(value) for value in hkl), hkl


def _powder_hkl(h: int, k: int, l: int) -> tuple[int, int, int]:
    """Use one representative for a Friedel pair, retaining relative signs."""
    hkl = (h, k, l)
    return tuple(-value for value in hkl) if next(value for value in hkl if value) < 0 else hkl


def format_hkl_family(labels: set[tuple[int, int, int]]) -> str:
    ordered = sorted(labels, key=_hkl_sort_key)
    shown = [f"({h} {k} {l})" for h, k, l in ordered[:4]]
    if len(ordered) > 4:
        shown.append(f"… {len(ordered) - 4}")
    return "+".join(shown)


def _parse_symmetry_operation(expression: str, *, metric=None) -> tuple[np.ndarray, np.ndarray]:
    try:
        return parse_symmetry_operation(expression, metric=metric)
    except XRDDataError as exc:
        raise XRDDataError("diffraction_symmetry", expression=expression) from exc


def _present_cell_reflections(limits, reciprocal, d_min: float, symmetry):
    """hkl of the search box, in loop order, that may be inside the d limit
    and are not systematically absent (the caller applies the exact limit)."""
    grid = np.asarray(_box_inside_sphere(limits, reciprocal, d_min), dtype=np.int64).reshape(-1, 3)
    if symmetry and len(grid):
        grid = grid[~absent_mask(grid, symmetry)]
    return [tuple(int(v) for v in row) for row in grid]


def _calculate_cell_only_reflections(
    structure: DiffractionStructure,
    radiations: Sequence[RadiationLine],
    min_two_theta: float,
    max_two_theta: float,
) -> list[ReflectionRow]:
    reciprocal = _reciprocal_metric(structure.cell)
    shortest_wavelength = min(wavelength for _, wavelength, _ in radiations)
    d_min = shortest_wavelength / (
        2.0 * math.sin(math.radians(max_two_theta / 2.0))
    )
    limits = [math.ceil(length / d_min) + 1 for length in structure.cell[:3]]
    direct = direct_basis(*structure.cell)
    symmetry = [
        _parse_symmetry_operation(item, metric=direct.T @ direct)
        for item in structure.symmetry_operations
    ]
    grouped: dict[float, dict[str, object]] = {}
    for h, k, l in _present_cell_reflections(limits, reciprocal, d_min, symmetry):
        q2 = _q2(h, k, l, reciprocal)
        if q2 <= 0:
            continue
        d = 1.0 / math.sqrt(q2)
        if d < d_min * (1.0 - 1e-10):
            continue
        key = round(q2, 8)
        group = grouped.setdefault(
            key,
            {"d": d, "multiplicity": 0, "labels": set()},
        )
        group["multiplicity"] = int(group["multiplicity"]) + 1
        labels = group["labels"]
        assert isinstance(labels, set)
        labels.add(_powder_hkl(h, k, l))

    rows: list[ReflectionRow] = []
    for group in grouped.values():
        d = float(group["d"])
        labels = group["labels"]
        assert isinstance(labels, set)
        for radiation, wavelength, weight in radiations:
            argument = wavelength / (2.0 * d)
            if argument > 1.0:
                continue
            two_theta = math.degrees(2.0 * math.asin(argument))
            if min_two_theta <= two_theta <= max_two_theta:
                rows.append(
                    ReflectionRow(
                        format_hkl_family(labels),
                        d,
                        two_theta,
                        radiation,
                        wavelength,
                        weight,
                        int(group["multiplicity"]),
                        None,
                        None,
                        tuple(
                            sorted(labels, key=_hkl_sort_key)
                        ),
                    )
                )
    rows.sort(key=lambda row: (row.two_theta, row.radiation))
    return rows


def calculate_reflections(
    structure: DiffractionStructure,
    factors: ScatteringFactors,
    radiations: Sequence[RadiationLine],
    min_two_theta: float = 5.0,
    max_two_theta: float = 120.0,
    min_intensity: float = 0.1,
    *,
    anomalous: bool = True,
) -> list[ReflectionRow]:
    """Calculate powder reflections without importing a UI toolkit.

    Intensities are relative: the strongest row is 100 and rows below
    ``min_intensity`` are dropped. See integrated_intensities for the
    unnormalised values. ``anomalous`` adds f′ and f″ for tabulated lines
    (dispersion_for).
    """

    validate_intensity_threshold(min_intensity)
    _check_reflection_input(radiations, min_two_theta, max_two_theta)
    if structure.cell_only:
        return _calculate_cell_only_reflections(
            structure,
            radiations,
            min_two_theta,
            max_two_theta,
        )
    raw_rows = _raw_reflection_rows(structure, factors, radiations,
                                    min_two_theta, max_two_theta, None, anomalous)
    if not raw_rows:
        return []
    maximum = max(float(row.intensity) for row in raw_rows)
    rows = [
        ReflectionRow(
            row.hkl,
            row.d,
            row.two_theta,
            row.radiation,
            row.wavelength,
            row.weight,
            row.multiplicity,
            row.f2_sum,
            100.0 * float(row.intensity) / maximum,
            row.equivalents,
        )
        for row in raw_rows
        if 100.0 * float(row.intensity) / maximum >= min_intensity
    ]
    rows.sort(key=lambda row: (row.two_theta, row.radiation))
    return rows


def integrated_intensities(
    structure: DiffractionStructure,
    factors: ScatteringFactors,
    radiations: Sequence[RadiationLine],
    min_two_theta: float = 5.0,
    max_two_theta: float = 120.0,
    *,
    monochromator_two_theta: float | None = None,
    anomalous: bool = True,
) -> list[ReflectionRow]:
    """Unnormalised integrated intensity of every reflection family.

    ``intensity`` = weight × Σ|F|² × Lp, the sum running over all members of
    the family, so the multiplicity is already included and is not applied
    again. No maximum normalisation and no threshold.

    Bragg–Brentano intensity model: D. L. Bish & S. A. Howard, J. Appl.
    Cryst. 21 (1988) 86–91, doi:10.1107/S0021889887009415. Their scale
    factor includes 1/V² of the phase; here, as in the Hill–Howard
    convention (doi:10.1107/S0021889887086199) used by
    services.quantitative, intensities are per unit cell without 1/V or
    1/V², so that weight fractions follow from S·Z·M·V. Dividing by V²
    here and multiplying by V there would give the same fractions but
    two conventions to keep in step.

    ``anomalous`` adds f′ and f″ (EPDL97) for the tabulated preset lines;
    a custom wavelength keeps f₀ only.

    Cell Phases have no atoms and raise ``diffraction_needs_atoms``.
    """

    _check_reflection_input(radiations, min_two_theta, max_two_theta)
    if structure.cell_only or not structure.atoms:
        raise XRDDataError("diffraction_needs_atoms")
    if monochromator_two_theta is not None and not (
            math.isfinite(monochromator_two_theta) and 0.0 <= monochromator_two_theta < 180.0):
        raise XRDDataError("diffraction_monochromator_angle")
    rows = _raw_reflection_rows(structure, factors, radiations, min_two_theta,
                                max_two_theta, monochromator_two_theta, anomalous)
    rows.sort(key=lambda row: (row.two_theta, row.radiation))
    return rows


def _check_reflection_input(radiations, min_two_theta, max_two_theta) -> None:
    if not radiations:
        raise XRDDataError("diffraction_no_radiation")
    if not 0.0 <= min_two_theta < max_two_theta < 180.0:
        raise XRDDataError("diffraction_limits")
    if any(
        not math.isfinite(wavelength)
        or not math.isfinite(weight)
        or wavelength <= 0
        or weight <= 0
        for _, wavelength, weight in radiations
    ):
        raise XRDDataError("diffraction_radiation_positive")


def _raw_reflection_rows(structure, factors, radiations, min_two_theta, max_two_theta,
                         monochromator_two_theta, anomalous=False) -> list[ReflectionRow]:
    reciprocal = _reciprocal_metric(structure.cell)
    shortest_wavelength = min(wavelength for _, wavelength, _ in radiations)
    d_min = shortest_wavelength / (
        2.0 * math.sin(math.radians(max_two_theta / 2.0))
    )
    a, b, c = structure.cell[:3]
    limits = [math.ceil(length / d_min) + 1 for length in (a, b, c)]

    grouped: dict[float, dict[str, object]] = {}
    indices: list[tuple[int, int, int]] = []
    spacings: list[float] = []
    for h, k, l in _box_inside_sphere(limits, reciprocal, d_min):
        q2 = _q2(h, k, l, reciprocal)
        if q2 <= 0:
            continue
        d = 1.0 / math.sqrt(q2)
        if d < d_min * (1.0 - 1e-10):
            continue
        indices.append((h, k, l))
        spacings.append(d)
    hkl_array = np.asarray(indices, dtype=float).reshape(-1, 3)
    d_array = np.asarray(spacings, dtype=float)
    f2_values = structure_factors_squared(hkl_array, d_array, structure.atoms, factors)
    # |F|² of each line with its own f′ and f″; lines without a table keep f₀.
    line_f2: dict[str, np.ndarray] = {}
    if anomalous:
        for radiation, wavelength, _weight in radiations:
            table = dispersion_for(wavelength)
            if table is not None:
                line_f2[radiation] = structure_factors_squared(
                    hkl_array, d_array, structure.atoms, factors, table)
    candidates = [(index, h, k, l, d, float(f2))
                  for index, ((h, k, l), d, f2) in enumerate(zip(indices, spacings, f2_values))]
    max_single_f2 = max((c[5] for c in candidates), default=0.0)

    extinction_limit = max(max_single_f2 * 1e-12, 1e-10)
    for index, h, k, l, d, f2 in candidates:
        if f2 < extinction_limit:
            continue
        key = round(1.0 / (d * d), 8)
        group = grouped.setdefault(
            key,
            {"d": d, "f2_sum": 0.0, "multiplicity": 0, "labels": set(), "lines": {}},
        )
        group["f2_sum"] = float(group["f2_sum"]) + f2
        sums = group["lines"]
        for radiation, values in line_f2.items():
            sums[radiation] = sums.get(radiation, 0.0) + float(values[index])
        group["multiplicity"] = int(group["multiplicity"]) + 1
        labels = group["labels"]
        assert isinstance(labels, set)
        labels.add(_powder_hkl(h, k, l))

    raw_rows: list[ReflectionRow] = []
    for group in grouped.values():
        d = float(group["d"])
        for radiation, wavelength, weight in radiations:
            argument = wavelength / (2.0 * d)
            if argument > 1.0:
                continue
            two_theta = math.degrees(2.0 * math.asin(argument))
            if not min_two_theta <= two_theta <= max_two_theta:
                continue
            f2_sum = float(group["lines"].get(radiation, group["f2_sum"]))
            raw = weight * f2_sum * _lorentz_polarization(two_theta, monochromator_two_theta)
            labels = group["labels"]
            assert isinstance(labels, set)
            raw_rows.append(
                ReflectionRow(
                    format_hkl_family(labels),
                    d,
                    two_theta,
                    radiation,
                    wavelength,
                    weight,
                    int(group["multiplicity"]),
                    f2_sum,
                    raw,
                    tuple(sorted(labels, key=_hkl_sort_key)),
                )
            )
    return raw_rows


def gaussian_powder_profile(
    rows: Iterable[ReflectionRow],
    minimum: float,
    maximum: float,
    fwhm: float,
    *,
    point_count: int = 5000,
    normalize_to: float = 100.0,
    missing_intensity: float = 0.0,
) -> PowderProfile:
    """Build a Gaussian profile and its radiation components on one grid."""

    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum >= maximum
    ):
        raise XRDDataError("diffraction_profile_limits")
    if not math.isfinite(fwhm) or fwhm <= 0:
        raise XRDDataError("diffraction_profile_fwhm")
    if point_count < 2:
        raise XRDDataError("diffraction_profile_points")
    if not math.isfinite(normalize_to) or normalize_to <= 0:
        raise XRDDataError("diffraction_profile_scale")

    grid = np.linspace(minimum, maximum, int(point_count))
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    grouped: dict[str, list[ReflectionRow]] = defaultdict(list)
    for row in rows:
        grouped[row.radiation].append(row)

    components: dict[str, np.ndarray] = {}
    for radiation, radiation_rows in grouped.items():
        profile = np.zeros_like(grid)
        for row in radiation_rows:
            intensity = (
                missing_intensity if row.intensity is None else row.intensity
            )
            profile += float(intensity) * np.exp(
                -0.5 * ((grid - row.two_theta) / sigma) ** 2
            )
        components[radiation] = profile

    total = sum(components.values(), np.zeros_like(grid))
    maximum_profile = float(np.max(total)) if total.size else 0.0
    if maximum_profile > 0:
        scale = normalize_to / maximum_profile
        total *= scale
        for radiation in components:
            components[radiation] *= scale
    return PowderProfile(grid, total, components)


__all__ = [
    "calculate_reflections",
    "integrated_intensities",
    "format_hkl_family",
    "gaussian_powder_profile",
]
