"""Cell masses and Hill–Howard weight fractions (no GUI).

Weight fraction of phase p in a mixture of crystalline phases
(R. J. Hill & C. J. Howard, J. Appl. Cryst. 20 (1987) 467–474,
doi:10.1107/S0021889887086199):

    W_p = S_p (ZMV)_p / Σ_i S_i (ZMV)_i

S is the scale factor of a phase whose intensities are computed per unit
cell (Σ|F|² with F in electrons per cell, without a 1/V² factor), ZM the
mass of the unit cell and V its volume. Only ratios are used, so the
common units (u, Å³) and any factor shared by all S cancel. The X-ray
intensity model that will supply S is that of D. L. Bish & S. A. Howard,
J. Appl. Cryst. 21 (1988) 86–91, doi:10.1107/S0021889887009415.

Amorphous content, microabsorption and preferred orientation are outside
this relation: the fractions refer to the crystalline phases given.

Problems are returned as codes with context; the interface words them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ..models.atomic_masses import (
    ESTIMATED,
    NUCLIDE_MASSES,
    NUCLIDE_SOURCE,
    STANDARD_ATOMIC_WEIGHTS,
    STANDARD_SOURCE,
)
from ..models.crystal import CrystalAtom, CrystalStructure
from ..models.diffraction import ReflectionRow

# Symbols that name one nuclide by themselves.
NUCLIDE_SYMBOLS = {"D": ("H", 2)}


@dataclass(frozen=True)
class Problem:
    """Why a mass or a fraction cannot be given. ``phase`` indexes the input."""

    code: str
    context: dict = field(default_factory=dict)
    phase: int | None = None


@dataclass(frozen=True)
class ElementMass:
    element: str
    mass: float           # atomic mass used, u
    source: str           # "standard", "nuclide" or "given"
    mass_number: int | None = None
    estimated: bool = False   # AME value extrapolated, not measured


@dataclass(frozen=True)
class CellMass:
    """Mass (u) of the expanded unit cell and its volume (Å³)."""

    mass: float | None
    volume: float | None
    content: dict[str, float]               # element -> Σ occupancy in the cell
    masses: dict[str, ElementMass]
    problems: tuple[Problem, ...] = ()

    @property
    def usable(self) -> bool:
        return not self.problems and self.mass is not None and self.volume is not None


@dataclass(frozen=True)
class PhaseFractions:
    """Q_p = S_p·m_p·V_p and W_p = Q_p / ΣQ; ``fractions`` is None with problems."""

    q: tuple[float, ...] | None
    fractions: tuple[float, ...] | None
    problems: tuple[Problem, ...] = ()


def element_mass(element: str, *, mass_numbers: Mapping[str, int] | None = None,
                 atomic_masses: Mapping[str, float] | None = None) -> ElementMass | Problem:
    """Atomic mass of an element: given mass, given nuclide, then standard weight.

    Standard atomic weights apply to normal terrestrial isotopic composition.
    An element without one needs an explicit nuclide or mass; none is chosen
    silently.
    """
    mass_numbers = mass_numbers or {}
    atomic_masses = atomic_masses or {}
    if element in atomic_masses and element in mass_numbers:
        return Problem("mass_twice_given", {"element": element})
    if element in atomic_masses:
        value = atomic_masses[element]
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value <= 0:
            return Problem("invalid_atomic_mass", {"element": element, "value": value})
        return ElementMass(element, float(value), "given")
    nuclide = None
    if element in mass_numbers:
        number = mass_numbers[element]
        if isinstance(number, bool) or not isinstance(number, int):
            return Problem("invalid_mass_number", {"element": element, "value": number})
        nuclide = (NUCLIDE_SYMBOLS.get(element, (element,))[0], number)
    elif element in NUCLIDE_SYMBOLS:
        nuclide = NUCLIDE_SYMBOLS[element]
    if nuclide is not None:
        symbol, number = nuclide
        if element in NUCLIDE_SYMBOLS and number != NUCLIDE_SYMBOLS[element][1]:
            return Problem("invalid_mass_number", {"element": element, "value": number})
        mass = NUCLIDE_MASSES.get(symbol, {}).get(number)
        if mass is None:
            return Problem("unknown_nuclide", {"element": element, "mass_number": number})
        return ElementMass(element, mass, "nuclide", number, (symbol, number) in ESTIMATED)
    if element in STANDARD_ATOMIC_WEIGHTS:
        return ElementMass(element, STANDARD_ATOMIC_WEIGHTS[element][0], "standard")
    if element in NUCLIDE_MASSES:
        return Problem("mass_number_needed", {"element": element})
    return Problem("unknown_element", {"element": element})


def cell_mass(atoms: Sequence[CrystalAtom], direct: np.ndarray | None, *,
              mass_numbers: Mapping[str, int] | None = None,
              atomic_masses: Mapping[str, float] | None = None,
              model_issues: Sequence[dict] = ()) -> CellMass:
    """Mass of the cell from atoms already expanded by symmetry.

    Each atom counts with its occupancy; Z is not applied again, because the
    expanded atoms are the whole cell. The volume is that of the same cell.
    """
    problems: list[Problem] = []
    content: dict[str, float] = {}
    for atom in atoms:
        if not math.isfinite(atom.occupancy) or atom.occupancy < 0:
            problems.append(Problem("invalid_occupancy", {"label": atom.label}))
            continue
        content[atom.element] = content.get(atom.element, 0.0) + float(atom.occupancy)
    if not atoms:
        problems.append(Problem("no_atoms"))
    for issue in model_issues:
        problems.append(Problem("atomic_model", dict(issue)))
    masses: dict[str, ElementMass] = {}
    for element in sorted(content):
        found = element_mass(element, mass_numbers=mass_numbers, atomic_masses=atomic_masses)
        if isinstance(found, Problem):
            problems.append(found)
        else:
            masses[element] = found
    volume = None
    if direct is None:
        problems.append(Problem("no_cell"))
    else:
        volume = abs(float(np.linalg.det(np.asarray(direct, dtype=float))))
        if not math.isfinite(volume) or volume <= 0:
            problems.append(Problem("invalid_volume"))
            volume = None
    mass = None
    if not problems:
        mass = sum(count * masses[element].mass for element, count in content.items())
        if not mass > 0:
            problems.append(Problem("zero_mass"))
            mass = None
    return CellMass(mass, volume, content, masses, tuple(problems))


def crystal_cell_mass(crystal: CrystalStructure | None, **kwargs) -> CellMass:
    """cell_mass for a CIF structure; a Cell Phase (no structure) has no atoms."""
    if crystal is None:
        return CellMass(None, None, {}, {}, (Problem("no_atoms"),))
    return cell_mass(crystal.atoms, crystal.direct,
                     model_issues=getattr(crystal, "issues", ()), **kwargs)


def hill_howard_fractions(scales: Sequence[float],
                          cells: Sequence[CellMass]) -> PhaseFractions:
    """Weight fractions from scale factors (Hill & Howard 1987, eq. above).

    Q_p = S_p · m_p · V_p, W_p = Q_p / Σ Q. All problems of all phases are
    returned together so that they can be reported at once.
    """
    if len(scales) != len(cells):
        raise ValueError("one scale factor per phase is required")
    problems: list[Problem] = []
    if not cells:
        problems.append(Problem("no_phases"))
    q: list[float] = []
    for index, (scale, cell) in enumerate(zip(scales, cells)):
        for problem in cell.problems:
            problems.append(Problem(problem.code, problem.context, index))
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) \
                or not math.isfinite(scale) or scale < 0:
            problems.append(Problem("invalid_scale", {"value": scale}, index))
            continue
        if cell.usable:
            q.append(float(scale) * cell.mass * cell.volume)
    if problems:
        return PhaseFractions(None, None, tuple(problems))
    total = math.fsum(q)
    if not total > 0 or not math.isfinite(total):
        return PhaseFractions(tuple(q), None, (Problem("zero_total", {"total": total}),))
    return PhaseFractions(tuple(q), tuple(value / total for value in q))


# --------------------------------------------------------------------------
# Scale factors from the areas of assigned reflections
# --------------------------------------------------------------------------
# A_h ≈ S_p · I_h for each refined, uniquely assigned peak of phase p, with
# A the Do Fit area on the source 2θ axis (the Kα1 component: Kα2 and Kβ
# companions are separate peaks) and I the unnormalised Kα1 intensity of
# services.diffraction.integrated_intensities (Bish & Howard 1988,
# doi:10.1107/S0021889887009415, without 1/V², see there). Peaks that share
# intensity with another phase or line are excluded, never divided.

DEFAULT_MIN_REFLECTIONS = 2
# Calculated rows weaker than this fraction of the strongest Kα1 row of their
# phase are not counted as interference.
DEFAULT_MIN_INTERFERENCE = 0.01
# A calculated row whose centre is closer than this many FWHM to a peak is
# not resolved from it. Do Fit separates components further apart (their
# areas are then correlated, which their σ reflects).
DEFAULT_RESOLUTION = 0.5


@dataclass(frozen=True)
class PhaseIntensities:
    """One phase of the mixture: its cell, calculated rows and cell mass.

    ``rows`` come from integrated_intensities with every spectral line; the
    row whose ``radiation`` is the analysed line gives I, the others are
    checked for overlaps.
    """

    phase_id: str
    cell: tuple[float, float, float, float, float, float]
    rows: Sequence[ReflectionRow]
    mass: CellMass


@dataclass(frozen=True)
class UsedReflection:
    peak: int
    phase_id: str
    hkl: tuple[str, ...]
    two_theta: float
    area: float
    area_sigma: float | None
    intensity: float
    residual: float = math.nan            # A − S·I
    relative_residual: float = math.nan   # A / (S·I) − 1
    normalized_residual: float | None = None  # (A − S·I) / σ_A


@dataclass(frozen=True)
class ExcludedPeak:
    peak: int
    code: str
    context: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PhaseScale:
    phase_id: str
    scale: float | None
    scale_esd: float | None
    weighting: str                     # "sigma" (w = 1/σ²) or "equal"
    reduced_chi2: float | None         # with σ weights; None otherwise
    used: tuple[UsedReflection, ...]


@dataclass(frozen=True)
class ScaleAnalysis:
    phases: tuple[PhaseScale, ...]
    excluded: tuple[ExcludedPeak, ...]
    fractions: PhaseFractions
    fraction_esd: tuple[float, ...] | None = None


def _q2(cell, hkl) -> float:
    from .cell_refinement import d_spacing
    d = d_spacing(cell, hkl)
    return 1.0 / (d * d) if d > 0 and math.isfinite(d) else math.nan


def _family_row(phase: PhaseIntensities, hkl, line: str) -> ReflectionRow | None:
    """Calculated row of the analysed line holding hkl (rows are grouped by d)."""
    q2 = _q2(phase.cell, hkl)
    if not math.isfinite(q2):
        return None
    for row in phase.rows:
        if row.radiation == line and abs(1.0 / (row.d * row.d) - q2) <= 1e-7 * q2:
            return row
    return None


def _fit_scale(used: list[UsedReflection]) -> tuple[float, float | None, str, float | None]:
    sigmas = [u.area_sigma for u in used]
    weighted = all(s is not None and math.isfinite(s) and s > 0 for s in sigmas)
    weights = [1.0 / (s * s) for s in sigmas] if weighted else [1.0] * len(used)
    sii = math.fsum(w * u.intensity * u.intensity for w, u in zip(weights, used))
    sia = math.fsum(w * u.intensity * u.area for w, u in zip(weights, used))
    scale = sia / sii
    chi2 = math.fsum(w * (u.area - scale * u.intensity) ** 2 for w, u in zip(weights, used))
    dof = len(used) - 1
    if weighted:
        esd = math.sqrt(1.0 / sii)
        return scale, esd, "sigma", (chi2 / dof if dof > 0 else None)
    esd = math.sqrt(chi2 / dof / sii) if dof > 0 else None
    return scale, esd, "equal", None


def estimate_scales(
    peaks: Sequence,
    phases: Sequence[PhaseIntensities],
    *,
    line: str,
    min_reflections: int = DEFAULT_MIN_REFLECTIONS,
    resolution: float = DEFAULT_RESOLUTION,
    min_interference: float = DEFAULT_MIN_INTERFERENCE,
) -> ScaleAnalysis:
    """Scale factor S of every phase and Hill–Howard fractions.

    ``peaks`` are SessionPeak objects (or anything with the same fields):
    primary peaks refined by Do Fit on a 2θ axis, with ``hkl_assignments``
    ``(phase_id, h, k, l)``. S = Σ w·I·A / Σ w·I² through the origin, with
    w = 1/σ_A² when every used area of the phase has a σ, else w = 1.
    Fractions are given only if every phase has at least ``min_reflections``.
    """
    from ..models.viewer import is_two_theta

    by_id = {phase.phase_id: phase for phase in phases}
    strongest = {
        phase.phase_id: max((float(row.intensity) for row in phase.rows
                             if row.radiation == line and row.intensity is not None), default=0.0)
        for phase in phases
    }
    excluded: list[ExcludedPeak] = []
    used: dict[str, list[UsedReflection]] = {phase.phase_id: [] for phase in phases}

    for peak in peaks:
        assignments = tuple(peak.hkl_assignments)
        if not assignments or getattr(peak, "kind", "primary") != "primary":
            continue
        number = peak.number
        if not getattr(peak, "refined", True):
            excluded.append(ExcludedPeak(number, "not_refined"))
            continue
        if not is_two_theta(getattr(peak, "axis_name", "")):
            excluded.append(ExcludedPeak(number, "not_two_theta", {"axis": peak.axis_name}))
            continue
        area = float(peak.source_area)
        if not math.isfinite(area) or area <= 0:
            excluded.append(ExcludedPeak(number, "no_area"))
            continue
        assigned_phases = {entry[0] for entry in assignments}
        unknown = sorted(assigned_phases - set(by_id))
        if unknown:
            excluded.append(ExcludedPeak(number, "phase_not_analysed", {"phases": unknown}))
            continue
        if len(assigned_phases) > 1:
            excluded.append(ExcludedPeak(number, "phase_overlap",
                                         {"phases": sorted(assigned_phases)}))
            continue
        phase = by_id[assignments[0][0]]
        own: dict[float, ReflectionRow] = {}
        missing = None
        for _, h, k, l in assignments:
            row = _family_row(phase, (h, k, l), line)
            if row is None:
                missing = (h, k, l)
                break
            own[row.d] = row
        if missing is not None:
            excluded.append(ExcludedPeak(number, "no_calculated_reflection",
                                         {"phase": phase.phase_id, "hkl": missing}))
            continue
        center = float(peak.source_center)
        own_rows = list(own.values())
        intensity = math.fsum(float(row.intensity) for row in own_rows)
        if not intensity > 0:
            excluded.append(ExcludedPeak(number, "zero_intensity", {"phase": phase.phase_id}))
            continue
        # Local offset between measured and calculated positions, so that a
        # zero shift does not move interfering rows in or out of the window.
        calculated = math.fsum(float(r.intensity) * r.two_theta for r in own_rows) / intensity
        offset = center - calculated
        window = resolution * float(peak.source_fwhm)
        interference = []
        own_alpha2 = []
        for other in phases:
            limit = min_interference * strongest[other.phase_id]
            for row in other.rows:
                if other is phase and row.radiation == line and row.d in own:
                    continue
                if row.intensity is None or float(row.intensity) < limit:
                    continue
                if abs(row.two_theta + offset - center) < window:
                    entry = (other.phase_id, row.hkl, row.radiation, row.two_theta)
                    if other is phase and row.d in own:
                        own_alpha2.append(entry)   # the same reflection, another line
                    else:
                        interference.append(entry)
        if interference:
            excluded.append(ExcludedPeak(number, "unresolved_overlap",
                                         {"with": tuple(interference)}))
            continue
        if own_alpha2:
            excluded.append(ExcludedPeak(number, "unresolved_own_line",
                                         {"with": tuple(own_alpha2)}))
            continue
        errors = getattr(peak, "errors", {}) or {}
        sigma = errors.get("area")
        sigma = float(sigma) if sigma is not None and math.isfinite(sigma) and sigma > 0 else None
        used[phase.phase_id].append(UsedReflection(
            number, phase.phase_id, tuple(row.hkl for row in own_rows), center,
            area, sigma, intensity))

    results: list[PhaseScale] = []
    problems: list[Problem] = []
    for index, phase in enumerate(phases):
        rows = used[phase.phase_id]
        if len(rows) < max(min_reflections, 1):
            problems.append(Problem("too_few_reflections",
                                    {"found": len(rows), "needed": max(min_reflections, 1)}, index))
            if not rows:
                results.append(PhaseScale(phase.phase_id, None, None, "equal", None, ()))
                continue
        scale, esd, weighting, chi2 = _fit_scale(rows)
        rows = [_with_residual(u, scale) for u in rows]
        results.append(PhaseScale(phase.phase_id, scale, esd, weighting, chi2, tuple(rows)))

    if problems:
        return ScaleAnalysis(tuple(results), tuple(excluded),
                             PhaseFractions(None, None, tuple(problems)))
    fractions = hill_howard_fractions([r.scale for r in results], [p.mass for p in phases])
    esd = None
    if fractions.fractions is not None and all(r.scale_esd is not None for r in results):
        q = fractions.q
        total = math.fsum(q)
        sq = [qi * r.scale_esd / r.scale for qi, r in zip(q, results)]
        esd = tuple(
            math.sqrt(math.fsum(((total - q[p]) if j == p else -q[p]) ** 2 * sq[j] ** 2
                                for j in range(len(q)))) / total ** 2
            for p in range(len(q)))
    return ScaleAnalysis(tuple(results), tuple(excluded), fractions, esd)


def _with_residual(row: UsedReflection, scale: float) -> UsedReflection:
    calculated = scale * row.intensity
    residual = row.area - calculated
    return UsedReflection(row.peak, row.phase_id, row.hkl, row.two_theta, row.area,
                          row.area_sigma, row.intensity, residual,
                          row.area / calculated - 1.0 if calculated else math.nan,
                          residual / row.area_sigma if row.area_sigma else None)


__all__ = [
    "CellMass",
    "ElementMass",
    "ExcludedPeak",
    "PhaseIntensities",
    "PhaseScale",
    "ScaleAnalysis",
    "UsedReflection",
    "NUCLIDE_SOURCE",
    "PhaseFractions",
    "Problem",
    "STANDARD_SOURCE",
    "cell_mass",
    "crystal_cell_mass",
    "element_mass",
    "estimate_scales",
    "hill_howard_fractions",
]
