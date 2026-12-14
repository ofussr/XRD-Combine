"""Propose phase and hkl assignments for measured peaks (no GUI imports).

Measured peaks and calculated reflections are compared on the 2θ scale of
the primary (Kα1) wavelength. Only proposals are made here; the caller
decides which of them become ``SessionPeak.hkl_assignments``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

from ..models.diffraction import ReflectionRow
from ..models.viewer import axis_key, is_two_theta

# Statuses of one measured peak.
UNIQUE = "unique"          # one reflection of one phase
AMBIGUOUS = "ambiguous"    # several reflection families of one phase
OVERLAP = "overlap"        # reflections of two or more phases
UNEXPLAINED = "unexplained"

# Below this many unique matches a common shift is not reported.
MIN_SHIFT_MATCHES = 3
# A shift smaller than this (°2θ) is not worth reporting.
MIN_REPORTED_SHIFT = 0.01


def axis_kind(axis_name: str) -> str | None:
    """Return 'two_theta', 'theta' or 'd' for supported scan axes."""
    if is_two_theta(axis_name):
        return "two_theta"
    key = axis_key(axis_name)
    if key in {"theta", "θ"}:
        return "theta"
    if key in {"d", "dspacing"}:
        return "d"
    return None


def to_two_theta(value: float, kind: str, wavelength: float) -> float:
    """Convert a scan coordinate to 2θ (degrees) for ``wavelength``."""
    if kind == "two_theta":
        return float(value)
    if kind == "theta":
        return 2.0 * float(value)
    argument = wavelength / (2.0 * float(value)) if value > 0 else math.inf
    if not 0.0 < argument <= 1.0:
        return math.nan
    return math.degrees(2.0 * math.asin(argument))


def width_to_two_theta(width: float, value: float, kind: str, wavelength: float) -> float:
    """Convert a width (FWHM, standard error) at ``value`` to °2θ."""
    if kind == "two_theta":
        return abs(float(width))
    if kind == "theta":
        return 2.0 * abs(float(width))
    two_theta = to_two_theta(value, kind, wavelength)
    if not math.isfinite(two_theta) or value <= 0:
        return math.nan
    # d(2θ) = -2 tanθ · dd / d  (radians)
    return math.degrees(2.0 * math.tan(math.radians(two_theta / 2.0)) * abs(width) / value)


@dataclass(frozen=True)
class MeasuredPeak:
    """A primary measured peak, already expressed in °2θ of the Kα1 line."""

    number: int
    two_theta: float
    fwhm: float
    center_error: float | None = None
    height: float = 0.0


@dataclass(frozen=True)
class PhaseReflections:
    """Kα1 reflections of one displayed phase."""

    uid: str
    name: str
    rows: tuple[ReflectionRow, ...]

    @property
    def has_intensities(self) -> bool:
        return any(row.intensity is not None for row in self.rows)


@dataclass(frozen=True)
class MatchSettings:
    fwhm_fraction: float = 0.5
    sigma_factor: float = 3.0
    minimum_tolerance: float = 0.02
    minimum_intensity: float = 1.0  # percent of the strongest line of the phase

    def tolerance(self, peak: MeasuredPeak) -> float:
        parts = [self.minimum_tolerance, self.fwhm_fraction * peak.fwhm]
        if peak.center_error is not None and math.isfinite(peak.center_error):
            parts.append(self.sigma_factor * peak.center_error)
        return max(p for p in parts if math.isfinite(p))


@dataclass(frozen=True)
class Candidate:
    phase_uid: str
    phase_name: str
    family: str
    hkl: tuple[int, int, int]
    d: float
    two_theta: float
    delta: float  # observed minus calculated, °2θ
    intensity: float | None

    @property
    def label(self) -> str:
        """Family notation with the conventional representative, e.g. {1 1 0}."""
        return "{" + " ".join(str(v) for v in self.hkl) + "}"

    def significance(self, peak: MeasuredPeak) -> float | None:
        if peak.center_error is None or not peak.center_error > 0:
            return None
        return self.delta / peak.center_error


@dataclass(frozen=True)
class PeakMatch:
    peak: MeasuredPeak
    tolerance: float
    candidates: tuple[Candidate, ...]

    @property
    def status(self) -> str:
        phases = {c.phase_uid for c in self.candidates}
        if not phases:
            return UNEXPLAINED
        if len(phases) > 1:
            return OVERLAP
        return AMBIGUOUS if len(self.candidates) > 1 else UNIQUE


@dataclass(frozen=True)
class ShiftHint:
    shift: float     # median observed minus calculated, °2θ
    spread: float    # robust standard deviation of the differences
    count: int


@dataclass(frozen=True)
class AssignmentResult:
    matches: tuple[PeakMatch, ...]
    phases: tuple[PhaseReflections, ...]
    shift: ShiftHint | None = None
    # Unexplained peak number -> number of the matched peak it may be Kα2 of.
    alpha2_hints: dict[int, int] = field(default_factory=dict)

    def families(self, phase_uid: str) -> tuple[str, ...]:
        """Reflection families of one phase found among the measured peaks."""
        found: dict[str, float] = {}
        for match in self.matches:
            for candidate in match.candidates:
                if candidate.phase_uid == phase_uid:
                    found.setdefault(candidate.label, candidate.two_theta)
        return tuple(sorted(found, key=found.get))

    def by_status(self, status: str) -> tuple[PeakMatch, ...]:
        return tuple(match for match in self.matches if match.status == status)


def _representative(row: ReflectionRow) -> tuple[int, int, int]:
    """Conventional member of the family: fewest negative, then largest indices."""
    if row.equivalents:
        members = [tuple(int(v) for v in hkl) for hkl in row.equivalents]
        return min(members, key=lambda hkl: (sum(v < 0 for v in hkl),
                                             sum(abs(v) for v in hkl),
                                             tuple(-v for v in hkl)))
    numbers = [int(v) for v in row.hkl.strip("()").split("+")[0].strip("()").split()]
    return numbers[0], numbers[1], numbers[2]


def _strong_rows(phase: PhaseReflections, minimum_intensity: float) -> list[ReflectionRow]:
    if not phase.has_intensities:
        return list(phase.rows)
    strongest = max((row.intensity or 0.0) for row in phase.rows)
    if strongest <= 0:
        return list(phase.rows)
    return [row for row in phase.rows
            if row.intensity is not None and 100.0 * row.intensity / strongest >= minimum_intensity]


def match_peaks(peaks: Sequence[MeasuredPeak], phases: Sequence[PhaseReflections],
                settings: MatchSettings = MatchSettings(), *,
                alpha2_ratio: float | None = None) -> AssignmentResult:
    """Match measured peaks to calculated reflections within each peak's tolerance.

    A reflection is matched to at most one measured peak, the nearest one
    relative to its tolerance. ``alpha2_ratio`` is λ(Kα2)/λ(Kα1); when given,
    unexplained peaks at the Kα2 position of a matched peak are reported.
    """
    peaks = [p for p in peaks if math.isfinite(p.two_theta)]
    tolerances = {p.number: settings.tolerance(p) for p in peaks}
    claims: dict[int, list[Candidate]] = {p.number: [] for p in peaks}
    for phase in phases:
        for row in _strong_rows(phase, settings.minimum_intensity):
            best = None
            for peak in peaks:
                delta = peak.two_theta - float(row.two_theta)
                score = abs(delta) / tolerances[peak.number]
                if score <= 1.0 and (best is None or score < best[0]):
                    best = score, peak, delta
            if best is None:
                continue
            _score, peak, delta = best
            claims[peak.number].append(Candidate(
                phase.uid, phase.name, row.hkl, _representative(row), float(row.d),
                float(row.two_theta), float(delta), row.intensity,
            ))
    matches = tuple(
        PeakMatch(peak, tolerances[peak.number],
                  tuple(sorted(claims[peak.number], key=lambda c: abs(c.delta))))
        for peak in sorted(peaks, key=lambda p: p.two_theta)
    )
    return AssignmentResult(matches, tuple(phases), _shift_hint(matches),
                            _alpha2_hints(matches, alpha2_ratio))


def _shift_hint(matches: Sequence[PeakMatch]) -> ShiftHint | None:
    deltas = np.asarray([m.candidates[0].delta for m in matches if m.status == UNIQUE])
    if deltas.size < MIN_SHIFT_MATCHES:
        return None
    median = float(np.median(deltas))
    spread = 1.4826 * float(np.median(np.abs(deltas - median)))
    # Report a shift only when it clearly exceeds the scatter of the matches.
    if abs(median) < MIN_REPORTED_SHIFT or abs(median) <= 3.0 * spread / math.sqrt(deltas.size):
        return None
    return ShiftHint(median, spread, int(deltas.size))


def _alpha2_hints(matches: Sequence[PeakMatch], ratio: float | None) -> dict[int, int]:
    if ratio is None or not ratio > 1.0:
        return {}
    explained = [m for m in matches if m.status != UNEXPLAINED]
    hints = {}
    for match in matches:
        if match.status != UNEXPLAINED:
            continue
        for parent in explained:
            argument = ratio * math.sin(math.radians(parent.peak.two_theta / 2.0))
            if argument >= 1.0:
                continue
            expected = math.degrees(2.0 * math.asin(argument))
            if abs(match.peak.two_theta - expected) <= match.tolerance:
                hints[match.peak.number] = parent.peak.number
                break
    return hints


def phase_name_from_cif(data) -> str | None:
    """Return a chemical/mineral name declared in a CIF, if any."""
    if data is None:
        return None
    for tag in ("_chemical_name_mineral", "_chemical_name_common",
                "_chemical_name_systematic", "_chemical_name_structure_type"):
        value = data.get(tag)
        if value is not None:
            value = " ".join(str(value).split())
            if value and value not in {"?", "."}:
                return value
    return None


__all__ = [
    "AMBIGUOUS", "OVERLAP", "UNEXPLAINED", "UNIQUE",
    "AssignmentResult", "Candidate", "MatchSettings", "MeasuredPeak", "PeakMatch",
    "PhaseReflections", "ShiftHint", "axis_kind", "match_peaks", "phase_name_from_cif",
    "to_two_theta", "width_to_two_theta",
]
