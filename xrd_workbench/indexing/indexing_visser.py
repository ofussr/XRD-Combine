"""Visser zone indexing of powder patterns.

Independent implementation from J. W. Visser, "A fully automatic program for
finding the unit cell from powder data", J. Appl. Cryst. 2 (1969) 89–95
(DOI 10.1107/S0021889869006649). It does not execute, wrap, translate or
depend on the author's program (ITO) or its source code.

Steps of the paper (Q = 1/d²; the paper uses 10⁴/d²):

1. Zones. For Q′ among the first three and Q″ among the first six lines
   (Q′ = Q″ included), every observed Q and m, n ∈ {1, 2} give
   |R| = |Q − m²Q′ − n²Q″| / (mn); values of R that recur (at least four
   times) define zones Q(h, k) = h²Q′ + k²Q″ + hkR, up to four per pair.
   Zones are reduced to the shortest axes.
2. Each zone is tested for halving of either axis and for centring (added
   or removed), evaluated by the probability C that it fits the observed
   lines by chance — C = Nc!/(No!(Nc−No)!) p^No (1−p)^(Nc−No), p the fraction
   of the Q range covered by the line tolerances, a line and its higher
   orders counted once and three parameters deducted — and refined by one
   round of least squares. The six zones with the largest 1/C are kept.
3. Every pair of these zones (each zone also with itself) with a common
   row among the four shortest points of each gives A, B, C, E, F; the
   remaining constant D comes from the most frequent values of
   (Q − h²A − k²B − l²C − hlE − hkF)/(kl), −2 ≤ h ≤ 2, k = ±1, ±2,
   l = 1, 2 (the best value and up to three nearly as frequent ones).
4. Each lattice is reduced: the shortest non-coplanar translations, then
   two symmetry tests (two equal axes with a non-zero angle factor; an angle
   factor equal to an axis constant), which redescribe the lattice on
   orthogonal axes as a centred cell.
5. The first 20 lines are indexed with least-squares refinement; the
   Bravais type (P, A, B, C, I, F) follows from whether every indexed line
   can be indexed on the centred lattice; this is repeated once; the number
   of indexed lines and de Wolff's M20 are noted. The paper ranks lattices
   by the number of indexed lines among the first 20, then M20.

Deviations, reported in the diagnostics:

* Tolerances are the line tolerances (from the user or Do Fit), not the fixed
  0.3 % of the paper; the R and D values are grouped within their propagated
  tolerances instead of on fixed memory cells.
* A value of R defines a zone with four occurrences (the paper's example
  threshold) or, when fewer points m, n ≤ 2 fall inside the line list, with
  all of them (a rectangular zone otherwise needs 4(Q′ + Q″) to be observed).
* C is computed as the binomial tail P(X ≥ No): the paper's single term for
  exactly No is also small when a zone fits fewer lines than chance would,
  and then rates nonsense zones with many calculated points highly.
* Halving and centring of a zone are adopted when they raise 1/C (the paper
  asks for a "sufficient" number of fitting lines without a number).
* Extra values of D are kept when they occur at least half as often as the
  best one ("not much less frequent").
* The final lists of lines and figures of merit use every reflection the
  cell (and its centring) allows; all input lines are reviewed after the
  test on the first 20, and F(N) (Smith & Snyder 1979) is added.
* The paper's extra test for special centred monoclinic lattices is not
  described there and is not implemented.
* Every lattice is also evaluated as combined, before the symmetry tests,
  and each result is shown in its standard conventional cell with its
  centring (spglib): the paper's reduction handles symmetry above twofold
  poorly (a face-centred cubic lattice can end up as a singular
  orthorhombic description).

* Ranking follows de Wolff (1968): cells leaving at most two of the first
  20 lines unindexed come first, then the others. They are ordered by M20
  computed with each unindexed line counted at its tolerance, so that cells
  leaving different numbers of lines unindexed can be compared. With
  measurement errors a cell that predicts many more lines often indexes
  one more line, and the paper's order (number of indexed lines first) put
  it above the right cell.

The crystal system is the metric symmetry of the lattice within three line
tolerances; the standard conventional cell is refined with the constraints of
that system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal, Sequence
import itertools
import math

import numpy as np
from scipy.stats import binom
from spglib import SpglibError

from ..services.timings import stage, timed_stage
from .lattice import (CENTRING_CONDITIONS, CalculatedLines, ObservedLines, ReflectionLimitError, conventional_cell,
                      figures_of_merit,
                      lattice_lines, match_lines, prepare_lines, primitive_reciprocal,
                      reduced_direct, same_powder_pattern, same_reduced, two_theta)
from .models import IndexingError, IndexedLine, Peak as VisserPeak, Publication, UnindexedLine, UnitCell
from .reduction import cell_from_metric


METHOD_ID = "visser"
METHOD_NAME = "Visser"
METHOD_DESCRIPTION = "Visser zone indexing"

REFERENCE_AUTHOR = "J. W. Visser"
REFERENCE_TITLE = "A fully automatic program for finding the unit cell from powder data"
REFERENCE_JOURNAL = "Journal of Applied Crystallography"
REFERENCE_YEAR = 1969
REFERENCE_VOLUME = 2
REFERENCE_PAGES = "89-95"
REFERENCE_DOI = "10.1107/S0021889869006649"
REFERENCE_URL = f"https://doi.org/{REFERENCE_DOI}"
REFERENCE_CITATION = (
    f"J. W. Visser, \"{REFERENCE_TITLE}\", {REFERENCE_JOURNAL} {REFERENCE_VOLUME} "
    f"({REFERENCE_YEAR}) {REFERENCE_PAGES}. DOI: {REFERENCE_DOI}"
)
REFERENCE_BIBTEX = """@article{Visser1969,
  author  = {Visser, J. W.},
  title   = {A fully automatic program for finding the unit cell from powder data},
  journal = {Journal of Applied Crystallography},
  year    = {1969},
  volume  = {2},
  pages   = {89--95},
  doi     = {10.1107/S0021889869006649}
}"""
M20_REFERENCE_DOI = "10.1107/S002188986800508X"

InputKind = Literal["two_theta", "d", "q"]

VISSER_PUBLICATION = Publication(REFERENCE_AUTHOR, REFERENCE_TITLE, REFERENCE_JOURNAL,
                                 REFERENCE_YEAR, REFERENCE_VOLUME, REFERENCE_PAGES, REFERENCE_DOI)
DE_WOLFF_PUBLICATION = Publication(
    "P. M. de Wolff", "A simplified criterion for the reliability of a powder pattern indexing",
    "Journal of Applied Crystallography", 1968, 1, "108-113", M20_REFERENCE_DOI)
SMITH_SNYDER_PUBLICATION = Publication(
    "G. S. Smith; R. L. Snyder",
    "F_N: A criterion for rating powder diffraction patterns and evaluating the reliability "
    "of powder-pattern indexing",
    "Journal of Applied Crystallography", 1979, 12, "60-65", "10.1107/S002188987901178X")

DEVIATIONS = (
    "line tolerances instead of a fixed 0.3 % in Q",
    "zone threshold: four occurrences of R, or every point the zone can place in the line list",
    "chance probability of a zone as the binomial tail P(X >= No), not the single term",
    "R and D grouped within propagated tolerances",
    "halving and centring of a zone adopted when they raise 1/C",
    "extra D values kept at >= 1/2 of the best count",
    "final review of all lines and figures of merit with every allowed reflection; F(N) added",
    "special test for centred monoclinic lattices not implemented (not described)",
    "the lattice before the symmetry tests is also evaluated; every lattice is shown in its "
    "standard conventional cell (spglib), refined with the constraints of its system",
    "ranking: cells with at most two unindexed lines among the first 20 first (de Wolff 1968), "
    "by M20 with unindexed lines counted at their tolerance; the paper sorts by the number "
    "of indexed lines first",
)

CENTRING_ORDER = ("F", "I", "C", "A", "B")
LOW_POINTS = ((1, 0), (0, 1), (1, 1), (1, -1))
ANGLE_FACTORS = ((1, 2), (0, 2), (0, 1))          # D, E, F positions in G*
CYCLIC_PAIRS = ((0, 1), (1, 2), (2, 0))


@dataclass(frozen=True)
class VisserSettings:
    search_peak_count: int = 20       # lines of the final test and of M20
    min_required_peaks: int = 10
    max_input_peaks: int = 40         # lines used for R, D and the review
    max_candidates: int = 4           # the paper prints the four best lattices

    two_theta_tolerance_deg: float = 0.03   # lines without their own tolerance
    q_absolute_tolerance: float = 2.0e-5
    q_relative_tolerance: float = 2.0e-3

    zone_first_lines: int = 3         # Q′ from these lines
    zone_second_lines: int = 6        # Q″ from these lines
    zone_index_max: int = 2           # m, n ≤ 2 (no gain beyond, Visser 1969)
    zone_min_count: int = 4           # occurrences of R defining a zone
    zone_values_per_pair: int = 4
    zone_limit_fraction: float = 0.8  # zones evaluated up to 0.8 Q_max
    best_zones: int = 6
    d_min_count: int = 4
    d_relative_count: float = 0.5
    d_values: int = 4

    min_cell_length: float = 2.0      # plausibility of the primitive reduced cell
    max_cell_length: float = 50.0

    def validate(self) -> None:
        if self.min_required_peaks < 6:
            raise ValueError("min_required_peaks must be at least 6")
        if self.search_peak_count < self.min_required_peaks:
            raise ValueError("search_peak_count must be >= min_required_peaks")
        if self.max_input_peaks < self.search_peak_count:
            raise ValueError("max_input_peaks must be >= search_peak_count")
        if self.max_candidates < 1 or self.best_zones < 1:
            raise ValueError("candidate and zone counts must be positive")
        if not 1 <= self.zone_first_lines <= self.zone_second_lines:
            raise ValueError("invalid zone line counts")
        if self.zone_index_max < 1 or self.zone_min_count < 2 or self.d_min_count < 2:
            raise ValueError("invalid zone or D settings")
        if not 0 < self.zone_limit_fraction <= 1 or not 0 < self.d_relative_count <= 1:
            raise ValueError("fractions must lie in (0, 1]")
        if self.two_theta_tolerance_deg <= 0 or self.q_absolute_tolerance <= 0 \
                or self.q_relative_tolerance <= 0:
            raise ValueError("Tolerances must be positive")
        if self.min_cell_length <= 0 or self.max_cell_length <= self.min_cell_length:
            raise ValueError("Invalid cell-length limits")


@dataclass(frozen=True)
class VisserCandidate:
    rank: int
    cell: UnitCell                    # conventional cell (centring below)
    reciprocal_metric: tuple[tuple[float, float, float], ...]
    indexed_lines: tuple[IndexedLine, ...]
    unindexed_lines: tuple[UnindexedLine, ...]
    indexed_search_lines: int
    indexed_total_lines: int
    mean_abs_delta_q: float
    rms_normalized_residual: float
    m20: float | None
    n20: int | None
    q20: float | None
    merit_lines: int | None = None
    f20: float | None = None
    crystal_system: str = "triclinic"
    centring: str = "P"

    @property
    def volume(self) -> float:
        return self.cell.volume


@dataclass(frozen=True)
class VisserDiagnostics:
    input_line_count: int
    retained_line_count: int
    search_line_count: int
    zones_found: int
    zones: tuple[dict, ...]           # the evaluated zones, best first
    combinations: int
    lattices: int
    distinct_lattices: int
    deviations: tuple[str, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class VisserResult:
    method_id: str
    method_name: str
    publication: Publication
    m20_publication: Publication
    input_kind: InputKind
    wavelength: float | None
    candidates: tuple[VisserCandidate, ...]
    diagnostics: VisserDiagnostics

    @property
    def best(self) -> VisserCandidate | None:
        return self.candidates[0] if self.candidates else None


@dataclass
class Zone:
    A: float                          # Q(h, k) = h²A + k²B + hkF, reduced 0 ≤ F ≤ A ≤ B
    B: float
    F: float
    lines: tuple[int, int]
    count: int
    quality: float = 0.0              # log10(1/C)
    fitted: int = 0                   # No
    calculated: int = 0               # Nc
    tests: tuple[str, ...] = ()


@dataclass
class _Lattice:
    g: np.ndarray                     # reciprocal metric
    fixed: frozenset = frozenset()    # angle-factor positions fixed at zero
    source: str = ""
    centring: str = "P"
    system: str = "triclinic"
    base: np.ndarray | None = None    # primitive lattice before the symmetry tests
    review: dict = field(default_factory=dict)


def _reduce_net(A, B, F):
    """Two-dimensional reduction: 0 ≤ F ≤ A ≤ B (F = 2a·b)."""
    for _ in range(100):
        if A > B:
            A, B = B, A
        if abs(F) <= A * (1 + 1e-12):
            break
        n = round(F / (2 * A))
        B, F = B - n * F + n * n * A, F - 2 * n * A
    return A, B, abs(F)


def _net_points(A, B, F, q_limit, primitive_only=False):
    det = A * B - F * F / 4
    if det <= 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    hmax = int(math.sqrt(q_limit * B / det)) + 1
    kmax = int(math.sqrt(q_limit * A / det)) + 1
    h, k = np.meshgrid(np.arange(0, hmax + 1), np.arange(-kmax, kmax + 1), indexing="ij")
    h, k = h.ravel(), k.ravel()
    half = (h > 0) | ((h == 0) & (k > 0))
    h, k = h[half], k[half]
    if primitive_only:
        keep = np.gcd(h, k) == 1
        h, k = h[keep], k[keep]
    q = h * h * A + k * k * B + h * k * F
    keep = q <= q_limit
    return h[keep], k[keep], q[keep]


def _clusters(values, tols, min_count, limit, relative=0.0):
    """Groups of values equal within their tolerances, most populated first."""
    values, tols = np.asarray(values, float), np.asarray(tols, float)
    alive = np.ones(values.size, dtype=bool)
    found = []
    while len(found) < limit and alive.any():
        best = None
        for k in np.flatnonzero(alive):
            members = alive & (np.abs(values - values[k]) <= np.maximum(tols, tols[k]))
            count = int(members.sum())
            if best is None or count > best[0]:
                best = (count, members)
        count, members = best
        if count < min_count or (found and count < relative * found[0][1]):
            break
        weight = 1.0 / tols[members] ** 2
        found.append((float(np.sum(weight * values[members]) / weight.sum()), count))
        alive &= ~members
    return found


def _calculated(q, hkl) -> CalculatedLines:
    order = np.argsort(q, kind="stable")
    q, hkl = np.asarray(q)[order], np.asarray(hkl)[order]
    new = np.ones(q.size, dtype=bool)
    new[1:] = np.diff(q) > 1e-9 * q[1:]
    starts = np.flatnonzero(new)
    return CalculatedLines(q[starts], starts, hkl)


class VisserIndexer:
    METHOD_ID: ClassVar[str] = METHOD_ID
    METHOD_NAME: ClassVar[str] = METHOD_NAME
    METHOD_DESCRIPTION: ClassVar[str] = METHOD_DESCRIPTION
    PUBLICATION: ClassVar[Publication] = VISSER_PUBLICATION
    M20_PUBLICATION: ClassVar[Publication] = DE_WOLFF_PUBLICATION
    REFERENCE_DOI: ClassVar[str] = REFERENCE_DOI
    REFERENCE_URL: ClassVar[str] = REFERENCE_URL
    REFERENCE_CITATION: ClassVar[str] = REFERENCE_CITATION
    REFERENCE_BIBTEX: ClassVar[str] = REFERENCE_BIBTEX

    def __init__(self, settings: VisserSettings | None = None, *, cancel_check=None, progress=None):
        self.settings = settings or VisserSettings()
        self.settings.validate()
        self._cancel_check = cancel_check or (lambda: None)
        self._progress = progress or (lambda info: None)

    # ------------------------------------------------------------------ input

    def _prepare(self, peaks, input_kind, wavelength) -> ObservedLines:
        s = self.settings
        return prepare_lines(peaks, input_kind, wavelength, two_theta_tolerance=s.two_theta_tolerance_deg,
                             q_absolute=s.q_absolute_tolerance, q_relative=s.q_relative_tolerance)

    def index(self, peaks: Sequence[VisserPeak], *, input_kind: InputKind = "two_theta",
              wavelength: float | None = None) -> VisserResult:
        s = self.settings
        if input_kind not in ("two_theta", "d", "q"):
            raise ValueError("input_kind must be 'two_theta', 'd', or 'q'")
        if input_kind == "two_theta" and (wavelength is None or not math.isfinite(wavelength)
                                          or wavelength <= 0):
            raise ValueError("A positive wavelength is required for two_theta input")
        lines = self._prepare(peaks, input_kind, wavelength)
        if lines.count < s.min_required_peaks:
            raise ValueError(f"Visser indexing needs at least {s.min_required_peaks} valid lines; "
                             f"received {lines.count}")
        warnings = []
        input_count = lines.count
        lines = lines.head(s.max_input_peaks)
        if input_count > lines.count:
            warnings.append(f"Only the first {lines.count} lines are used.")
        search = lines.head(min(s.search_peak_count, lines.count))
        if search.count < 20:
            warnings.append(f"Only {search.count} lines for the final test; M(N) uses them.")
        self._q, self._tol = lines.q0, lines.tol0
        # Relative length tolerance for metric symmetry: Q tolerance / Q (twice the
        # relative length error of one line, as cell lengths come from several).
        self._relative = float(np.median(lines.tol0 / lines.q0))

        self._progress(dict(stage="zones", method="visser"))
        zones = self._find_zones()
        best = zones[:s.best_zones]
        self._progress(dict(stage="combinations", method="visser", zones=len(best)))
        lattices, combinations = self._combine(best)
        self._progress(dict(stage="final", method="visser", lattices=len(lattices)))
        tested = []
        with stage("visser.test_lattices"):
            for lattice in lattices:
                self._cancel_check()
                reduced = self._reduce(lattice)
                if reduced is None:
                    continue
                tested.extend(self._final_test(reduced, search, lines))
        distinct = self._distinct(tested)
        distinct.sort(key=lambda x: _rank_key(x, search.count, lines.q0, lines.tol0))
        distinct = _prefer_symmetry(distinct, lines.q0, lines.tol0)
        candidates = tuple(self._candidate(rank + 1, lattice, lines, search.count)
                           for rank, lattice in enumerate(distinct[:s.max_candidates]))
        diagnostics = VisserDiagnostics(
            input_line_count=input_count, retained_line_count=lines.count,
            search_line_count=search.count, zones_found=len(zones),
            zones=tuple(dict(A=z.A, B=z.B, F=z.F, quality_log10=z.quality, fitted=z.fitted,
                             calculated=z.calculated, lines=z.lines, occurrences=z.count,
                             tests=z.tests) for z in zones[:12]),
            combinations=combinations, lattices=len(lattices), distinct_lattices=len(distinct),
            deviations=DEVIATIONS, warnings=tuple(warnings))
        return VisserResult(METHOD_ID, METHOD_NAME, VISSER_PUBLICATION, DE_WOLFF_PUBLICATION,
                            input_kind, wavelength, candidates, diagnostics)

    def _tol_at(self, q):
        return np.interp(q, self._q, self._tol)

    # ------------------------------------------------------------ 1–2. zones

    @timed_stage("visser.find_zones")
    def _find_zones(self) -> list[Zone]:
        s = self.settings
        q, tol = self._q, self._tol
        raw = []
        for i in range(min(s.zone_first_lines, q.size)):
            for j in range(i, min(s.zone_second_lines, q.size)):
                self._cancel_check()
                values, tols = [], []
                for m in range(1, s.zone_index_max + 1):
                    for n in range(1, s.zone_index_max + 1):
                        if i == j and m > n:
                            continue          # Q′ = Q″: (m, n) and (n, m) are the same point
                        r = np.abs(q - m * m * q[i] - n * n * q[j]) / (m * n)
                        rt = (tol + m * m * tol[i] + n * n * tol[j]) / (m * n)
                        ok = r < 2 * math.sqrt(q[i] * q[j]) - rt
                        values.extend(r[ok]); tols.extend(rt[ok])
                kept = 0
                for value, count in _clusters(values, tols, 2, 4 * s.zone_values_per_pair):
                    # At least four occurrences (the paper's threshold), or
                    # all the points this zone can place in the observed range.
                    if count < min(s.zone_min_count, self._possible(q[i], q[j], value, i == j)):
                        continue
                    raw.append(Zone(*_reduce_net(q[i], q[j], value), lines=(i, j), count=count))
                    kept += 1
                    if kept == s.zone_values_per_pair:
                        break
        zones = []
        for zone in raw:
            self._cancel_check()
            self._evaluate(zone)
            if not any(self._same_zone(zone, other) for other in zones):
                zones.append(zone)
            else:
                twin = next(other for other in zones if self._same_zone(zone, other))
                if zone.quality > twin.quality:
                    zones[zones.index(twin)] = zone
        zones.sort(key=lambda z: -z.quality)
        return zones

    def _possible(self, q1, q2, r, same) -> int:
        """Number of points m, n ≤ zone_index_max (both signs of R) inside the line list."""
        top = float(self._q[-1] + self._tol[-1])
        signs = (1,) if abs(r) <= self._tol_at(q1) + self._tol_at(q2) else (1, -1)
        count = 0
        for m in range(1, self.settings.zone_index_max + 1):
            for n in range(1, self.settings.zone_index_max + 1):
                if same and m > n:
                    continue
                count += sum(1 for sign in signs if m * m * q1 + n * n * q2 + sign * m * n * r <= top)
        return count

    def _same_zone(self, a: Zone, b: Zone) -> bool:
        return (abs(a.A - b.A) <= self._tol_at(a.A) and abs(a.B - b.B) <= self._tol_at(a.B)
                and abs(a.F - b.F) <= self._tol_at(a.A) + self._tol_at(a.B))

    def _quality(self, A, B, F):
        """log10 of 1/C, the reciprocal probability of a chance fit, with No and Nc."""
        q, tol = self._q, self._tol
        limit = self.settings.zone_limit_fraction * float(q[-1])
        _h, _k, calc = _net_points(A, B, F, limit, primitive_only=True)
        calc = np.unique(np.round(calc, 12))
        inside = q <= limit
        if calc.size == 0 or not inside.any():
            return -math.inf, 0, 0
        p = min(float(np.sum(2 * tol[inside])) / limit, 0.999)
        pos = np.clip(np.searchsorted(q, calc), 1, q.size - 1)
        fits = ((np.abs(q[pos] - calc) <= tol[pos]) | (np.abs(q[pos - 1] - calc) <= tol[pos - 1]))
        n_calc, n_obs = int(calc.size) - 3, int(fits.sum()) - 3
        if n_obs <= 0 or n_calc <= 0:
            return 0.0, int(fits.sum()), int(calc.size)
        n_obs = min(n_obs, n_calc)
        # Probability of at least No chance fits among Nc points. The paper
        # writes the single binomial term for No; for No above the chance
        # expectation the two agree, below it the single term would also be
        # small and rate a zone that fits worse than chance as a good one.
        log_c = float(binom.logsf(n_obs - 1, n_calc, p))
        return -log_c / math.log(10), int(fits.sum()), int(calc.size)

    def _evaluate(self, zone: Zone) -> None:
        """Halving and centring tests, quality, one round of least squares."""
        current = (zone.A, zone.B, zone.F)
        best = self._quality(*current)
        tests = []
        for _ in range(3):
            A, B, F = current
            options = {"a*/2": (A / 4, B, F / 2), "b*/2": (A, B / 4, F / 2),
                       "centred": ((A + B + F) / 4, (A + B - F) / 4, (A - B) / 2),
                       "decentred": (A + B + F, A + B - F, 2 * (A - B))}
            scored = []
            for name, net in options.items():
                net = _reduce_net(*net)
                scored.append((self._quality(*net), name, net))
            (quality, name, net) = max(scored, key=lambda item: item[0][0])
            if quality[0] <= best[0]:
                break
            current, best = net, quality
            tests.append(name)
        zone.A, zone.B, zone.F = current
        zone.quality, zone.fitted, zone.calculated = best
        zone.tests = tuple(tests)
        refined = self._refine_zone(*current)
        if refined is not None:
            zone.A, zone.B, zone.F = _reduce_net(*refined)

    def _refine_zone(self, A, B, F):
        q, tol = self._q, self._tol
        limit = self.settings.zone_limit_fraction * float(q[-1])
        h, k, calc = _net_points(A, B, F, limit)
        if calc.size < 3:
            return None
        lines = _calculated(calc, np.column_stack([h, k, np.zeros_like(h)]))
        inside = q <= limit
        match = match_lines(q[inside], tol[inside], lines)
        if len(match) < 4:
            return None
        rows, obs, weight = [], [], []
        for i, j in match.items():
            hh, kk, _ = lines.group(j)[0]
            rows.append((hh * hh, kk * kk, hh * kk)); obs.append(q[i]); weight.append(1 / tol[i])
        rows, obs, weight = np.array(rows, float), np.array(obs), np.array(weight)
        if np.linalg.matrix_rank(rows * weight[:, None]) < 3:
            return None
        A2, B2, F2 = np.linalg.lstsq(rows * weight[:, None], obs * weight, rcond=None)[0]
        return (A2, B2, F2) if A2 > 0 and B2 > 0 and A2 * B2 - F2 * F2 / 4 > 0 else None

    # ------------------------------------------------------ 3. combinations

    @timed_stage("visser.combine_zones")
    def _combine(self, zones: list[Zone]):
        lattices, combinations = [], 0
        for i, first in enumerate(zones):
            for second in zones[i:]:
                self._cancel_check()
                for p1 in LOW_POINTS:
                    for p2 in LOW_POINTS:
                        q1, q2 = _net_q(first, p1), _net_q(second, p2)
                        if abs(q1 - q2) > 2 * self._tol_at(0.5 * (q1 + q2)):
                            continue
                        combinations += 1
                        B, F = _complete(first, p1)
                        C, E = _complete(second, p2)
                        A = 0.5 * (q1 + q2)
                        for D in self._d_values(A, B, C, E, F):
                            g = np.array([[A, F / 2, E / 2], [F / 2, B, D / 2], [E / 2, D / 2, C]])
                            if np.linalg.eigvalsh(g)[0] > 0:
                                lattices.append(_Lattice(g, source=f"zones {zones.index(first) + 1}+"
                                                                    f"{zones.index(second) + 1}"))
        return lattices, combinations

    def _d_values(self, A, B, C, E, F):
        s = self.settings
        q, tol = self._q, self._tol
        values, tols = [], []
        bound = 2 * math.sqrt(B * C)
        for h in range(-2, 3):
            for k in (-2, -1, 1, 2):
                for l in (1, 2):
                    d = (q - h * h * A - k * k * B - l * l * C - h * l * E - h * k * F) / (k * l)
                    ok = np.abs(d) < bound
                    values.extend(d[ok]); tols.extend(tol[ok] / abs(k * l))
        found = _clusters(values, tols, s.d_min_count, s.d_values, relative=s.d_relative_count)
        return [value for value, _count in found]

    # ------------------------------------------------------------ 4. reduction

    def _reduce(self, lattice: _Lattice) -> _Lattice | None:
        g = lattice.g
        basis = _shortest_basis(g)
        if basis is None:
            return None
        g = basis @ g @ basis.T
        base = g.copy()
        fixed = set()
        for _ in range(3):                       # at most a face-centred cell
            changed = False
            for i, j in CYCLIC_PAIRS:
                qi, qj, f = g[i, i], g[j, j], 2 * g[i, j]
                ti, tj = 2 * self._tol_at(qi), 2 * self._tol_at(qj)
                if abs(f) <= ti + tj:
                    continue
                sign = math.copysign(1.0, f)
                m = np.eye(3)
                if abs(qi - qj) <= max(ti, tj):            # (a) equal axes, oblique
                    m[i] = 0; m[j] = 0
                    m[i, i], m[i, j] = 0.5, -0.5 * sign
                    m[j, i], m[j, j] = 0.5, 0.5 * sign
                elif abs(abs(f) - qi) <= ti:               # (b) F = A
                    m[i] = 0; m[j] = 0
                    m[i, i] = 0.5
                    m[j, i], m[j, j] = -0.5 * sign, 1.0
                elif abs(abs(f) - qj) <= tj:               # (b) F = B
                    m[i] = 0; m[j] = 0
                    m[j, j] = 0.5
                    m[i, i], m[i, j] = 1.0, -0.5 * sign
                else:
                    continue
                g = m @ g @ m.T
                g[i, j] = g[j, i] = 0.0
                fixed.add((min(i, j), max(i, j)))
                changed = True
                break
            if not changed:
                break
        # Angle factors already zero within their tolerance stay zero.
        for i, j in ANGLE_FACTORS:
            if abs(2 * g[i, j]) <= self._tol_at(g[i, i]) + self._tol_at(g[j, j]):
                g[i, j] = g[j, i] = 0.0
                fixed.add((i, j))
        if np.linalg.eigvalsh(g)[0] <= 0:
            return None
        # A conventional cell may be up to four times the primitive one.
        if np.sqrt(np.max(np.diag(np.linalg.inv(g)))) > 4 * self.settings.max_cell_length:
            return None
        return _Lattice(g, frozenset(fixed), lattice.source, base=base)

    # ------------------------------------------------------------ 5. final test

    def _final_test(self, lattice: _Lattice, search: ObservedLines, lines: ObservedLines) -> list[_Lattice]:
        """Index the first lines with refinement and the Bravais test (twice)."""
        q, tol = search.q0, search.tol0
        top = float(q[-1] + 2 * tol[-1])
        g, centring = lattice.g, "P"
        for _round in range(2):                 # "This procedure is repeated once"
            calc = lattice_lines(g, top).restricted(CENTRING_CONDITIONS[centring])
            g = _refine_metric(g, lattice.fixed, q, tol, calc, match_lines(q, tol, calc))
            if g is None:
                return []
            centring = self._bravais(g, q, tol)
        # The lattice is the primitive lattice of the centred cell. When the
        # lines also allow the cell itself (always), both lattices are kept:
        # positions alone may not decide (a cubic P cell whose lines all allow
        # C-centring is also a tetragonal lattice of half its volume).
        variants = [primitive_reciprocal(g, centring)]
        if centring != "P":
            variants.append(g)
        # The lattice as combined, before the symmetry tests: the paper's
        # reduction handles symmetry above twofold poorly (a face-centred
        # cubic lattice can end up described by a singular orthorhombic one).
        if lattice.base is not None:
            variants.append(lattice.base)
        results = [self._finish(variant, lattice.source, search, lines) for variant in variants]
        return [r for r in results if r is not None]

    def _finish(self, primitive, source, search: ObservedLines, lines: ObservedLines):
        """Describe the lattice by its standard conventional cell, refine it
        with the constraints of its crystal system, review all lines."""
        q, tol = search.q0, search.tol0
        top = float(q[-1] + 2 * tol[-1])
        try:
            g, centring, system = conventional_cell(primitive, 3 * self._relative)
            if centring not in CENTRING_CONDITIONS:
                return None
            for _ in range(3):
                calc = lattice_lines(g, top).restricted(CENTRING_CONDITIONS[centring])
                refined = _refine_system(system, g, q, tol, calc, match_lines(q, tol, calc))
                if refined is None:
                    return None
                if np.allclose(refined, g, rtol=1e-10, atol=0):
                    break
                g = refined
            reduced = reduced_direct(primitive_reciprocal(g, centring))
        except (np.linalg.LinAlgError, SpglibError, ReflectionLimitError):
            return None
        except IndexingError as error:
            if error.code != "reduction_failed":
                raise
            return None
        edges = np.sqrt(np.diag(reduced))
        s = self.settings
        if edges.min() < s.min_cell_length * 0.98 or edges.max() > s.max_cell_length * 1.02:
            return None
        result = _Lattice(g, frozenset(), source, centring, system)
        result.review = self._review(g, centring, lines, search.count)
        result.review["reduced"] = reduced
        return result if result.review["search_indexed"] >= 6 else None

    def _bravais(self, g, q, tol) -> str:
        """The most restrictive centring that every indexable line allows."""
        calc = lattice_lines(g, float(q[-1] + 2 * tol[-1]))
        if len(calc) == 0:
            return "P"
        windows = []
        for value, t in zip(q, tol):
            start = int(np.searchsorted(calc.q, value - t, side="left"))
            stop = int(np.searchsorted(calc.q, value + t, side="right"))
            if stop > start:
                windows.append(np.array([hkl for j in range(start, stop) for hkl in calc.group(j)]))
        if len(windows) < 6:
            return "P"
        for centring in CENTRING_ORDER:
            condition = CENTRING_CONDITIONS[centring]
            if all(condition(hkl).any() for hkl in windows):
                return centring
        return "P"

    def _review(self, g, centring, lines: ObservedLines, search_count: int) -> dict:
        q, tol = lines.q0, lines.tol0
        calc = lattice_lines(g, float(q[-1] + 2 * tol[-1])).restricted(CENTRING_CONDITIONS[centring])
        match = match_lines(q, tol, calc)
        delta_q = {i: float(q[i] - calc.q[j]) for i, j in match.items()}
        delta_tt = None
        if lines.two_theta is not None and lines.wavelength is not None:
            delta_tt = {i: float(lines.two_theta[i] - two_theta(calc.q[j], lines.wavelength))
                        for i, j in match.items()}
        merit = figures_of_merit(q, delta_q, calc.q, first=min(20, search_count),
                                 delta_two_theta=delta_tt)
        return dict(calc=calc, match=match, merit=merit,
                    search_indexed=sum(1 for i in match if i < search_count))

    def _distinct(self, lattices: list[_Lattice]) -> list[_Lattice]:
        ordered = sorted(lattices, key=lambda x: (-x.review["search_indexed"], -_merit(x)))  # best of each lattice
        kept: list[_Lattice] = []
        for lattice in ordered:
            if not any(same_reduced(lattice.review["reduced"], other.review["reduced"])
                       for other in kept):
                kept.append(lattice)
        return kept

    def _candidate(self, rank, lattice: _Lattice, lines: ObservedLines, search_count) -> VisserCandidate:
        review = lattice.review
        g, calc, match, merit = lattice.g, review["calc"], review["match"], review["merit"]
        q, tol = lines.q0, lines.tol0
        indexed, unindexed = [], []
        for i in range(lines.count):
            original = int(lines.index[i])
            observed_tt = None if lines.two_theta is None else float(lines.two_theta[i])
            if i not in match:
                unindexed.append(UnindexedLine(original, float(lines.position[i]), 1 / math.sqrt(q[i]),
                                               float(q[i]), lines.intensity[i], lines.label[i]))
                continue
            j = match[i]
            h, k, l = calc.group(j)[0]
            q_calc = float(calc.q[j])
            calc_tt = None if lines.wavelength is None else float(two_theta(q_calc, lines.wavelength))
            if calc_tt is not None and not math.isfinite(calc_tt):
                calc_tt = None
            indexed.append(IndexedLine(
                observed_index=original, observed_position=float(lines.position[i]),
                observed_d=1 / math.sqrt(q[i]), observed_q=float(q[i]), h=h, k=k, l=l,
                calculated_d=1 / math.sqrt(q_calc), calculated_q=q_calc,
                delta_q=float(q[i] - q_calc), normalized_residual=abs(q[i] - q_calc) / tol[i],
                intensity=lines.intensity[i], label=lines.label[i], equivalent_hkls=calc.group(j),
                observed_two_theta=observed_tt, calculated_two_theta=calc_tt,
                delta_two_theta=None if observed_tt is None or calc_tt is None else observed_tt - calc_tt))
        cell = cell_from_metric(np.linalg.inv(g))
        residuals = [line.normalized_residual for line in indexed]
        return VisserCandidate(
            rank=rank, cell=cell, reciprocal_metric=tuple(tuple(float(v) for v in row) for row in g),
            indexed_lines=tuple(indexed), unindexed_lines=tuple(unindexed),
            indexed_search_lines=review["search_indexed"], indexed_total_lines=len(indexed),
            mean_abs_delta_q=float(np.mean([abs(l.delta_q) for l in indexed])) if indexed else math.inf,
            rms_normalized_residual=float(math.sqrt(np.mean(np.square(residuals)))) if residuals else math.inf,
            m20=None if merit is None else merit.m, n20=None if merit is None else merit.n_calc,
            q20=None if merit is None else merit.q_n, merit_lines=None if merit is None else merit.lines,
            f20=None if merit is None else merit.f,
            crystal_system=lattice.system, centring=lattice.centring)


SYSTEM_RANK = ("cubic", "hexagonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic")


def _prefer_symmetry(lattices: list[_Lattice], q, tol) -> list[_Lattice]:
    """Cells that predict the same powder lines (lattice metric singularities,
    e.g. a cubic lattice and a tetragonal one of half its volume) cannot be
    told apart by positions: such a group is listed in decreasing symmetry
    at the place of its best member."""
    items = list(lattices)
    i = 0
    while i < len(items):
        rank = SYSTEM_RANK.index(items[i].system)
        best = None
        for j in range(i + 1, len(items)):
            other = SYSTEM_RANK.index(items[j].system)
            if other < rank and _same_lines(items[i], items[j], q, tol):
                best, rank = j, other
        if best is None:
            i += 1
        else:
            items.insert(i, items.pop(best))
    return items


def _same_lines(a: _Lattice, b: _Lattice, q, tol) -> bool:
    merit = a.review["merit"]
    top = merit.q_n if merit is not None else float(q[min(19, q.size - 1)])
    return same_powder_pattern(a.review["calc"].q, b.review["calc"].q, q, tol, top)


def _rank_key(lattice: _Lattice, search_count: int, q, tol):
    """De Wolff (1968): an indexing of the first 20 lines with at most two of
    them unindexed is judged by M20. Such cells come first, the others after.
    To compare cells that leave different numbers of lines unindexed, the
    ranking figure counts each unindexed line among the first 20 with the
    largest accepted discrepancy (its tolerance); the reported M(N) is de
    Wolff's, over the indexed lines."""
    first = min(20, search_count)
    unindexed = first - lattice.review["search_indexed"]
    review = lattice.review
    calc_q = review["calc"].q
    match = review["match"]
    errors = [abs(q[i] - calc_q[match[i]]) if i in match else tol[i] for i in range(first)]
    n_calc = int(np.count_nonzero(calc_q <= q[first - 1] * (1 + 1e-9)))
    mean = float(np.mean(errors))
    figure = q[first - 1] / (2 * mean * n_calc) if mean > 0 and n_calc else math.inf
    return (unindexed > 2, unindexed if unindexed > 2 else 0, -figure)


def _merit(lattice: _Lattice) -> float:
    merit = lattice.review.get("merit")
    return -math.inf if merit is None or merit.m is None else merit.m


def _net_q(zone: Zone, point) -> float:
    h, k = point
    return h * h * zone.A + k * k * zone.B + h * k * zone.F


def _complete(zone: Zone, point):
    """Second axis of the zone with ``point`` as first: the shortest vector
    completing a basis; returns its Q and the angle factor (≥ 0)."""
    h, k = point
    g = np.array([[zone.A, zone.F / 2], [zone.F / 2, zone.B]])
    p = np.array([h, k], float)
    # h·s − k·r = 1 with (r, s) the second basis vector.
    for r, s in itertools.product(range(-2, 3), repeat=2):
        if h * s - k * r == 1:
            w = np.array([r, s], float)
            break
    n = round(-(w @ g @ p) / (p @ g @ p))
    w = w + n * p
    factor = 2 * float(w @ g @ p)
    return float(w @ g @ w), abs(factor)


def _shortest_basis(g) -> np.ndarray | None:
    """Shortest non-coplanar translations (forming a basis) of a reciprocal lattice."""
    vectors = np.array([v for v in itertools.product(range(-4, 5), repeat=3)
                        if any(v) and next(x for x in v if x) > 0], dtype=float)
    q = np.einsum("ni,ij,nj->n", vectors, g, vectors)
    order = np.argsort(q)
    chosen = []
    for index in order:
        v = vectors[index]
        if not chosen:
            chosen.append(v)
        elif len(chosen) == 1:
            cross = np.cross(chosen[0], v)
            if np.any(cross) and math.gcd(*map(int, np.abs(cross))) == 1:
                chosen.append(v)
        elif round(abs(np.linalg.det(np.array([*chosen, v])))) == 1:
            chosen.append(v)
            return np.array(chosen)
    return None


def _refine_system(system, g, q, tol, calc: CalculatedLines, match) -> np.ndarray | None:
    """Weighted least squares of a standard conventional cell with the metric
    constraints of its crystal system (Q linear in reciprocal parameters)."""
    from . import dichotomy as D
    if len(match) < max(D.DIMENSIONS[system] + 1, 4):
        return None
    rows, obs, weight = [], [], []
    for i, j in match.items():
        rows.append(D.coefficients(system, *calc.group(j)[0])); obs.append(q[i]); weight.append(1 / tol[i])
    rows, obs, weight = np.array(rows), np.array(obs), np.array(weight)
    if np.linalg.matrix_rank(rows * weight[:, None]) < rows.shape[1]:
        return None
    p = np.linalg.lstsq(rows * weight[:, None], obs * weight, rcond=None)[0]
    new = D.metric(system, p)
    return new if np.linalg.eigvalsh(new)[0] > 0 else None


def _refine_metric(g, fixed, q, tol, calc: CalculatedLines, match) -> np.ndarray | None:
    """Weighted least squares of the six constants; fixed angle factors stay zero."""
    if len(match) < 6:
        return None
    columns = [("d", 0, 0), ("d", 1, 1), ("d", 2, 2)] + [("o", i, j) for i, j in ANGLE_FACTORS
                                                         if (i, j) not in fixed]
    rows, obs, weight = [], [], []
    for i, j in match.items():
        h = np.array(calc.group(j)[0], float)
        rows.append([h[a] * h[b] * (1 if kind == "d" else 2) for kind, a, b in columns])
        obs.append(q[i]); weight.append(1 / tol[i])
    rows, obs, weight = np.array(rows), np.array(obs), np.array(weight)
    if np.linalg.matrix_rank(rows * weight[:, None]) < len(columns):
        return g
    values = np.linalg.lstsq(rows * weight[:, None], obs * weight, rcond=None)[0]
    new = np.zeros((3, 3))
    for (kind, a, b), value in zip(columns, values):
        new[a, b] = new[b, a] = value
    try:
        if np.linalg.eigvalsh(new)[0] <= 0:
            return None
    except np.linalg.LinAlgError:
        return None
    return new


def index_visser(positions: Sequence[float], *, wavelength: float | None = None,
                 input_kind: InputKind = "two_theta", intensities=None, uncertainties=None,
                 labels=None, settings: VisserSettings | None = None) -> VisserResult:
    """Convenience function for array-like peak lists (2θ in degrees, d in Å, Q = 1/d²)."""
    count = len(positions)
    for optional, name in ((intensities, "intensities"), (uncertainties, "uncertainties"),
                           (labels, "labels")):
        if optional is not None and len(optional) != count:
            raise ValueError(f"{name} must have the same length as positions")
    peaks = [VisserPeak(float(value),
                        None if intensities is None else float(intensities[i]),
                        None if uncertainties is None else float(uncertainties[i]),
                        None if labels is None else labels[i])
             for i, value in enumerate(positions)]
    return VisserIndexer(settings).index(peaks, input_kind=input_kind, wavelength=wavelength)
