"""Boultif–Louër successive-dichotomy powder indexing.

Independent implementation from Boultif & Louër (1991, 2004); it does not
execute, wrap, translate or depend on the authors' program (DICVOL) or its
source code. Louër & Louër (1972) is cited as the origin of the successive
dichotomy method; it was not used as a source for this code.

* Boultif & Louër (1991): extension to monoclinic and triclinic lattices,
  triclinic search in reciprocal-metric (Q) space, hypotheses for the
  indices of the first two lines, rejection of a domain when two successive
  lines could only take the same reflection.
* Boultif & Louër (2004): tolerance for spurious lines, a-priori
  zero-shift estimate (reflection pairs, Dong et al. 1999), least-squares
  zero-shift refinement, review of all input lines from the solution found
  with the first (usually 20) lines, reduced-cell analysis of equivalent
  solutions, volume shells of 400 Å³, search from cubic to triclinic with
  the volume limit of lower symmetries replaced by the volume of a solution
  found in higher symmetry, |h|+|k|+|l| < 6 for the first five lines and
  < 9 for the others, defaults 25 Å / 2500 Å³ / β ≤ 130° / 0.03° 2θ.

Deviations, kept deliberately and reported in the diagnostics:

* Q-space parameters are used for every system (exact interval bounds);
  the papers use direct lengths and angle above triclinic.
* Monoclinic cells are searched in the reduced setting of the ac net,
  |2 a·c| <= a² (so β <= 120°), which every monoclinic lattice has; this
  removes repeated descriptions of one lattice, not lattices.
* Triclinic volume shells are scanned upwards from the smallest volume; the
  1991 paper searches first within ±30 % of the Smith (1977) estimate, which
  can return a supercell first.
* Lower symmetries are searched below, not up to, the volume of a credible
  higher-symmetry solution: the same volume only re-describes that lattice.
* By default the search of a system stops after the first volume shell that
  gives a credible solution (M >= ``min_merit``); the 2004 paper explores
  each system up to the volume limit. ``full_volume_scan`` restores that.
* A domain is finished when each line has one candidate reflection (or its
  narrowest candidate is known within three line errors); least squares on
  that assignment replaces a fixed number of final dichotomy levels.
* A budget of domains per system (and zero correction) bounds the time; when
  it is reached the search is reported incomplete, with the volume up to
  which it was complete.

Each system and zero hypothesis records whether its planned volume range was
searched completely, stopped after a credible solution, or stopped by the
domain budget; the overall status is the least complete of these. Only a
completed plan covers the volume range; in the other cases cells outside the
covered volumes were not examined.

Domains are also shrunk by constraint propagation (a line that only one
reflection can index must be indexed by it), which removes only parameter
values without a solution.

The search part lives in :mod:`dichotomy`; this module prepares lines,
refines cells, reviews all lines, computes figures of merit and ranks.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal, Sequence
import math

import numpy as np
from spglib import SpglibError

from ..services.timings import stage, timed_stage
from . import dichotomy as D
from .lattice import (ObservedLines, dq_dtwo_theta, figures_of_merit, lattice_lines,
                      match_lines, prepare_lines, reduced_direct, same_powder_pattern, same_reduced,
                      two_theta)
from .models import IndexingCancelled, IndexingError, IndexedLine, Peak as BoultifLouerPeak, Publication
from .models import UnindexedLine, UnitCell
from .reduction import cell_from_metric, reduce_metric
from .zero_shift import ZeroShiftEstimate, estimate_zero_shift


METHOD_ID = "boultif_louer"
METHOD_NAME = "Boultif-Louër"
METHOD_DESCRIPTION = "Boultif-Louër successive dichotomy indexing"

REFERENCE_AUTHOR = "A. Boultif; D. Louër"
REFERENCE_TITLE = "Powder pattern indexing with the dichotomy method"
REFERENCE_JOURNAL = "Journal of Applied Crystallography"
REFERENCE_YEAR = 2004
REFERENCE_VOLUME = 37
REFERENCE_PAGES = "724-731"
REFERENCE_DOI = "10.1107/S0021889804014876"
REFERENCE_URL = f"https://doi.org/{REFERENCE_DOI}"
REFERENCE_CITATION = (
    f"A. Boultif and D. Louër, \"{REFERENCE_TITLE}\", "
    f"{REFERENCE_JOURNAL} {REFERENCE_VOLUME} ({REFERENCE_YEAR}) "
    f"{REFERENCE_PAGES}. DOI: {REFERENCE_DOI}"
)
REFERENCE_BIBTEX = """@article{BoultifLouer2004,
  author  = {Boultif, A. and Lou{\\\"e}r, D.},
  title   = {Powder pattern indexing with the dichotomy method},
  journal = {Journal of Applied Crystallography},
  year    = {2004},
  volume  = {37},
  pages   = {724--731},
  doi     = {10.1107/S0021889804014876}
}"""

THEORY_REFERENCE_DOI = "10.1107/S0021889891006441"
ORIGIN_REFERENCE_DOI = "10.1107/S0021889872009483"
M20_REFERENCE_DOI = "10.1107/S002188986800508X"
F20_REFERENCE_DOI = "10.1107/S002188987901178X"
ZERO_SHIFT_REFERENCE_DOI = "10.1107/S0021889899007396"

InputKind = Literal["two_theta", "d", "q"]
CrystalSystem = Literal["cubic", "tetragonal", "hexagonal", "orthorhombic", "monoclinic", "triclinic"]
CRYSTAL_SYSTEMS: tuple[CrystalSystem, ...] = D.SYSTEM_ORDER

BOULTIF_LOUER_PUBLICATION = Publication(
    REFERENCE_AUTHOR, REFERENCE_TITLE, REFERENCE_JOURNAL, REFERENCE_YEAR,
    REFERENCE_VOLUME, REFERENCE_PAGES, REFERENCE_DOI)
BOULTIF_LOUER_1991_PUBLICATION = Publication(
    "A. Boultif; D. Louër",
    "Indexing of powder diffraction patterns for low-symmetry lattices by the successive dichotomy method",
    "Journal of Applied Crystallography", 1991, 24, "987-993", THEORY_REFERENCE_DOI)
LOUER_LOUER_1972_PUBLICATION = Publication(
    "D. Louër; M. Louër",
    "Méthode d'essais et erreurs pour l'indexation automatique des diagrammes de poudre",
    "Journal of Applied Crystallography", 1972, 5, "271-275", ORIGIN_REFERENCE_DOI)
DE_WOLFF_PUBLICATION = Publication(
    "P. M. de Wolff", "A simplified criterion for the reliability of a powder pattern indexing",
    "Journal of Applied Crystallography", 1968, 1, "108-113", M20_REFERENCE_DOI)
SMITH_SNYDER_PUBLICATION = Publication(
    "G. S. Smith; R. L. Snyder",
    "F_N: A criterion for rating powder diffraction patterns and evaluating the reliability "
    "of powder-pattern indexing",
    "Journal of Applied Crystallography", 1979, 12, "60-65", F20_REFERENCE_DOI)
ZERO_SHIFT_PUBLICATION = Publication(
    "C. Dong; F. Wu; H. Chen",
    "Correction of zero shift in powder diffraction patterns using the reflection-pair method",
    "Journal of Applied Crystallography", 1999, 32, "850-853", ZERO_SHIFT_REFERENCE_DOI)
METHOD_PUBLICATIONS = (LOUER_LOUER_1972_PUBLICATION, BOULTIF_LOUER_1991_PUBLICATION,
                       BOULTIF_LOUER_PUBLICATION)

MAX_ZERO_SHIFT_DEG = 1.0     # a refined zero beyond this is not a zero error
SAME_VOLUME = 0.01           # relative volume difference treated as the same cell volume


@dataclass(frozen=True)
class BoultifLouerSettings:
    search_peak_count: int = 20          # N lines used for the search
    min_required_peaks: int = 8
    max_input_peaks: int = 80            # lines reviewed after the search
    systems: tuple[CrystalSystem, ...] = CRYSTAL_SYSTEMS
    max_candidates: int = 12

    min_cell_length: float = 2.5
    max_cell_length: float = 25.0
    max_cell_volume: float = 2500.0
    max_beta_deg: float = 130.0          # monoclinic

    # Used for lines without their own error; the UI always fills it in.
    two_theta_tolerance_deg: float = 0.03
    q_absolute_tolerance: float = 2.0e-5
    q_relative_tolerance: float = 2.0e-3

    max_spurious_search_lines: int = 0   # Boultif & Louër 2004: an option, off unless needed
    first_lines: int = 5
    first_lines_max_index_sum: int = 5   # |h|+|k|+|l| < 6
    other_lines_max_index_sum: int = 8   # |h|+|k|+|l| < 9

    volume_shell: float = 400.0
    full_volume_scan: bool = False
    # de Wolff (1968): an indexing with M20 >= 10 and at most two unindexed
    # lines among the first 20 is substantially correct (barring
    # geometrical ambiguities). Used here to stop a system's volume scan
    # and to set the volume limit of lower symmetries.
    min_merit: float = 10.0
    max_domains_per_system: int = 2_000_000   # safety budget, reported when reached

    estimate_zero_shift: bool = False    # reflection pairs (Dong et al. 1999)
    zero_shift_window_deg: float = 0.20
    refine_zero_shift: bool = False      # least squares with the cell

    def validate(self) -> None:
        if self.min_required_peaks < 4:
            raise ValueError("min_required_peaks must be at least 4")
        if self.search_peak_count < self.min_required_peaks:
            raise ValueError("search_peak_count must be >= min_required_peaks")
        if self.max_input_peaks < self.search_peak_count:
            raise ValueError("max_input_peaks must be >= search_peak_count")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        if not self.systems:
            raise ValueError("At least one crystal system must be enabled")
        unknown = set(self.systems) - set(CRYSTAL_SYSTEMS)
        if unknown:
            raise ValueError(f"Unknown crystal system(s): {sorted(unknown)}")
        if self.min_cell_length <= 0 or self.max_cell_length <= self.min_cell_length:
            raise ValueError("Invalid cell-length limits")
        if self.max_cell_volume <= 0:
            raise ValueError("max_cell_volume must be positive")
        if not 90.0 < self.max_beta_deg < 180.0:
            raise ValueError("max_beta_deg must lie between 90 and 180 degrees")
        if self.two_theta_tolerance_deg <= 0 or self.q_absolute_tolerance <= 0 \
                or self.q_relative_tolerance <= 0:
            raise ValueError("Tolerances must be positive")
        if not 0 <= self.max_spurious_search_lines < self.search_peak_count - 3:
            raise ValueError("Invalid number of spurious lines")
        if self.first_lines < 0 or self.first_lines_max_index_sum < 1 \
                or self.other_lines_max_index_sum < self.first_lines_max_index_sum:
            raise ValueError("Invalid hkl constraints")
        if self.volume_shell <= 0:
            raise ValueError("volume_shell must be positive")
        if self.min_merit < 0:
            raise ValueError("min_merit cannot be negative")
        if self.max_domains_per_system < 1000:
            raise ValueError("max_domains_per_system is too small")
        if self.zero_shift_window_deg <= 0:
            raise ValueError("zero_shift_window_deg must be positive")


@dataclass(frozen=True)
class BoultifLouerCandidate:
    rank: int
    crystal_system: CrystalSystem
    cell: UnitCell
    reciprocal_metric: tuple[tuple[float, float, float], ...]
    indexed_lines: tuple[IndexedLine, ...]
    unindexed_lines: tuple[UnindexedLine, ...]
    indexed_search_lines: int
    indexed_total_lines: int
    spurious_search_lines: int
    mean_abs_delta_q: float
    rms_normalized_residual: float
    zero_shift_deg: float
    m20: float | None          # M(N) over the indexed lines among the first 20
    f20: float | None          # F(N)
    n20_possible: int | None   # N_calc up to Q_N
    q20: float | None          # Q_N
    merit_lines: int | None = None   # N
    equivalent_descriptions: int = 0

    @property
    def volume(self) -> float:
        return self.cell.volume


@dataclass(frozen=True)
class ShellDiagnostics:
    volume_low: float
    volume_high: float
    domains: int
    leaves: int
    solutions: int
    incomplete: tuple[str, ...] = ()     # searches stopped by the domain limit


@dataclass(frozen=True)
class SystemDiagnostics:
    crystal_system: CrystalSystem
    zero_shift_deg: float
    volume_limit: float
    shells: tuple[ShellDiagnostics, ...]
    domains: int
    solutions: int
    # "completed": every shell up to volume_limit was searched;
    # "stopped_after_solution": the search stopped after the first shell with
    # a credible solution, larger volumes up to volume_limit were not searched;
    # "domain_limit": the domain budget ran out inside a shell.
    status: str
    complete_up_to_volume: float     # every volume below this was searched
    volume_limit_source: str = "settings"   # or "higher_symmetry_solution"


@dataclass(frozen=True)
class BoultifLouerDiagnostics:
    input_line_count: int
    retained_line_count: int
    search_line_count: int
    systems_searched: tuple[CrystalSystem, ...]
    zero_shifts_tested: tuple[float, ...]
    zero_shift_estimate: dict | None
    system_runs: tuple[SystemDiagnostics, ...]
    # Overall state of the search over all systems and zero hypotheses:
    # "domain_limit" if any run ran out of domains, else
    # "stopped_after_solution" if any run stopped early, else "completed".
    search_status: str
    status_counts: dict
    coverage: tuple[str, ...]
    deviations: tuple[str, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class BoultifLouerResult:
    method_id: str
    method_name: str
    publication: Publication
    theory_publication: Publication
    origin_publication: Publication
    m20_publication: Publication
    f20_publication: Publication
    input_kind: InputKind
    wavelength: float | None
    candidates: tuple[BoultifLouerCandidate, ...]
    diagnostics: BoultifLouerDiagnostics

    @property
    def best(self) -> BoultifLouerCandidate | None:
        return self.candidates[0] if self.candidates else None


DEVIATIONS = (
    "Q-space parameters for all crystal systems",
    "monoclinic cells in the reduced setting of the ac net (beta <= 120 degrees)",
    "triclinic volume shells scanned upwards from the smallest volume",
    "lower symmetries searched below (not up to) the volume of a credible higher-symmetry solution",
    "least squares on the assignment of a resolved domain instead of fixed final levels",
)


_Lines = ObservedLines

RUN_STATUSES = ("completed", "stopped_after_solution", "domain_limit")


def _coverage_text(run: SystemDiagnostics) -> str:
    """One line per system and zero hypothesis: what was searched."""
    head = f"{run.crystal_system} (zero correction {run.zero_shift_deg:+.3f}°): "
    limit = f"{run.volume_limit:.0f} Å^3" + (
        " (below a credible higher-symmetry solution)"
        if run.volume_limit_source == "higher_symmetry_solution" else "")
    if not run.shells:
        return head + f"no cell of this system fits below {limit}"
    if run.status == "completed":
        return head + f"searched up to {limit}"
    if run.status == "stopped_after_solution":
        return head + (f"stopped after a credible solution; searched up to "
                       f"{run.complete_up_to_volume:.0f} Å^3 of {limit}, larger volumes not searched")
    return head + (f"domain limit reached; complete only up to {run.complete_up_to_volume:.0f} Å^3 "
                   f"of {limit}")


@dataclass
class _Solution:
    system: str
    parameters: np.ndarray
    zero: float
    reduced: np.ndarray                 # reduced direct metric, for comparisons
    search_indexed: int
    review: dict | None = None
    equivalents: int = 0

    @property
    def merit(self):
        return None if self.review is None else self.review["merit"]

    @property
    def merit_value(self) -> float:
        merit = self.merit
        return -math.inf if merit is None or merit.m is None else merit.m

    @property
    def volume(self) -> float:
        return 1.0 / math.sqrt(float(np.linalg.det(D.metric(self.system, self.parameters))))


class BoultifLouerIndexer:
    METHOD_ID: ClassVar[str] = METHOD_ID
    METHOD_NAME: ClassVar[str] = METHOD_NAME
    METHOD_DESCRIPTION: ClassVar[str] = METHOD_DESCRIPTION
    PUBLICATION: ClassVar[Publication] = BOULTIF_LOUER_PUBLICATION
    THEORY_PUBLICATION: ClassVar[Publication] = BOULTIF_LOUER_1991_PUBLICATION
    ORIGIN_PUBLICATION: ClassVar[Publication] = LOUER_LOUER_1972_PUBLICATION
    METHOD_PUBLICATIONS: ClassVar[tuple[Publication, ...]] = METHOD_PUBLICATIONS
    M20_PUBLICATION: ClassVar[Publication] = DE_WOLFF_PUBLICATION
    F20_PUBLICATION: ClassVar[Publication] = SMITH_SNYDER_PUBLICATION
    REFERENCE_DOI: ClassVar[str] = REFERENCE_DOI
    REFERENCE_URL: ClassVar[str] = REFERENCE_URL
    REFERENCE_CITATION: ClassVar[str] = REFERENCE_CITATION
    REFERENCE_BIBTEX: ClassVar[str] = REFERENCE_BIBTEX

    def __init__(self, settings: BoultifLouerSettings | None = None, *,
                 cancel_check=None, progress=None) -> None:
        self.settings = settings or BoultifLouerSettings()
        self.settings.validate()
        self._cancel_check = cancel_check or (lambda: None)
        self._progress = progress or (lambda info: None)

    # ------------------------------------------------------------------ input

    def index(self, peaks: Sequence[BoultifLouerPeak], *, input_kind: InputKind = "two_theta",
              wavelength: float | None = None) -> BoultifLouerResult:
        settings = self.settings
        if input_kind not in ("two_theta", "d", "q"):
            raise ValueError("input_kind must be 'two_theta', 'd', or 'q'")
        if input_kind == "two_theta" and (wavelength is None or not math.isfinite(wavelength)
                                          or wavelength <= 0):
            raise ValueError("A positive wavelength is required for two_theta input")
        if wavelength is not None and (not math.isfinite(wavelength) or wavelength <= 0):
            raise ValueError("wavelength must be positive when supplied")
        if (settings.estimate_zero_shift or settings.refine_zero_shift) and input_kind != "two_theta":
            raise ValueError("zero-shift estimate and refinement require two_theta input")
        lines = self._prepare(peaks, input_kind, wavelength)
        if lines.count < settings.min_required_peaks:
            raise ValueError(f"Boultif-Louër indexing needs at least {settings.min_required_peaks} "
                             f"valid lines; received {lines.count}")
        warnings = []
        if lines.count < settings.search_peak_count:
            warnings.append(f"Only {lines.count} lines are available; the search uses all of them.")
        input_count = lines.count
        lines = lines.head(settings.max_input_peaks)
        if input_count > lines.count:
            warnings.append(f"Only the first {lines.count} lines are reviewed.")
        search = lines.head(min(settings.search_peak_count, lines.count))

        estimate: ZeroShiftEstimate | None = None
        zeros = [0.0]
        if settings.estimate_zero_shift:
            with stage("boultif_louer.estimate_zero_shift"):
                estimate = estimate_zero_shift(lines.two_theta, window=settings.zero_shift_window_deg,
                                               tolerance=float(np.median(lines.tol_two_theta)))
            if estimate.corrections:
                zeros = list(estimate.corrections)
            else:
                warnings.append("Too few reflection pairs for an a-priori zero-shift estimate; "
                                "the search uses the observed positions.")

        solutions: list[_Solution] = []
        runs: list[SystemDiagnostics] = []
        for zero in zeros:
            found, system_runs = self._search_all(search, lines, zero)
            solutions.extend(found)
            runs.extend(system_runs)
        solutions = self._distinct(solutions)
        solutions.sort(key=lambda s: (-s.merit_value, CRYSTAL_SYSTEMS.index(s.system), s.volume))
        solutions = self._prefer_symmetry(solutions, lines)[:settings.max_candidates]
        candidates = tuple(self._candidate(rank + 1, solution, lines, search.count)
                           for rank, solution in enumerate(solutions))
        counts = {status: sum(run.status == status for run in runs) for status in RUN_STATUSES}
        search_status = next((status for status in ("domain_limit", "stopped_after_solution")
                              if counts[status]), "completed")
        for run in runs:
            if run.status == "domain_limit":
                warnings.append(f"The {run.crystal_system} search reached the domain limit and is not "
                                f"exhaustive: complete up to {run.complete_up_to_volume:.0f} Å^3 "
                                f"(zero correction {run.zero_shift_deg:+.3f}°).")
        deviations = DEVIATIONS + (() if settings.full_volume_scan else (
            "each system stops after the first volume shell with a credible solution",))
        diagnostics = BoultifLouerDiagnostics(
            input_line_count=input_count, retained_line_count=lines.count,
            search_line_count=search.count, systems_searched=tuple(
                s for s in CRYSTAL_SYSTEMS if s in settings.systems),
            zero_shifts_tested=tuple(float(z) for z in zeros),
            zero_shift_estimate=None if estimate is None else _estimate_report(estimate),
            system_runs=tuple(runs), search_status=search_status, status_counts=counts,
            coverage=tuple(_coverage_text(run) for run in runs), deviations=deviations,
            warnings=tuple(warnings))
        return BoultifLouerResult(METHOD_ID, METHOD_NAME, BOULTIF_LOUER_PUBLICATION,
                                  BOULTIF_LOUER_1991_PUBLICATION, LOUER_LOUER_1972_PUBLICATION,
                                  DE_WOLFF_PUBLICATION, SMITH_SNYDER_PUBLICATION, input_kind,
                                  wavelength, candidates, diagnostics)

    def _prepare(self, peaks, input_kind, wavelength) -> _Lines:
        settings = self.settings
        return prepare_lines(peaks, input_kind, wavelength,
                             two_theta_tolerance=settings.two_theta_tolerance_deg,
                             q_absolute=settings.q_absolute_tolerance,
                             q_relative=settings.q_relative_tolerance)

    # ----------------------------------------------------------------- search

    def _limits(self) -> D.Limits:
        s = self.settings
        return D.Limits(min_length=s.min_cell_length, max_length=s.max_cell_length,
                        max_volume=s.max_cell_volume, max_beta_deg=s.max_beta_deg,
                        first_lines=s.first_lines, first_lines_max_sum=s.first_lines_max_index_sum,
                        other_lines_max_sum=s.other_lines_max_index_sum,
                        spurious=s.max_spurious_search_lines, shell_volume=s.volume_shell,
                        max_boxes=s.max_domains_per_system)

    def _search_all(self, search: _Lines, lines: _Lines, zero: float):
        """Systems from cubic to triclinic; a credible solution caps the volume below."""
        limit = self.settings.max_cell_volume
        solutions, runs = [], []
        for system in CRYSTAL_SYSTEMS:
            if system not in self.settings.systems:
                continue
            with stage(f"boultif_louer.search.{system}"):
                found, run = self._search_system(system, search, lines, zero, limit,
                                                 limit < self.settings.max_cell_volume)
            solutions.extend(found)
            runs.append(run)
            credible = [s.volume for s in found if self._credible(s)]
            if credible:
                # Boultif & Louër (2004) replace the volume limit by the volume found. The
                # same volume only re-describes the found lattice in lower
                # symmetry (many equivalent settings, a costly search), so the
                # limit is set just below it; subcells (hexagonal → orthorhombic
                # V/2, rhombohedral → monoclinic, ...) remain inside.
                limit = min(limit, min(credible) * (1.0 - SAME_VOLUME))
        return solutions, runs

    def _credible(self, solution: _Solution) -> bool:
        return solution.merit_value >= self.settings.min_merit

    def _search_system(self, system, search: _Lines, lines: _Lines, zero: float, volume_limit: float,
                       capped: bool = False):
        """Volume shells upwards; for triclinic, each first-two-lines hypothesis.

        One budget of domains covers the whole system. When it runs out the
        system search stops and the volume up to which it was complete is
        reported (smaller volumes are always covered first)."""
        limits = self._limits()
        q, tol = search.q(zero), search.tol(zero)
        low = D.minimum_volume(system, limits)
        shells = D.shells(low, volume_limit, limits.shell_volume) if volume_limit > low else []
        boxes = ([(case, lo, hi) for case, lo, hi in D.triclinic_boxes(q, tol, limits)]
                 if system == "triclinic" else [(None, None, None)])
        found: list[_Solution] = []
        stats = D.SearchStats()
        shell_reports, stopped, aborted = [], False, False
        complete_up_to = low if shells else float(volume_limit)
        for shell_number, shell in enumerate(shells):
            leaves, incomplete = [], []
            before = stats.boxes
            for case_number, (case, lo, hi) in enumerate(boxes):
                info = dict(stage="search", system=system, zero=zero, volume=shell,
                            shell=(shell_number + 1, len(shells)),
                            case=None if case is None else (case_number + 1, len(boxes)))
                self._progress(dict(info, domains=0, boxes=stats.boxes))
                try:
                    with stage("boultif_louer.subdivide_domains"):
                        leaves.extend(D.search(
                            system, q, tol, limits, volume_range=shell,
                            box=None if lo is None else (lo, hi), cancel=self._cancel_check,
                            stats=stats, progress=lambda depth, n, info=info: self._progress(
                                dict(info, level=depth, domains=n, boxes=stats.boxes))))
                except D.SearchAborted:
                    incomplete.extend("all" if c is None else _case_text(c)
                                      for c, _lo, _hi in boxes[case_number:])
                    aborted = True
                    break
            new = self._solutions(system, leaves, search, lines, zero, found)
            found.extend(new)
            shell_reports.append(ShellDiagnostics(shell[0], shell[1], stats.boxes - before,
                                                  len(leaves), len(new), tuple(incomplete)))
            if aborted:
                break
            complete_up_to = shell[1]
            if not self.settings.full_volume_scan and any(self._credible(s) for s in new):
                stopped = True
                break
        if aborted:
            status = "domain_limit"
        elif stopped and complete_up_to < volume_limit:
            status = "stopped_after_solution"
        else:
            status = "completed"     # includes a stop in the last shell
        run = SystemDiagnostics(system, float(zero), float(volume_limit), tuple(shell_reports),
                                stats.boxes, len(found), status, float(complete_up_to),
                                "higher_symmetry_solution" if capped else "settings")
        return found, run

    @timed_stage("boultif_louer.test_candidates")
    def _solutions(self, system, leaves, search: _Lines, lines: _Lines, zero, known) -> list[_Solution]:
        """Least squares on each leaf assignment, then review of all lines."""
        q, tol = search.q(zero), search.tol(zero)
        coeff = D.search_templates(system, float(q[-1] + tol[-1]), self._limits())[0].coefficients
        need = search.count - self.settings.max_spurious_search_lines
        dim = coeff.shape[1]
        result: list[_Solution] = []
        for p in self._leaf_points(system, leaves, coeff, q, tol, need):
            self._cancel_check()
            # Many leaves describe a lattice already found; compare before refining.
            try:
                key = reduced_direct(D.metric(system, p))
            except (np.linalg.LinAlgError, SpglibError):
                continue
            except IndexingError as error:
                if error.code != "reduction_failed":
                    raise
                continue
            if any(s.system == system and same_reduced(s.reduced, key) for s in (*known, *result)):
                continue
            refined = self._refine(system, p, zero, search, refine_zero=False)
            if refined is None or len(refined["match"]) < need:
                continue
            p = refined["parameters"]
            if system == "triclinic":
                p = D.parameters("triclinic", np.asarray(reduce_metric(D.metric(system, p)).reciprocal_metric))
            try:
                key = reduced_direct(D.metric(system, p))
            except (np.linalg.LinAlgError, SpglibError):
                continue
            except IndexingError as error:
                if error.code != "reduction_failed":
                    raise
                continue
            if any(s.system == system and same_reduced(s.reduced, key) for s in (*known, *result)):
                continue
            solution = _Solution(system, p, zero, key, len(refined["match"]))
            solution.review = self._review(solution, lines)
            if solution.review is None:
                continue
            result.append(solution)
        return result

    def _leaf_points(self, system, leaves, coeff, q, tol, need, chunk: int = 4096):
        """Weighted least squares on every leaf assignment at once; keeps the
        points whose calculated lines index enough observed lines, one per
        cell of a fine grid in parameter space (leaves of the same solution
        differ only in the indices chosen for coincident reflections)."""
        dim = coeff.shape[1]
        seen: set = set()
        for begin in range(0, len(leaves), chunk):
            self._cancel_check()
            a = np.array([leaf.assignment for leaf in leaves[begin:begin + chunk]])
            used = a >= 0
            x = coeff[np.where(used, a, 0)] * (used / tol)[:, :, None]
            y = np.where(used, q / tol, 0.0)
            normal = np.einsum("lni,lnj->lij", x, x)
            rhs = np.einsum("lni,ln->li", x, y)
            eig = np.linalg.eigvalsh(normal)
            ok = (used.sum(axis=1) >= dim) & (eig[:, 0] > 1e-10 * np.maximum(eig[:, -1], 1e-300))
            if not ok.any():
                continue
            p = np.linalg.solve(normal[ok], rhs[ok][:, :, None])[:, :, 0]
            g = D.metrics(system, p)
            positive = np.linalg.eigvalsh(g)[:, 0] > 0
            p = p[positive]
            if p.shape[0] == 0:
                continue
            calc = np.sort(p @ coeff.T, axis=1)
            offset = (np.arange(p.shape[0]) * (calc.max() + q.max() + 1.0))[:, None]
            flat = (calc + offset).ravel()
            target = q[None, :] + offset
            pos = np.clip(np.searchsorted(flat, target), 1, flat.size - 1)
            nearest = np.minimum(np.abs(flat[pos] - target), np.abs(flat[pos - 1] - target))
            good = (nearest <= tol[None, :]).sum(axis=1) >= need
            for point in p[good]:
                key = tuple(np.round(point / (1e-4 * float(np.max(point[:D.DIAGONAL[system]])))).astype(int))
                if key not in seen:
                    seen.add(key)
                    yield point

    # ------------------------------------------------------------- refinement

    def _refine(self, system, p, zero, lines: _Lines, *, refine_zero: bool, iterations: int = 12):
        """Iterative strict matching and weighted least squares (optionally with zero)."""
        dim = len(p)
        previous = None
        state = None
        for _ in range(iterations):
            self._cancel_check()
            q, tol = lines.q(zero), lines.tol(zero)
            g = D.metric(system, p)
            if not _positive_definite(g):
                return None
            calc = lattice_lines(g, float(q[-1] + 2 * tol[-1]))
            match = match_lines(q, tol, calc)
            pairs = sorted(match.items())
            state = dict(parameters=p, zero=zero, match=match, calc=calc, q=q, tol=tol)
            if len(pairs) < dim + int(refine_zero):
                return None
            rows = np.array([D.coefficients(system, *calc.group(j)[0]) for _i, j in pairs])
            obs = np.array([q[i] for i, _j in pairs])
            weight = 1.0 / np.array([tol[i] for i, _j in pairs])
            if refine_zero:
                slope = dq_dtwo_theta(lines.two_theta[[i for i, _j in pairs]] + zero, lines.wavelength)
                rows = np.column_stack([rows, -slope])
            if np.linalg.matrix_rank(rows * weight[:, None]) < rows.shape[1]:
                return state if previous is not None else None
            solution = np.linalg.lstsq(rows * weight[:, None], obs * weight, rcond=None)[0]
            new_p = solution[:dim]
            step = float(solution[dim]) if refine_zero else 0.0
            if abs(zero + step) > MAX_ZERO_SHIFT_DEG:
                step = 0.0
            done = (pairs == previous and np.linalg.norm(new_p - p) <= 1e-10 * np.linalg.norm(p)
                    and abs(step) < 1e-7)
            p, zero, previous = new_p, zero + step, pairs
            if done:
                break
        q, tol = lines.q(zero), lines.tol(zero)
        g = D.metric(system, p)
        if not _positive_definite(g):
            return None
        calc = lattice_lines(g, float(q[-1] + 2 * tol[-1]))
        return dict(parameters=p, zero=zero, match=match_lines(q, tol, calc), calc=calc, q=q, tol=tol)

    def _review(self, solution: _Solution, lines: _Lines):
        """Refine on all retained lines (review, Boultif & Louër 2004) and compute M(N), F(N)."""
        refined = self._refine(solution.system, solution.parameters, solution.zero, lines,
                               refine_zero=self.settings.refine_zero_shift)
        if refined is None:
            return None
        if solution.system == "triclinic":
            reduced = np.asarray(reduce_metric(D.metric("triclinic", refined["parameters"])).reciprocal_metric)
            again = self._refine("triclinic", D.parameters("triclinic", reduced), refined["zero"], lines,
                                 refine_zero=False, iterations=1)
            refined = again or refined
        solution.parameters, solution.zero = refined["parameters"], refined["zero"]
        q, calc, match = refined["q"], refined["calc"], refined["match"]
        delta_q = {i: float(q[i] - calc.q[j]) for i, j in match.items()}
        delta_tt = None
        if lines.two_theta is not None and lines.wavelength is not None:
            observed = lines.two_theta + (solution.zero if lines.shiftable else 0.0)
            delta_tt = {i: float(observed[i] - two_theta(calc.q[j], lines.wavelength))
                        for i, j in match.items()}
        merit = figures_of_merit(q, delta_q, calc.q, first=20, delta_two_theta=delta_tt)
        return dict(refined, merit=merit, delta_q=delta_q, delta_two_theta=delta_tt)

    # ---------------------------------------------------------------- results

    def _distinct(self, solutions: list[_Solution]) -> list[_Solution]:
        """One solution per lattice (reduced-cell comparison): the highest
        symmetry description, then the best figure of merit."""
        ordered = sorted(solutions, key=lambda s: (CRYSTAL_SYSTEMS.index(s.system), -s.merit_value))
        kept: list[_Solution] = []
        for solution in ordered:
            self._cancel_check()
            solution.reduced = reduced_direct(D.metric(solution.system, solution.parameters))
            twin = next((k for k in kept if same_reduced(k.reduced, solution.reduced)), None)
            if twin is None:
                kept.append(solution)
            else:
                twin.equivalents += 1
        return kept

    def _prefer_symmetry(self, solutions: list[_Solution], lines: _Lines) -> list[_Solution]:
        """Cells that predict the same powder lines (lattice metric
        singularities, Boultif & Louër 2004, section 4.2: a hexagonal cell and
        its orthorhombic subcell of half the volume; a face-centred cubic cell
        and a tetragonal cell of half its volume) cannot be told apart by
        positions; their figures of merit differ by how coincident lines are
        counted and how extra parameters absorb errors. Such a group is listed
        in decreasing symmetry at the place of its best member."""
        items = list(solutions)
        i = 0
        while i < len(items):
            rank = CRYSTAL_SYSTEMS.index(items[i].system)
            best = None
            for j in range(i + 1, len(items)):
                other = CRYSTAL_SYSTEMS.index(items[j].system)
                if other < rank and self._same_pattern(items[i], items[j]):
                    best, rank = j, other
            if best is None:
                i += 1
            else:
                items.insert(i, items.pop(best))
        return items

    @staticmethod
    def _same_pattern(a: _Solution, b: _Solution) -> bool:
        review = a.review
        merit = review["merit"]
        q, tol = review["q"], review["tol"]
        top = merit.q_n if merit is not None else float(q[min(19, q.size - 1)])
        return same_powder_pattern(review["calc"].q, b.review["calc"].q, q, tol, top)

    def _candidate(self, rank: int, solution: _Solution, lines: _Lines, search_count: int):
        review = solution.review
        g = D.metric(solution.system, solution.parameters)
        cell = cell_from_metric(np.linalg.inv(g))
        q, tol, calc, match = review["q"], review["tol"], review["calc"], review["match"]
        indexed, unindexed = [], []
        wavelength = lines.wavelength
        for i in range(lines.count):
            original = int(lines.index[i])
            observed_tt = None
            if lines.two_theta is not None:
                observed_tt = float(lines.two_theta[i] + (solution.zero if lines.shiftable else 0.0))
            if i not in match:
                unindexed.append(UnindexedLine(original, float(lines.position[i]), 1 / math.sqrt(q[i]),
                                               float(q[i]), lines.intensity[i], lines.label[i]))
                continue
            j = match[i]
            h, k, l = calc.group(j)[0]
            q_calc = float(calc.q[j])
            calc_tt = None if wavelength is None else float(two_theta(q_calc, wavelength))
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
        merit = review["merit"]
        residuals = [line.normalized_residual for line in indexed]
        search_indexed = sum(1 for i in match if i < search_count)
        return BoultifLouerCandidate(
            rank=rank, crystal_system=solution.system, cell=cell,
            reciprocal_metric=tuple(tuple(float(v) for v in row) for row in g),
            indexed_lines=tuple(indexed), unindexed_lines=tuple(unindexed),
            indexed_search_lines=search_indexed, indexed_total_lines=len(indexed),
            spurious_search_lines=search_count - search_indexed,
            mean_abs_delta_q=float(np.mean([abs(l.delta_q) for l in indexed])) if indexed else math.inf,
            rms_normalized_residual=float(math.sqrt(np.mean(np.square(residuals)))) if residuals else math.inf,
            zero_shift_deg=float(solution.zero),
            m20=None if merit is None else merit.m, f20=None if merit is None else merit.f,
            n20_possible=None if merit is None else merit.n_calc,
            q20=None if merit is None else merit.q_n,
            merit_lines=None if merit is None else merit.lines,
            equivalent_descriptions=solution.equivalents)


def _positive_definite(g) -> bool:
    try:
        return bool(np.linalg.eigvalsh(g)[0] > 0)
    except np.linalg.LinAlgError:
        return False


def _case_text(case) -> str:
    return " ".join("".join(str(v) for v in hkl) for hkl in case)


def _estimate_report(estimate: ZeroShiftEstimate) -> dict:
    return dict(decision=estimate.decision, corrections=list(estimate.corrections),
                pairs=[dict(low_two_theta=p.low_two_theta, high_two_theta=p.high_two_theta,
                            order=p.order, zero_shift=p.zero_shift) for p in estimate.pairs],
                positive=len(estimate.positive), negative=len(estimate.negative))


DichotomyPeak = BoultifLouerPeak
DichotomySettings = BoultifLouerSettings
DichotomyCandidate = BoultifLouerCandidate
DichotomyDiagnostics = BoultifLouerDiagnostics
DichotomyResult = BoultifLouerResult
DichotomyIndexer = BoultifLouerIndexer


def index_boultif_louer(positions: Sequence[float], *, wavelength: float | None = None,
                        input_kind: InputKind = "two_theta", intensities=None, uncertainties=None,
                        labels=None, settings: BoultifLouerSettings | None = None) -> BoultifLouerResult:
    """Convenience function for array-like peak lists (2θ in degrees, d in Å, Q = 1/d²)."""
    count = len(positions)
    for optional, name in ((intensities, "intensities"), (uncertainties, "uncertainties"),
                           (labels, "labels")):
        if optional is not None and len(optional) != count:
            raise ValueError(f"{name} must have the same length as positions")
    peaks = [BoultifLouerPeak(position=float(value),
                              intensity=None if intensities is None else float(intensities[i]),
                              uncertainty=None if uncertainties is None else float(uncertainties[i]),
                              label=None if labels is None else labels[i])
             for i, value in enumerate(positions)]
    return BoultifLouerIndexer(settings).index(peaks, input_kind=input_kind, wavelength=wavelength)


def index_dichotomy(*args, **kwargs) -> BoultifLouerResult:
    return index_boultif_louer(*args, **kwargs)
