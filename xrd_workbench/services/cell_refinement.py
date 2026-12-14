"""Least-squares refinement of a known cell from indexed peak positions (no GUI).

Peak positions are °2θ of one wavelength (Kα1). Cell constraints come from
the phase's space-group setting; parameters the reflections cannot
determine keep their starting values. An optional zero shift is refined
only when the data separate it from the cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import re
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

from ..cif_lexer import CifLexError, CifToken, lex_cif_text
from ..models.crystal import parse_symmetry_operation
from ..space_groups import SETTINGS, SpaceGroupSetting, cell_parameter_rules

Cell = tuple[float, float, float, float, float, float]
Rules = tuple[int | float, ...]

# Statuses of one cell parameter.
REFINED = "refined"
CONSTRAINED = "constrained"      # equal to another refined parameter
FIXED = "fixed"                  # fixed by the crystal system (e.g. 90°)
UNDETERMINED = "undetermined"    # independent, but not determined by the data

# Smallest standard error accepted for a peak position, °2θ.
MIN_SIGMA = 1e-4
# Used when a peak has no standard error.
DEFAULT_SIGMA = 0.01
# Relative singular value below which a direction is not determined.
RANK_TOLERANCE = 1e-6
# Weighted residual standing for a reflection the trial cell cannot produce.
IMPOSSIBLE_RESIDUAL = 1e6
# Function evaluations allowed; normal refinements need fewer than 100.
MAX_EVALUATIONS = 2000
# |correlation| between zero and a cell parameter reported as a warning.
HIGH_CORRELATION = 0.95


@dataclass(frozen=True)
class Observation:
    number: int
    hkl: tuple[int, int, int]
    two_theta: float
    sigma: float | None = None

    @property
    def weight_sigma(self) -> float:
        if self.sigma is None or not math.isfinite(self.sigma) or self.sigma <= 0:
            return DEFAULT_SIGMA
        return max(float(self.sigma), MIN_SIGMA)


@dataclass(frozen=True)
class CellRefinement:
    initial: Cell
    cell: Cell
    esd: tuple[float | None, ...]
    status: tuple[str, ...]
    volume: float
    volume_esd: float | None
    zero: float
    zero_esd: float | None
    zero_refined: bool
    observations: tuple[Observation, ...]
    calculated_initial: tuple[float, ...]
    calculated: tuple[float, ...]
    chi2: float
    dof: int
    zero_correlation: float | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def residuals(self) -> tuple[float, ...]:
        """Observed minus calculated (including the zero shift), °2θ."""
        return tuple(o.two_theta - c - self.zero
                     for o, c in zip(self.observations, self.calculated))

    @property
    def reduced_chi2(self) -> float | None:
        return self.chi2 / self.dof if self.dof > 0 else None

    def change_percent(self, index: int) -> float:
        return 100.0 * (self.cell[index] - self.initial[index]) / self.initial[index]


class CellRefinementError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# ------------------------------------------------------------------ geometry
def metric(cell: Sequence[float]) -> np.ndarray:
    a, b, c = cell[:3]
    ca, cb, cg = (math.cos(math.radians(v)) for v in cell[3:])
    return np.array([[a * a, a * b * cg, a * c * cb],
                     [a * b * cg, b * b, b * c * ca],
                     [a * c * cb, b * c * ca, c * c]])


def volume(cell: Sequence[float]) -> float:
    determinant = float(np.linalg.det(metric(cell)))
    return math.sqrt(determinant) if determinant > 0 else math.nan


def d_spacing(cell: Sequence[float], hkl: Sequence[int]) -> float:
    try:
        reciprocal = np.linalg.inv(metric(cell))
    except np.linalg.LinAlgError:
        return math.nan
    h = np.asarray(hkl, dtype=float)
    q = float(h @ reciprocal @ h)
    return 1.0 / math.sqrt(q) if q > 0 else math.nan


def two_theta(cell: Sequence[float], hkl: Sequence[int], wavelength: float) -> float:
    d = d_spacing(cell, hkl)
    argument = wavelength / (2.0 * d) if d > 0 else math.inf
    if not 0.0 < argument <= 1.0:
        return math.nan
    return math.degrees(2.0 * math.asin(argument))


# ---------------------------------------------------------------- symmetry
def _operation_key(matrix: np.ndarray, translation: np.ndarray) -> tuple:
    shift = np.round(np.mod(translation, 1.0), 4) % 1.0
    return tuple(int(round(v)) for v in matrix.ravel()), tuple(float(v) for v in shift)


@lru_cache(maxsize=None)
def _setting_keys(hall_number: int) -> frozenset:
    setting = next(s for s in SETTINGS if s.hall_number == hall_number)
    return frozenset(_operation_key(*parse_symmetry_operation(op)) for op in setting.operations)


def setting_for_operations(operations) -> SpaceGroupSetting | None:
    """The tabulated setting with exactly these (matrix, translation) operations."""
    keys = frozenset(_operation_key(np.asarray(m), np.asarray(t)) for m, t in operations)
    for setting in SETTINGS:
        if len(setting.operations) == len(keys) and _setting_keys(setting.hall_number) == keys:
            return setting
    return None


def setting_for_expressions(expressions) -> SpaceGroupSetting | None:
    """Setting from operation strings such as 'x,y,z'; None if unknown."""
    try:
        return setting_for_operations([parse_symmetry_operation(e) for e in expressions])
    except (ValueError, SyntaxError):
        return None


def rules_from_metric(cell: Sequence[float], tolerance: float = 1e-4) -> Rules:
    """Constraints suggested by the cell alone, when no setting is known."""
    a, b, c, alpha, beta, gamma = cell

    def same(x, y):
        return math.isclose(x, y, rel_tol=tolerance, abs_tol=tolerance)

    right = [same(v, 90.0) for v in (alpha, beta, gamma)]
    if all(right):
        if same(a, b) and same(b, c):
            return (0, 0, 0, 90., 90., 90.)
        if same(a, b):
            return (0, 0, 2, 90., 90., 90.)
        return (0, 1, 2, 90., 90., 90.)
    if same(a, b) and right[0] and right[1] and same(gamma, 120.0):
        return (0, 0, 2, 90., 90., 120.)
    if same(a, b) and same(b, c) and same(alpha, beta) and same(beta, gamma):
        return (0, 0, 0, 3, 3, 3)
    if sum(right) == 2:
        angles = [90. if r else i + 3 for i, r in enumerate(right)]
        return (0, 1, 2, *angles)
    return (0, 1, 2, 3, 4, 5)


def rules_for(setting: SpaceGroupSetting | None, cell: Sequence[float]) -> Rules:
    return cell_parameter_rules(setting) if setting is not None else rules_from_metric(cell)


_SYSTEM_BY_RULES = {
    (0, 0, 0, 90., 90., 90.): "cubic",
    (0, 0, 2, 90., 90., 90.): "tetragonal",
    (0, 0, 2, 90., 90., 120.): "hexagonal",
    (0, 1, 2, 90., 90., 90.): "orthorhombic",
}


def system_for_rules(rules: Rules) -> str | None:
    """Crystal system implied by metric constraints (None: triclinic or unclear)."""
    if rules in _SYSTEM_BY_RULES:
        return _SYSTEM_BY_RULES[rules]
    if sum(isinstance(r, float) for r in rules[3:]) == 2:
        return "monoclinic"
    return None


def constraint_rules(setting: SpaceGroupSetting | None,
                     cell: Sequence[float]) -> tuple[Rules, bool]:
    """Constraints and whether they come from the space group.

    Without a known setting, or for P1 written for a cell of higher metric
    symmetry (a common shortcut in hand-made CIFs), the metric decides.
    """
    if setting is not None and setting.number > 1:
        return cell_parameter_rules(setting), True
    metric_rules = rules_from_metric(cell)
    if setting is not None and metric_rules == (0, 1, 2, 3, 4, 5):
        return metric_rules, True
    return metric_rules, False


def _expand(rules: Rules, values: dict[int, float]) -> Cell:
    return tuple(float(values[r]) if isinstance(r, int) else float(r) for r in rules)


# -------------------------------------------------------------- refinement
def _weighted_jacobian(cell, rules, free, observations, wavelength, zero_column: bool):
    """Numerical derivatives of the weighted residuals at ``cell``."""
    base = np.array([two_theta(cell, o.hkl, wavelength) for o in observations])
    weights = np.array([1.0 / o.weight_sigma for o in observations])
    columns = []
    values = dict(enumerate(cell))
    for index in free:
        step = 1e-6 * max(abs(values[index]), 1.0)
        shifted = dict(values)
        shifted[index] = values[index] + step
        trial = _expand(rules, shifted)
        calc = np.array([two_theta(trial, o.hkl, wavelength) for o in observations])
        columns.append(-(calc - base) / step * weights)
    if zero_column:
        columns.append(-weights)
    return np.column_stack(columns) if columns else np.zeros((len(observations), 0))


def _determined(matrix: np.ndarray, candidates: Sequence[int], accepted: list[int]) -> list[int]:
    """Greedily keep columns that add an independent direction."""
    kept = list(accepted)
    for column in candidates:
        trial = kept + [column]
        if matrix.shape[0] < len(trial):
            break
        block = matrix[:, trial]
        norms = np.linalg.norm(block, axis=0)
        if np.any(norms == 0):
            continue
        singular = np.linalg.svd(block / norms, compute_uv=False)
        if singular[-1] > RANK_TOLERANCE * singular[0]:
            kept = trial
    return kept


def identifiable(cell: Cell, rules: Rules, observations: Sequence[Observation],
                 wavelength: float, *, with_zero: bool) -> tuple[list[int], bool]:
    """Independent cell parameters the data determine, and whether zero also is."""
    free = [i for i, r in enumerate(rules) if isinstance(r, int) and r == i]
    usable = [o for o in observations if math.isfinite(two_theta(cell, o.hkl, wavelength))]
    if not usable:
        return [], False
    jacobian = _weighted_jacobian(cell, rules, free, usable, wavelength, zero_column=with_zero)
    order = sorted(range(len(free)), key=lambda k: (free[k] >= 3, free[k]))
    kept = _determined(jacobian, order, [])
    zero_ok = False
    if with_zero:
        zero_column = len(free)
        # At least one redundant reflection, so the zero gets an uncertainty.
        zero_ok = (len(usable) >= len(kept) + 2
                   and zero_column in _determined(jacobian, [zero_column], kept))
    return [free[k] for k in sorted(kept)], zero_ok


def refine_cell(initial: Cell, rules: Rules, observations: Sequence[Observation],
                wavelength: float, *, refine_zero: bool = False) -> CellRefinement:
    """Refine the determined parameters; raise CellRefinementError if none."""
    initial = tuple(float(v) for v in initial)
    observations = tuple(o for o in observations
                         if math.isfinite(two_theta(initial, o.hkl, wavelength)))
    if not observations:
        raise CellRefinementError("no_reflections")
    free, zero_ok = identifiable(initial, rules, observations, wavelength, with_zero=refine_zero)
    use_zero = refine_zero and zero_ok
    if not free:
        raise CellRefinementError("undetermined")
    sigmas = np.array([o.weight_sigma for o in observations])
    observed = np.array([o.two_theta for o in observations])
    start = dict(enumerate(initial))

    def cell_of(x) -> Cell:
        values = dict(start)
        values.update({index: float(v) for index, v in zip(free, x)})
        return _expand(rules, values)

    def residual(x):
        cell = cell_of(x)
        zero = float(x[len(free)]) if use_zero else 0.0
        calc = np.array([two_theta(cell, o.hkl, wavelength) for o in observations])
        out = (observed - zero - calc) / sigmas
        return np.where(np.isfinite(out), out, IMPOSSIBLE_RESIDUAL)

    x0 = np.array([initial[i] for i in free] + ([0.0] if use_zero else []))
    scale = np.array([max(abs(v), 1.0) for v in x0])
    fit = least_squares(residual, x0, x_scale=scale, method="lm" if x0.size <= len(observations)
                        else "trf", xtol=1e-14, ftol=1e-14, gtol=1e-14,
                        max_nfev=MAX_EVALUATIONS)
    # status <= 0: evaluation limit reached or improper input. Only the
    # convergence tests (1-4) make the result a refined cell.
    if fit.status <= 0:
        raise CellRefinementError("not_converged")
    if not np.all(np.isfinite(fit.x)) or np.any(np.abs(fit.fun) >= IMPOSSIBLE_RESIDUAL):
        raise CellRefinementError("failed")
    cell = cell_of(fit.x)
    if not math.isfinite(volume(cell)):
        raise CellRefinementError("failed")
    zero = float(fit.x[len(free)]) if use_zero else 0.0
    chi2 = float(np.dot(fit.fun, fit.fun))
    dof = len(observations) - x0.size
    covariance = None
    try:
        covariance = np.linalg.inv(fit.jac.T @ fit.jac)
        if dof > 0:
            # Fitted σ of peak centres usually underestimate the scatter.
            covariance *= max(chi2 / dof, 1.0)
    except np.linalg.LinAlgError:
        covariance = None

    status = []
    esd: list[float | None] = []
    position = {index: k for k, index in enumerate(free)}
    for i, rule in enumerate(rules):
        if not isinstance(rule, int):
            status.append(FIXED)
            esd.append(None)
            continue
        source = rule
        if source in position:
            status.append(REFINED if source == i else CONSTRAINED)
            k = position[source]
            esd.append(None if covariance is None else math.sqrt(max(covariance[k, k], 0.0)))
        else:
            status.append(UNDETERMINED if source == i else CONSTRAINED)
            esd.append(None)
    # A constrained parameter follows its source's status.
    status = [status[r] if s == CONSTRAINED and isinstance(r, int) and status[r] == UNDETERMINED
              else s for s, r in zip(status, rules)]

    volume_esd = None
    zero_esd = None
    correlation = None
    if covariance is not None:
        gradient = []
        for k, index in enumerate(free):
            step = 1e-6 * max(abs(fit.x[k]), 1.0)
            shifted = fit.x.copy()
            shifted[k] += step
            gradient.append((volume(cell_of(shifted)) - volume(cell)) / step)
        if use_zero:
            gradient.append(0.0)
        gradient = np.asarray(gradient)
        volume_esd = math.sqrt(max(float(gradient @ covariance @ gradient), 0.0))
        if use_zero:
            z = len(free)
            zero_esd = math.sqrt(max(covariance[z, z], 0.0))
            diagonal = np.sqrt(np.clip(np.diag(covariance), 1e-300, None))
            correlations = covariance[z, :z] / (diagonal[z] * diagonal[:z])
            correlation = float(np.max(np.abs(correlations))) if correlations.size else None

    warnings = []
    if refine_zero and not use_zero:
        warnings.append("zero_undetermined")
    if correlation is not None and correlation > HIGH_CORRELATION:
        warnings.append("zero_correlated")
    if dof <= 0:
        warnings.append("no_redundancy")
    if UNDETERMINED in status:
        warnings.append("undetermined_parameters")

    return CellRefinement(
        initial=initial, cell=cell, esd=tuple(esd), status=tuple(status),
        volume=volume(cell), volume_esd=volume_esd, zero=zero, zero_esd=zero_esd,
        zero_refined=use_zero, observations=observations,
        calculated_initial=tuple(two_theta(initial, o.hkl, wavelength) for o in observations),
        calculated=tuple(two_theta(cell, o.hkl, wavelength) for o in observations),
        chi2=chi2, dof=dof, zero_correlation=correlation, warnings=tuple(warnings),
    )


# ----------------------------------------------------------------- CIF text
def format_with_esd(value: float, esd: float | None, *, decimals: int = 6) -> str:
    """CIF number with its standard uncertainty in parentheses, e.g. 5.4312(3)."""
    if esd is None or not math.isfinite(esd) or esd <= 0:
        return f"{value:.{decimals}f}"
    exponent = math.floor(math.log10(esd))
    leading = esd / 10 ** exponent
    # Two digits for uncertainties starting with 1 (the "19 rule").
    digits = max(0, -(exponent - (1 if leading < 2 else 0)))
    places = min(digits, 10)
    uncertainty = round(esd * 10 ** places)
    if uncertainty == 0:
        return f"{value:.{places}f}"
    return f"{value:.{places}f}({uncertainty})"


CELL_TAGS = ("_cell_length_a", "_cell_length_b", "_cell_length_c",
             "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")


def _scalar_items(text: str) -> dict[str, tuple[CifToken, CifToken]]:
    """(tag, value) tokens of the scalar items, read like io.cif.read_cif_data."""
    try:
        tokens = lex_cif_text(text)
    except CifLexError as exc:
        raise CellRefinementError("cif_cell_tag") from exc
    items: dict[str, tuple[CifToken, CifToken]] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "loop":
            index += 1
            while index < len(tokens) and tokens[index].kind == "tag":
                index += 1
            while index < len(tokens) and tokens[index].kind == "value":
                index += 1
            continue
        if token.kind == "tag" and index + 1 < len(tokens) and tokens[index + 1].kind == "value":
            items.setdefault(token.value.lower(), (token, tokens[index + 1]))
            index += 2
            continue
        index += 1
    return items


def _replace_value(lines: list[str], tag: CifToken, value: CifToken, new: str) -> None:
    """Replace one value token in place; the value may follow its tag on a later line."""
    line_index = value.line_number - 1
    line = lines[line_index]
    if line.startswith(";"):
        raise CellRefinementError("cif_cell_tag")  # text field: not a cell number
    start = 0
    if value.line_number == tag.line_number:
        found = line.lower().find(tag.value.lower())
        if found < 0:
            raise CellRefinementError("cif_cell_tag")
        start = found + len(tag.value)
    candidates = ([f"'{value.value}'", f'"{value.value}"'] if value.quoted else [value.value])
    for raw in candidates:
        match = re.compile(rf"(?<!\S){re.escape(raw)}(?!\S)").search(line, start)
        if match:
            lines[line_index] = line[:match.start()] + new + line[match.end():]
            return
    raise CellRefinementError("cif_cell_tag")


def rewrite_cif_cell(text: str, refinement: CellRefinement, comment: str) -> str:
    """Replace the cell (and volume) of a single-block CIF; other text is kept.

    Values are located with the CIF lexer used on import, so a value on the
    line after its tag, comments in between or quoted values are handled.
    The result is read back and checked.
    """
    replacements = {}
    for index, tag in enumerate(CELL_TAGS):
        if refinement.status[index] in {REFINED, CONSTRAINED}:
            replacements[tag] = format_with_esd(refinement.cell[index], refinement.esd[index])
    if replacements:
        replacements["_cell_volume"] = format_with_esd(refinement.volume, refinement.volume_esd,
                                                       decimals=4)
    items = _scalar_items(text)
    lines = text.splitlines(keepends=True)
    # Lexer line numbers count str.splitlines() lines: the same split.
    for tag, value in replacements.items():
        if tag not in items:
            if tag == "_cell_volume":
                continue
            raise CellRefinementError("cif_cell_tag")
        _replace_value(lines, *items[tag], value)
    result = "".join(lines)
    written = _scalar_items(result)
    for tag, value in replacements.items():
        pair = written.get(tag)
        if tag in items and (pair is None or pair[1].value != value):
            raise CellRefinementError("cif_cell_tag")
    note = "".join(f"# {line}\n" for line in comment.splitlines())
    # A CIF magic line (#\#CIF_1.1, #\#CIF_2.0) must stay first.
    if result.startswith("#\\#CIF"):
        head, _, tail = result.partition("\n")
        return f"{head}\n{note}{tail}"
    return note + result


__all__ = [
    "CONSTRAINED", "FIXED", "REFINED", "UNDETERMINED",
    "CellRefinement", "CellRefinementError", "constraint_rules", "Observation", "format_with_esd",
    "identifiable", "refine_cell", "rewrite_cif_cell", "rules_for", "rules_from_metric",
    "setting_for_expressions", "setting_for_operations", "system_for_rules", "two_theta", "volume",
]
