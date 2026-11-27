"""Calculated powder lines, figures of merit and lattice comparison.

Shared by both indexing methods. Index ranges follow from the cell and the
largest Q considered, never from a fixed |hkl| limit, so long axes are
indexed and N_calc in the figures of merit is complete.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .reduction import reduce_metric


MAX_REFLECTIONS = 4_000_000     # index box enumerated by lattice_lines


class ReflectionLimitError(ValueError):
    """A trial cell would exceed the existing reflection-enumeration limit."""


class CalculatedLines:
    """Distinct calculated Q values (ascending) and the reflections of each."""

    def __init__(self, q: np.ndarray, starts: np.ndarray, hkl: np.ndarray):
        self.q = q
        self._starts = starts          # first reflection of each value in ``hkl``
        self._hkl = hkl

    def __len__(self) -> int:
        return int(self.q.size)

    def group(self, j: int) -> tuple[tuple[int, int, int], ...]:
        """Reflections with the j-th value, simplest first."""
        stop = self._starts[j + 1] if j + 1 < self._starts.size else self._hkl.shape[0]
        members = [tuple(int(v) for v in row) for row in self._hkl[self._starts[j]:stop]]
        return tuple(sorted(members, key=lambda t: (sum(map(abs, t)), [-v for v in t])))

    @property
    def hkls(self) -> tuple[tuple[tuple[int, int, int], ...], ...]:
        return tuple(self.group(j) for j in range(len(self)))

    def restricted(self, allowed) -> "CalculatedLines":
        """Only reflections for which ``allowed(hkl_array)`` is true (e.g. a
        lattice centring); lines left without a reflection disappear."""
        if self.q.size == 0:
            return self
        keep = np.asarray(allowed(self._hkl), dtype=bool)
        sizes = np.diff(np.append(self._starts, self._hkl.shape[0]))
        group = np.repeat(np.arange(self.q.size), sizes)[keep]
        hkl = self._hkl[keep]
        if group.size == 0:
            return CalculatedLines(self.q[:0], np.zeros(0, dtype=int), hkl)
        first = np.ones(group.size, dtype=bool)
        first[1:] = group[1:] != group[:-1]
        return CalculatedLines(self.q[group[first]], np.flatnonzero(first), hkl)


CENTRING_CONDITIONS = {
    "P": lambda hkl: np.ones(hkl.shape[0], dtype=bool),
    "A": lambda hkl: (hkl[:, 1] + hkl[:, 2]) % 2 == 0,
    "B": lambda hkl: (hkl[:, 0] + hkl[:, 2]) % 2 == 0,
    "C": lambda hkl: (hkl[:, 0] + hkl[:, 1]) % 2 == 0,
    "I": lambda hkl: hkl.sum(axis=1) % 2 == 0,
    "F": lambda hkl: ((hkl % 2) == (hkl[:, :1] % 2)).all(axis=1),
    "R": lambda hkl: (-hkl[:, 0] + hkl[:, 1] + hkl[:, 2]) % 3 == 0,   # obverse, hexagonal axes
}

# Rows: primitive direct basis vectors in terms of the conventional ones.
PRIMITIVE_BASIS = {
    "P": np.eye(3),
    "A": np.array([[1, 0, 0], [0, .5, .5], [0, -.5, .5]]),
    "B": np.array([[.5, 0, .5], [0, 1, 0], [-.5, 0, .5]]),
    "C": np.array([[.5, .5, 0], [-.5, .5, 0], [0, 0, 1]]),
    "I": np.array([[-.5, .5, .5], [.5, -.5, .5], [.5, .5, -.5]]),
    "F": np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]),
    "R": np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]]) / 3,
}


def primitive_reciprocal(reciprocal_metric, centring: str) -> np.ndarray:
    """Reciprocal metric of the primitive cell of a centred conventional cell."""
    basis = PRIMITIVE_BASIS[centring]
    direct = np.linalg.inv(np.asarray(reciprocal_metric, dtype=float))
    return np.linalg.inv(basis @ direct @ basis.T)


def lattice_lines(reciprocal_metric, q_max: float, *, relative_merge: float = 1e-9) -> CalculatedLines:
    """All distinct Q(hkl) ≤ q_max of a lattice (one of each Friedel pair)."""
    g_star = np.asarray(reciprocal_metric, dtype=float)
    direct = np.linalg.inv(g_star)
    # |h| = |d*·a| ≤ |d*| |a|  ⇒  |h| ≤ sqrt(Q g_hh).
    limits = [int(math.floor(math.sqrt(max(q_max * direct[i, i], 0.0)) + 1e-9)) for i in range(3)]
    if math.prod(2 * n + 1 for n in limits) > MAX_REFLECTIONS:
        raise ReflectionLimitError("cell too large for the Q range")
    ranges = [np.arange(-n, n + 1) for n in limits]
    hkl = np.array(np.meshgrid(*ranges, indexing="ij")).reshape(3, -1).T
    first = np.where(hkl[:, 0] != 0, hkl[:, 0], np.where(hkl[:, 1] != 0, hkl[:, 1], hkl[:, 2]))
    hkl = hkl[first > 0]
    q = np.einsum("ni,ij,nj->n", hkl, g_star, hkl)
    keep = (q > 0) & (q <= q_max)
    hkl, q = hkl[keep], q[keep]
    order = np.argsort(q, kind="stable")
    hkl, q = hkl[order], q[order]
    if q.size == 0:
        return CalculatedLines(q, np.zeros(0, dtype=int), hkl)
    new = np.ones(q.size, dtype=bool)
    new[1:] = np.diff(q) > relative_merge * q[1:]
    starts = np.flatnonzero(new)
    return CalculatedLines(q[starts], starts, hkl)


def match_lines(q_obs: np.ndarray, tol: np.ndarray, calculated: CalculatedLines,
                factor: float = 1.0) -> dict[int, int]:
    """One-to-one assignment observed line → calculated line within factor × tol.

    Each observed line and each calculated line is used at most once, and
    every pair lies within the observed line's own tolerance. Among such
    assignments the one with the largest number of pairs is chosen; among
    those with that number, the one with the smallest sum of
    (ΔQ / (factor · tol))². A line can therefore stay unindexed although a
    calculated line lies within its tolerance, when another line takes that
    calculated line in the chosen assignment.

    A line competes with another only through a shared calculated line, so
    the problem splits into connected groups (overlapping tolerance windows).
    A group with one observed line takes its closest reflection; larger
    groups are solved exactly with the Hungarian method, each line also
    having an "unindexed" option whose cost exceeds the sum of all pair
    costs of the group, so that the number of matches always comes first.
    """
    q_obs = np.asarray(q_obs, dtype=float)
    tol = np.asarray(tol, dtype=float)
    q_calc = calculated.q
    if q_obs.size == 0 or q_calc.size == 0:
        return {}
    width = factor * tol
    start = np.searchsorted(q_calc, q_obs - width, side="left")
    stop = np.searchsorted(q_calc, q_obs + width, side="right")
    lines = np.flatnonzero(stop > start)
    if lines.size == 0:
        return {}
    lines = lines[np.argsort(start[lines], kind="stable")]
    result: dict[int, int] = {}
    group = [int(lines[0])]
    reach = int(stop[lines[0]])
    for i in lines[1:]:
        if start[i] < reach:                    # shares a calculated line with the group
            group.append(int(i))
            reach = max(reach, int(stop[i]))
        else:
            _assign_group(group, q_obs, width, q_calc, start, stop, result)
            group, reach = [int(i)], int(stop[i])
    _assign_group(group, q_obs, width, q_calc, start, stop, result)
    return result


def _assign_group(group, q_obs, width, q_calc, start, stop, result) -> None:
    if len(group) == 1:
        i = group[0]
        candidates = np.arange(start[i], stop[i])
        result[i] = int(candidates[np.argmin(np.abs(q_calc[candidates] - q_obs[i]))])
        return
    first = int(min(start[i] for i in group))
    last = int(max(stop[i] for i in group))
    columns = np.arange(first, last)
    rows = np.array(group)
    residual = (q_obs[rows, None] - q_calc[None, columns]) / width[rows, None]
    allowed = (columns[None, :] >= start[rows, None]) & (columns[None, :] < stop[rows, None])
    n = rows.size
    pair_cost = np.where(allowed, np.minimum(residual * residual, 1.0), 4.0 * (n + 1))
    # Each pair costs at most 1, so leaving one more line unindexed (n + 1)
    # always costs more than any difference in the residuals.
    costs = np.hstack([pair_cost, np.full((n, n), float(n + 1))])
    chosen_rows, chosen_columns = linear_sum_assignment(costs)
    for r, c in zip(chosen_rows, chosen_columns):
        if c < columns.size and allowed[r, c]:
            result[int(rows[r])] = int(columns[c])


@dataclass(frozen=True)
class Merit:
    m: float | None            # de Wolff M_N
    f: float | None            # Smith–Snyder F_N
    lines: int                 # N: indexed lines among the first observed ones
    n_calc: int                # distinct calculated lines up to Q_N
    q_n: float
    mean_delta_q: float
    mean_delta_two_theta: float | None


def figures_of_merit(q_obs: np.ndarray, delta_q: dict[int, float],
                     calculated_q: np.ndarray, *, first: int = 20,
                     delta_two_theta: dict[int, float] | None = None) -> Merit | None:
    """M_N (de Wolff 1968) and F_N (Smith & Snyder 1979) for the indexed
    lines among the first ``first`` observed lines (N = their number)."""
    indexed = [i for i in range(min(first, q_obs.size)) if i in delta_q]
    if len(indexed) < 4:
        return None
    q_n = float(q_obs[indexed[-1]])
    n_calc = int(np.count_nonzero(calculated_q <= q_n * (1 + 1e-9)))
    if n_calc == 0:
        return None
    mean = float(np.mean([abs(delta_q[i]) for i in indexed]))
    # Differences at rounding level (exact synthetic data) give an infinite merit.
    m = math.inf if mean <= 1e-13 * q_n else q_n / (2.0 * mean * n_calc)
    f, mean_tt = None, None
    if delta_two_theta is not None and all(i in delta_two_theta for i in indexed):
        mean_tt = float(np.mean([abs(delta_two_theta[i]) for i in indexed]))
        f = math.inf if mean_tt <= 1e-11 else (1.0 / mean_tt) * (len(indexed) / n_calc)
    return Merit(m, f, len(indexed), n_calc, q_n, mean, mean_tt)


_SIGNED_PERMUTATIONS = [np.diag(signs) @ np.eye(3)[list(perm)]
                        for perm in itertools.permutations(range(3))
                        for signs in itertools.product((1, -1), repeat=3)]


def reduced_direct(reciprocal) -> np.ndarray:
    """Niggli-reduced direct metric of a lattice given by its reciprocal metric."""
    return np.asarray(reduce_metric(np.asarray(reciprocal, dtype=float)).direct_metric)


_UNIMODULAR: np.ndarray | None = None


def _unimodular() -> np.ndarray:
    """Integer 3×3 matrices with entries −1, 0, 1 and determinant ±1."""
    global _UNIMODULAR
    if _UNIMODULAR is None:
        m = np.array(list(itertools.product((-1, 0, 1), repeat=9)), dtype=float).reshape(-1, 3, 3)
        _UNIMODULAR = m[np.isclose(np.abs(np.linalg.det(m)), 1.0)]
    return _UNIMODULAR


def same_reduced(a: np.ndarray, b: np.ndarray, *, relative: float = 2e-3) -> bool:
    """Compare two reduced direct metrics. Near-degenerate lattices can reduce
    to different equivalent cells (a face-centred cubic lattice to 60° or to
    90°/120° angles), so after axis permutations and sign changes every basis
    change with entries −1, 0, 1 is tried."""
    scale = max(float(np.max(np.diag(a))), float(np.max(np.diag(b))))
    det_a, det_b = np.linalg.det(a), np.linalg.det(b)
    if abs(det_a - det_b) > 3 * relative * abs(det_a):
        return False
    if np.max(np.abs(np.sort(np.diag(a)) - np.sort(np.diag(b)))) > relative * scale * 10:
        # Reduced cells of one lattice share their shortest lengths.
        return False
    if any(np.max(np.abs(p @ a @ p.T - b)) <= relative * scale for p in _SIGNED_PERMUTATIONS):
        return True
    t = _unimodular()
    transformed = np.einsum("nij,jk,nlk->nil", t, a, t)
    return bool(np.any(np.max(np.abs(transformed - b), axis=(1, 2)) <= relative * scale))


def same_lattice(reciprocal_a, reciprocal_b, *, relative: float = 2e-3) -> bool:
    """True when two reciprocal metrics describe the same lattice within ``relative``."""
    return same_reduced(reduced_direct(reciprocal_a), reduced_direct(reciprocal_b), relative=relative)


def two_theta(q: float | np.ndarray, wavelength: float):
    """2θ (degrees) of Q = 1/d² (NaN beyond the Ewald limit)."""
    s = wavelength * np.sqrt(np.asarray(q, dtype=float)) / 2.0
    with np.errstate(invalid="ignore"):
        return np.degrees(2.0 * np.arcsin(np.where(s <= 1.0, s, np.nan)))


def q_from_two_theta(angle, wavelength: float):
    return (2.0 * np.sin(np.radians(np.asarray(angle, dtype=float) / 2.0)) / wavelength) ** 2


def dq_dtwo_theta(angle, wavelength: float):
    """dQ/d(2θ) per degree."""
    return 2.0 * np.sin(np.radians(np.asarray(angle, dtype=float))) / wavelength ** 2 * math.pi / 180.0


def two_theta_tolerance(angle, error, wavelength):
    """Q tolerance of lines at 2θ = angle with an angular tolerance ``error``."""
    return _angle_tolerance(angle, error, wavelength)


def _angle_tolerance(angle, error, wavelength):
    q = q_from_two_theta(angle, wavelength)
    high = q_from_two_theta(np.minimum(angle + error, 179.999999), wavelength)
    low = q_from_two_theta(np.maximum(angle - error, 1e-9), wavelength)
    return np.maximum(np.abs(high - q), np.abs(q - low))


@dataclass(frozen=True)
class ObservedLines:
    """Retained observed lines, ascending in Q at zero correction."""
    index: np.ndarray                  # position in the supplied peak sequence
    position: np.ndarray               # supplied coordinate
    two_theta: np.ndarray | None       # observed 2θ (input, or from d/q and λ)
    tol_two_theta: np.ndarray | None   # 2θ input only
    q0: np.ndarray
    tol0: np.ndarray
    intensity: tuple
    label: tuple
    wavelength: float | None
    shiftable: bool                    # 2θ input: a zero correction can be applied

    @property
    def count(self) -> int:
        return int(self.q0.size)

    def q(self, zero: float = 0.0) -> np.ndarray:
        if not self.shiftable or zero == 0:
            return self.q0
        return q_from_two_theta(self.two_theta + zero, self.wavelength)

    def tol(self, zero: float = 0.0) -> np.ndarray:
        if not self.shiftable or zero == 0:
            return self.tol0
        return _angle_tolerance(self.two_theta + zero, self.tol_two_theta, self.wavelength)

    def head(self, n: int) -> "ObservedLines":
        part = lambda a: None if a is None else a[:n]
        return replace(self, index=self.index[:n], position=self.position[:n],
                       two_theta=part(self.two_theta), tol_two_theta=part(self.tol_two_theta),
                       q0=self.q0[:n], tol0=self.tol0[:n], intensity=self.intensity[:n],
                       label=self.label[:n])


def prepare_lines(peaks, input_kind: str, wavelength: float | None, *, two_theta_tolerance: float,
                  q_absolute: float, q_relative: float) -> ObservedLines:
    default_angle_error = two_theta_tolerance
    """Enabled peaks as lines sorted by Q with their Q tolerances.

    A peak's own uncertainty is its tolerance in the input coordinate; lines
    without one use ``two_theta_tolerance`` (2θ input) or
    max(q_absolute, q_relative·Q) (d or Q input).
    """
    rows = []
    for index, peak in enumerate(peaks):
        if not peak.enabled or not math.isfinite(peak.position) or peak.position <= 0:
            continue
        error = peak.uncertainty
        if error is not None and (not math.isfinite(error) or error <= 0):
            raise ValueError("Peak uncertainty must be positive and finite")
        value = float(peak.position)
        angle, angle_error = None, None
        if input_kind == "two_theta":
            if value >= 180:
                continue
            angle, angle_error = value, float(error if error is not None else default_angle_error)
            q = float(q_from_two_theta(angle, wavelength))
            tol = float(_angle_tolerance(angle, angle_error, wavelength))
        else:
            q = 1.0 / value ** 2 if input_kind == "d" else value
            if error is None:
                tol = max(q_absolute, q_relative * q)
            elif input_kind == "d":
                tol = max(abs(q - 1.0 / max(value - error, 1e-12) ** 2), abs(q - 1.0 / (value + error) ** 2))
            else:
                tol = float(error)
            if wavelength is not None:
                angle = float(two_theta(q, wavelength))
                angle = angle if math.isfinite(angle) else None
        rows.append((q, index, value, angle, angle_error, tol, peak.intensity, peak.label))
    rows.sort(key=lambda row: row[0])
    has_angle = bool(rows) and all(row[3] is not None for row in rows)
    return ObservedLines(
        index=np.array([r[1] for r in rows], dtype=int),
        position=np.array([r[2] for r in rows], dtype=float),
        two_theta=np.array([r[3] for r in rows], dtype=float) if has_angle else None,
        tol_two_theta=np.array([r[4] for r in rows], dtype=float) if input_kind == "two_theta" else None,
        q0=np.array([r[0] for r in rows], dtype=float),
        tol0=np.array([r[5] for r in rows], dtype=float),
        intensity=tuple(None if r[6] is None else float(r[6]) for r in rows),
        label=tuple(r[7] for r in rows), wavelength=wavelength,
        shiftable=input_kind == "two_theta")


def same_powder_pattern(calc_a: np.ndarray, calc_b: np.ndarray, q_obs: np.ndarray,
                        tol_obs: np.ndarray, top: float, factor: float = 2.0) -> bool:
    """Two cells predict the same powder lines up to ``top``: every calculated
    line of one lies within ``factor`` line tolerances of a line of the other.
    Both sets of positions come from refinements with errors of about one
    tolerance, hence the factor 2 (lattice metric singularities)."""
    margin = top + 3 * factor * float(np.interp(top, q_obs, tol_obs))
    a, b = calc_a[calc_a <= top], calc_b[calc_b <= top]
    if a.size == 0 or b.size == 0:
        return False
    # Lines just below Q_N in one cell may lie just above it in the other.
    for x, y in ((a, calc_b[calc_b <= margin]), (b, calc_a[calc_a <= margin])):
        pos = np.clip(np.searchsorted(y, x), 1, max(y.size - 1, 1))
        nearest = np.minimum(np.abs(y[np.minimum(pos, y.size - 1)] - x), np.abs(y[pos - 1] - x))
        if np.any(nearest > factor * np.interp(x, q_obs, tol_obs)):
            return False
    return True


SYSTEMS_BY_NUMBER = ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
                     (142, "tetragonal"), (194, "hexagonal"), (230, "cubic"))


def conventional_cell(primitive_reciprocal_metric, relative: float):
    """Standard conventional cell of a lattice (spglib, tolerance ``relative``
    on lengths): reciprocal metric, centring letter and crystal system."""
    from spglib import get_symmetry_dataset, standardize_cell
    direct = np.linalg.inv(np.asarray(primitive_reciprocal_metric, dtype=float))
    basis = np.linalg.cholesky(direct)
    symprec = max(2.0 * relative * float(np.sqrt(np.max(np.diag(direct)))), 1e-5)
    cell = (basis, [[0.0, 0.0, 0.0]], [1])
    dataset = get_symmetry_dataset(cell, symprec=symprec)
    standard = standardize_cell(cell, to_primitive=False, no_idealize=True, symprec=symprec)
    if dataset is None or standard is None:
        return np.asarray(primitive_reciprocal_metric, dtype=float), "P", "triclinic"
    lattice = np.asarray(standard[0], dtype=float)
    system = next(name for limit, name in SYSTEMS_BY_NUMBER if int(dataset.number) <= limit)
    centring = dataset.international[0]
    return np.linalg.inv(lattice @ lattice.T), centring, system
