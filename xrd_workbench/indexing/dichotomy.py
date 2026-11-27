"""Exhaustive successive-dichotomy search in reciprocal-metric (Q) space.

Independent implementation of the successive-dichotomy search as described
by Boultif & Louër (1991, 2004) (method of Louër & Louër 1972):

* a parameter domain is kept while every observed line (but a tolerated
  number of spurious ones) lies within the calculated bounds
  [Q-(hkl) - ΔQ, Q+(hkl) + ΔQ] of some reflection, and is then bisected;
* the search is exhaustive within the input limits (cell lengths, volume,
  monoclinic angle, triclinic hkl constraints); no domain is discarded for
  any other reason;
* triclinic: |h|+|k|+|l| < 6 for the first five lines and < 9 for the others
  (Boultif & Louër 2004) and hypotheses for the hkl of the first two lines
  (1991 and 2004 papers); other systems consider every reflection a cell within the length
  limits can place below the last line;
* a branch is abandoned when two successive lines could only be indexed by
  the same reflection (Boultif & Louër 1991); with spurious lines allowed
  this uses up one of them;
* volume is searched in shells (400 Å³ by default) by the caller, smallest
  first.

The method works in Q space for all systems. Q(hkl) is linear in the
reciprocal-metric parameters, so the bounds of every domain are exact; the
1991 paper uses this parameterisation for triclinic lattices and direct
lengths and angle for the others, which describe the same search. Domains
are also shrunk by constraint propagation and resolved domains are finished
by least squares in the caller (see indexing_boultif_louer).

The module is numerical only: it returns parameter points with the
reflection assigned to every line. Refinement, figures of merit and the
choice among solutions belong to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np

# A domain is resolved when the narrowest reflection that can index each
# line is known to within this many line errors; least squares on the
# assignment finishes the job (instead of a fixed number of final levels).
RESOLUTION = 3.0

SYSTEM_ORDER = ("cubic", "tetragonal", "hexagonal", "orthorhombic", "monoclinic", "triclinic")
DIMENSIONS = {"cubic": 1, "tetragonal": 2, "hexagonal": 2, "orthorhombic": 3,
              "monoclinic": 4, "triclinic": 6}
DIAGONAL = {"cubic": 1, "tetragonal": 2, "hexagonal": 2, "orthorhombic": 3,
            "monoclinic": 3, "triclinic": 3}

# Hypotheses for the hkl of the first two lines in triclinic symmetry:
# the fourteen cases of Boultif & Louër (1991) and the additions of 2004.
TRICLINIC_FIRST_LINES = (
    ((1, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((1, 0, 0), (0, 1, -1)),
    ((1, 0, 0), (0, 2, 0)), ((1, -1, 0), (0, 1, 0)), ((2, 0, 0), (0, 1, 0)),
    ((1, 1, 0), (0, 0, 1)), ((2, 0, 0), (1, -1, 0)), ((1, 1, 0), (0, 0, 2)),
    ((2, 0, 0), (0, 1, -1)), ((1, 1, 0), (0, 2, 0)), ((1, -1, 0), (0, 1, 1)),
    ((1, 1, 0), (1, -1, 0)), ((2, 0, 0), (0, 2, 0)),
    ((1, 0, 0), (2, 1, 0)), ((1, 0, 0), (2, -1, 0)), ((1, 0, 0), (0, 1, 2)),
)


class SearchCancelled(Exception):
    pass


class SearchAborted(RuntimeError):
    """The safety limit on domains was reached; the search is incomplete."""


def coefficients(system: str, h: int, k: int, l: int) -> tuple[float, ...]:
    """Coefficients c with Q(hkl) = c · p for the system's parameters p."""
    if system == "cubic":
        return (float(h * h + k * k + l * l),)
    if system == "tetragonal":
        return (float(h * h + k * k), float(l * l))
    if system == "hexagonal":
        return (float(h * h + h * k + k * k), float(l * l))
    if system == "orthorhombic":
        return (float(h * h), float(k * k), float(l * l))
    if system == "monoclinic":   # b unique: p = (a*², b*², c*², a*c* cos β*)
        return (float(h * h), float(k * k), float(l * l), float(2 * h * l))
    # p = (a*², b*², c*², b*c* cos α*, a*c* cos β*, a*b* cos γ*)
    return (float(h * h), float(k * k), float(l * l),
            float(2 * k * l), float(2 * h * l), float(2 * h * k))


def metric(system: str, p) -> np.ndarray:
    """Reciprocal metric tensor G* for parameters p."""
    p = np.asarray(p, dtype=float)
    if system == "cubic":
        return np.diag([p[0]] * 3)
    if system == "tetragonal":
        return np.diag([p[0], p[0], p[1]])
    if system == "hexagonal":
        return np.array([[p[0], p[0] / 2, 0], [p[0] / 2, p[0], 0], [0, 0, p[1]]])
    if system == "orthorhombic":
        return np.diag(p[:3])
    if system == "monoclinic":
        return np.array([[p[0], 0, p[3]], [0, p[1], 0], [p[3], 0, p[2]]])
    return np.array([[p[0], p[5], p[4]], [p[5], p[1], p[3]], [p[4], p[3], p[2]]])


def metrics(system: str, p: np.ndarray) -> np.ndarray:
    """Reciprocal metric tensors for parameter rows p (n × dim)."""
    p = np.atleast_2d(np.asarray(p, dtype=float))
    g = np.zeros((p.shape[0], 3, 3))
    if system == "cubic":
        g[:, 0, 0] = g[:, 1, 1] = g[:, 2, 2] = p[:, 0]
    elif system in ("tetragonal", "hexagonal"):
        g[:, 0, 0] = g[:, 1, 1] = p[:, 0]
        g[:, 2, 2] = p[:, 1]
        if system == "hexagonal":
            g[:, 0, 1] = g[:, 1, 0] = p[:, 0] / 2
    elif system == "orthorhombic":
        g[:, 0, 0], g[:, 1, 1], g[:, 2, 2] = p[:, 0], p[:, 1], p[:, 2]
    elif system == "monoclinic":
        g[:, 0, 0], g[:, 1, 1], g[:, 2, 2] = p[:, 0], p[:, 1], p[:, 2]
        g[:, 0, 2] = g[:, 2, 0] = p[:, 3]
    else:
        g[:, 0, 0], g[:, 1, 1], g[:, 2, 2] = p[:, 0], p[:, 1], p[:, 2]
        g[:, 1, 2] = g[:, 2, 1] = p[:, 3]
        g[:, 0, 2] = g[:, 2, 0] = p[:, 4]
        g[:, 0, 1] = g[:, 1, 0] = p[:, 5]
    return g


def parameters(system: str, g) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    if system == "cubic":
        return np.array([np.trace(g) / 3])
    if system in ("tetragonal", "hexagonal"):
        return np.array([0.5 * (g[0, 0] + g[1, 1]), g[2, 2]])
    if system == "orthorhombic":
        return np.diag(g).copy()
    if system == "monoclinic":
        return np.array([g[0, 0], g[1, 1], g[2, 2], g[0, 2]])
    return np.array([g[0, 0], g[1, 1], g[2, 2], g[1, 2], g[0, 2], g[0, 1]])


@dataclass(frozen=True)
class Templates:
    """Distinct coefficient vectors (one per family of hkl with the same Q form)."""
    system: str
    coefficients: np.ndarray        # T × dim
    hkls: tuple[tuple[tuple[int, int, int], ...], ...]
    index_sum: np.ndarray           # smallest |h|+|k|+|l| in each family
    transposed: np.ndarray = field(default=None, compare=False, repr=False)
    transposed_abs: np.ndarray = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "transposed", np.ascontiguousarray(self.coefficients.T))
        object.__setattr__(self, "transposed_abs", np.ascontiguousarray(np.abs(self.coefficients.T)))


_TEMPLATE_CACHE: dict[tuple[str, int], Templates] = {}


def _build_templates(system: str, keep) -> Templates:
    grouped: dict[tuple[float, ...], list[tuple[int, int, int]]] = {}
    for hkl in keep:
        grouped.setdefault(coefficients(system, *hkl), []).append(hkl)
    families = [tuple(sorted(group, key=lambda t: (sum(map(abs, t)), [-v for v in t])))
                for group in grouped.values()]
    order = sorted(range(len(families)), key=lambda i: (sum(map(abs, families[i][0])),
                                                        families[i][0]))
    keys = list(grouped)
    return Templates(system, np.array([keys[i] for i in order], dtype=float),
                     tuple(families[i] for i in order),
                     np.array([sum(map(abs, families[i][0])) for i in order], dtype=int))


def _half_space(limit: int):
    for h, k, l in itertools.product(range(-limit, limit + 1), repeat=3):
        if (h, k, l) != (0, 0, 0) and next(v for v in (h, k, l) if v) > 0:
            yield h, k, l           # one of each Friedel pair


def templates(system: str, max_sum: int) -> Templates:
    """Reflections with |h|+|k|+|l| <= max_sum (triclinic constraint, Boultif & Louër 2004)."""
    key = ("sum", system, max_sum)
    if key not in _TEMPLATE_CACHE:
        _TEMPLATE_CACHE[key] = _build_templates(
            system, [t for t in _half_space(max_sum) if sum(map(abs, t)) <= max_sum])
    return _TEMPLATE_CACHE[key]


def index_box_templates(system: str, limit: int) -> Templates:
    """Every reflection with |h|, |k|, |l| <= limit."""
    key = ("box", system, limit)
    if key not in _TEMPLATE_CACHE:
        _TEMPLATE_CACHE[key] = _build_templates(system, list(_half_space(limit)))
    return _TEMPLATE_CACHE[key]


def search_templates(system: str, q_max: float, limits: "Limits") -> tuple[Templates, np.ndarray]:
    """Reflections the search must consider, and which may index the first lines.

    Triclinic: |h|+|k|+|l| < 6 for the first five lines and < 9 for the
    others (Boultif & Louër 2004; the 1991 version had 3 and 6). Other systems: every reflection that a cell
    within the length limits can place at or below the last line,
    |h| <= a_max |d*|max, without an index constraint.
    """
    if system == "triclinic":
        tpl = templates(system, limits.other_lines_max_sum)
        return tpl, tpl.index_sum <= limits.first_lines_max_sum
    limit = max(1, int(math.floor(limits.max_length * math.sqrt(q_max) + 1e-9)))
    full = index_box_templates(system, limit)
    lo, hi = initial_box(system, limits)
    coeff = full.coefficients
    lowest = np.clip(coeff, 0, None) @ lo + np.clip(coeff, None, 0) @ hi
    keep = lowest <= q_max
    key = ("search", system, limit, limits.min_length, limits.max_length, limits.max_beta_deg,
           round(q_max, 12))
    if key not in _TEMPLATE_CACHE:
        _TEMPLATE_CACHE[key] = Templates(system, coeff[keep],
                                         tuple(f for f, k in zip(full.hkls, keep) if k),
                                         full.index_sum[keep])
    tpl = _TEMPLATE_CACHE[key]
    return tpl, np.ones(tpl.coefficients.shape[0], dtype=bool)


@dataclass(frozen=True)
class Limits:
    min_length: float = 2.5
    max_length: float = 25.0
    max_volume: float = 2500.0
    max_beta_deg: float = 130.0          # monoclinic
    first_lines: int = 5
    first_lines_max_sum: int = 5         # |h|+|k|+|l| < 6
    other_lines_max_sum: int = 8         # |h|+|k|+|l| < 9
    spurious: int = 0
    shell_volume: float = 400.0
    max_depth: int = 80
    max_boxes: int = 30_000_000          # safety stop; reported, never silent


@dataclass
class SearchStats:
    boxes: int = 0
    leaves: int = 0
    shells: list = field(default_factory=list)


def _volume_bounds(system: str, lo: np.ndarray, hi: np.ndarray):
    """Bounds of det G* over boxes (rows); conservative for triclinic."""
    if system == "cubic":
        return lo[:, 0] ** 3, hi[:, 0] ** 3
    if system == "tetragonal":
        return lo[:, 0] ** 2 * lo[:, 1], hi[:, 0] ** 2 * hi[:, 1]
    if system == "hexagonal":
        return 0.75 * lo[:, 0] ** 2 * lo[:, 1], 0.75 * hi[:, 0] ** 2 * hi[:, 1]
    if system == "orthorhombic":
        return np.prod(lo[:, :3], axis=1), np.prod(hi[:, :3], axis=1)
    if system == "monoclinic":       # det = b*² (a*² c*² − D²), D ≥ 0
        return (lo[:, 1] * (lo[:, 0] * lo[:, 2] - hi[:, 3] ** 2),
                hi[:, 1] * (hi[:, 0] * hi[:, 2] - lo[:, 3] ** 2))
    # det = ABC + 2DEF − A D² − B E² − C F² by interval arithmetic.
    A, B, C, D, E, F = ((lo[:, i], hi[:, i]) for i in range(6))

    def mul(x, y):
        values = np.stack([x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]])
        return values.min(axis=0), values.max(axis=0)

    def square(x):
        low = np.where((x[0] <= 0) & (x[1] >= 0), 0.0, np.minimum(x[0] ** 2, x[1] ** 2))
        return low, np.maximum(x[0] ** 2, x[1] ** 2)

    abc, d_e_f = mul(mul(A, B), C), mul(mul(D, E), F)
    t1, t2, t3 = mul(A, square(D)), mul(B, square(E)), mul(C, square(F))
    return (abc[0] + 2 * d_e_f[0] - t1[1] - t2[1] - t3[1],
            abc[1] + 2 * d_e_f[1] - t1[0] - t2[0] - t3[0])


def _min_abs(lo, hi):
    return np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))


def _shape_ok(system: str, lo: np.ndarray, hi: np.ndarray, limits: Limits) -> np.ndarray:
    """Basis conventions removing redundant descriptions (necessary conditions)."""
    ok = np.ones(lo.shape[0], dtype=bool)
    if system == "orthorhombic":          # a ≤ b ≤ c  ⇔  a*² ≥ b*² ≥ c*²
        ok &= (hi[:, 0] >= lo[:, 1]) & (hi[:, 1] >= lo[:, 2])
    elif system == "monoclinic":          # a ≤ c, 90° ≤ β ≤ β_max
        ok &= hi[:, 0] >= lo[:, 2]
        cos_limit = -math.cos(math.radians(limits.max_beta_deg))
        ok &= lo[:, 3] <= cos_limit * np.sqrt(np.maximum(hi[:, 0] * hi[:, 2], 0))
        # Reduced setting of the ac net, |2 a·c| ≤ a² (then β ≤ 120°), which
        # every monoclinic lattice has; in reciprocal terms 2 a*c* cos β* ≤ c*².
        ok &= 2 * lo[:, 3] <= hi[:, 2]
    elif system == "triclinic":
        # Reduced reciprocal basis: a* ≤ b* ≤ c*, |2 b*·c*| ≤ b*²,
        # |2 a*·c*| ≤ a*², |2 a*·b*| ≤ a*². Every lattice has such a basis.
        ok &= (lo[:, 0] <= hi[:, 1]) & (lo[:, 1] <= hi[:, 2])
        ok &= 2 * _min_abs(lo[:, 3], hi[:, 3]) <= hi[:, 1]
        ok &= 2 * _min_abs(lo[:, 4], hi[:, 4]) <= hi[:, 0]
        ok &= 2 * _min_abs(lo[:, 5], hi[:, 5]) <= hi[:, 0]
    return ok


def initial_box(system: str, limits: Limits) -> tuple[np.ndarray, np.ndarray]:
    """Parameter ranges allowed by the cell-length and angle limits."""
    low, high = 1.0 / limits.max_length ** 2, 1.0 / limits.min_length ** 2
    if system == "hexagonal":
        return (np.array([4 / (3 * limits.max_length ** 2), low]),
                np.array([4 / (3 * limits.min_length ** 2), high]))
    if system == "monoclinic":
        top = high / math.sin(math.radians(limits.max_beta_deg)) ** 2
        cos_limit = -math.cos(math.radians(limits.max_beta_deg))
        return (np.array([low, low, low, 0.0]), np.array([top, high, top, cos_limit * top]))
    if system == "triclinic":
        # Reciprocal lengths of a cell with edges ≥ L_min and reduced angles
        # (≥ 60°) stay below 1/(L_min sin 60°)²; ≥ 1/L_max² always.
        top = high / math.sin(math.radians(60.0)) ** 2
        return (np.array([low, low, low, -top / 2, -top / 2, -top / 2]),
                np.array([top, top, top, top / 2, top / 2, top / 2]))
    dim = DIMENSIONS[system]
    return np.full(dim, low), np.full(dim, high)


def contract(lo, hi, coeff, q_low, q_high, passes=6):
    """Shrink a box so that coeff·p can lie in [q_low, q_high]; None if impossible."""
    lo, hi = lo.astype(float).copy(), hi.astype(float).copy()
    coeff = np.asarray(coeff, dtype=float)
    for _ in range(passes):
        changed = False
        for j in np.flatnonzero(np.abs(coeff) > 0):
            term_low = np.where(coeff >= 0, coeff * lo, coeff * hi)
            term_high = np.where(coeff >= 0, coeff * hi, coeff * lo)
            others_low = term_low.sum() - term_low[j]
            others_high = term_high.sum() - term_high[j]
            if coeff[j] > 0:
                new_lo, new_hi = (q_low - others_high) / coeff[j], (q_high - others_low) / coeff[j]
            else:
                new_lo, new_hi = (q_high - others_low) / coeff[j], (q_low - others_high) / coeff[j]
            if new_lo > lo[j] * (1 + 1e-12) + 1e-300:
                lo[j], changed = new_lo, True
            if new_hi < hi[j] * (1 - 1e-12) - 1e-300 or new_hi < hi[j] - 1e-15:
                hi[j], changed = new_hi, True
            if lo[j] > hi[j]:
                return None
        if not changed:
            break
    return lo, hi


@dataclass(frozen=True)
class Leaf:
    point: np.ndarray                  # parameters at the domain centre
    assignment: tuple[int, ...]        # template of each line, −1 unindexed


MAX_HITS = 4_000_000     # entries of the sparse hit list per evaluation batch


def _filter_rows(keep, rows, arrays, entries):
    """Keep a subset of boxes in the per-box arrays and the sparse hit list."""
    remap = np.cumsum(keep) - 1
    arrays = [a[keep] for a in arrays]
    hb, ht, ii = entries
    sel = keep[hb]
    return rows[keep], arrays, (remap[hb[sel]], ht[sel], ii[sel])


def _evaluate(system, lo, hi, tpl, q_low, q_high, tol, first, allowed_first, limits,
              det_low, det_high, need_detail, envelopes):
    """Feasibility of boxes; for survivors also contraction, resolution and
    split sensitivity. Reflections that can index each line are kept as a
    sparse list (box, reflection, line): an interval of Q only meets a
    contiguous run of the sorted observed lines."""
    ok = _shape_ok(system, lo, hi, limits)
    dlow, dhigh = _volume_bounds(system, lo, hi)
    ok &= (dhigh >= det_low) & (dlow <= det_high) & (dhigh > 0)
    index = np.flatnonzero(ok)
    if index.size == 0:
        return index, None
    lo, hi = lo[index], hi[index]
    coeff = tpl.coefficients
    # Exact interval bounds of c.p (up to rounding, ~1e-16 relative) from
    # the box centre and half-widths.
    centre = (0.5 * (lo + hi)) @ tpl.transposed
    spread = (0.5 * (hi - lo)) @ tpl.transposed_abs
    Qlo, Qhi = centre - spread, centre + spread
    relevant = Qlo.min(axis=0) <= q_high[-1]
    relevant_index = np.flatnonzero(relevant)
    Qlo, Qhi = Qlo[:, relevant], Qhi[:, relevant]
    coeff = coeff[relevant]
    first_mask = allowed_first[relevant]
    n_lines = q_low.size
    high_env, low_env = envelopes
    start = np.searchsorted(high_env, Qlo, side="left")
    stop = np.searchsorted(low_env, Qhi, side="right")
    start = np.where(first_mask[None, :], start, np.maximum(start, first))
    length = np.clip(stop - start, 0, None)
    # Cheap elimination on the (superset) coverage of each line.
    rr, cc = np.nonzero(length > 0)
    width_marks = index.size * (n_lines + 1)
    opening = rr * (n_lines + 1) + start[rr, cc]
    marks = (np.bincount(opening, minlength=width_marks)
             - np.bincount(opening + length[rr, cc], minlength=width_marks))
    cover = np.cumsum(marks.reshape(index.size, n_lines + 1), axis=1)[:, :n_lines]
    alive = (cover == 0).sum(axis=1) <= limits.spurious
    rows = np.flatnonzero(alive)
    if rows.size == 0:
        return index[:0], None
    Qlo, Qhi, start, length = Qlo[rows], Qhi[rows], start[rows], length[rows]
    total = int(length.sum())
    if total > MAX_HITS and rows.size > 16:
        half = rows.size // 2
        parts = [_evaluate(system, lo[rows[s]], hi[rows[s]], tpl, q_low, q_high, tol, first,
                           allowed_first, limits, det_low, det_high, need_detail, envelopes)
                 for s in (slice(0, half), slice(half, None))]
        found = [(index[rows[s]][i], d) for s, (i, d) in zip((slice(0, half), slice(half, None)), parts)
                 if d is not None]
        if not found:
            return index[:0], None
        detail = {key: np.concatenate([d[key] for _i, d in found]) for key in found[0][1]}
        return np.concatenate([i for i, _d in found]), detail
    bb, tt = np.nonzero(length > 0)
    runs = length[bb, tt]
    entry = np.repeat(np.arange(bb.size), runs)
    offsets = np.cumsum(runs) - runs
    ii = start[bb, tt][entry] + (np.arange(total) - offsets[entry])
    hb, ht = bb[entry], tt[entry]
    exact = (Qlo[hb, ht] <= q_high[ii]) & (Qhi[hb, ht] >= q_low[ii])
    entries = (hb[exact], ht[exact], ii[exact])
    B = rows.size

    def tallies(entries, B):
        hb, ht, ii = entries
        key = hb * n_lines + ii
        count = np.bincount(key, minlength=B * n_lines).reshape(B, n_lines)
        which = np.rint(np.bincount(key, weights=ht, minlength=B * n_lines)).astype(int)
        return count, which.reshape(B, n_lines)

    count, which = tallies(entries, B)
    uncovered = (count == 0).sum(axis=1)
    # Two successive (distinct) lines whose only possible reflection is the same.
    only = count == 1
    distinct = q_low[1:] > q_high[:-1]
    clashes = (only[:, 1:] & only[:, :-1] & (which[:, 1:] == which[:, :-1])
               & distinct[None, :]).sum(axis=1)
    # Each clash leaves one of the two lines unindexed (a spurious line).
    keep = uncovered + clashes <= limits.spurious
    uncovered = np.where(clashes > 0, -1, uncovered)    # no contraction below
    box_lo, box_hi = lo[rows].copy(), hi[rows].copy()
    rows, (Qlo, Qhi, count, which, uncovered, box_lo, box_hi), entries = _filter_rows(
        keep, rows, [Qlo, Qhi, count, which, uncovered, box_lo, box_hi], entries)
    # Constraint propagation: a line that only one reflection can index in
    # this domain must be indexed by it (no spurious line left to spend), so
    # the domain shrinks to the slab q_low <= c.p <= q_high. Only parameter
    # values without any solution are removed; the search stays exhaustive.
    must = uncovered >= limits.spurious
    b_idx, n_idx = np.nonzero((count == 1) & must[:, None])
    if b_idx.size:
        c = coeff[which[b_idx, n_idx]]
        lo_e, hi_e = box_lo[b_idx], box_hi[b_idx]
        term_low = np.where(c >= 0, c * lo_e, c * hi_e)
        term_high = np.where(c >= 0, c * hi_e, c * lo_e)
        others_low = term_low.sum(axis=1)[:, None] - term_low
        others_high = term_high.sum(axis=1)[:, None] - term_high
        ql, qh = q_low[n_idx][:, None], q_high[n_idx][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            new_lo = np.where(c > 0, (ql - others_high) / c,
                              np.where(c < 0, (qh - others_low) / c, -np.inf))
            new_hi = np.where(c > 0, (qh - others_low) / c,
                              np.where(c < 0, (ql - others_high) / c, np.inf))
        np.maximum.at(box_lo, b_idx, new_lo)
        np.minimum.at(box_hi, b_idx, new_hi)
        slack = 1e-12 * np.maximum(np.abs(box_hi), np.abs(box_lo)) + 1e-300
        feasible = (box_lo <= box_hi + slack).all(axis=1)
        box_lo = np.minimum(box_lo, box_hi)
        rows, (Qlo, Qhi, count, box_lo, box_hi), entries = _filter_rows(
            feasible, rows, [Qlo, Qhi, count, box_lo, box_hi], entries)
    B = rows.size
    hb, ht, ii = entries
    key = hb * n_lines + ii
    width = Qhi[hb, ht] - Qlo[hb, ht]
    narrowest = np.full(B * n_lines, np.inf)
    np.minimum.at(narrowest, key, width)
    narrowest = narrowest.reshape(B, n_lines)
    narrowest = np.where(count > 0, narrowest, 0.0)
    # A domain is resolved once each line has a single possible reflection
    # (or its narrowest candidate is known to within the line's error): the
    # cell then follows from least squares on that assignment, as after the
    # last dichotomy levels in the papers.
    resolved = ((count <= 1) | (narrowest <= RESOLUTION * tol[None, :])).all(axis=1)
    # Split along the parameters the still ambiguous lines depend on;
    # splitting others would multiply domains without resolving them.
    pending = (count > 1) & (narrowest > RESOLUTION * tol[None, :])
    sel = pending[hb, ii]
    weights = np.abs(coeff[ht[sel]])
    sensitivity = np.column_stack([np.bincount(hb[sel], weights=weights[:, d], minlength=B)
                                   for d in range(coeff.shape[1])]) if B else np.zeros((0, coeff.shape[1]))
    assignment = np.full((B, n_lines), -1, dtype=int)
    picked = resolved[hb] if not need_detail else np.ones(hb.size, dtype=bool)
    if picked.any():
        pb, pt, pi, pk = hb[picked], ht[picked], ii[picked], key[picked]
        distance = np.abs(0.5 * (Qlo[pb, pt] + Qhi[pb, pt]) - 0.5 * (q_low[pi] + q_high[pi]))
        order = np.argsort(pk + distance / (2.0 * distance.max() + 1e-300), kind="stable")
        sorted_key = pk[order]
        firsts = order[np.r_[True, sorted_key[1:] != sorted_key[:-1]]]
        assignment[pb[firsts], pi[firsts]] = relevant_index[pt[firsts]]
    detail = dict(resolved=resolved, sensitivity=sensitivity, lo=box_lo, hi=box_hi,
                  assignment=assignment)
    return index[rows], detail


def _spatial_order(values: np.ndarray, levels: int = 64) -> np.ndarray:
    """Order of boxes along a Morton (Z-order) curve of their log lower corners."""
    logs = np.log(np.maximum(values, 1e-300))
    low, high = logs.min(axis=0), logs.max(axis=0)
    cells = np.floor((logs - low) / np.maximum(high - low, 1e-300) * (levels - 1)).astype(np.int64)
    key = np.zeros(values.shape[0], dtype=np.int64)
    for bit in range(int(math.log2(levels))):
        for axis in range(values.shape[1]):
            key |= ((cells[:, axis] >> bit) & 1) << (bit * values.shape[1] + axis)
    return np.argsort(key, kind="stable")


def search(system: str, q: np.ndarray, tol: np.ndarray, limits: Limits, *,
           volume_range: tuple[float, float] | None = None,
           box: tuple[np.ndarray, np.ndarray] | None = None,
           cancel=None, progress=None, stats: SearchStats | None = None,
           chunk: int = 2048) -> list[Leaf]:
    """Resolved domains of one system within a volume range (one per assignment)."""
    stats = stats if stats is not None else SearchStats()
    q = np.asarray(q, dtype=float)
    tol = np.asarray(tol, dtype=float)
    tpl, allowed_first = search_templates(system, float(q[-1] + tol[-1]), limits)
    q_low, q_high = q - tol, q + tol
    # Monotone envelopes: the lines an interval of Q can meet lie in one run.
    envelopes = (np.maximum.accumulate(q_high), np.minimum.accumulate(q_low[::-1])[::-1])
    first = min(limits.first_lines, q.size)
    vmin, vmax = volume_range or (0.0, limits.max_volume)
    det_low = 1.0 / vmax ** 2
    det_high = math.inf if vmin <= 0 else 1.0 / vmin ** 2
    lo, hi = box if box is not None else initial_box(system, limits)
    lo, hi = np.atleast_2d(lo).astype(float), np.atleast_2d(hi).astype(float)
    positive_axis = np.zeros(lo.shape[1], dtype=bool)
    positive_axis[:DIAGONAL[system]] = True
    leaves: dict[tuple[int, ...], np.ndarray] = {}
    for depth in range(limits.max_depth + 1):
        if lo.shape[0] == 0:
            break
        survivors_lo, survivors_hi, survivors_sense = [], [], []
        if lo.shape[0] > chunk:
            # Neighbouring domains share their candidate reflections; grouping
            # them keeps the per-batch reflection list short.
            order = _spatial_order(lo[:, :DIAGONAL[system]])
            lo, hi = lo[order], hi[order]
        for start in range(0, lo.shape[0], chunk):
            if cancel is not None:
                cancel()
            blo, bhi = lo[start:start + chunk], hi[start:start + chunk]
            stats.boxes += blo.shape[0]
            if stats.boxes > limits.max_boxes:
                raise SearchAborted(system)
            index, detail = _evaluate(system, blo, bhi, tpl, q_low, q_high, tol, first,
                                      allowed_first, limits, det_low, det_high,
                                      depth == limits.max_depth, envelopes)
            if detail is None:
                continue
            blo, bhi = detail["lo"], detail["hi"]
            done = detail["resolved"] | (depth == limits.max_depth)
            for row in np.flatnonzero(done):
                key = tuple(int(v) for v in detail["assignment"][row])
                if key not in leaves:
                    leaves[key] = 0.5 * (blo[row] + bhi[row])
            more = ~done
            survivors_lo.append(blo[more]); survivors_hi.append(bhi[more])
            survivors_sense.append(detail["sensitivity"][more])
        if not survivors_lo:
            break
        lo, hi = np.concatenate(survivors_lo), np.concatenate(survivors_hi)
        sense = np.concatenate(survivors_sense)
        if lo.shape[0] == 0:
            break
        # Bisect each domain along the parameter with the largest effect on the
        # reflections that can still index its lines. Diagonal parameters
        # (positive) are halved geometrically, so large and small cells reach
        # the same relative precision; parameters no candidate reflection
        # depends on (e.g. a short axis in a dominant zone) are not split.
        geometric = positive_axis[None, :] & (lo > 0)
        span = np.where(geometric, np.log(np.maximum(hi, 1e-300) / np.maximum(lo, 1e-300))
                        * 0.5 * (lo + hi), hi - lo)
        axis = np.argmax(span * sense, axis=1)
        rows = np.arange(lo.shape[0])
        low_value, high_value = lo[rows, axis], hi[rows, axis]
        mid = np.where(geometric[rows, axis], np.sqrt(np.maximum(low_value * high_value, 0)),
                       0.5 * (low_value + high_value))
        lo1, hi1, lo2, hi2 = lo.copy(), hi.copy(), lo.copy(), hi.copy()
        hi1[rows, axis] = mid
        lo2[rows, axis] = mid
        lo, hi = np.concatenate([lo1, lo2]), np.concatenate([hi1, hi2])
        if progress is not None:
            progress(depth, lo.shape[0])
    stats.leaves += len(leaves)
    return [Leaf(point, key) for key, point in leaves.items()]


def shells(low: float, high: float, step: float) -> list[tuple[float, float]]:
    edges = list(np.arange(low, high, step)) + [high]
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def minimum_volume(system: str, limits: Limits) -> float:
    lo, hi = initial_box(system, limits)
    dlow, dhigh = _volume_bounds(system, lo[None], hi[None])
    return 1.0 / math.sqrt(float(dhigh[0])) if dhigh[0] > 0 else 0.0


def triclinic_boxes(q, tol, limits: Limits):
    """Initial domains for each first-two-lines hypothesis, contracted on those lines."""
    lo0, hi0 = initial_box("triclinic", limits)
    boxes = []
    for first, second in TRICLINIC_FIRST_LINES:
        lo, hi = lo0, hi0
        for (h, k, l), qi, ti in ((first, q[0], tol[0]), (second, q[1], tol[1])):
            contracted = contract(lo, hi, coefficients("triclinic", h, k, l), qi - ti, qi + ti)
            if contracted is None:
                lo = None
                break
            lo, hi = contracted
        if lo is not None:
            boxes.append(((first, second), lo, hi))
    return boxes
