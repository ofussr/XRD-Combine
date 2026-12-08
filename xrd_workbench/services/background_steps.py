"""Detection of sharp steps in a measured background.

Two sources of candidates are combined:

* **Filter edges.** The white-radiation streak of a strong reflection is cut
  by the K absorption edge of the β filter (Ni for Cu radiation). Its angle
  follows from the reflection's position, so the data need only confirm it.
* **Data.** Any other abrupt level change (attenuator or detector range
  change, an edge of an unidentified reflection). These need a stricter test
  because the flank of a narrow peak also looks like a jump.

A candidate is accepted when a local model "smooth curve + smoothed step"
explains the data, the step is sharp (width comparable to the instrument
resolution, not to a peak width) and the new level persists beyond the
transition. Results are suggestions for the user to confirm. No Qt imports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from .timings import timed_stage
from scipy.special import erf

# Kα1 wavelength of the anode -> K edge of its usual β filter, in Å.
FILTER_EDGES = {
    1.54056: ("Ni", 1.48791),   # Cu
    1.78897: ("Fe", 1.74334),   # Co
    0.70932: ("Zr", 0.68887),   # Mo
    2.28970: ("V", 2.26869),    # Cr
    1.93604: ("Mn", 1.89607),   # Fe
}

WINDOW = 0.25          # degrees on each side used to judge a step
PERSIST = (0.10, 0.40)  # interval after the step that must keep the new level


@dataclass(frozen=True)
class StepCandidate:
    position: float
    height: float          # level change, positive when intensity rises with angle
    width: float           # Gaussian sigma of the transition
    significance: float    # height / its standard error
    source: str            # "edge" or "data"
    parent: float | None = None   # reflection whose filter edge this is
    persistence: float = 1.0
    reduced_chi2: float = 1.0


# ---------------------------------------------------------------- physics

def filter_edge(wavelength: float) -> tuple[str, float] | None:
    """The β-filter element and K edge for an anode Kα1 wavelength."""
    for known, edge in FILTER_EDGES.items():
        if abs(wavelength - known) <= 0.01 * known:
            return edge
    return None


def filter_edge_angle(two_theta: float, *, wavelength: float = 1.54056,
                      edge: float | None = None) -> float:
    """Angle at which the filter edge cuts the white-radiation streak of a
    reflection observed at ``two_theta`` with ``wavelength``."""
    if edge is None:
        known = filter_edge(wavelength)
        if known is None:
            return float("nan")
        edge = known[1]
    spacing = wavelength / (2.0 * np.sin(np.radians(two_theta) / 2.0))
    ratio = edge / (2.0 * spacing)
    if not 0.0 < ratio < 1.0:
        return float("nan")
    return float(2.0 * np.degrees(np.arcsin(ratio)))


def strong_reflections(x: np.ndarray, y: np.ndarray, *, contrast: float = 5.0,
                       limit: int = 20) -> list[float]:
    """Positions of sharp reflections much stronger than their surroundings."""
    step = float(np.median(np.diff(x)))
    floor = median_filter(y, size=max(int(round(2.0 / step)) | 1, 3), mode="nearest")
    smooth = median_filter(y, size=3, mode="nearest")
    excess = smooth / np.maximum(floor, 1.0)
    indices, properties = find_peaks(excess, height=contrast,
                                     distance=max(int(round(0.3 / step)), 1))
    order = np.argsort(properties["peak_heights"])[::-1][:limit]
    return sorted(float(x[indices[i]]) for i in order)


# ------------------------------------------------------------ local tests

def _weights(y: np.ndarray) -> np.ndarray:
    return 1.0 / np.maximum(np.abs(y), 1.0)


def _line_scan(x, y, window, gap, grid):
    """Jump significance on a grid from weighted lines fitted on each side.

    Uses prefix sums, so the cost is linear in the number of points.
    """
    w = _weights(y)
    centre = float(np.mean(x))
    u = x - centre
    sums = [np.r_[0.0, np.cumsum(v)] for v in (w, w * u, w * u * u, w * y, w * u * y)]
    positions = np.arange(x[0] + window + gap, x[-1] - window - gap, grid)

    def side(low, high, at):
        i0 = np.searchsorted(x, low, side="left")
        i1 = np.searchsorted(x, high, side="right")
        s0, s1, s2, sy, sxy = (s[i1] - s[i0] for s in sums)
        det = s0 * s2 - s1 * s1
        ok = (i1 - i0 >= 10) & (det > 0)
        det = np.where(ok, det, 1.0)
        slope = (s0 * sxy - s1 * sy) / det
        intercept = (s2 * sy - s1 * sxy) / det
        t = at - centre
        value = intercept + slope * t
        variance = (s2 - 2.0 * s1 * t + s0 * t * t) / det
        return value, variance, ok

    left, vl, okl = side(positions - gap - window, positions - gap, positions)
    right, vr, okr = side(positions + gap, positions + gap + window, positions)
    z = np.where(okl & okr, (right - left) / np.sqrt(np.maximum(vl + vr, 1e-300)), 0.0)
    return positions, z


def _step_model(params, u):
    a, b, c, height, shift, width = params
    return (a + b * u + c * u * u
            + height * 0.5 * (1.0 + erf((u - shift) / (np.sqrt(2.0) * width))))


def examine_step(x: np.ndarray, y: np.ndarray, near: float, *,
                 window: float = WINDOW, freedom: float = 0.06) -> StepCandidate | None:
    """Fit "quadratic + smoothed step" around ``near``; None if it cannot."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    inside = np.abs(x - near) <= window
    if np.count_nonzero(inside) < 16:
        return None
    u, values = x[inside] - near, y[inside]
    w = np.sqrt(_weights(values))
    quarter = max(values.size // 4, 2)
    low, high = float(np.mean(values[:quarter])), float(np.mean(values[-quarter:]))
    step = float(np.median(np.diff(x)))
    lower = [-np.inf, -np.inf, -np.inf, -np.inf, -freedom, max(step / 2.0, 1e-4)]
    upper = [np.inf, np.inf, np.inf, np.inf, freedom, 0.3]
    start = [low, 0.0, 0.0, high - low, 0.0, max(0.02, step)]
    try:
        fit = least_squares(lambda p: (_step_model(p, u) - values) * w, start,
                            bounds=(lower, upper), x_scale="jac", max_nfev=400)
    except ValueError:
        return None
    if not fit.success:
        return None
    a, b, c, height, shift, width = fit.x
    reduced = float(fit.fun @ fit.fun) / max(values.size - 6, 1)
    try:
        covariance = np.linalg.inv(fit.jac.T @ fit.jac) * max(reduced, 1.0)
        error = float(np.sqrt(max(covariance[3, 3], 1e-300)))
    except np.linalg.LinAlgError:
        return None
    position = near + shift
    # Does the new level persist after the transition, or return like a peak flank?
    after = (x >= position + PERSIST[0]) & (x <= position + PERSIST[1])
    if np.count_nonzero(after) >= 5 and height != 0:
        span = x[after] - near
        before = a + b * span + c * span * span   # the curve without the step
        persistence = float(np.median(y[after] - before) / height)
    else:
        persistence = 1.0
    return StepCandidate(float(position), float(height), float(width),
                         float(height / error), "data", None, persistence, reduced)


def _is_step(candidate: StepCandidate | None, *, sharpness: float, significance: float,
             chi_max: float, persistence: float) -> bool:
    return (candidate is not None
            and candidate.width <= sharpness
            and abs(candidate.significance) >= significance
            and candidate.reduced_chi2 <= chi_max
            and candidate.persistence >= persistence)


# --------------------------------------------------------------- detection

@timed_stage("background.detect_steps")
def detect_steps(x: np.ndarray, y: np.ndarray, *, wavelength: float | None = 1.54056,
                 reflections: list[float] | None = None,
                 ignored=(), data_significance: float = 10.0,
                 edge_significance: float = 5.0) -> list[StepCandidate]:
    """Suggest background steps, strongest evidence first within each source.

    ``reflections`` are positions of strong reflections whose filter edges are
    checked; by default they are found in the data. ``ignored`` intervals
    (saturated substrate reflections) are not searched for data steps, but
    filter edges inside them are still tested.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 50 or np.any(np.diff(x) <= 0):
        return []
    step = float(np.median(np.diff(x)))
    sharpness = max(0.035, 4.0 * step)
    found: list[StepCandidate] = []

    def taken(position):
        return any(abs(position - item.position) < WINDOW for item in found)

    # 1. Filter edges of strong reflections: a low threshold suffices because
    #    the position is predicted, but the level must rise with angle.
    if wavelength is not None and filter_edge(wavelength) is not None:
        parents = strong_reflections(x, y) if reflections is None else list(reflections)
        for parent in parents:
            predicted = filter_edge_angle(parent, wavelength=wavelength)
            if not np.isfinite(predicted) or not x[0] + WINDOW < predicted < x[-1] - WINDOW:
                continue
            # A narrower window copes with the curved tail of the parent itself.
            for window in (WINDOW, 0.6 * WINDOW):
                candidate = examine_step(x, y, predicted, window=window, freedom=0.1)
                if (candidate is not None and candidate.height > 0
                        and _is_step(candidate, sharpness=sharpness,
                                     significance=edge_significance, chi_max=3.0,
                                     persistence=0.5)):
                    break
            else:
                continue
            if not taken(candidate.position):
                found.append(StepCandidate(candidate.position, candidate.height,
                                           candidate.width, candidate.significance,
                                           "edge", parent, candidate.persistence,
                                           candidate.reduced_chi2))

    # 2. Abrupt changes anywhere else: strict tests against peak flanks.
    gap = max(3.0 * step, 0.01)
    positions, z = _line_scan(x, y, WINDOW, gap, max(step, 0.005))
    blocked = np.zeros(positions.size, dtype=bool)
    for low, high in ignored:
        blocked |= (positions > min(low, high) - WINDOW) & (positions < max(low, high) + WINDOW)
    strength = np.where(blocked, 0.0, np.abs(z))
    indices, _ = find_peaks(strength, height=data_significance,
                            distance=max(int(round(2 * WINDOW / max(step, 0.005))), 1))
    for index in indices[np.argsort(strength[indices])[::-1]]:
        if taken(positions[index]):
            continue
        candidate = examine_step(x, y, float(positions[index]))
        if _is_step(candidate, sharpness=sharpness, significance=data_significance,
                    chi_max=2.0, persistence=0.5) and not taken(candidate.position):
            found.append(candidate)
    return sorted(found, key=lambda item: item.position)


def refine_step(x: np.ndarray, y: np.ndarray, near: float) -> StepCandidate:
    """Refine a step the user placed approximately (within about 0.1°)."""
    best = None
    for offset in (0.0, -0.08, 0.08):
        candidate = examine_step(x, y, near + offset, freedom=0.1)
        if candidate is not None and (best is None or
                                      abs(candidate.significance) > abs(best.significance)):
            best = candidate
    if best is None:
        raise ValueError("No step can be fitted here")
    return best


__all__ = ["StepCandidate", "FILTER_EDGES", "filter_edge", "filter_edge_angle",
           "strong_reflections", "examine_step", "detect_steps", "refine_step"]
