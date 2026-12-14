"""Joint refinement of a smooth background and Voigt components.

The background is a cubic B-spline whose curvature is penalised. Near each
component the penalty is raised so that the background cannot form a bend
narrower than ``KAPPA`` times that component's FWHM: a feature the user has
declared a peak is therefore not absorbed back into the background. Optional
level hints from the draw gesture act as soft constraints.

All components and the background are refined together against the original
measurement, with noise weights computed from the model. See FITTING_SPEC.md.
No Qt imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, lsq_linear, nnls
from scipy.sparse.linalg import spsolve
from scipy.special import erf, erfcx, voigt_profile, wofz

from .background import estimate_background, estimate_search_background
from .spectral_lines import Companion, companion_center, companion_slope
from .timings import timed_stage, stage

KAPPA = 4.0            # minimum background bend, in FWHM of a nearby component
REACH = 1.0            # stiff region around a component, in its FWHM
BASE_BEND = 4.0        # minimum background bend away from components, in spacing
HINT_FRACTION = 0.15   # level-hint uncertainty, fraction of the drawn peak height
ROBUST_SCALE = 3.0     # robust threshold for data residuals, in noise sigma
PROFILE_WINDOW = 60.0   # profiles are evaluated within this many FWHM of the centre
# Reweighting passes (robust weights, noise model) and their stopping rule:
# the previous pass's solution may fit the current pass's objective worse by
# at most CHI2_TOLERANCE (a joint shift of all parameters below ~0.1 σ).
OUTER_PASSES = 25
OSCILLATION_RATIO = 0.5  # change not below this share of two passes before: average
CHI2_TOLERANCE = 0.01
RELATIVE_PRECISION = 1e-4   # data are never more precise than this fraction of the level
PARAMETERS = ("height", "center", "sigma", "gamma", "asymmetry")
ASYMMETRY_LIMIT = 5.0  # largest ratio between the left and right widths


class JointFitError(ValueError):
    """The refinement could not produce a usable result."""


class FitCancelled(Exception):
    """The caller asked the refinement to stop."""


@dataclass(frozen=True)
class JointFitProgress:
    passes: float
    struggling: bool = False
    uncertainty: bool = False


@dataclass(frozen=True)
class ComponentSeed:
    center: float
    height: float
    sigma: float
    gamma: float
    key: int | None = None
    # None: symmetric Voigt. A number: split Voigt whose low-angle widths are
    # this many times the high-angle widths (starting value, refined).
    asymmetry: float | None = None
    # Largest Gaussian σ and Lorentzian γ allowed; None: five times the
    # seed's FWHM. A caller refining in several rounds passes the limit of
    # the first round, so the widths cannot grow without bound.
    widest: float | None = None
    # A second spectral line (Kα2) with the same widths, at the position and
    # area ratio the Companion gives; height, centre and widths are Kα1's.
    companion: Companion | None = None


@dataclass(frozen=True)
class LevelHint:
    """The user's statement that the background near ``center`` is ``level``."""
    center: float
    level: float
    peak_height: float


@dataclass(frozen=True)
class FittedComponent:
    key: int | None
    center: float
    height: float
    sigma: float
    gamma: float
    fwhm: float
    area: float
    errors: dict[str, float] = field(default_factory=dict)
    asymmetry: float | None = None   # left/right width ratio of a split Voigt
    # Kα1 + Kα2 doublet: the other fields describe Kα1 alone.
    companion: Companion | None = None

    @property
    def companion_center(self) -> float | None:
        if self.companion is None:
            return None
        return companion_center(self.center, self.companion.wavelength_ratio)

    @property
    def companion_area(self) -> float | None:
        return None if self.companion is None else self.companion.intensity_ratio * self.area

    def seed(self) -> ComponentSeed:
        return ComponentSeed(self.center, self.height, self.sigma, self.gamma, self.key,
                             self.asymmetry, companion=self.companion)

    def values(self, x: np.ndarray) -> np.ndarray:
        return self.height * line_shape(np.asarray(x, dtype=float), self.center, self.sigma,
                                        self.gamma, self.asymmetry or 1.0, self.companion)


@dataclass(frozen=True)
class JointFitResult:
    status: str                 # "converged" or "limit"
    message: str
    components: tuple[FittedComponent, ...]
    knots: np.ndarray
    coefficients: np.ndarray
    noise: tuple[float, float]  # variance = a + k * max(model, 0)
    reduced_chi2: float
    evaluations: int
    steps: tuple[tuple[float, float, float], ...] = ()  # position, width, height

    @property
    def converged(self) -> bool:
        return self.status == "converged"

    def background(self, coordinates: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(coordinates, dtype=float),
                    self.knots[3], self.knots[-4])
        values = BSpline(self.knots, self.coefficients, 3, extrapolate=False)(x)
        for position, width, height in self.steps:
            values = values + height * _step(np.asarray(coordinates, dtype=float),
                                             position, width)
        return values

    def model(self, coordinates: np.ndarray) -> np.ndarray:
        x = np.asarray(coordinates, dtype=float)
        total = self.background(x)
        for item in self.components:
            total = total + item.values(x)
        return total


# ---------------------------------------------------------------- profiles

def voigt(x: np.ndarray, height: float, center: float,
          sigma: float, gamma: float) -> np.ndarray:
    return height * voigt_profile(x - center, sigma, gamma) / voigt_profile(0.0, sigma, gamma)


def shape(x: np.ndarray, center: float, sigma: float, gamma: float,
          ratio: float = 1.0) -> np.ndarray:
    """Unit-height (split) Voigt: low-angle widths are ``ratio`` times larger."""
    if ratio == 1.0:
        return voigt(x, 1.0, center, sigma, gamma)
    values = voigt(x, 1.0, center, sigma, gamma)
    left = x < center
    values[left] = voigt(x[left], 1.0, center, sigma * ratio, gamma * ratio)
    return values


def line_shape(x: np.ndarray, center: float, sigma: float, gamma: float,
               ratio: float = 1.0, companion: Companion | None = None) -> np.ndarray:
    """Unit-height first line plus, for a doublet, its second line.

    The second line has the same widths and asymmetry; its height is the
    intensity ratio (equal widths: the area ratio too).
    """
    values = shape(x, center, sigma, gamma, ratio)
    if companion is not None:
        second = companion_center(center, companion.wavelength_ratio)
        if np.isfinite(second):
            values = values + companion.intensity_ratio * shape(x, second, sigma, gamma, ratio)
    return values


# Coefficients of w'(z) in the tail: -(i/sqrt(pi)) z^-2 times a
# polynomial in z^-2. Differentiate DLMF 7.12.1 term by term.
_INV_SQRT_PI = 1.0 / np.sqrt(np.pi)
_FADDEEVA_SLOPE_TAIL = (
    1., 1.5, 3.75, 13.125, 59.0625, 324.84375, 2111.484375,
    15836.1328125, 134607.12890625,
)


def _faddeeva_tail_slope(z):
    inverse_squared = (1.0 / z) ** 2
    return (-1j * _INV_SQRT_PI * inverse_squared
            * np.polynomial.polynomial.polyval(inverse_squared, _FADDEEVA_SLOPE_TAIL))


def _shape_derivatives(x, center, sigma, gamma, ratio=1., *, asymmetric=False):
    """Derivatives of a unit-height split Voigt in solver column order.

    The left side uses the reduced displacement (x - center) / ratio.
    Chain-rule derivatives are with respect to center, sigma, gamma and,
    for a split profile, log(ratio). The profile is normalized at x = center,
    so the width derivatives include the derivative of that normalizer.
    """
    inverse_width = 1.0 / (np.sqrt(2.) * sigma)
    dx = x - center
    if asymmetric:
        left = dx < 0.
        center_scale = np.where(left, 1. / ratio, 1.)
        u = dx * (center_scale * inverse_width)
    else:
        center_scale = 1.
        u = dx * inverse_width
    eta = gamma * inverse_width
    z = u + 1j * eta
    w = wofz(z)
    norm = erfcx(eta)                       # w(i*eta), real and positive
    if eta >= 16.:
        w_prime = _faddeeva_tail_slope(z)
        norm_prime = -_faddeeva_tail_slope(1j * eta).imag
    else:
        # DLMF 7.10.2. The imaginary terms nearly cancel in the tails.
        w_prime = 2j * _INV_SQRT_PI - 2. * z * w
        norm_prime = 2. * eta * norm - 2. * _INV_SQRT_PI
        tail = u*u + eta*eta >= 256.
        if np.any(tail):
            w_prime[tail] = _faddeeva_tail_slope(z[tail])
    slope_u = w_prime.real / norm
    slope_eta = (-w_prime.imag - (w.real / norm) * norm_prime) / norm
    columns = (-slope_u * (center_scale * inverse_width),
               -(u * slope_u + eta * slope_eta) / sigma,
               slope_eta * inverse_width)
    if asymmetric:
        columns += (np.where(left, -u * slope_u, 0.),)
    return columns


def _line_derivatives(x, center, sigma, gamma, ratio=1., companion=None, *,
                      asymmetric=False):
    """Derivatives of line_shape: the second line moves with dc₂/dc₁."""
    columns = _shape_derivatives(x, center, sigma, gamma, ratio, asymmetric=asymmetric)
    if companion is None:
        return columns
    second = companion_center(center, companion.wavelength_ratio)
    if not np.isfinite(second):
        return columns
    extra = _shape_derivatives(x, second, sigma, gamma, ratio, asymmetric=asymmetric)
    slope = companion_slope(center, companion.wavelength_ratio)
    scale = companion.intensity_ratio
    return tuple(own + scale * (other * slope if j == 0 else other)
                 for j, (own, other) in enumerate(zip(columns, extra)))


def split_fwhm(sigma: float, gamma: float, ratio: float = 1.0) -> float:
    return voigt_fwhm(sigma, gamma) * (1.0 + ratio) / 2.0


def split_area(height: float, sigma: float, gamma: float, ratio: float = 1.0) -> float:
    return voigt_area(height, sigma, gamma) * (1.0 + ratio) / 2.0


def voigt_fwhm(sigma: float, gamma: float) -> float:
    """Olivero–Longbothum approximation, accurate to about 0.02 %."""
    gaussian = 2.0 * sigma * np.sqrt(2.0 * np.log(2.0))
    lorentzian = 2.0 * gamma
    return float(0.5346 * lorentzian + np.sqrt(0.2166 * lorentzian ** 2 + gaussian ** 2))


def voigt_area(height: float, sigma: float, gamma: float) -> float:
    return float(height / voigt_profile(0.0, sigma, gamma))


def widths_for_fwhm(fwhm: float) -> tuple[float, float]:
    """Equal Gaussian and Lorentzian widths giving the requested FWHM."""
    part = fwhm / (0.5346 + np.sqrt(0.2166 + 1.0))
    return part / (2.0 * np.sqrt(2.0 * np.log(2.0))), part / 2.0


def seed_from_gesture(center: float, half_width: float, top: float, level: float,
                      *, existing: float = 0.0,
                      key: int | None = None) -> tuple[ComponentSeed, LevelHint]:
    """Turn a draw gesture into a prepared component and a background hint.

    ``top`` is read on the measured curve, so the contribution of already
    accepted components at the centre (``existing``) is not counted twice.
    """
    if not np.all(np.isfinite((center, half_width, top, level, existing))):
        raise JointFitError("The drawn peak must have finite coordinates")
    height = top - level - existing
    if half_width <= 0 or height <= 0:
        raise JointFitError("Draw the peak from its top down to the background, with a width")
    sigma, gamma = widths_for_fwhm(2.0 * abs(half_width))
    return (ComponentSeed(float(center), float(height), sigma, gamma, key),
            LevelHint(float(center), float(level), float(height)))


# ------------------------------------------------------------------- noise

def _floor(y: np.ndarray) -> float:
    scale = float(np.nanmax(np.abs(y))) if y.size else 1.0
    return max((1e-6 * scale) ** 2, 1e-300)


def estimate_noise(x: np.ndarray, y: np.ndarray, segments: int = 24) -> tuple[float, float]:
    """Estimate ``variance = a + k * level`` from local second differences."""
    y = np.asarray(y, dtype=float)
    if y.size < 8:
        return float(np.var(y)) or 1.0, 0.0
    d = y[:-2] - 2.0 * y[1:-1] + y[2:]
    level = y[1:-1]
    parts = np.array_split(np.arange(d.size), max(2, min(segments, d.size // 6)))
    rows, values = [], []
    for part in parts:
        if part.size < 4:
            continue
        mad = np.median(np.abs(d[part] - np.median(d[part])))
        rows.append((1.0, max(float(np.median(level[part])), 0.0)))
        values.append((1.4826 * mad) ** 2 / 6.0)
    return _fit_variance(np.asarray(rows), np.asarray(values), _floor(y))


def _fit_variance(rows: np.ndarray, values: np.ndarray, floor: float) -> tuple[float, float]:
    if rows.size == 0:
        return floor, 0.0
    scale = np.array([1.0, max(float(np.max(rows[:, 1])), 1e-300)])
    solution, _ = nnls(rows / scale, values)
    a, k = solution / scale
    if a + k * float(np.median(rows[:, 1])) <= floor:
        a = max(float(np.median(values)), floor)
    return float(max(a, floor)), float(max(k, 0.0))


def _variance(noise, model: np.ndarray, floor: float) -> np.ndarray:
    """Point variance from the noise law, never below the data's precision.

    The relative term (``RELATIVE_PRECISION`` of the level) is negligible for
    counting data but keeps noiseless input (calculated patterns) from
    driving the noise estimate to zero, where the robust weights would
    oscillate without end.
    """
    level = np.maximum(model, 0.0)
    return np.maximum(noise[0] + noise[1] * level + (RELATIVE_PRECISION * model) ** 2, floor)


def _update_noise(model: np.ndarray, residual: np.ndarray, floor: float) -> tuple[float, float]:
    """Re-estimate the variance law from fit residuals binned by model level."""
    order = np.argsort(model)
    rows, values = [], []
    for part in np.array_split(order, max(2, min(12, model.size // 30))):
        if part.size < 10:
            continue
        rows.append((1.0, max(float(np.median(model[part])), 0.0)))
        # Median of a chi-square variable with one degree of freedom is 0.455.
        values.append(float(np.median(residual[part] ** 2)) / 0.4549)
    return _fit_variance(np.asarray(rows), np.asarray(values), floor)


# -------------------------------------------------------------- background

def _knots(x: np.ndarray, spacing: float, limit: int = 1500) -> np.ndarray:
    span = float(x[-1] - x[0])
    intervals = int(np.clip(np.ceil(span / spacing), 1, limit))
    inner = np.linspace(x[0], x[-1], intervals + 1)
    return np.r_[[x[0]] * 3, inner, [x[-1]] * 3]


def _design(x: np.ndarray, knots: np.ndarray) -> sparse.csr_matrix:
    return BSpline.design_matrix(np.clip(x, knots[3], knots[-4]), knots, 3).tocsr()


def _step(x: np.ndarray, position: float, width: float) -> np.ndarray:
    """A unit step smoothed over ``width`` (one Gaussian sigma)."""
    return 0.5 * (1.0 + erf((x - position) / (np.sqrt(2.0) * width)))


def _background_design(x: np.ndarray, knots: np.ndarray, steps) -> sparse.csr_matrix:
    """Columns: the spline, then one per step."""
    spline = _design(x, knots)
    columns = [_step(x, position, width) for position, width in steps]
    if not columns:
        return spline
    return sparse.hstack([spline, sparse.csr_matrix(np.column_stack(columns))]).tocsr()


def step_width(x: np.ndarray) -> float:
    """Default edge sharpness: a few data points, at least 0.01 degree."""
    return max(3.0 * float(np.median(np.diff(x))), 0.01)


def locate_step(x: np.ndarray, y: np.ndarray, near: float, *, window: float = 0.3) -> float:
    """Refine an approximate step position (see services.background_steps)."""
    from .background_steps import refine_step
    try:
        return refine_step(x, y, near).position
    except ValueError as exc:
        raise JointFitError(str(exc)) from exc


def filter_edge_angle(two_theta: float, *, wavelength: float = 1.54056,
                      edge: float | None = None) -> float:
    from .background_steps import filter_edge_angle as angle
    return angle(two_theta, wavelength=wavelength, edge=edge)


def initial_background(x: np.ndarray, y: np.ndarray, seeds, *, spacing: float,
                       excluded=(), steps=()) -> np.ndarray:
    """First estimate from the measurement minus the prepared components."""
    remainder = np.asarray(y, dtype=float).copy()
    for seed in seeds:
        remainder -= seed.height * line_shape(x, seed.center, seed.sigma, seed.gamma,
                                              seed.asymmetry or 1.0, seed.companion)
    estimate = estimate_background(x, remainder, axis_name="", spacing=spacing,
                                   excluded=tuple(excluded),
                                   steps=tuple(float(p) for p in steps))
    return estimate.values(x)


def _penalty(knots: np.ndarray, x: np.ndarray, weights: np.ndarray, components,
             spacing: float, excluded, steps=()) -> sparse.csr_matrix:
    """Second-difference penalty whose stiffness follows the component widths.

    Only the spline is penalised; steps are free.
    """
    m = knots.size - 4
    extra = len(steps)
    greville = np.array([knots[i + 1:i + 4].mean() for i in range(m)])[1:-1]
    h = float(np.median(np.diff(np.unique(knots))))
    step = float(np.median(np.diff(x)))
    points = max(h / step, 1.0)
    bend = np.full(greville.size, BASE_BEND * h)
    for center, left, right in components:
        near = (greville >= center - REACH * left) & (greville <= center + REACH * right)
        bend[near] = np.maximum(bend[near], KAPPA * (left + right) / 2.0)
    for low, high in excluded:
        inside = (greville >= low - h) & (greville <= high + h)
        bend[inside] = np.maximum(bend[inside], 50.0 * max(high - low, h))
    local_weight = np.interp(greville, x, weights)
    # A bend of length L is suppressed when the penalty on one wavelength
    # outweighs the data information it spans.
    strength = local_weight * points / (2.0 * np.sin(np.pi * np.minimum(h / bend, .5))) ** 4
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m + extra))
    return sparse.diags(np.sqrt(strength)) @ d2


# ------------------------------------------------------------------- fit

class _Problem:
    """Weighted, penalised least squares with the linear part solved exactly.

    For fixed centres and widths the model is linear in the spline
    coefficients and the peak heights; those are solved exactly (variable
    projection) so the optimiser only handles the shape parameters. Profiles
    are evaluated in a window around each peak, and the optimiser receives
    Kaufman's variable-projection Jacobian instead of finite differences of
    the whole model.
    """

    def __init__(self, x, y, design, knots, hints, hint_levels, layout, steps=()):
        self.x, self.y, self.design, self.knots = x, y, design, knots
        self.m = design.shape[1]
        # Lower bounds of the linear unknowns: background free, heights ≥ 0.
        self.lower = np.r_[np.full(self.m, -np.inf), np.zeros(len(layout))]
        self.layout = layout            # (offset, asymmetric, companion) per component
        self.count = len(layout)
        self.step = float(np.median(np.diff(x)))
        self.hints = hints
        self.hint_levels = hint_levels
        self.hint_design = (_background_design(np.array([h.center for h in hints]),
                                               knots, steps).toarray()
                            if hints else np.zeros((0, self.m)))
        self.cancelled = None           # optional callable; True aborts the fit
        self._cache = None
        self._held = None               # active set of the last bounded solve

    def set_weights(self, omega, penalty, hint_sigma):
        self.omega = omega
        self.penalty = penalty.tocsr()
        self.hint_sigma = hint_sigma
        weighted = (sparse.diags(omega) @ self.design).tocsr()
        self.normal_bb = ((weighted.T @ weighted) + (self.penalty.T @ self.penalty)).toarray()
        rhs = weighted.T @ (omega * self.y)
        if self.hints:
            scaled = self.hint_design / hint_sigma[:, None]
            self.normal_bb += scaled.T @ scaled
            rhs = rhs + scaled.T @ (self.hint_levels / hint_sigma)
        self.rhs_b = rhs
        self.weighted_design = weighted
        self.weighted_design_t = weighted.T.tocsr()
        self._cache = None

    def shapes(self, nonlinear):
        """(center, sigma, gamma, ratio) of each component."""
        result = []
        for offset, asymmetric, _companion in self.layout:
            center, sigma, gamma = nonlinear[offset:offset + 3]
            ratio = float(np.exp(nonlinear[offset + 3])) if asymmetric else 1.0
            result.append((center, sigma, gamma, ratio))
        return result

    def window(self, center, sigma, gamma, ratio, companion=None):
        fwhm = voigt_fwhm(sigma, gamma)
        left = max(PROFILE_WINDOW * fwhm * ratio, 50.0 * self.step)
        right = max(PROFILE_WINDOW * fwhm, 50.0 * self.step)
        low = high = center
        if companion is not None:
            second = companion_center(center, companion.wavelength_ratio)
            if np.isfinite(second):
                low, high = min(center, second), max(center, second)
        return (int(np.searchsorted(self.x, low - left)),
                int(np.searchsorted(self.x, high + right, side="right")))

    def companions(self):
        return [companion for _offset, _asymmetric, companion in self.layout]

    @timed_stage("fit.profiles")
    def profiles(self, nonlinear):
        """Unit-height profiles as a sparse (points × components) matrix."""
        rows, cols, values = [], [], []
        for i, (parameters, companion) in enumerate(zip(self.shapes(nonlinear),
                                                        self.companions())):
            a, b = self.window(*parameters, companion)
            rows.append(np.arange(a, b))
            cols.append(np.full(b - a, i))
            values.append(line_shape(self.x[a:b], *parameters, companion))
        if not rows:
            return sparse.csc_matrix((self.x.size, 0))
        return sparse.csc_matrix((np.concatenate(values),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(self.x.size, self.count))

    def _normal(self, profiles):
        wp = (sparse.diags(self.omega) @ profiles).tocsc()
        cross = np.asarray((self.weighted_design_t @ wp).todense())
        pp = np.asarray((wp.T @ wp).todense())
        normal = np.block([[self.normal_bb, cross], [cross.T, pp]])
        return normal, wp

    @timed_stage("fit.linear_coefficients")
    def solve(self, nonlinear):
        """Exact coefficients and heights for the given centres and widths."""
        key = np.asarray(nonlinear, dtype=float).tobytes()
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1], self._cache[2]
        if self.cancelled is not None and self.cancelled():
            raise FitCancelled()
        profiles = self.profiles(nonlinear)
        normal, wp = self._normal(profiles)
        rhs = np.r_[self.rhs_b, wp.T @ (self.omega * self.y)]
        free = np.ones(normal.shape[0], dtype=bool)
        theta = _solve_normal(normal, rhs, free)
        if np.any(theta < self.lower):
            theta, free = self._bounded_normal(normal, rhs, profiles)
        self._cache = (key, theta, profiles, normal, wp, free)
        return theta, profiles

    def _bounded_normal(self, normal, rhs, profiles):
        """Bounded solution from the normal equations (small and dense).

        ``normal = RᵀR`` turns the penalised least squares into the
        equivalent ``min ‖R θ − R⁻ᵀ rhs‖`` with as many rows as unknowns.
        Returns the solution and the unknowns not held at a bound.
        """
        scale = np.sqrt(np.maximum(np.diag(normal), 1e-300))
        # Active set started from the previous solution's: consecutive
        # solves during the optimisation rarely change it. Unknowns below
        # their (zero) bound are held; a held unknown whose gradient points
        # into the feasible side is released, one at a time.
        bounded = np.isfinite(self.lower)
        held = (self._held.copy() if self._held is not None and self._held.size == rhs.size
                else np.zeros(rhs.size, dtype=bool))
        tolerance = 1e-9 * max(float(np.max(np.abs(rhs / scale))), 1e-300)
        for _iteration in range(60):
            theta = _solve_normal(normal, rhs, ~held)
            infeasible = ~held & bounded & (theta < self.lower)
            if infeasible.any():
                held |= infeasible
                continue
            gradient = (normal @ theta - rhs) / scale
            release = held & (gradient < -tolerance)
            if not release.any():
                self._held = held
                return theta, ~held
            held[int(np.argmin(np.where(release, gradient, np.inf)))] = False
        try:
            factor = np.linalg.cholesky(normal / np.outer(scale, scale)).T
            target = np.linalg.solve(factor.T, rhs / scale)
            solution = lsq_linear(factor, target, bounds=(self.lower * scale, np.inf),
                                  method="bvls").x / scale
        except np.linalg.LinAlgError:
            solution = self._bounded(profiles)
        held = bounded & (solution <= self.lower + 1e-12 * np.maximum(np.abs(solution), 1.0))
        solution = np.where(held, self.lower, solution)
        self._held = held
        return solution, ~held

    def _bounded(self, profiles):
        wp = (sparse.diags(self.omega) @ profiles).tocsr()
        blocks = [[self.weighted_design, wp],
                  [self.penalty, sparse.csr_matrix((self.penalty.shape[0], self.count))]]
        if self.hints:
            blocks.append([sparse.csr_matrix(self.hint_design / self.hint_sigma[:, None]),
                           sparse.csr_matrix((len(self.hints), self.count))])
        matrix = sparse.bmat(blocks, format="csr")
        target = np.r_[self.omega * self.y, np.zeros(self.penalty.shape[0]),
                       self.hint_levels / self.hint_sigma if self.hints else []]
        lower = self.lower
        if matrix.shape[0] * matrix.shape[1] <= 20_000_000:
            # An exact solution keeps the optimiser's residuals smooth.
            return lsq_linear(matrix.toarray(), target, bounds=(lower, np.inf)).x
        return lsq_linear(matrix, target, bounds=(lower, np.inf), lsmr_tol=1e-12,
                          lsq_solver="lsmr").x

    def objective(self, model, coefficients) -> float:
        """Penalised weighted χ² of a model under the current weights."""
        total = float(np.sum((self.omega * (model - self.y)) ** 2))
        total += float(np.sum((self.penalty @ coefficients) ** 2))
        if self.hints:
            total += float(np.sum(((self.hint_design @ coefficients - self.hint_levels)
                                   / self.hint_sigma) ** 2))
        return total

    @timed_stage("fit.residual")
    def residual(self, nonlinear):
        theta, profiles = self.solve(nonlinear)
        c, heights = theta[:self.m], theta[self.m:]
        model = self.design @ c + profiles @ heights
        parts = [self.omega * (model - self.y), self.penalty @ c]
        if self.hints:
            parts.append((self.hint_design @ c - self.hint_levels) / self.hint_sigma)
        return np.concatenate(parts)

    @timed_stage("fit.jacobian")
    def jacobian(self, nonlinear):
        """Kaufman's variable-projection Jacobian: J = -(I - P) (dA/dθ) c."""
        theta, profiles = self.solve(nonlinear)
        _key, _theta, _profiles, normal, wp, free = self._cache
        heights = theta[self.m:]
        directions = self._directions(nonlinear, heights)
        # Remove what the exactly solved linear parameters can absorb.
        projected = np.r_[np.asarray((self.weighted_design_t @ directions).todense()),
                          np.asarray((wp.T @ directions).todense())]
        z = _solve_normal(normal, projected, free)
        zb, zh = z[:self.m], z[self.m:]
        data = directions.toarray() - self.weighted_design @ zb - wp @ zh
        parts = [data, -(self.penalty @ zb)]
        if self.hints:
            parts.append(-(self.hint_design @ zb) / self.hint_sigma[:, None])
        return np.vstack(parts)

    @timed_stage("fit.voigt_derivatives")
    def _directions(self, nonlinear, heights):
        """Assemble weighted profile derivative columns in sparse CSC order."""
        rows, values, bounds = [], [], [0]
        for (_, asymmetric, companion), height, parameters in zip(
                self.layout, heights, self.shapes(nonlinear), strict=True):
            count = 4 if asymmetric else 3
            if height == 0.:
                bounds.extend([bounds[-1]] * count)
                continue
            first, last = self.window(*parameters, companion)
            offset, length = bounds[-1], last - first
            bounds.extend(offset + j * length for j in range(1, count + 1))
            rows.extend([np.arange(first, last, dtype=np.int32)] * count)
            weight = self.omega[first:last] * height
            values.extend(weight * column for column in _line_derivatives(
                self.x[first:last], *parameters, companion, asymmetric=asymmetric))
        shape = (self.x.size, np.asarray(nonlinear).size)
        if not values:
            return sparse.csc_matrix(shape)
        return sparse.csc_matrix((np.concatenate(values), np.concatenate(rows),
                                  np.asarray(bounds)), shape=shape)

    @timed_stage("fit.uncertainty_jacobian")
    def full_jacobian(self, heights, nonlinear, minimum):
        """Jacobian in all parameters, for the covariance at the solution.

        Columns: background, then per component height, centre, sigma,
        gamma and, for a split Voigt, the logarithm of its width ratio.
        """
        data = [self.weighted_design.toarray()]
        for height, (offset, asymmetric, companion) in zip(heights, self.layout):
            size = 4 if asymmetric else 3
            own = np.array(nonlinear[offset:offset + size], dtype=float)
            def unit(values):
                ratio = float(np.exp(values[3])) if asymmetric else 1.0
                return line_shape(self.x, values[0], values[1], values[2], ratio, companion)
            base = unit(own)
            fwhm = voigt_fwhm(own[1], own[2])
            block = np.empty((self.x.size, size + 1))
            block[:, 0] = base
            for j in range(size):
                delta = 1e-6 * (max(abs(own[0]), fwhm) if j == 0 else
                                max(abs(own[j]), minimum) if j < 3 else 1.0)
                shifted = own.copy()
                shifted[j] += delta
                block[:, j + 1] = height * (unit(shifted) - base) / delta
            data.append(block * self.omega[:, None])
        top = np.hstack(data)
        width = top.shape[1] - self.m
        extra = [np.hstack([self.penalty.toarray(), np.zeros((self.penalty.shape[0], width))])]
        if self.hints:
            extra.append(np.hstack([self.hint_design / self.hint_sigma[:, None],
                                    np.zeros((len(self.hints), width))]))
        return np.vstack([top, *extra])


@timed_stage("fit.joint")
def joint_fit(x: np.ndarray, y: np.ndarray, seeds, *, spacing: float,
              hints=(), excluded=(), steps=(), ignored=(),
              background: np.ndarray | None = None,
              noise: tuple[float, float] | None = None,
              max_nfev: int = 200, cancelled=None, progress=None) -> JointFitResult:
    """Refine every component and the background against the measurement.

    ``background`` (values on ``x``) is the starting background; without it a
    first estimate is made from the measurement minus the seeds. Raises
    JointFitError for unusable input or a failed calculation. A result whose
    optimiser stopped at ``max_nfev`` has status ``"limit"``.

    ``steps`` are positions of sharp background steps (filter absorption
    edges, detector or attenuator changes). Each receives a free height; an
    entry may also be a ``(position, width)`` pair.

    ``ignored`` intervals are removed from the fit altogether (for example a
    saturated substrate reflection); the background is bridged smoothly
    across them by its stiffness.

    ``cancelled`` is an optional callable polled during the refinement; when
    it returns True, FitCancelled is raised and nothing is returned.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    seeds = tuple(seeds)
    hints = tuple(hints)
    if (x.ndim != 1 or x.shape != y.shape or x.size < 12
            or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or np.any(np.diff(x) <= 0)):
        raise JointFitError("The measurement needs a finite, increasing axis and 12 points")
    if not np.isfinite(spacing) or spacing <= 0:
        raise JointFitError("Background spacing must be positive")
    step = float(np.median(np.diff(x)))
    span = float(x[-1] - x[0])
    floor = _floor(y)
    knots = _knots(x, spacing)
    width = step_width(x)
    keep = np.ones(x.size, dtype=bool)
    for low, high in ignored:
        keep &= (x < min(low, high)) | (x > max(low, high))
    if np.count_nonzero(keep) < 12:
        raise JointFitError("Too few points remain outside the ignored intervals")
    if background is not None:
        background = np.asarray(background, dtype=float)
        if background.shape != keep.shape:
            raise JointFitError("The starting background must match the measurement")
        background = background[keep]
    x, y = x[keep], y[keep]
    steps = tuple((float(item), width) if np.isscalar(item) else (float(item[0]), float(item[1]))
                  for item in steps)
    for position, sharpness in steps:
        if not (x[0] < position < x[-1]) or not sharpness > 0:
            raise JointFitError("Each step must lie inside the measured range")
    design = _background_design(x, knots, steps)
    m = design.shape[1]
    spline_size = m - len(steps)
    count = len(seeds)

    minimum = max(step / 5.0, span * 1e-8)
    start, lower, upper, layout = [], [], [], []
    for seed in seeds:
        values = (seed.height, seed.center, seed.sigma, seed.gamma)
        if not np.all(np.isfinite(values)) or not x[0] < seed.center < x[-1]:
            raise JointFitError("Each component must lie inside the measured range")
        sigma, gamma = max(seed.sigma, minimum * 1.01), max(seed.gamma, minimum * 1.01)
        width = voigt_fwhm(sigma, gamma)
        reach = max(width, 5.0 * step)
        widest = (min(max(5.0 * width, 4.0 * step), span) if seed.widest is None
                  else min(max(float(seed.widest), 4.0 * step), span))
        layout.append((len(start), seed.asymmetry is not None, seed.companion))
        start += [seed.center, min(sigma, widest * .99), min(gamma, widest * .99)]
        lower += [max(x[0], seed.center - reach), minimum, minimum]
        upper += [min(x[-1], seed.center + reach), widest, widest]
        if seed.asymmetry is not None:
            limit = np.log(ASYMMETRY_LIMIT)
            ratio = float(seed.asymmetry) if seed.asymmetry > 0 else 1.0
            start.append(float(np.clip(np.log(ratio), -limit * .99, limit * .99)))
            lower.append(-limit)
            upper.append(limit)
    nonlinear = np.asarray(start, dtype=float)
    lower, upper = np.asarray(lower), np.asarray(upper)

    warm = background is not None
    if not warm and steps and not seeds and not excluded and not ignored:
        background = estimate_search_background(x, y, steps=steps)
    if background is None:
        background = initial_background(x, y, seeds, spacing=spacing, excluded=excluded,
                                        steps=[position for position, _width in steps])
    model = np.asarray(background, dtype=float) + sum(
        s.height * line_shape(x, s.center, s.sigma, s.gamma, s.asymmetry or 1.0, s.companion)
        for s in seeds)
    problem = _Problem(x, y, design, knots, hints,
                       np.array([h.level for h in hints]), layout, steps)
    problem.cancelled = cancelled
    counts = noise is None and bool(np.all(y >= 0) and np.all(y == np.round(y)))
    if noise is None:
        # Non-negative integers are raw detector counts: Poisson variance.
        noise = (0.25, 1.0) if counts else estimate_noise(x, y)

    evaluations, status, message = 0, "limit", ""
    previous = None
    robust = np.ones_like(x)
    def component_widths(values):
        rows = []
        for (center, sigma, gamma, ratio), companion in zip(problem.shapes(values),
                                                            problem.companions()):
            width = voigt_fwhm(sigma, gamma)
            rows.append((center, width * ratio, width))
            if companion is not None:
                second = companion_center(center, companion.wavelength_ratio)
                if np.isfinite(second):
                    rows.append((second, width * ratio, width))
        return np.array(rows).reshape(-1, 3)

    # The weights, the noise law and the stiff zones of each pass follow a
    # reference model: normally the last solution. The weights depend on the
    # solution (variance, robust weights, component widths in the penalty);
    # beside strong unaccepted reflections, or with a profile parameter that
    # has two nearly equal optima, they can drive the solution between two
    # states for ever. Once the passes stop improving (the change is not
    # smaller than two passes before), the reference becomes the running mean
    # of the solutions from then on; the mean converges, and so do the passes.
    reference, reference_widths = model, component_widths(nonlinear)
    model_sum, widths_sum, averaged = np.zeros_like(x), np.zeros_like(reference_widths), 0
    changes: list[float] = []
    if warm:
        # A supplied background with the seeds is usually a converged model
        # (repeated Do Fit, asymmetry trials): start the reweighting from it
        # instead of from uniform weights.
        if not counts:
            noise = _update_noise(model, y - model, floor)
        robust = _robust_weights((y - model) / np.sqrt(_variance(noise, model, floor)))
    struggling = False
    for _outer in range(OUTER_PASSES):
        variance = _variance(noise, reference, floor)
        omega = robust / np.sqrt(variance)
        widths = [tuple(row) for row in reference_widths]
        penalty = _penalty(knots, x, 1.0 / variance, widths, spacing, excluded, steps)
        hint_sigma = np.array([
            np.sqrt((HINT_FRACTION * h.peak_height) ** 2
                    + noise[0] + noise[1] * max(h.level, 0.0)) for h in hints])
        problem.set_weights(omega, penalty, hint_sigma)
        if count:
            jacobian = problem.jacobian
            if progress is not None:
                jacobian_calls = 0

                def report_jacobian(parameters):
                    nonlocal jacobian_calls
                    matrix = problem.jacobian(parameters)
                    jacobian_calls += 1
                    # Report work on the existing jacobian hook. Older
                    # SciPy versions do not have a solver callback.
                    fraction = jacobian_calls / (jacobian_calls + 8.)
                    progress(JointFitProgress(_outer + fraction, struggling))
                    return matrix

                jacobian = report_jacobian
            try:
                with _single_thread_blas(), stage("fit.nonlinear_solver"):
                    result = least_squares(problem.residual, np.clip(nonlinear, lower, upper),
                                           jac=jacobian, bounds=(lower, upper),
                                           method="trf", x_scale="jac", max_nfev=max_nfev)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                raise JointFitError(f"Refinement failed: {exc}") from exc
            evaluations += int(result.nfev)
            if not np.all(np.isfinite(result.x)) or result.status < 0:
                raise JointFitError(f"Refinement failed: {result.message}")
            nonlinear = result.x
            message = str(result.message)
            optimiser_status = int(result.status)
        else:
            # Background only: the problem is linear; reweighting is the iteration.
            evaluations += 1
            optimiser_status, message = 1, "Linear background fit"
        with _single_thread_blas():
            theta, profiles = problem.solve(nonlinear)
        model = design @ theta[:m] + profiles @ theta[m:]
        if averaged or (len(changes) >= 3 and changes[-1] > OSCILLATION_RATIO * changes[-3]):
            model_sum, widths_sum = model_sum + model, widths_sum + component_widths(nonlinear)
            averaged += 1
            reference, reference_widths = model_sum / averaged, widths_sum / averaged
        else:
            reference, reference_widths = model, component_widths(nonlinear)
        if not counts:
            noise = _update_noise(reference, y - reference, floor)
        robust = _robust_weights((y - reference) / np.sqrt(_variance(noise, reference, floor)))
        if optimiser_status == 0:
            message = "The optimiser reached its evaluation limit"
            break
        # Converged when the previous pass's solution is as good as this one
        # for this pass's objective: Δχ² below CHI2_TOLERANCE means every
        # parameter combination moved by less than about 0.1 of its standard
        # error. Unlike a pointwise model change, this ignores moves along
        # directions the data do not determine (two equal profile shapes)
        # and counts small coherent shifts of well-determined quantities.
        current = (model, theta[:m])
        if previous is not None:
            changes.append(abs(problem.objective(*previous) - problem.objective(*current)))
            if changes[-1] < CHI2_TOLERANCE:
                status = "converged"
                break
            if progress is not None:
                # Require the existing oscillation signal on two consecutive
                # comparisons before marking slow or oscillating convergence.
                struggling = len(changes) >= 4 and all(
                    new > max(CHI2_TOLERANCE, OSCILLATION_RATIO * old)
                    for old, new in zip(changes[-4:-2], changes[-2:], strict=True)
                )
        if progress is not None:
            progress(JointFitProgress(_outer + 1, struggling))
        previous = current
    else:
        message = (f"The background and components still changed after "
                   f"{OUTER_PASSES} reweighting passes")

    if progress is not None and status == "converged":
        progress(JointFitProgress(_outer + 1, uncertainty=True))
    theta, profiles = problem.solve(nonlinear)
    c, heights = theta[:m], theta[m:]
    model = design @ c + profiles @ heights
    variance = _variance(noise, model, floor)
    # Robust weights from the last pass: unaccepted reflections must not
    # inflate the error estimate of the accepted components.
    chi2 = float(np.sum(robust ** 2 * (y - model) ** 2 / variance))
    reduced = chi2 / max(float(np.sum(robust ** 2)) - nonlinear.size - count - m, 1.0)
    covariance = _covariance(problem.full_jacobian(heights, nonlinear, minimum), reduced)
    components = []
    offset = m
    for index, (height, (start_index, asymmetric, _companion)) in enumerate(zip(heights, layout)):
        size = 5 if asymmetric else 4
        block = covariance[offset:offset + size, offset:offset + size]
        offset += size
        values = np.r_[height, nonlinear[start_index:start_index + size - 1]]
        center, sigma, gamma = values[1:4]
        ratio = float(np.exp(values[4])) if asymmetric else 1.0
        errors = {name: float(np.sqrt(max(block[i, i], 0.0)))
                  for i, name in enumerate(PARAMETERS[:4])}
        if asymmetric:
            errors["asymmetry"] = ratio * float(np.sqrt(max(block[4, 4], 0.0)))
        def ratio_of(p):
            return float(np.exp(p[4])) if asymmetric else 1.0
        errors["fwhm"] = _derived_error(lambda p: split_fwhm(p[2], p[3], ratio_of(p)),
                                        values, block)
        errors["area"] = _derived_error(lambda p: split_area(p[0], p[2], p[3], ratio_of(p)),
                                        values, block)
        components.append(FittedComponent(
            seeds[index].key, float(center), float(height), float(sigma), float(gamma),
            split_fwhm(sigma, gamma, ratio), split_area(height, sigma, gamma, ratio), errors,
            ratio if asymmetric else None, seeds[index].companion))
    return JointFitResult(status, message, tuple(components), knots,
                          np.asarray(c[:spline_size], dtype=float), noise, reduced, evaluations,
                          tuple((position, sharpness, float(height)) for (position, sharpness), height
                                in zip(steps, c[spline_size:])))


def _single_thread_blas():
    """Small dense solves are slower with threaded BLAS, notably beside a GUI."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        from contextlib import nullcontext
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def _robust_weights(normalised: np.ndarray) -> np.ndarray:
    """Row scales for iteratively reweighted least squares.

    Points far above the model (an unaccepted reflection) lose influence
    quickly (Cauchy); points below it keep the gentler soft-L1 behaviour, so
    the background is not pushed up by peaks the user has not accepted.
    """
    z = normalised / ROBUST_SCALE
    above = z > 0
    weights = (1.0 + z * z) ** -0.25
    weights[above] = (1.0 + z[above] ** 2) ** -0.5
    return weights


def _solve_normal(normal: np.ndarray, rhs: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Solve the normal equations for the ``free`` unknowns; the rest are zero."""
    a = normal[np.ix_(free, free)]
    b = rhs[free]
    scale = np.sqrt(np.maximum(np.diag(a), 1e-300))
    shaped = scale if b.ndim == 1 else scale[:, None]
    try:
        part = np.linalg.solve(a / np.outer(scale, scale), b / shaped) / shaped
    except np.linalg.LinAlgError:
        part = np.linalg.lstsq(a, b, rcond=None)[0]
    result = np.zeros((normal.shape[0],) + b.shape[1:])
    result[free] = part
    return result


@timed_stage("fit.covariance")
def _covariance(jac, scale: float) -> np.ndarray:
    matrix = np.asarray(jac)
    norms = np.sqrt(np.maximum(np.sum(matrix * matrix, axis=0), 1e-300))
    inverse = np.linalg.pinv((matrix / norms).T @ (matrix / norms), rcond=1e-12)
    return inverse / np.outer(norms, norms) * scale


def _derived_error(function, values, block: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    gradient = np.zeros(values.size)
    for i in range(values.size):
        delta = 1e-6 * max(abs(values[i]), 1e-6 if i == 4 else 1e-12)
        shifted = values.copy()
        shifted[i] += delta
        gradient[i] = (function(shifted) - function(values)) / delta
    return float(np.sqrt(max(gradient @ block @ gradient, 0.0)))


__all__ = [
    "ComponentSeed", "LevelHint", "FittedComponent", "JointFitResult", "JointFitError",
    "FitCancelled",
    "joint_fit", "seed_from_gesture", "estimate_noise", "initial_background",
    "locate_step", "filter_edge_angle", "step_width",
    "voigt", "voigt_fwhm", "voigt_area", "widths_for_fwhm",
    "shape", "line_shape", "split_fwhm", "split_area",
]
