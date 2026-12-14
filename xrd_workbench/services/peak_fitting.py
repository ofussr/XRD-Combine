"""Peak fitting calculations shared by graphical interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..models.data_errors import XRDDataError
from .joint_fit import widths_for_fwhm
from .timings import timed_stage

try:
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import brentq, curve_fit, least_squares
    from scipy.signal import find_peaks, peak_widths
    from scipy.special import voigt_profile
except ImportError:  # pragma: no cover - exercised only without optional SciPy
    curve_fit = None
    least_squares = None


def fit_gaussian_peak(
    coordinates: np.ndarray,
    intensities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit one positive Gaussian peak with a linear background."""

    if curve_fit is None:
        raise XRDDataError("peak_fit_scipy")
    x = np.asarray(coordinates, dtype=float)
    y = np.asarray(intensities, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 7:
        raise XRDDataError("peak_fit_points", count=int(x.size))
    if float(np.max(y)) <= float(np.min(y)):
        raise XRDDataError("peak_fit_flat")
    x_min, x_max = float(np.min(x)), float(np.max(x))
    x_mid = 0.5 * (x_min + x_max)

    def model(values, c0, c1, amplitude, center, sigma):
        return (
            c0
            + c1 * (values - x_mid)
            + amplitude * np.exp(-0.5 * ((values - center) / sigma) ** 2)
        )

    spread = max(x_max - x_min, 1e-8)
    initial = [
        float(np.min(y)),
        0.0,
        float(np.max(y) - np.min(y)),
        float(x[np.argmax(y)]),
        max(spread / 6.0, 1e-6),
    ]
    parameters, _covariance = curve_fit(
        model,
        x,
        y,
        p0=initial,
        bounds=(
            [-np.inf, -np.inf, 0.0, x_min, 1e-8],
            [np.inf, np.inf, np.inf, x_max, spread],
        ),
        maxfev=20000,
    )
    center = float(parameters[3])
    intensity = float(model(np.asarray([center]), *parameters)[0])
    fit_x = np.linspace(x_min, x_max, 500)
    return fit_x, model(fit_x, *parameters), center, intensity


@dataclass(frozen=True)
class VoigtPeak:
    center: float
    height: float
    area: float
    sigma: float
    gamma: float
    fwhm: float
    profile: np.ndarray


@dataclass(frozen=True)
class VoigtRegionFit:
    x: np.ndarray
    fitted: np.ndarray
    background: np.ndarray
    peaks: tuple[VoigtPeak, ...]
    # Each peak is the first line of a doublet with this second line.
    companion: object | None = None


@dataclass(frozen=True)
class VoigtSeed:
    center: float
    height: float
    sigma: float
    gamma: float
    fwhm: float
    center_bounds: tuple[float, float]
    # A second line (Kα2) with the same widths moves with the centre.
    companion: object | None = None


MAX_MANUAL_PEAKS = 6


def _component(values, height, center, sigma, gamma):
    return height * voigt_profile(values - center, sigma, gamma) / voigt_profile(
        0.0, sigma, gamma
    )


def _line(values, height, center, sigma, gamma, companion=None):
    """One component, plus its second line for a doublet."""
    total = _component(values, height, center, sigma, gamma)
    if companion is not None:
        from .spectral_lines import companion_center
        second = companion_center(center, companion.wavelength_ratio)
        if np.isfinite(second):
            total = total + _component(values, companion.intensity_ratio * height, second,
                                       sigma, gamma)
    return total


def supported_region(result, peaks):
    """Rebuild the preview after rejecting unsupported components, including Kα2."""
    fitted = result.background.copy()
    for p in peaks:
        fitted += _line(result.x, p.height, p.center, p.sigma, p.gamma, result.companion)
    return VoigtRegionFit(result.x, fitted, result.background, tuple(peaks), result.companion)


def _region_least_squares(x, signal, guess, lower, upper, *, offset=0, midpoint=0.,
                          max_nfev=120, companions=None):
    def residual(parameters):
        baseline = (parameters[0] + parameters[1] * (x - midpoint)) if offset else 0.
        lines = companions or [None] * ((len(parameters) - offset) // 4)
        return (baseline + sum(_line(x, *parameters[i:i+4], companion)
                              for i, companion in zip(range(offset, len(parameters), 4), lines))
                - signal)

    return least_squares(residual, guess, bounds=(lower, upper), x_scale="jac",
                         max_nfev=max_nfev)


def _voigt_peak(x, parameters):
    height, center, sigma, gamma = map(float, parameters)
    maximum = voigt_profile(0.0, sigma, gamma)
    half_width = brentq(
        lambda dx: voigt_profile(dx, sigma, gamma) - maximum / 2.0,
        0.0, 10.0 * (sigma + gamma),
    )
    return VoigtPeak(center, height, height / maximum, sigma, gamma, 2.0 * half_width,
                     _component(x, height, center, sigma, gamma))


@timed_stage("peaks.voigt_region")
def refine_voigt_region(x: np.ndarray, y: np.ndarray, background: np.ndarray,
                        seeds: tuple[VoigtSeed, ...]) -> tuple[VoigtPeak, ...] | None:
    """Fit the supplied maxima with the regional Voigt model and fixed background.

    The caller supplies sorted, finite samples and disjoint centre bounds.
    No maxima are added or removed. If a local fit is unusable, its caller
    can keep the original estimates.
    """
    if least_squares is None or not seeds or x.size < max(12, 4 * len(seeds) + 1):
        return None
    step = float(np.median(np.diff(x)))
    span = float(x[-1] - x[0])
    minimum = max(step / 5.0, span * 1e-7)
    guess, lower, upper = [], [], []
    for seed in seeds:
        lo, hi = max(seed.center_bounds[0], x[0]), min(seed.center_bounds[1], x[-1])
        # Bound both widths so an uncertain initial maximum cannot grow into
        # a wide component that absorbs its neighbours or the baseline.
        max_sigma, max_gamma = widths_for_fwhm(min(span, 3.0 * seed.fwhm))
        if not lo < seed.center < hi or min(max_sigma, max_gamma) <= minimum:
            return None
        guess.extend((seed.height, seed.center, float(np.clip(seed.sigma, minimum, max_sigma)),
                      float(np.clip(seed.gamma, minimum, max_gamma))))
        lower.extend((0., lo, minimum, minimum))
        upper.extend((np.inf, hi, max_sigma, max_gamma))

    try:
        result = _region_least_squares(x, y - background, guess, lower, upper,
                                       companions=[seed.companion for seed in seeds])
        if not result.success or not np.all(np.isfinite(result.x)):
            return None
        peaks = tuple(_voigt_peak(x, result.x[i:i+4]) for i in range(0, len(guess), 4))
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError):
        return None
    if any(p.height < 0.1 * s.height for p, s in zip(peaks, seeds)):
        return None
    return peaks


@timed_stage("peaks.voigt_region")
def fit_voigt_region(coordinates: np.ndarray, intensities: np.ndarray,
                     background: np.ndarray | None = None, *,
                     search_bounds: tuple[float, float] | None = None,
                     allow_local_background: bool = False,
                     companion=None, smoothed: np.ndarray | None = None) -> VoigtRegionFit:
    """Fit up to six resolved maxima with Voigt profiles.

    Search bounds limit which peak centres may be proposed; all supplied
    coordinates, including the margins outside those bounds, enter the fit.
    The model count is selected by comparing residuals; ambiguous shoulders
    remain one fitted peak. The caller always confirms the proposed components.
    Without a supplied background, fit a local line alongside the profiles.
    With one, keep it fixed unless the caller allows a local correction and
    the supplied level prevents detection of a prominent maximum. The line
    is then added to the supplied shape, preserving its curvature and steps.
    With ``companion`` (a 2θ axis), each peak is a Kα1 + Kα2 doublet and a
    maximum at the Kα2 position of a stronger one is not a peak of its own.
    ``smoothed`` (values on ``coordinates``) is where maxima are looked for,
    with the threshold scaled to the noise left on it; profiles are fitted
    to the measured points.
    """
    if least_squares is None:
        raise XRDDataError("peak_fit_scipy")
    x = np.asarray(coordinates, dtype=float)
    y = np.asarray(intensities, dtype=float)
    fixed_background = background is not None
    if background is not None:
        base = np.asarray(background, dtype=float)
        if x.shape != y.shape or base.shape != x.shape:
            raise ValueError("Background must match scan coordinates")
    else:
        base = np.zeros_like(y)
    detect = None if smoothed is None else np.asarray(smoothed, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(base)
    if detect is not None:
        valid &= np.isfinite(detect)
        detect = detect[valid]
    x, y, base = x[valid], y[valid], base[valid]
    if x.size < 12:
        raise XRDDataError("peak_find_points", count=int(x.size))
    order = np.argsort(x)
    x, y, base = x[order], y[order], base[order]
    if detect is not None:
        detect = detect[order]
    if np.any(np.diff(x) <= 0.0):
        raise XRDDataError("peak_fit_axis")
    if search_bounds is not None:
        search_low, search_high = sorted(map(float, search_bounds))
        if (not np.isfinite(search_low) or not np.isfinite(search_high)
                or search_low >= search_high):
            raise ValueError("Peak search bounds must be finite and increasing")
    spread = float(x[-1] - x[0])
    residual_y = y - base
    signal = float(np.max(residual_y) - np.min(residual_y))
    if not spread > 0 or not signal > 0:
        raise XRDDataError("peak_fit_flat")
    step = float(np.median(np.diff(x)))
    midpoint = (x[0] + x[-1]) / 2.0
    edge_count = max(2, x.size // 8)
    left = float(np.median(residual_y[:edge_count]))
    right = float(np.median(residual_y[-edge_count:]))
    differences = np.diff(residual_y)
    noise = float(
        1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2)
    )
    threshold = max(4.0 * noise, 1e-6 * signal)
    peak_height_floor = max(3.0 * noise, 1e-6 * signal)

    def in_search(indices):
        if search_bounds is None:
            return indices
        return indices[(x[indices] >= search_low) & (x[indices] <= search_high)]

    # A maximum must be prominent even when its height is underestimated.
    # Use a local line only if the residual also shows a systematic negative
    # offset; otherwise even a prominent fluctuation below the background
    # must not be offered as a peak.
    fixed_count = 0
    if allow_local_background and fixed_background and np.median(residual_y) < -noise:
        raw_smoothed = gaussian_filter1d(residual_y, 1.1)
        prominent, _ = find_peaks(raw_smoothed, prominence=threshold, distance=3)
        heights = raw_smoothed[in_search(prominent)]
        fixed_count = np.count_nonzero(heights >= threshold)
        fixed_background = fixed_count == heights.size

    baseline = (np.zeros_like(x) if fixed_background else
                left + (right - left) * (x - x[0]) / spread)
    if detect is None:
        smoothed = gaussian_filter1d(residual_y - baseline, 1.1)
    else:
        smoothed = detect - base - baseline
        scatter = 1.4826 * float(np.median(np.abs(smoothed - np.median(smoothed))))
        if noise > 0:
            # 5 σ of the noise left on the smoothed curve (see full_peak_search).
            threshold = max(5.0 * noise * min(1.0, scatter / noise), 1e-6 * signal)
            peak_height_floor = min(peak_height_floor, threshold)
    # After an offset correction, height is only a sanity check; prominence
    # from the nearest valleys still has to meet the original threshold.
    corrected = background is not None and not fixed_background
    height_threshold = peak_height_floor if corrected else threshold
    maxima, _properties = find_peaks(
        smoothed, prominence=threshold, height=height_threshold, distance=3,
    )
    maxima = in_search(maxima)
    if corrected and maxima.size <= fixed_count:
        return fit_voigt_region(x, y, base, search_bounds=search_bounds, companion=companion,
                                smoothed=detect)
    if maxima.size and companion is not None:
        from .spectral_lines import pair_by_position
        widths = peak_widths(smoothed, maxima, rel_height=0.5)[0] * step
        drop = {pair.child for pair in pair_by_position(
            ((int(i), float(x[i]), float(w)) for i, w in zip(maxima, widths)),
            companion.wavelength_ratio) if smoothed[pair.child] < smoothed[pair.parent]}
        maxima = np.asarray([i for i in maxima if int(i) not in drop], dtype=int)
    if maxima.size == 0:
        raise XRDDataError("peak_fit_flat")
    if maxima.size > MAX_MANUAL_PEAKS:
        raise XRDDataError("peak_fit_many")
    maxima = maxima[np.argsort(x[maxima])]
    half_widths = dict(zip(
        map(int, maxima), peak_widths(smoothed, maxima, rel_height=0.5)[0] * step
    ))
    min_width = max(step / 5.0, spread * 1e-7)
    max_fwhm = spread / 2.0

    peak_offset = 0 if fixed_background else 2
    def fitted(indices):
        guess = [] if fixed_background else [(left + right) / 2.0, (right - left) / spread]
        lower = [] if fixed_background else [-np.inf, -np.inf]
        upper = [] if fixed_background else [np.inf, np.inf]
        for index in indices:
            seed_width = max(step, half_widths[index] / 3.0)
            guess += [max(float(residual_y[index] - baseline[index]), signal * 0.02), float(x[index]),
                      min(seed_width, max_fwhm * 0.8),
                      min(seed_width, max_fwhm * 0.8)]
            lower += [0.0, float(x[0]) if search_bounds is None else search_low,
                      min_width, min_width]
            upper += [np.inf, float(x[-1]) if search_bounds is None else search_high,
                      max_fwhm, max_fwhm]
        result = _region_least_squares(
            x, residual_y, guess, lower, upper, offset=peak_offset,
            midpoint=midpoint, max_nfev=120 if len(indices) <= 2 else 100,
            companions=[companion] * len(indices),
        )
        # A wide interval with several peaks may reach the iteration limit
        # while fitting a deliberately incomplete one-peak trial. The next
        # model is still compared using the actual residual of that trial.
        if not np.all(np.isfinite(result.x)):
            raise XRDDataError("peak_fit_flat")
        return result.x, float(np.dot(result.fun, result.fun))

    strongest_first = sorted(maxima, key=lambda index: -smoothed[index])
    if len(strongest_first) > 2:
        # For a multi-peak interval, fitting every smaller subset in turn is
        # prohibitively slow and poorly conditioned. Fit all well-separated
        # detected maxima together and let the user inspect the preview.
        parameters, _rss = fitted([int(index) for index in strongest_first])
        if (min(parameters[peak_offset::4]) < peak_height_floor
                or min(np.diff(np.sort(parameters[peak_offset + 1::4]))) < 2.0 * step):
            if corrected and fixed_count:
                return fit_voigt_region(x, y, base, search_bounds=search_bounds,
                                        companion=companion, smoothed=detect)
            raise XRDDataError("peak_fit_flat")
    else:
        parameters, single_rss = fitted([int(strongest_first[0])])
        if len(strongest_first) == 2:
            double, double_rss = fitted([int(index) for index in strongest_first])
            n = x.size
            single_bic = n * np.log(max(single_rss / n, 1e-24)) + len(parameters) * np.log(n)
            double_bic = n * np.log(max(double_rss / n, 1e-24)) + len(double) * np.log(n)
            if (single_bic - double_bic > 10.0
                    and min(double[peak_offset::4]) >= peak_height_floor
                    and abs(double[peak_offset + 1] - double[peak_offset + 5]) >= 2.0 * step):
                parameters = double

    fit_x = np.linspace(float(x[0]), float(x[-1]), 400)
    baseline_fit = np.interp(fit_x, x, base)
    if not fixed_background:
        baseline_fit += parameters[0] + parameters[1] * (fit_x - midpoint)
    peaks = [_voigt_peak(fit_x, parameters[i:i+4])
             for i in range(peak_offset, len(parameters), 4)]
    peaks.sort(key=lambda peak: peak.center)
    lines = sum((_line(fit_x, peak.height, peak.center, peak.sigma, peak.gamma, companion)
                 for peak in peaks), np.zeros_like(fit_x))
    return VoigtRegionFit(fit_x, baseline_fit + lines, baseline_fit, tuple(peaks), companion)


@lru_cache(maxsize=1)
def _unit_voigt_half_width() -> float:
    return brentq(
        lambda distance: voigt_profile(distance, 1.0, 1.0)
        / voigt_profile(0.0, 1.0, 1.0) - 0.5,
        0.0, 10.0,
    )


def drawn_voigt_profile(values: np.ndarray, *, center: float,
                        half_width: float, height: float) -> tuple[np.ndarray, float, float]:
    """Return the peak drawn by a top, baseline and half-width gesture."""
    if least_squares is None:
        raise XRDDataError("peak_fit_scipy")
    if (not np.all(np.isfinite((center, half_width, height)))
            or half_width <= 0.0 or height <= 0.0):
        raise XRDDataError("peak_fit_axis")
    sigma = gamma = float(half_width / _unit_voigt_half_width())
    profile = height * voigt_profile(np.asarray(values) - center, sigma, gamma) / voigt_profile(
        0.0, sigma, gamma)
    return profile, sigma, gamma


def draw_voigt_peak(coordinates: np.ndarray, background: np.ndarray, *,
                    center: float, half_width: float, height: float) -> VoigtRegionFit:
    """Insert precisely the drawn Voigt shape without reading measured intensities."""
    x = np.asarray(coordinates, dtype=float)
    base = np.asarray(background, dtype=float)
    if (x.ndim != 1 or x.shape != base.shape or x.size < 12
            or not np.all(np.isfinite(x + base)) or np.any(np.diff(x) <= 0)
            or not x[0] < center < x[-1]):
        raise XRDDataError("peak_fit_axis")
    profile, sigma, gamma = drawn_voigt_profile(
        x, center=center, half_width=half_width, height=height)
    peak = VoigtPeak(center, height, height / voigt_profile(0.0, sigma, gamma),
                     sigma, gamma, 2.0 * half_width, profile)
    baseline_fit = base.copy()
    return VoigtRegionFit(x, baseline_fit + profile, baseline_fit, (peak,))


def companion_two_theta(primary_two_theta: float, primary_wavelength: float,
                        companion_wavelength: float) -> float:
    """Predict a second spectral line of the same lattice reflection."""

    argument = (companion_wavelength / primary_wavelength) * np.sin(
        np.deg2rad(primary_two_theta / 2.0)
    )
    if not 0.0 < argument < 1.0:
        return float("nan")
    return float(np.rad2deg(2.0 * np.arcsin(argument)))



__all__ = ["fit_gaussian_peak", "fit_voigt_region", "draw_voigt_peak",
           "drawn_voigt_profile", "refine_voigt_region",
           "VoigtPeak", "VoigtRegionFit", "VoigtSeed",
           "MAX_MANUAL_PEAKS", "companion_two_theta"]
