"""Smoothing and Fourier filtering of measured intensities. No Qt imports.

All filters work on the sequence of points (the scan's sorted active axis),
so a setting behaves the same on scans with different step sizes. The
measured points themselves are never replaced: callers ask for the smoothed
values when they need them (display, peak search, Do Fit on request).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import savgol_filter

from ..models.analysis import SmoothingSettings

FOURIER_TAPER = 0.01      # width of the cosine edges of a frequency band, of Nyquist
WHITTAKER_LOWEST = -2.0   # log10 λ: below this the curve is practically unchanged


def noise_level(y: np.ndarray) -> float:
    """Point-to-point noise σ from second differences (robust to peaks)."""
    y = np.asarray(y, dtype=float)
    if y.size < 5:
        return 0.0
    d = y[:-2] - 2.0 * y[1:-1] + y[2:]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(6.0))


def whittaker(y: np.ndarray, lam: float) -> np.ndarray:
    """Minimise Σ(y − z)² + λ Σ(Δ²z)²: (I + λ DᵀD) z = y, a banded solve."""
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 5 or not lam > 0:
        return y.copy()
    diagonal = np.full(n, 6.0)
    diagonal[[0, -1]] = 1.0
    diagonal[[1, -2]] = 5.0
    first = np.full(n - 1, -4.0)
    first[[0, -1]] = -2.0
    banded = np.zeros((3, n))
    banded[0, 2:] = lam
    banded[1, 1:] = lam * first
    banded[2] = 1.0 + lam * diagonal
    return solveh_banded(banded, y, check_finite=False)


def _whittaker_trace(size: int, lam: float) -> float:
    """Trace of the smoother matrix from its frequency response (large n)."""
    w = np.pi * np.arange(size) / size
    return float(np.sum(1.0 / (1.0 + lam * (2.0 - 2.0 * np.cos(w)) ** 2)))


def whittaker_range(y: np.ndarray) -> tuple[float, float, float]:
    """(lowest, default, highest) log10 λ for this curve.

    The highest strength smooths over a quarter of the curve (a Whittaker
    filter of order 2 has a cut-off period of about 2π λ^¼ points). The
    default minimises generalised cross-validation: it removes what looks
    like independent point noise and keeps what neighbouring points share,
    such as peaks a few points wide.
    """
    y = np.asarray(y, dtype=float)
    high = 4.0 * math.log10(max(y.size / 4.0 / (2.0 * math.pi), 2.0))
    high = float(np.clip(high, WHITTAKER_LOWEST + 1.0, 14.0))
    low = WHITTAKER_LOWEST
    if y.size < 5 or not noise_level(y) > 0:
        return low, low, high
    n = y.size

    def gcv(strength):
        lam = 10.0 ** strength
        rss = float(np.sum((y - whittaker(y, lam)) ** 2))
        return n * rss / max(n - _whittaker_trace(n, lam), 1.0) ** 2

    grid = np.linspace(low, high, 41)
    scores = [gcv(s) for s in grid]
    best = int(np.argmin(scores))
    a, b = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    for _ in range(30):           # golden-section refinement around the grid minimum
        c, d = b - 0.618 * (b - a), a + 0.618 * (b - a)
        if gcv(c) < gcv(d):
            b = d
        else:
            a = c
        if b - a < 1e-3:
            break
    return low, float((a + b) / 2.0), high


def savitzky_golay(y: np.ndarray, window: int, order: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if window < 3 or window % 2 == 0 or not 0 <= order < window:
        raise ValueError("The window must be odd, at least 3 points and longer than the order")
    if window > y.size:
        raise ValueError("The window is longer than the measurement")
    return savgol_filter(y, window, order, mode="interp")


def _mirrored_spectrum(y: np.ndarray) -> np.ndarray:
    # An even extension has no jump at the ends, so the edges do not ring.
    return np.fft.rfft(np.r_[y, y[::-1]])


def _edge(f: np.ndarray, position: float, rising: bool) -> np.ndarray:
    """0 → 1 (or 1 → 0) cosine step of width FOURIER_TAPER centred on ``position``."""
    u = np.clip((f - position) / FOURIER_TAPER + 0.5, 0.0, 1.0)
    step = 0.5 - 0.5 * np.cos(np.pi * u)
    return step if rising else 1.0 - step


def frequency_mask(size: int, band: tuple[float, float],
                   cuts: tuple[tuple[float, float], ...] = ()) -> np.ndarray:
    """Weights of the ``size + 1`` frequencies (fractions 0…1 of Nyquist)."""
    f = np.arange(size + 1) / max(size, 1)
    low, high = band
    mask = np.ones_like(f)
    if low > 0:
        mask *= _edge(f, low, True)
    if high < 1:
        mask *= _edge(f, high, False)
    for start, end in cuts:
        mask *= 1.0 - _edge(f, start, True) * _edge(f, end, False)
    mask[0] = 1.0           # the mean is always kept
    return mask


def fourier_filter(y: np.ndarray, band: tuple[float, float],
                   cuts: tuple[tuple[float, float], ...] = ()) -> np.ndarray:
    """Keep the frequency ``band`` and remove ``cuts``; the mean is always kept."""
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 4:
        return y.copy()
    spectrum = _mirrored_spectrum(y) * frequency_mask(n, band, cuts)
    return np.fft.irfft(spectrum, 2 * n)[:n]


def power_spectrum(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frequency index 0…n, power) of the curve, as the filter sees it."""
    y = np.asarray(y, dtype=float)
    spectrum = _mirrored_spectrum(y)
    return np.arange(spectrum.size), np.abs(spectrum) ** 2


def smooth(y: np.ndarray, settings: SmoothingSettings) -> np.ndarray:
    if settings.method == "whittaker":
        return whittaker(y, 10.0 ** settings.strength)
    if settings.method == "savgol":
        return savitzky_golay(y, settings.window, settings.order)
    return fourier_filter(y, settings.band, settings.cuts)


def smoothed_values(x: np.ndarray, y: np.ndarray, settings: SmoothingSettings) -> np.ndarray:
    """Smoothed ``y`` in the measurement's own point order (NaN where not finite).

    The filter runs along increasing ``x``, as the curve is drawn.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(y.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if valid.size == 0:
        return out
    order = valid[np.argsort(x[valid], kind="stable")]
    out[order] = smooth(y[order], settings)
    return out


__all__ = ["FOURIER_TAPER", "fourier_filter", "frequency_mask", "noise_level",
           "power_spectrum", "savitzky_golay", "smooth", "smoothed_values", "whittaker", "whittaker_range"]
