"""Geometry-guided checks for periodic modulation of angular scans."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from ..models.viewer import is_two_theta


@dataclass(frozen=True)
class DetectorNoise:
    expected: float
    period: float | None = None
    votes: int = 0

    def markers(self, n: int) -> tuple[float, ...]:
        """Frequency indices for a spectrum computed on the even extension."""
        return tuple(min(float(n), h * 2 * n / self.expected)
                     for h in range(1, 5) if 2*h <= self.expected + 1.e-6)


def _positive(optics, name):
    try:
        v = float(optics.get(name, 0))
    except (ValueError, TypeError, OverflowError):
        return 0.
    return v if np.isfinite(v) and v > 0 else 0.


def detector_noise(x, y, optics, axis_name="2Theta") -> DetectorNoise | None:
    if not optics or not is_two_theta(axis_name):
        return None
    if str(optics.get("detector_mode", "Scanning")).casefold() != "scanning":
        return None
    pitch = _positive(optics, "pitch_mm")
    radius = _positive(optics, "detector_radius_mm")
    channels = _positive(optics, "equatorial_channels")
    if pitch and radius:
        angle = math.degrees(math.atan2(pitch, radius))
    elif channels >= 2 and channels.is_integer():
        angle = _positive(optics, "active_length_deg") / channels
    else:
        return None
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or x.shape != y.shape or x.ndim != 1 or not np.isfinite(y).all():
        return None
    dx = np.diff(x)
    step = float(np.median(dx))
    if not step > 0 or not np.allclose(dx, step, rtol=.005, atol=1e-10):
        return None
    expected = angle / step
    if not np.isfinite(expected) or expected < 2:
        return None
    guide = DetectorNoise(expected)
    # A global FFT maximum alone can easily be a real diffraction feature.
    if not 4 <= expected <= 32 or x.size < max(768, 192 * expected):
        return guide
    a = 2*np.sqrt(np.maximum(y, 0.) + .375)
    r = a - median_filter(a, size=round(5*expected) | 1, mode="nearest")
    scale = max(1., 1.4826 * float(np.median(np.abs(r))))
    r = np.clip(r, -4*scale, 4*scale)

    def peak(v):
        n = len(v)
        freqs = np.fft.rfftfreq(4*n)
        power = np.abs(np.fft.rfft(np.hanning(n) * (v - np.mean(v)), 4*n))**2
        dist = np.abs(freqs * expected - 1.)
        region = np.flatnonzero(dist <= .025)
        k = region[np.argmax(power[region])]
        floor = np.median(power[(dist > .035) & (dist < .2)])
        ratio = float(power[k] / max(float(floor), 1.e-12))
        return float(freqs[k]), ratio

    freq, ratio = peak(r)
    if ratio < 25:
        return guide
    votes = sum(score >= 12 and abs(f - freq) <= 1.5 / len(v)
                for v in np.array_split(r, 6) for f, score in (peak(v),))
    if votes < 3:
        return guide
    return DetectorNoise(expected, 1. / freq, votes)


def search_signal(y, period):
    """Centred one-cycle average with fractional end samples and no phase shift."""
    y = np.asarray(y, float)
    inner = max(1, 2 * int((period - 1) // 2) + 1)
    fraction = .5 * (period - inner)
    a = uniform_filter1d(y, inner, mode="reflect") * inner
    b = uniform_filter1d(y, inner+2, mode="reflect") * (inner+2)
    return (a * (1.-fraction) + b * fraction) / period


def locate_signal(x, y, period, settings):
    """Avoid averaging across known background jumps or excluded regions."""
    edges = [p for p, _ in settings.steps]
    edges.extend(p for interval in settings.ignored for p in interval)
    result = np.asarray(y, float).copy()
    cuts = sorted({0, len(x), *np.searchsorted(x, edges)})
    for a, b in zip(cuts, cuts[1:]):
        if b-a >= period:
            result[a:b] = search_signal(y[a:b], period)
    return result


def resolution_limit(center, instrument, wavelength):
    """Calibrated Voigt core only. Never infer a resolution from pixel size."""
    if instrument is None or not 0 < center < 180:
        return None
    from .joint_fit import split_fwhm
    from .powder_model import widths
    sigma, gamma = widths(center, wavelength, instrument)
    return split_fwhm(sigma, gamma, instrument.asymmetry)


def supported(x, y, center, width, *, period=None, instrument=None, wavelength=1.54056, step=None):
    """Require a resolved excess over a local chord in measured samples."""
    if len(x) < 3 or not (np.isfinite(width) and width > 0):
        return False
    dx = float(np.median(np.diff(x))) if step is None else step
    if not dx > 0:
        return False
    limit = resolution_limit(center, instrument, wavelength)
    if limit is not None and width + dx < limit:
        return False
    if not period:
        return True
    if width < 2.5 * dx:
        return False
    m = max(round(period), round(.75 * width / dx))
    i = int(np.searchsorted(x, center)) - m//2
    distance = max(m, round(1.25 * width/dx))
    a, b = i-distance, i+distance
    if a < 0 or b+m > len(y):
        return False
    left, top, right = y[a:a+m], y[i:i+m], y[b:b+m]
    excess = np.sum(top) - .5 * (np.sum(left) + np.sum(right))
    variance = np.sum(np.abs(top)) + .25*(np.sum(np.abs(left)) + np.sum(np.abs(right)))
    return bool(excess > 3.5 * np.sqrt(max(variance, 1.)))
