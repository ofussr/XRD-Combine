"""Find initial peak components over the full extent of a measured scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..models.data_errors import XRDDataError
from .analysis import BackgroundSettings
from .background import estimate_background, estimate_search_background
from .joint_fit import shape, voigt_area, widths_for_fwhm

# Bounded local searches keep a distant strong peak from setting the scale
# for a weak one. The second grid moves peaks away from tile boundaries.
TILE_SAMPLES = 750


@dataclass(frozen=True)
class PeakCandidate:
    center: float
    height: float
    fwhm: float
    sigma: float
    gamma: float
    area: float
    x: np.ndarray
    background: np.ndarray
    profile: np.ndarray
    spacing: float


def search_full_scan(
    coordinates: np.ndarray, intensities: np.ndarray, *, axis_name: str,
    settings: BackgroundSettings, existing_profiles: np.ndarray | None = None,
    existing_centers: tuple[float, ...] = (),
) -> tuple[PeakCandidate, ...]:
    """Estimate unresolved initial parameters for each prominent local maximum.

    Two overlapping partitions estimate the temporary background locally. Only
    measured samples enter the search, with accepted profiles removed if
    provided. Accepted steps constrain the background; no step is added to
    the project here. Returned components still require a joint fit.
    """
    x = np.asarray(coordinates, dtype=float)
    raw = np.asarray(intensities, dtype=float)
    y = raw if existing_profiles is None else raw - existing_profiles
    valid = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 12:
        raise XRDDataError("peak_find_points", count=int(np.count_nonzero(valid)))
    order = np.argsort(x[valid], kind="stable")
    x, y, raw = x[valid][order], y[valid][order], raw[valid][order]
    if np.any(np.diff(x) <= 0):
        raise XRDDataError("peak_fit_axis")
    allowed = np.ones(x.size, dtype=bool)
    for low, high in settings.ignored:
        allowed &= (x < min(low, high)) | (x > max(low, high))
    counts = bool(np.all((raw >= 0) & (raw == np.rint(raw))))
    proposals = []
    changes = np.flatnonzero(np.diff(np.r_[False, allowed, False]))
    for start, end in zip(changes[::2], changes[1::2]):
        if end - start < 12:
            continue
        alignments = (0,) if end - start <= TILE_SAMPLES else (0, TILE_SAMPLES // 2)
        for offset in alignments:
            for a in range(start - offset, end, TILE_SAMPLES):
                b = min(a + TILE_SAMPLES, end)
                first = max(a - TILE_SAMPLES // 2, start)
                last = min(b + TILE_SAMPLES // 2, end)
                proposals.extend(_search_tile(
                    x[first:last], y[first:last], raw[first:last], counts,
                    axis_name, settings, existing_centers,
                    max(start, a) - first, b - first,
                ))

    chosen = {}
    for _score, candidate in sorted(proposals, key=lambda proposal: -proposal[0]):
        index = int(np.searchsorted(x, candidate.center))
        # Deduplicate the same sampled maximum on the two grids. Distinct
        # nearby maxima can still be resolved as separate components.
        if not any(i in chosen for i in range(index - 2, index + 3)):
            chosen[index] = candidate
    return tuple(chosen[i] for i in sorted(chosen))


def _search_tile(x, y, raw, counts, axis_name, settings, existing_centers, first, last):
    spacing = float(np.median(np.diff(x)))
    steps = tuple((p, w) for p, w in settings.steps if x[0] < p < x[-1])
    background = estimate_search_background(x, y, steps=steps)
    if background is None:
        background = estimate_background(
            x, y, axis_name=axis_name,
            spacing=min(settings.spacing, 8.0 * spacing),
            steps=tuple(p for p, _w in steps),
        ).values(x)
    residual = y - background
    smooth = gaussian_filter1d(residual, 1.1)
    differences = np.diff(residual)
    noise = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2.0)
    if counts:
        # Count noise also grows on the flanks of a very strong reflection.
        noise = np.maximum(noise, np.sqrt(np.maximum(gaussian_filter1d(raw, 5.), 1.)))
    threshold = np.maximum(3.5 * noise, 1e-6 * max(np.max(np.abs(y)), np.ptp(residual), 1.))
    maxima, properties = find_peaks(
        smooth, prominence=threshold, height=threshold, distance=4, width=2.5,
    )
    if not maxima.size:
        return
    indices = np.arange(x.size)
    for j, i in enumerate(maxima):
        center = float(x[i])
        if not first <= i < last:
            continue
        if any(abs(center - p) <= max(4.0 * w, 2. * spacing) for p, w in steps):
            continue
        if any(abs(center - p) < 2. * spacing for p in existing_centers):
            continue
        fwhm = float(np.interp(properties['right_ips'][j], indices, x)
                     - np.interp(properties['left_ips'][j], indices, x))
        height = float(max(residual[i], smooth[i]))
        sigma, gamma = widths_for_fwhm(fwhm)
        # Keep a local support for the prepared component. Its analytic
        # profile can still be evaluated anywhere during Do Fit or drawing.
        lo, hi = np.searchsorted(x, (center - 4. * fwhm, center + 4. * fwhm))
        support = x[lo:hi].copy()
        score = float(properties["prominences"][j])
        yield score, PeakCandidate(center, height, fwhm, sigma, gamma,
                                   voigt_area(height, sigma, gamma), support,
                                   background[lo:hi].copy(),
                                   height * shape(support, center, sigma, gamma), spacing)
