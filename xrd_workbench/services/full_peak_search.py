"""Find initial peak components over the full extent of a measured scan."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..models.data_errors import XRDDataError
from .analysis import BackgroundSettings
from .background import estimate_background, estimate_search_background
from .joint_fit import shape, voigt_area, widths_for_fwhm
from .peak_fitting import MAX_MANUAL_PEAKS, VoigtSeed, refine_voigt_region
from .spectral_lines import Companion, companion_center, is_two_theta_axis, pair_by_position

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
    # Kα1 + Kα2 doublet: the other fields describe Kα1 (``profile`` too).
    companion: Companion | None = None
    # Index of the peak whose Kβ line this may be (a single line).
    beta_parent: int | None = None

    @property
    def companion_center(self) -> float | None:
        if self.companion is None:
            return None
        return companion_center(self.center, self.companion.wavelength_ratio)


def search_full_scan(
    coordinates: np.ndarray, intensities: np.ndarray, *, axis_name: str,
    settings: BackgroundSettings, existing_profiles: np.ndarray | None = None,
    existing_centers: tuple[float, ...] = (),
    background: np.ndarray | None = None,
    companion: Companion | None = None,
    beta_ratio: float | None = None,
    smoothed: np.ndarray | None = None,
    optics=None, instrument=None, wavelength: float = 1.54056,
) -> tuple[PeakCandidate, ...]:
    """Find prominent maxima cheaply, then fit their profiles locally.

    Two overlapping partitions estimate the temporary background locally. Only
    measured samples enter the search, with accepted profiles removed if
    provided. Accepted steps constrain the background; no step is added to
    the project here. The optional accepted background is used only for the
    local profile fits. Returned components still require a joint fit.

    On a 2θ axis, ``companion`` makes every peak a Kα1 + Kα2 doublet: a
    resolved maximum at the Kα2 position of a stronger one is not a peak of
    its own, and merged doublets are fitted as two lines. ``beta_ratio``
    (λKβ/λKα1) marks maxima at the Kβ position of a stronger peak; they stay
    single lines and their intensity is not constrained.

    ``smoothed`` (values on ``coordinates``) is where maxima are looked for;
    the noise threshold and the profile fits use the measured points.
    """
    if not is_two_theta_axis(axis_name):
        companion, beta_ratio = None, None
    x = np.asarray(coordinates, dtype=float)
    raw = np.asarray(intensities, dtype=float)
    y = raw if existing_profiles is None else raw - existing_profiles
    detect = None
    if smoothed is not None:
        detect = np.asarray(smoothed, dtype=float)
        if existing_profiles is not None:
            detect = detect - existing_profiles
    valid = np.isfinite(x) & np.isfinite(y)
    if detect is not None:
        valid &= np.isfinite(detect)
    if np.count_nonzero(valid) < 12:
        raise XRDDataError("peak_find_points", count=int(np.count_nonzero(valid)))
    order = np.argsort(x[valid], kind="stable")
    x, y, raw = x[valid][order], y[valid][order], raw[valid][order]
    if detect is not None:
        detect = detect[valid][order]
    if background is not None:
        background = np.asarray(background, dtype=float)[valid][order]
    if np.any(np.diff(x) <= 0):
        raise XRDDataError("peak_fit_axis")
    from .detector_noise import detector_noise, locate_signal, supported
    modulation = detector_noise(x, raw, optics, axis_name)
    period = modulation.period if modulation else None
    if period:
        detect = locate_signal(x, y if detect is None else detect, period, settings)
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
                    None if detect is None else detect[first:last],
                ))

    chosen = {}
    for _score, candidate, window_x, window_background in sorted(
        proposals, key=lambda proposal: -proposal[0]
    ):
        index = int(np.searchsorted(x, candidate.center))
        # Deduplicate the same sampled maximum on the two grids. Distinct
        # nearby maxima can still be resolved as separate components.
        if not any(i in chosen for i in range(index - 2, index + 3)):
            chosen[index] = candidate, (window_x, window_background)
    if companion is not None:
        # A resolved Kα2 maximum belongs to the stronger maximum before it.
        for pair in pair_by_position(((i, c.center, c.fwhm) for i, (c, _w) in chosen.items()),
                                     companion.wavelength_ratio,
                                     heights={i: c.height for i, (c, _) in chosen.items()}):
            del chosen[pair.child]
        chosen = {i: (replace(c, companion=companion), w) for i, (c, w) in chosen.items()}
    if not chosen:
        return ()
    indices = np.asarray(sorted(chosen))
    estimates, windows = map(list, zip(*(chosen[i] for i in indices)))

    def refine():
        for start, end in zip(changes[::2], changes[1::2]):
            # Fit on one side of a step or ignored interval at a time.
            cuts = sorted({int(np.searchsorted(x, p)) for p, _width in settings.steps
                           if x[start] < p < x[end - 1]})
            for lo, hi in zip((start, *cuts), (*cuts, end)):
                first, last = np.searchsorted(indices, (lo, hi))
                if first < last:
                    _refine_candidates(x[lo:hi], y[lo:hi],
                                       None if background is None else background[lo:hi],
                                       estimates, windows, first, last,
                                       axis_name=axis_name, spacing=settings.spacing)

    refine()
    if beta_ratio is not None:
        betas = {}
        for pair in pair_by_position(((i, c.center, c.fwhm) for i, c in enumerate(estimates)),
                                     beta_ratio, heights={i: c.height for i, c in enumerate(estimates)}):
            betas[pair.child] = pair.parent
        # A parent of a Kβ is a Kα peak; a Kβ line is single (no Kα2).
        betas = {child: parent for child, parent in betas.items() if parent not in betas}
        if betas:
            for child, parent in betas.items():
                estimates[child] = replace(estimates[child], companion=None, beta_parent=parent)
            if companion is not None:
                refine()
    if period or instrument is not None:
        step = float(np.median(np.diff(x)))
        kept = {i: p for i, p in enumerate(estimates)
                if supported(x, y, p.center, p.fwhm, period=period,
                             instrument=instrument, wavelength=wavelength, step=step)}
        mapping = {old: new for new, old in enumerate(kept)}
        return tuple(replace(p, beta_parent=mapping.get(p.beta_parent)) for p in kept.values())
    return tuple(estimates)


def _refine_candidates(x, y, background, estimates, windows, first, last, *, axis_name, spacing):
    """Fit overlapping candidates together with extra samples for the wings."""
    if x.size < 12:
        return
    seeds = estimates[first:last]
    centers = [p.center for p in seeds]
    midpoints = [(a + b) / 2.0 for a, b in zip(centers, centers[1:])]
    step = float(np.median(np.diff(x)))
    edges = [float(x[0]), *midpoints, float(x[-1])]
    start = 0
    def last_line(p):
        second = p.companion_center
        return p.center if second is None or not np.isfinite(second) else max(p.center, second)

    while start < len(seeds):
        end = start + 1
        right_core = last_line(seeds[start]) + 2.0 * seeds[start].fwhm
        while end < len(seeds) and end - start < MAX_MANUAL_PEAKS:
            p = seeds[end]
            if p.center - 2.0 * p.fwhm > right_core:
                break
            right_core = max(right_core, last_line(p) + 2.0 * p.fwhm)
            end += 1
        group = seeds[start:end]
        lo = max(edges[start], min(p.center - max(8.0 * p.fwhm, 12.0 * step) for p in group))
        hi = min(edges[end] if end == len(seeds) or group[-1].companion is None else x[-1],
                 max(last_line(p) + max(8.0 * p.fwhm, 12.0 * step) for p in group))
        a = int(np.searchsorted(x, lo))
        b = int(np.searchsorted(x, hi, side="right"))
        group_start = start
        start = end
        if b - a < max(12, 4 * len(group) + 1):
            continue
        u, v = x[a:b], y[a:b]
        base = None if background is None else background[a:b]
        if base is None or not np.all(np.isfinite(base)):
            # Use a wider window than the profile fit. Estimating the
            # background too close to a strong peak absorbs its wings.
            def margin(window):
                return min(u[0] - window[0][0], window[0][-1] - u[-1])

            support = max(windows[first + group_start:first + end], key=margin)
            if margin(support) < 0:
                pad = TILE_SAMPLES // 2
                bx, by = x[max(0, a - pad):b + pad], y[max(0, a - pad):b + pad]
                levels = estimate_search_background(bx, by)
                if levels is None:
                    levels = estimate_background(bx, by, axis_name=axis_name,
                                                 spacing=min(spacing, 8.0 * step)).values(bx)
                support = bx, levels
            base = np.interp(u, *support)
        fit_seeds = tuple(
            VoigtSeed(p.center, p.height, p.sigma, p.gamma, p.fwhm,
                      (max(edges[i] + .25 * step, p.center - .75 * p.fwhm),
                       min(edges[i + 1] - .25 * step, p.center + .75 * p.fwhm)), p.companion)
            for i, p in enumerate(group, group_start)
        )
        fitted = refine_voigt_region(u, v, base, fit_seeds)
        if fitted is not None:
            for i, (seed, peak) in enumerate(zip(group, fitted), first + group_start):
                inside = np.abs(u - peak.center) <= max(4.0 * peak.fwhm, 3.0 * step)
                estimates[i] = replace(
                    seed, center=peak.center, height=peak.height, fwhm=peak.fwhm,
                    sigma=peak.sigma, gamma=peak.gamma, area=peak.area,
                    x=u[inside], background=base[inside], profile=peak.profile[inside],
                )


def _search_tile(x, y, raw, counts, axis_name, settings, existing_centers, first, last,
                 detect=None):
    spacing = float(np.median(np.diff(x)))
    steps = tuple((p, w) for p, w in settings.steps if x[0] < p < x[-1])
    # On a smoothed curve the background is estimated from that curve: the
    # threshold is then low, and a background drawn under the noisy points
    # would leave slow bumps above it.
    level = y if detect is None else detect
    background = estimate_search_background(x, level, steps=steps)
    if background is None:
        background = estimate_background(
            x, level, axis_name=axis_name,
            spacing=min(settings.spacing, 8.0 * spacing),
            steps=tuple(p for p, _w in steps),
        ).values(x)
    residual = y - background
    smooth = gaussian_filter1d(residual, 1.1) if detect is None else detect - background
    differences = np.diff(residual)
    noise = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2.0)
    if counts:
        # Count noise also grows on the flanks of a very strong reflection.
        noise = np.maximum(noise, np.sqrt(np.maximum(gaussian_filter1d(raw, 5.), 1.)))
    if detect is not None:
        # The smoothed curve is quieter: scale the noise by the share left on
        # it. Its scatter about the background (robust to the sparse peaks)
        # against the point noise of the measurement.
        left = 1.4826 * np.median(np.abs(smooth - np.median(smooth)))
        point = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2.0)
        if point > 0:
            noise = noise * min(1.0, left / point)
    # Smoothed noise is correlated over many points, and slow residual bumps
    # of the background pass a 3.5 σ threshold: ask for 5 σ there.
    threshold = np.maximum((3.5 if detect is None else 5.0) * noise, 1e-6 * max(np.max(np.abs(y)), np.ptp(residual), 1.))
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
        candidate = PeakCandidate(center, height, fwhm, sigma, gamma,
                                  voigt_area(height, sigma, gamma), support,
                                  background[lo:hi].copy(),
                                  height * shape(support, center, sigma, gamma), spacing)
        yield score, candidate, x, background
