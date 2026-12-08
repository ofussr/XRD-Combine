"""Editable, session-only background estimates in measured scan coordinates."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.special import ndtr


from ..models.background import BackgroundAnchors
from .timings import timed_stage


@timed_stage("background.sonneveld_visser")
def estimate_search_background(
    x: np.ndarray,
    y: np.ndarray,
    *,
    steps: tuple[tuple[float, float], ...] = (),
) -> np.ndarray | None:
    """Average shifted Sonneveld–Visser estimates without smoothing across steps.

    Inputs are the sorted, finite samples in the search interval. If a
    segment is too short for the grids, use the caller's existing estimator.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 1 or y.shape != x.shape or x.size < 65
            or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or np.any(np.diff(x) <= 0)):
        return None

    cuts = sorted((p, w) for p, w in steps if x[0] < p < x[-1])
    if any(not np.isfinite(w) or w <= 0 for _p, w in cuts):
        return None
    edges = [(-np.inf, 0.), *cuts, (np.inf, 0.)]
    estimates = []
    for (lo, lw), (hi, hw) in zip(edges, edges[1:]):
        # Skip only the anchors in the transition. These observations still
        # enter peak search and joint refinement.
        use = (x > lo + 2.5 * lw) & (x < hi - 2.5 * hw)
        if np.count_nonzero(use) < 65:
            return None
        u, v = x[use], y[use]
        mean = np.zeros_like(u)
        for stride in (10, 20):
            for offset in range(stride):
                samples, levels = u[offset::stride], v[offset::stride].copy()
                fraction = np.diff(samples)[:-1] / (samples[2:] - samples[:-2])
                for _ in range(30):
                    chord = levels[:-2] + fraction * (levels[2:] - levels[:-2])
                    levels[1:-1] = np.minimum(levels[1:-1], chord)
                mean += np.interp(u, samples, levels)
        estimates.append(np.interp(x, u, mean / 30.))

    result = estimates[0]
    for (pos, width), after in zip(cuts, estimates[1:]):
        fraction = ndtr((x - pos) / width)
        result = (1. - fraction) * result + fraction * after
    return result


def estimate_background(
    coordinates: np.ndarray,
    intensities: np.ndarray,
    *,
    axis_name: str,
    spacing: float,
    excluded: tuple[tuple[float, float], ...] = (),
    steps: tuple[float, ...] = (),
) -> BackgroundAnchors:
    """Estimate a background that retains broad bands but excludes narrow peaks.

    ``steps`` are positions of sharp background steps. Each segment between
    steps is estimated separately, so a step stays sharp instead of being
    smeared over the smoothing window.

    The median of each X interval removes raw counting noise. A running local
    percentile ignores features narrower than its physical window, while wide
    scattering bands survive. Gentle symmetric smoothing then removes window
    steps without fitting another peak-rejecting baseline. Excluded anchors
    continue to bridge their interval by straight interpolation.
    """
    x = np.asarray(coordinates, dtype=float)
    y = np.asarray(intensities, dtype=float)
    if steps:
        return _estimate_segments(x, y, axis_name=axis_name, spacing=spacing,
                                  excluded=excluded, steps=steps)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3 or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Background requires at least three points and positive spacing")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    span = float(x[-1] - x[0])
    if span <= 0:
        raise ValueError("Background axis has zero width")
    bins = max(3, min(2500, int(np.ceil(span / spacing))))
    edges = np.linspace(x[0], x[-1], bins + 1)
    groups = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    starts = np.searchsorted(groups, np.arange(bins), side="left")
    ends = np.searchsorted(groups, np.arange(bins), side="right")
    support_x, support_y = [], []
    for first, last in zip(starts, ends):
        if first < last:
            support_x.append(float(np.median(x[first:last])))
            support_y.append(float(np.median(y[first:last])))
    if len(support_x) < 3:
        # Sparse or irregular axis: retain one anchor per distinct coordinate.
        distinct = np.r_[True, np.diff(x) > 0]
        support_x = list(x[distinct])
        support_y = list(y[distinct])
    raw = np.asarray(support_y, dtype=float)
    n = raw.size
    if n < 3:
        raise ValueError("Background requires three distinct axis positions")
    median_step = float(np.median(np.diff(support_x)))
    # At the default 0.25-degree support spacing the window spans about 5
    # degrees: wide diffuse bands survive; isolated 1–2 degree peaks do not.
    # Cap the window for short or non-angular scans. Spacing also controls the
    # physical distinction between narrow and broad features.
    window = min(span / 6.0, max(20.0 * median_step, span / 16.0))
    window_bins = max(3, int(round(window / median_step)) | 1)
    window_bins = min(window_bins, n if n % 2 else n - 1)
    envelope = percentile_filter(raw, percentile=35, size=window_bins,
                                 mode="reflect")
    smooth = gaussian_filter1d(envelope, sigma=max(0.7, window_bins / 6.0),
                               mode="nearest")
    anchor_x = np.r_[x[0], support_x, x[-1]]
    anchor_y = np.r_[smooth[0], smooth, smooth[-1]]
    # Binning can place an anchor on an endpoint; avoid duplicate X values.
    unique = np.r_[True, np.diff(anchor_x) > 0]
    return BackgroundAnchors(axis_name, float(spacing), anchor_x[unique],
                             anchor_y[unique], excluded)


def _estimate_segments(x, y, *, axis_name, spacing, excluded, steps):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    cuts = sorted(float(p) for p in steps if x[0] < float(p) < x[-1])
    bounds = [x[0] - 1.0, *cuts, x[-1] + 1.0]
    anchor_x, anchor_y = [], []
    for low, high in zip(bounds[:-1], bounds[1:]):
        inside = (x > low) & (x <= high) if low != bounds[0] else (x >= x[0]) & (x <= high)
        if np.count_nonzero(inside) < 3:
            continue
        part = estimate_background(x[inside], y[inside], axis_name=axis_name,
                                   spacing=spacing, excluded=excluded)
        anchor_x.append(part.source_x)
        anchor_y.append(part.source_y)
    if not anchor_x:
        raise ValueError("Background requires at least three points between steps")
    return BackgroundAnchors(axis_name, float(spacing), np.concatenate(anchor_x),
                             np.concatenate(anchor_y), excluded)
