"""Second spectral lines of one reflection: Kα2 doublets and Kβ positions.

Shared by the table companion search, peak search and Do Fit. A reflection
measured with a second wavelength λ₂ appears at 2θ₂ with
sin θ₂ = (λ₂/λ₁) sin θ₁. No Qt imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

from ..models.radiation import PRESETS
from ..models.viewer import is_two_theta as is_two_theta_axis


@dataclass(frozen=True)
class Companion:
    """A second line of every peak: wavelength and area ratios to the first."""

    wavelength_ratio: float
    intensity_ratio: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.wavelength_ratio) and self.wavelength_ratio > 0):
            raise ValueError("The wavelength ratio must be positive")
        if not (math.isfinite(self.intensity_ratio) and self.intensity_ratio > 0):
            raise ValueError("The intensity ratio must be positive")


def companion_center(two_theta: float, wavelength_ratio: float) -> float:
    """2θ of the second line, NaN when it is not diffracted."""
    argument = wavelength_ratio * math.sin(math.radians(two_theta / 2.0))
    if not 0.0 < argument < 1.0:
        return float("nan")
    return math.degrees(2.0 * math.asin(argument))


def companion_slope(two_theta: float, wavelength_ratio: float) -> float:
    """d(2θ₂)/d(2θ₁) = k cos θ₁ / cos θ₂."""
    theta = math.radians(two_theta / 2.0)
    second = math.radians(companion_center(two_theta, wavelength_ratio) / 2.0)
    return wavelength_ratio * math.cos(theta) / math.cos(second)


def companion_wavelengths(profile_key: str) -> tuple[float, float, float | None] | None:
    """(Kα1, Kα2, Kβ) of the anode element, also when only Kα1 is selected."""
    key = str(profile_key)
    source = ("cu_ka12_kb" if key.startswith("cu_") else
              "co_ka12" if key.startswith("co_") else None)
    if source is None:
        return None
    lines = next(preset.lines for preset in PRESETS if preset.key == source)
    return lines[0][1], lines[1][1], (lines[2][1] if len(lines) > 2 else None)


@dataclass(frozen=True)
class Pair:
    parent: int
    child: int
    predicted: float
    measured: float
    score: float


def pair_by_position(items: Iterable[tuple[int, float, float]],
                     wavelength_ratio: float, *, parents: set[int] | None = None,
                     heights: Mapping[int, float] | None = None) -> list[Pair]:
    """Match each (number, centre, fwhm) to the item at its second-line position.

    Tolerance: a third of the larger width (at least 0.02°), and never more
    than 0.45 of the line separation. The best match wins; each item is in
    at most one pair. ``parents`` limits which items may be first lines.
    With heights, reject stronger children before resolving competing matches.
    """
    if wavelength_ratio == 1.:
        return []
    items = list(items)
    possible: list[Pair] = []
    for number, center, fwhm in items:
        if parents is not None and number not in parents:
            continue
        predicted = companion_center(center, wavelength_ratio)
        if not math.isfinite(predicted):
            continue
        distance = abs(predicted - center)
        if distance == 0:
            continue
        for other, measured, width in items:
            if other == number or (heights is not None and heights[other] >= heights[number]):
                continue
            tolerance = min(max(0.02, 0.35 * max(fwhm, width)), 0.45 * distance)
            error = abs(measured - predicted)
            if error <= tolerance:
                possible.append(Pair(number, other, predicted, measured, error / tolerance))
    possible.sort(key=lambda pair: pair.score)
    used: set[int] = set()
    pairs = []
    for pair in possible:
        if pair.parent in used or pair.child in used:
            continue
        pairs.append(pair)
        used.update((pair.parent, pair.child))
    return pairs


__all__ = ["Companion", "Pair", "companion_center", "companion_slope",
           "companion_wavelengths", "is_two_theta_axis", "pair_by_position"]
