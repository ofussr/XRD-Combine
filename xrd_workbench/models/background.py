"""Background models in native measurement coordinates.

``FittedBackground`` is the result of the joint background/peak refinement
(services.joint_fit) together with the user's background settings: accepted
and rejected steps, excluded and ignored intervals. ``BackgroundAnchors`` is
the representation used up to 3.0.3a2; it is kept so that older projects show
their saved background unchanged until it is recalculated. It is also the
form of the first estimate made by services.background.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class BackgroundAnchors:
    """Anchor-point background (first estimate, and saved by 3.0.3a2 and older)."""

    axis_name: str
    spacing: float
    source_x: np.ndarray
    source_y: np.ndarray
    excluded: tuple[tuple[float, float], ...] = ()
    # center, correction radius, offset to the user's level, excluded half-width
    local_levels: tuple[tuple[float, float, float, float], ...] = ()
    fit_correction_x: np.ndarray | None = None
    fit_correction_y: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("source_x", "source_y", "fit_correction_x", "fit_correction_y"):
            values = getattr(self, name)
            if values is not None:
                array = np.asarray(values, dtype=float)
                if array.flags.writeable:
                    array = array.copy()
                    array.setflags(write=False)
                object.__setattr__(self, name, array)
        self.validate()

    def validate(self) -> None:
        """Validate interpolation domains and local corrections at every entry point."""
        def arrays(x, y):
            if (x.ndim != 1 or x.size < 2 or x.shape != y.shape
                    or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                    or np.any(np.diff(x) <= 0)):
                raise ValueError("Background arrays must have a finite, ordered axis")

        arrays(self.source_x, self.source_y)
        if not np.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("Background spacing must be positive and finite")
        for low, high in self.excluded:
            if not all(np.isfinite((low, high))) or low > high:
                raise ValueError("Excluded background intervals must be finite and ordered")
        for center, radius, delta, width in self.local_levels:
            if (not all(np.isfinite((center, radius, delta, width)))
                    or radius <= 0 or not 0 <= width < radius
                    or not self.source_x[0] <= center <= self.source_x[-1]):
                raise ValueError("Invalid local background level or correction radius")
        if (self.fit_correction_x is None) != (self.fit_correction_y is None):
            raise ValueError("Incomplete background correction")
        if self.fit_correction_x is not None:
            arrays(self.fit_correction_x, self.fit_correction_y)

    def values(self, coordinates: np.ndarray) -> np.ndarray:
        x, y = self._unmodified_anchors()
        coordinates = np.asarray(coordinates, dtype=float)
        result = self._apply_local_levels(coordinates, np.interp(coordinates, x, y))
        if self.fit_correction_x is not None and self.fit_correction_y is not None:
            result += np.interp(coordinates, self.fit_correction_x,
                                self.fit_correction_y, left=0.0, right=0.0)
        return result

    def _apply_local_levels(self, coordinates: np.ndarray,
                            values: np.ndarray) -> np.ndarray:
        result = np.array(values, copy=True)
        base_x, base_y = self._unmodified_anchors()
        for center, radius, delta, excluded_half_width in self.local_levels:
            distance = np.abs(coordinates - center) / radius
            taper = (1.0 + np.cos(np.pi * np.minimum(distance, 1.0))) / 2.0
            if excluded_half_width:
                keep = ((base_x < center - excluded_half_width)
                        | (base_x > center + excluded_half_width))
                keep[0] = keep[-1] = True
                bridged = np.interp(coordinates, base_x[keep], base_y[keep])
                original = np.interp(coordinates, base_x, base_y)
                result = result + (bridged - original + delta) * taper
            else:
                result = result + delta * taper
        return result

    def active_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._unmodified_anchors()
        return x, self._apply_local_levels(x, y)

    def _unmodified_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        keep = np.ones(self.source_x.size, dtype=bool)
        for low, high in self.excluded:
            keep &= (self.source_x < low) | (self.source_x > high)
        # Retain the domain endpoints so interpolation covers the whole scan.
        keep[0] = keep[-1] = True
        return self.source_x[keep], self.source_y[keep]


def _readonly(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.flags.writeable:
        array = array.copy()
        array.setflags(write=False)
    return array


def _intervals_valid(intervals) -> bool:
    return all(np.all(np.isfinite((low, high))) and low < high for low, high in intervals)


@dataclass(frozen=True)
class FittedBackground:
    """Spline background from the joint refinement, with its settings."""

    axis_name: str
    spacing: float
    knots: np.ndarray
    coefficients: np.ndarray
    # Accepted sharp steps: position, width (Gaussian sigma), height.
    steps: tuple[tuple[float, float, float], ...] = ()
    # Positions of suggested steps the user rejected; not suggested again.
    rejected_steps: tuple[float, ...] = ()
    # Intervals where the background is bridged straight (points still fit peaks).
    excluded: tuple[tuple[float, float], ...] = ()
    # Intervals removed from the fit altogether (e.g. saturated substrate peaks).
    ignored: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "knots", _readonly(self.knots))
        object.__setattr__(self, "coefficients", _readonly(self.coefficients))
        self.validate()

    def validate(self) -> None:
        knots, coefficients = self.knots, self.coefficients
        if (knots.ndim != 1 or coefficients.ndim != 1 or knots.size < 8
                or coefficients.size != knots.size - 4
                or not np.all(np.isfinite(knots)) or not np.all(np.isfinite(coefficients))
                or np.any(np.diff(knots) < 0) or knots[3] >= knots[-4]):
            raise ValueError("Invalid background spline")
        if not np.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("Background spacing must be positive and finite")
        for position, width, height in self.steps:
            if not np.all(np.isfinite((position, width, height))) or width <= 0:
                raise ValueError("Invalid background step")
        if not all(np.isfinite(position) for position in self.rejected_steps):
            raise ValueError("Invalid rejected background step")
        if not _intervals_valid(self.excluded) or not _intervals_valid(self.ignored):
            raise ValueError("Background intervals must be finite and ordered")

    @property
    def domain(self) -> tuple[float, float]:
        return float(self.knots[3]), float(self.knots[-4])

    def values(self, coordinates: np.ndarray) -> np.ndarray:
        from scipy.interpolate import BSpline
        from scipy.special import erf

        x = np.asarray(coordinates, dtype=float)
        low, high = self.domain
        result = BSpline(self.knots, self.coefficients, 3, extrapolate=False)(
            np.clip(x, low, high))
        for position, width, height in self.steps:
            result = result + height * 0.5 * (1.0 + erf((x - position) / (np.sqrt(2.0) * width)))
        return result

    def active_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        """Points shown as background markers: the spline knots."""
        low, high = self.domain
        x = np.unique(np.clip(self.knots[3:-3], low, high))
        return x, self.values(x)
