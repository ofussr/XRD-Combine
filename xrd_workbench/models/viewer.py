"""GUI-independent state and numeric transforms for the scan viewer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .data_errors import XRDDataError
from .scan import Scan1D, clone_scan
from .phase_scan import PhaseScanState


DEFAULT_PLOT_COLOURS = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
)


def axis_key(name: str) -> str:
    """Return a stable comparison key for a scan-axis name."""

    return str(name).replace(" ", "").replace("-", "").lower()


def is_two_theta(name: str) -> bool:
    return axis_key(name) in {"2theta", "twotheta", "2θ"}


def axis_has_degree_units(name: str) -> bool:
    return axis_key(name) in {
        "2theta",
        "twotheta",
        "2θ",
        "theta",
        "omega",
        "chi",
        "phi",
    }


@dataclass
class PlotItem:
    """One measurement or phase and its viewer-local presentation state."""

    uid: str
    name: str
    kind: str
    source: Path
    colour: str
    visible: bool = True
    scan: Scan1D | None = None
    structure: Any | None = None
    x_shift: float = 0.0
    x_scale: float = 1.0
    y_shift: float = 0.0
    y_factor: float = 1.0
    shift_omega: bool = True
    show_peak_sum: bool = True

    @property
    def is_measurement(self) -> bool:
        return self.scan is not None

    @property
    def is_phase(self) -> bool:
        return self.structure is not None

    def display_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self.scan is None:
            return np.empty(0), np.empty(0)
        return (
            np.asarray(self.scan.x, dtype=float) * self.x_scale + self.x_shift,
            np.asarray(self.scan.y, dtype=float) * self.y_factor + self.y_shift,
        )

    def reset_transform(self) -> None:
        self.x_shift = 0.0
        self.x_scale = 1.0
        self.y_shift = 0.0
        self.y_factor = 1.0
        self.shift_omega = True


@dataclass(frozen=True)
class ViewerViewport:
    """Current limits in the selected display coordinates.

    X follows the selected angle/d-spacing mode. Y is in counts for linear/log
    scales and transformed coordinates for sqrt/square, in both renderers.
    """

    x: tuple[float, float]
    y: tuple[float, float]

    def __post_init__(self) -> None:
        if any(not all(np.isfinite(pair)) or pair[0] >= pair[1] for pair in (self.x, self.y)):
            raise ValueError('Viewport limits must be finite and increasing.')


@dataclass
class PlotAppearance:
    """Accepted PyQtGraph plot formatting, shared with calculation pages."""

    line_width: float = 2.0
    grid_enabled: bool = True
    grid_alpha: float = .10
    legend_enabled: bool = True
    x_major_ticks: bool = True
    x_minor_ticks: bool = False
    y_major_ticks: bool = True
    y_minor_ticks: bool = False
    custom_x_label: str = ''
    custom_y_label: str = ''


@dataclass
class ViewerPlotState:
    """Matplotlib-independent state shared by present and future view adapters."""

    phase_layout: str = "overlay"
    phase_style: str = "sticks"
    intensity_scale: str = "log"
    x_display_mode: str = "angle"
    display_wavelength: float = 1.54056
    vertical_offset: float = 0.0
    phase_height_percent: float = 25.0
    overlay_single_line: bool = True
    overlay_height_percent: float = 10.0
    axes_linked: bool = True
    navigation_x_bounds: tuple[float, float] = (0.0, 1.0)
    navigation_y_bounds: tuple[float, float] = (0.0, 1.0)
    overlay_phase_top: float = 0.0
    profile_fwhm: float = 0.12
    manual_limits: tuple[float | None, float | None, float | None, float | None] = (None,) * 4
    viewport: ViewerViewport | None = None
    phase_viewport: ViewerViewport | None = None
    appearance: PlotAppearance = field(default_factory=PlotAppearance)

    def set_phase_height(self, value: float) -> float:
        if not np.isfinite(value):
            raise XRDDataError("viewer_phase_height")
        self.phase_height_percent = max(10.0, min(85.0, float(value)))
        return self.phase_height_percent

    def set_overlay_height(self, value: float) -> float:
        if not np.isfinite(value):
            raise XRDDataError("viewer_overlay_height")
        self.overlay_height_percent = max(1.0, min(100.0, float(value)))
        return self.overlay_height_percent


@dataclass
class ViewerState:
    """Ordered collection of objects connected to the Viewer workspace."""

    colours: Sequence[str] = DEFAULT_PLOT_COLOURS
    items: dict[str, PlotItem] = field(default_factory=dict)
    plot: ViewerPlotState = field(default_factory=ViewerPlotState)
    phase_scan: PhaseScanState = field(default_factory=PhaseScanState)
    selected_uid: str | None = None
    column_widths: tuple[int, ...] = (200, 48, 72, 48)
    # Knot spacing of the background spline on the source axis; the scale of
    # background change shown to the user is BASE_BEND (4) times this value.
    background_spacing: float = 0.75
    result_mode: str = 'add'
    _colour_index: int = 0
    _payloads: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def sync_document(self, document: Any) -> None:
        """Attach or refresh a project source while preserving presentation choices."""

        uid = document.uid
        item = self.items.get(uid)
        if item is None:
            item = PlotItem(uid, document.name, document.kind, document.source, self.next_colour())
            self.add(item)
        item.name = document.name
        item.source = document.source
        if self._payloads.get(uid) is document.payload:
            return
        if document.kind == 'scan':
            item.scan = clone_scan(document.payload)
            item.reset_transform()
            self.phase_scan.invalidate_measurement(uid)
            self.phase_scan.ensure_angles(uid, item.scan)
        else:
            item.structure = getattr(document.payload, 'diffraction', None)
        self._payloads[uid] = document.payload

    def next_colour(self) -> str:
        if not self.colours:
            raise XRDDataError("viewer_no_colours")
        colour = self.colours[self._colour_index % len(self.colours)]
        self._colour_index += 1
        return colour

    def add(self, item: PlotItem) -> bool:
        if item.uid in self.items:
            return False
        self.items[item.uid] = item
        return True

    def remove(self, uid: str) -> PlotItem | None:
        self._payloads.pop(uid, None)
        self.phase_scan.remove(uid)
        if self.selected_uid == uid:
            self.selected_uid = None
        return self.items.pop(uid, None)

    def clear(self) -> None:
        self.items.clear()
        self._colour_index = 0
        self.plot = ViewerPlotState()
        self.phase_scan = PhaseScanState()
        self._payloads.clear()
        self.selected_uid = None
        self.background_spacing = 0.75
        self.result_mode = 'add'

    def group_uids(self, uid: str) -> list[str]:
        item = self.items.get(uid)
        if item is None:
            return []
        return [
            key
            for key, value in self.items.items()
            if value.is_measurement == item.is_measurement
        ]

    def move_to_target(self, uid: str, target: str) -> list[str]:
        """Move within the measurement or phase group, preserving other items."""

        group = self.group_uids(uid)
        if uid == target or target not in group:
            return list(self.items)
        target_index = group.index(target)
        group.remove(uid)
        group.insert(target_index, uid)
        group_keys = set(group)
        iterator = iter(group)
        order = [next(iterator) if key in group_keys else key for key in self.items]
        reordered = {key: self.items[key] for key in order}
        self.items.clear()
        self.items.update(reordered)
        return order

    def visible_scans(self) -> list[PlotItem]:
        return [item for item in self.items.values() if item.visible and item.is_measurement]

    def visible_phases(self) -> list[PlotItem]:
        return [item for item in self.items.values() if item.visible and item.is_phase]

    def cif_axes_compatible(self) -> bool:
        return all(
            item.scan is not None and is_two_theta(item.scan.axis_name)
            for item in self.visible_scans()
        )

    def toggle(self, uid: str) -> bool | None:
        item = self.items.get(uid)
        if item is None:
            return None
        item.visible = not item.visible
        return item.visible

    def show_all(self) -> None:
        for item in self.items.values():
            item.visible = True


def transformed_intensity(values: np.ndarray, mode: str) -> np.ndarray:
    """Apply a display-only intensity transform to physical values."""

    array = np.asarray(values, dtype=float)
    if mode == "log":
        # A logarithmic axis cannot represent zero or negative intensities.
        # Keep genuine missing samples as NaN, but clip finite non-positive
        # values to the smallest positive value already present in this curve.
        # This matches the visual meaning of a log floor without introducing
        # artificial gaps or changing the source measurement.
        result = array.copy()
        finite = np.isfinite(result)
        positive = result[finite & (result > 0.0)]
        floor = float(np.min(positive)) if positive.size else 1.0
        result[finite & (result <= 0.0)] = floor
        return result
    if mode == "sqrt":
        return np.sqrt(np.clip(array, 0, None))
    if mode == "square":
        return np.square(array)
    return array


def two_theta_to_d(
    values: Sequence[float] | np.ndarray,
    wavelength: float,
) -> np.ndarray:
    """Convert 2-theta degrees to d spacing without mutating the source."""

    source = np.asarray(values, dtype=float)
    result = np.full(source.shape, np.nan, dtype=float)
    wavelength = float(wavelength)
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        return result
    valid = np.isfinite(source) & (source > 0.0) & (source < 180.0)
    sine = np.sin(np.deg2rad(source[valid] / 2.0))
    result[valid] = wavelength / (2.0 * sine)
    return result


def d_to_two_theta(
    values: Sequence[float] | np.ndarray,
    wavelength: float,
) -> np.ndarray:
    """Convert d spacing to 2-theta degrees for one wavelength."""

    source = np.asarray(values, dtype=float)
    result = np.full(source.shape, np.nan, dtype=float)
    wavelength = float(wavelength)
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        return result
    valid = np.isfinite(source) & (source > 0.0)
    argument = np.zeros(source.shape, dtype=float)
    argument[valid] = wavelength / (2.0 * source[valid])
    valid &= (argument > 0.0) & (argument < 1.0)
    result[valid] = np.rad2deg(2.0 * np.arcsin(argument[valid]))
    return result


def intensity_limits(
    values: Iterable[np.ndarray],
    *,
    logarithmic: bool = False,
) -> tuple[float, float]:
    """Return padded display limits without altering physical intensities."""

    finite_parts = []
    for value in values:
        array = np.asarray(value, dtype=float)
        finite = array[np.isfinite(array)]
        if finite.size:
            finite_parts.append(finite)
    merged = np.concatenate(finite_parts) if finite_parts else np.empty(0, dtype=float)
    if logarithmic:
        merged = merged[merged > 0]
    if merged.size == 0:
        return (0.1, 10.0) if logarithmic else (0.0, 1.0)
    low = float(np.min(merged))
    high = float(np.max(merged))
    if np.isclose(low, high, rtol=0.0, atol=1e-15):
        if logarithmic:
            return max(low / 2.0, np.finfo(float).tiny), high * 2.0
        padding = max(abs(low) * 0.05, 0.5)
        return low - padding, high + padding
    if logarithmic:
        return max(low / 1.25, np.finfo(float).tiny), high * 1.25
    padding = 0.04 * (high - low)
    return low - padding, high + padding


def overlay_phase_geometry(
    phase_count: int,
    *,
    single_line: bool = True,
    height_percent: float = 10.0,
) -> tuple[list[tuple[float, float]], float]:
    """Return phase baselines, amplitudes and the occupied axes fraction."""

    if phase_count <= 0:
        return [], 0.0
    if not np.isfinite(height_percent):
        raise XRDDataError("viewer_overlay_height")
    if single_line:
        amplitude = max(0.01, min(1.0, float(height_percent) / 100.0))
        return [(0.0, amplitude)] * phase_count, amplitude

    band_height = min(0.14, 0.42 / phase_count)
    bottom = 0.025
    bands = [
        (
            bottom + (phase_count - index - 1) * band_height,
            band_height * 0.75,
        )
        for index in range(phase_count)
    ]
    return bands, bottom + phase_count * band_height


def positive_data_x_limits(
    coordinates: np.ndarray,
    intensities: np.ndarray,
) -> tuple[float, float] | None:
    """Return padded X limits for values visible on a logarithmic plot."""

    x_values = np.asarray(coordinates, dtype=float)
    y_values = np.asarray(intensities, dtype=float)
    valid = np.isfinite(x_values) & np.isfinite(y_values) & (y_values > 0)
    if not np.any(valid):
        valid = np.isfinite(x_values) & np.isfinite(y_values)
    if not np.any(valid):
        return None
    displayed_x = np.sort(x_values[valid])
    if displayed_x.size >= 4:
        gaps = np.diff(displayed_x)
        ordinary_gaps = gaps[gaps > 0]
        if ordinary_gaps.size:
            threshold = 10.0 * float(np.median(ordinary_gaps))
            split_indices = np.flatnonzero(gaps > threshold) + 1
            segments = np.split(displayed_x, split_indices)
            dominant = max(segments, key=np.size)
            if dominant.size >= 0.75 * displayed_x.size:
                displayed_x = dominant
    lower = float(displayed_x[0])
    upper = float(displayed_x[-1])
    span = upper - lower
    padding = 0.02 * span if span > 0 else max(0.1, abs(lower) * 0.02)
    return lower - padding, upper + padding


def scan_x_limits(
    items: Iterable[PlotItem],
    *,
    default: tuple[float, float] = (5.0, 120.0),
) -> tuple[float, float]:
    """Find the complete shifted X range of visible measurements."""

    scans = [item for item in items if item.visible and item.scan is not None]
    if scans:
        displayed = [item.display_arrays()[0] for item in scans]
        minimum = min(float(np.nanmin(values)) for values in displayed)
        maximum = max(float(np.nanmax(values)) for values in displayed)
    else:
        minimum, maximum = map(float, default)
    if np.isclose(minimum, maximum, rtol=0.0, atol=1e-12):
        padding = max(0.5, abs(minimum) * 0.02)
        minimum -= padding
        maximum += padding
    return minimum, maximum


def resolve_limits(
    automatic: tuple[float, float],
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float, float]:
    """Apply optional manual bounds and validate the resulting interval."""

    low = automatic[0] if minimum is None else float(minimum)
    high = automatic[1] if maximum is None else float(maximum)
    if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
        raise XRDDataError("viewer_limits_order", minimum=low, maximum=high)
    return float(low), float(high)


def scrollbar_window(
    bounds: tuple[float, float],
    current: tuple[float, float],
    *,
    vertical: bool = False,
) -> tuple[float, float, bool]:
    """Return platform-neutral scrollbar fractions for the current view."""

    full_low, full_high = sorted(map(float, bounds))
    current_low, current_high = sorted(map(float, current))
    full_span = full_high - full_low
    current_span = current_high - current_low
    movable = (
        np.isfinite(full_span)
        and np.isfinite(current_span)
        and full_span > 0
        and current_span < full_span * (1.0 - 1e-9)
    )
    if not movable:
        return 0.0, 1.0, False
    if vertical:
        first = (full_high - current_high) / full_span
    else:
        first = (current_low - full_low) / full_span
    size = current_span / full_span
    first = max(0.0, min(1.0 - size, first))
    return first, first + size, True


def scrolled_limits(
    bounds: tuple[float, float],
    current: tuple[float, float],
    command: str,
    value: float,
    units: str = "units",
    *,
    vertical: bool = False,
) -> tuple[float, float]:
    """Calculate a new visible interval from a generic scrollbar command."""

    full_low, full_high = sorted(map(float, bounds))
    current_low, current_high = sorted(map(float, current))
    full_span = full_high - full_low
    view_span = min(current_high - current_low, full_span)
    if not np.isfinite(full_span) or full_span <= 0 or view_span >= full_span:
        return current_low, current_high

    if command == "moveto":
        fraction = float(value)
        if vertical:
            high = full_high - fraction * full_span
            low = high - view_span
        else:
            low = full_low + fraction * full_span
    elif command == "scroll":
        step = view_span * 0.8 if units == "pages" else full_span * 0.02
        direction = -1.0 if vertical else 1.0
        low = current_low + direction * float(value) * step
    else:
        return current_low, current_high

    low = max(full_low, min(full_high - view_span, low))
    return low, low + view_span


__all__ = [
    "DEFAULT_PLOT_COLOURS",
    "PlotItem",
    "ViewerPlotState",
    "ViewerState",
    "axis_has_degree_units",
    "axis_key",
    "d_to_two_theta",
    "is_two_theta",
    "intensity_limits",
    "overlay_phase_geometry",
    "positive_data_x_limits",
    "resolve_limits",
    "scan_x_limits",
    "scrolled_limits",
    "scrollbar_window",
    "transformed_intensity",
    "two_theta_to_d",
]
