"""Accepted measurement results, independent of widgets and plotting adapters."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Iterator

import numpy as np

from .background import BackgroundAnchors, FittedBackground

Background = BackgroundAnchors | FittedBackground
PEAK_ERROR_NAMES = frozenset({"center", "height", "fwhm", "area", "sigma", "gamma", "asymmetry"})
ASYMMETRY_RANGE = (0.2, 5.0)


def readonly_array(values: np.ndarray) -> np.ndarray:
    """Take ownership of writable input without copying immutable fit snapshots."""
    array = np.asarray(values, dtype=float)
    if array.flags.writeable:
        array = array.copy()
        array.setflags(write=False)
    return array


@dataclass(frozen=True)
class SessionPeak:
    number: int  # Stable project ID, independent of sorted table rows.
    scan_uid: str
    axis_name: str
    source_center: float
    source_x: np.ndarray
    source_background: np.ndarray
    source_profile: np.ndarray
    source_height: float
    source_area: float
    source_fwhm: float
    kind: str = "primary"
    parent_number: int | None = None
    filled: bool = True
    hkl_assignments: tuple[tuple[str, int, int, int], ...] = ()
    source_sigma: float = 0.0
    source_gamma: float = 0.0
    # False for a drawn or searched peak not yet refined by Do Fit.
    refined: bool = True
    # Background level the user indicated when drawing the peak.
    hint_level: float | None = None
    # Standard errors from the joint refinement, in source units.
    errors: dict[str, float] = field(default_factory=dict)
    # Split Voigt: low-angle widths are this many times the high-angle widths.
    asymmetry: float | None = None
    # The user forbade an asymmetric profile for this peak.
    symmetric_only: bool = False
    # Largest FWHM Do Fit may give this peak, fixed when it is drawn or found
    # (five times its FWHM then). A narrow peak cannot grow, Do Fit after
    # Do Fit, into a broad band that takes over the background; to make it
    # broad, redraw it. None (older files): set from the current width at the
    # next Do Fit.
    max_fwhm: float | None = None
    # A Kα2 line fitted as part of its parent's doublet: centre, widths and
    # area follow the parent (LineSettings), Do Fit recomputes it.
    linked: bool = False
    # Refined against the smoothed curve (SmoothingSettings.fit): the
    # points are no longer independent and the errors are understated.
    smoothed: bool = False

    def __post_init__(self) -> None:
        if self.linked and (self.kind != "ka2" or self.parent_number is None):
            raise ValueError("Only a Kα2 line with a parent can be linked")
        for name in ("source_x", "source_background", "source_profile"):
            object.__setattr__(self, name, readonly_array(getattr(self, name)))
        object.__setattr__(self, "errors", dict(self.errors))


@dataclass(frozen=True)
class LineSettings:
    """Spectral lines of one measurement axis that peak search and Do Fit model.

    ``alpha2``: every peak is a Kα1 + Kα2 doublet whose Kα2 area is
    ``alpha2_ratio`` times the Kα1 area. ``beta``: peak search marks peaks at
    Kβ positions; they stay free components (the Kβ intensity depends on the
    filter or monochromator). Both are off by default.
    """
    alpha2: bool = False
    alpha2_ratio: float = 0.5
    beta: bool = False

    def __post_init__(self) -> None:
        ratio = float(self.alpha2_ratio)
        if not (np.isfinite(ratio) and 0.0 < ratio <= 2.0):
            raise ValueError("The Kα2/Kα1 ratio must be between 0 and 2")
        object.__setattr__(self, "alpha2_ratio", ratio)
        object.__setattr__(self, "alpha2", bool(self.alpha2))
        object.__setattr__(self, "beta", bool(self.beta))


SMOOTHING_METHODS = ("whittaker", "savgol", "fourier")


@dataclass(frozen=True)
class SmoothingSettings:
    """Smoothing of one measurement axis; the measured points are not changed.

    ``whittaker``: penalised second differences, λ = 10**``strength``.
    ``savgol``: Savitzky–Golay, ``window`` points, polynomial ``order``.
    ``fourier``: the frequency ``band`` (fractions of the Nyquist frequency)
    is kept, ``cuts`` are removed; the mean is always kept.
    ``search``: peak search finds maxima on the smoothed curve (default).
    ``fit``: Do Fit refines against the smoothed curve (off by default).
    """
    method: str = "whittaker"
    strength: float = 0.0
    window: int = 7
    order: int = 2
    band: tuple[float, float] = (0.0, 1.0)
    cuts: tuple[tuple[float, float], ...] = ()
    search: bool = True
    fit: bool = False

    def __post_init__(self) -> None:
        if self.method not in SMOOTHING_METHODS:
            raise ValueError("Unknown smoothing method")
        strength = float(self.strength)
        if not (np.isfinite(strength) and -6.0 <= strength <= 14.0):
            raise ValueError("The smoothing strength is out of range")
        window, order = int(self.window), int(self.order)
        if window != self.window or order != self.order or window < 3 or window % 2 == 0 \
                or not 0 <= order < window or order > 6:
            raise ValueError("The Savitzky–Golay window must be odd and longer than the order")
        band = tuple(float(v) for v in self.band)
        cuts = tuple(tuple(float(v) for v in cut) for cut in self.cuts)
        for low, high in (band, *cuts):
            if not (0.0 <= low < high <= 1.0):
                raise ValueError("Frequency bands lie between 0 and 1, low below high")
        if any(len(cut) != 2 for cut in cuts):
            raise ValueError("A cut is a frequency band")
        object.__setattr__(self, "strength", strength)
        object.__setattr__(self, "window", window)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "band", band)
        object.__setattr__(self, "cuts", cuts)
        object.__setattr__(self, "search", bool(self.search))
        object.__setattr__(self, "fit", bool(self.fit))


@dataclass(frozen=True)
class CompanionProposal:
    parent_number: int
    parent_center: float
    predicted_center: float
    fitted_center: float
    existing_number: int


AnalysisListener = Callable[[frozenset[str]], None]


class MeasurementAnalysis:
    """Single owner of peaks, background estimates and their relationships.

    Results use native measurement coordinates and are keyed by document ID
    and axis. Display transforms do not invalidate them. ProjectStore resets
    them when data changes or a measurement leaves Viewer. Collections are
    exposed as snapshots; all changes use this API.
    """

    def __init__(self) -> None:
        self._peaks: dict[int, SessionPeak] = {}
        self._backgrounds: dict[tuple[str, str], Background] = {}
        self._line_settings: dict[tuple[str, str], LineSettings] = {}
        self._smoothing: dict[tuple[str, str], SmoothingSettings] = {}
        self._next_peak_number = 1
        self._listeners: list[AnalysisListener] = []
        self._batch_depth = 0
        self._changed_uids: set[str] = set()

    @property
    def peaks(self) -> tuple[SessionPeak, ...]:
        return tuple(self._peaks.values())

    @property
    def backgrounds(self) -> tuple[tuple[str, Background], ...]:
        return tuple((uid, value) for (uid, _axis), value in self._backgrounds.items())

    @property
    def next_peak_number(self) -> int:
        return self._next_peak_number

    def reserve_peak_numbers(self, next_number: int) -> None:
        if not isinstance(next_number, int) or isinstance(next_number, bool) or next_number < 1:
            raise ValueError('The next peak number must be a positive integer')
        self._next_peak_number = max(self._next_peak_number, next_number)

    def peaks_for(self, scan_uid: str, axis_name: str | None = None) -> tuple[SessionPeak, ...]:
        return tuple(peak for peak in self._peaks.values()
                     if peak.scan_uid == scan_uid
                     and (axis_name is None or peak.axis_name == axis_name))

    def peak(self, number: int, scan_uid: str | None = None) -> SessionPeak | None:
        peak = self._peaks.get(number)
        return peak if peak is not None and (scan_uid is None or peak.scan_uid == scan_uid) else None

    def subscribe(self, listener: AnalysisListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: AnalysisListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Coalesce notifications; callers prepare fallible results before committing."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if not self._batch_depth:
                self._notify()

    def _changed(self, *uids: str) -> None:
        self._changed_uids.update(uids)
        if not self._batch_depth:
            self._notify()

    def _notify(self) -> None:
        if not self._changed_uids:
            return
        uids = frozenset(self._changed_uids)
        self._changed_uids.clear()
        for listener in tuple(self._listeners):
            listener(uids)

    def put_peak(self, peak: SessionPeak) -> SessionPeak:
        """Import or replace one peak while retaining its document/axis identity."""
        if peak.number < 1:
            raise ValueError("Accepted peaks require positive stable IDs")
        previous = self._peaks.get(peak.number)
        if previous is not None and (previous.scan_uid, previous.axis_name) != (peak.scan_uid, peak.axis_name):
            raise ValueError("A peak ID cannot move to another measurement or axis")
        self._peaks[peak.number] = peak
        self._next_peak_number = max(self._next_peak_number, peak.number + 1)
        self._changed(peak.scan_uid)
        return peak

    def add_peak(self, scan_uid: str, axis_name: str, **values) -> SessionPeak:
        return self.put_peak(SessionPeak(self._next_peak_number, scan_uid, axis_name, **values))

    def update_peak(self, number: int, *, scan_uid: str | None = None, **values) -> SessionPeak | None:
        if {"number", "scan_uid", "axis_name"} & values.keys():
            raise ValueError("Peak identity cannot be changed")
        peak = self.peak(number, scan_uid)
        return self.put_peak(replace(peak, **values)) if peak is not None else None

    def accept_peak(self, scan_uid: str, axis_name: str, *, center_tolerance: float,
                    manual: bool = False, replace_number: int | None = None,
                    **values) -> SessionPeak | None:
        """Accept a preview: suppress duplicate found peaks, retain IDs on redraw.

        A drawn component (``manual``) is always added unless ``replace_number``
        names the peak being redrawn: a broad component drawn under a narrow
        one has the same centre but is a different component.
        """
        if manual and replace_number is None:
            return self.add_peak(scan_uid, axis_name, **values)
        if replace_number is not None:
            existing = self.peak(replace_number, scan_uid)
            if existing is None or existing.axis_name != axis_name:
                raise ValueError("The peak being replaced no longer belongs to this scan axis")
        else:
            existing = next((peak for peak in self.peaks_for(scan_uid, axis_name)
                             if abs(peak.source_center - values["source_center"]) < abs(center_tolerance)), None)
        if existing is not None:
            return self.update_peak(existing.number, **values) if manual else None
        return self.add_peak(scan_uid, axis_name, **values)

    def commit_fit(self, peaks: Iterable[SessionPeak], *, scan_uid: str,
                   axis_name: str, background: Background | None,
                   added: Iterable[dict] = (), removed: Iterable[int] = ()) -> None:
        """Commit a completed joint fit once, preserving unrelated measurements.

        ``added`` are the field values of new linked Kα2 lines (numbered
        here); ``removed`` the numbers of linked lines no longer modelled.
        """
        peaks, added, removed = tuple(peaks), tuple(added), tuple(removed)
        for peak in peaks:
            previous = self.peak(peak.number, scan_uid)
            if (previous is None or previous.axis_name != axis_name
                    or (peak.scan_uid, peak.axis_name) != (scan_uid, axis_name)):
                raise ValueError("Fit results no longer match the accepted peaks")
        for number in removed:
            previous = self.peak(number, scan_uid)
            if previous is None or previous.axis_name != axis_name or not previous.linked:
                raise ValueError("Only linked lines of this axis can be removed by a fit")
        if background is not None and background.axis_name != axis_name:
            raise ValueError("Fit background does not match the measurement axis")
        with self.batch():
            for number in removed:
                del self._peaks[number]
                self._changed(scan_uid)
            for peak in peaks:
                self.put_peak(peak)
            for values in added:
                self.add_peak(scan_uid, axis_name, **values)
            if background is not None:
                self.set_background(scan_uid, background)

    def line_settings_for(self, scan_uid: str, axis_name: str) -> LineSettings:
        return self._line_settings.get((scan_uid, axis_name), LineSettings())

    @property
    def line_settings(self) -> tuple[tuple[str, str, LineSettings], ...]:
        return tuple((uid, axis, value) for (uid, axis), value in self._line_settings.items())

    def set_line_settings(self, scan_uid: str, axis_name: str, settings: LineSettings) -> None:
        key = (scan_uid, axis_name)
        if settings == LineSettings():
            changed = self._line_settings.pop(key, None) is not None
        else:
            changed = self._line_settings.get(key) != settings
            self._line_settings[key] = settings
        if changed:
            self._changed(scan_uid)

    def smoothing_for(self, scan_uid: str, axis_name: str) -> SmoothingSettings | None:
        return self._smoothing.get((scan_uid, axis_name))

    @property
    def smoothings(self) -> tuple[tuple[str, str, SmoothingSettings], ...]:
        return tuple((uid, axis, value) for (uid, axis), value in self._smoothing.items())

    def set_smoothing(self, scan_uid: str, axis_name: str,
                      settings: SmoothingSettings | None) -> None:
        key = (scan_uid, axis_name)
        if settings is None:
            changed = self._smoothing.pop(key, None) is not None
        else:
            changed = self._smoothing.get(key) != settings
            self._smoothing[key] = settings
        if changed:
            self._changed(scan_uid)

    def rename_axis(self, scan_uid: str, old: str, new: str) -> None:
        """Move results to another name of the same coordinates (XY axis assignment)."""
        if old == new:
            return
        if self.peaks_for(scan_uid, new) or (scan_uid, new) in self._backgrounds:
            raise ValueError("The measurement already has results on that axis")
        with self.batch():
            for peak in self.peaks_for(scan_uid, old):
                self._peaks[peak.number] = replace(peak, axis_name=new)
            background = self._backgrounds.pop((scan_uid, old), None)
            if background is not None:
                self._backgrounds[(scan_uid, new)] = replace(background, axis_name=new)
            settings = self._line_settings.pop((scan_uid, old), None)
            if settings is not None:
                self._line_settings[(scan_uid, new)] = settings
            smoothing = self._smoothing.pop((scan_uid, old), None)
            if smoothing is not None:
                self._smoothing[(scan_uid, new)] = smoothing
            self._changed(scan_uid)

    def remove_peak(self, number: int, scan_uid: str | None = None) -> None:
        peak = self.peak(number, scan_uid)
        if peak is None:
            return
        with self.batch():
            del self._peaks[number]
            self._changed(peak.scan_uid)
            for companion in self.peaks_for(peak.scan_uid, peak.axis_name):
                if companion.parent_number != number:
                    continue
                if companion.linked:
                    # A linked Kα2 is part of its parent's doublet.
                    del self._peaks[companion.number]
                else:
                    self.update_peak(companion.number, kind="primary", parent_number=None)

    def clear_peaks(self, scan_uid: str | None = None, axis_name: str | None = None) -> None:
        with self.batch():
            for peak in self.peaks:
                if ((scan_uid is None or peak.scan_uid == scan_uid)
                        and (axis_name is None or peak.axis_name == axis_name)):
                    del self._peaks[peak.number]
                    self._changed(peak.scan_uid)

    def classify_companions(self, scan_uid: str, kind: str, pairs: dict[int, int]) -> None:
        if kind not in {"ka2", "kb"}:
            raise ValueError("Unknown companion type")
        if len(set(pairs.values())) != len(pairs) or pairs.keys() & set(pairs.values()):
            raise ValueError("A peak can participate in only one new companion pair")
        replacements = []
        for number, parent_number in pairs.items():
            peak, parent = self.peak(number, scan_uid), self.peak(parent_number, scan_uid)
            if (peak is None or parent is None or number == parent_number
                    or peak.axis_name != parent.axis_name
                    or peak.kind != "primary" or parent.kind != "primary"
                    or any(p.kind == kind and p.parent_number == parent_number
                           for p in self.peaks_for(scan_uid, parent.axis_name))):
                raise ValueError("Companions require a primary parent on the same measurement axis")
            replacements.append(replace(peak, kind=kind, parent_number=parent_number))
        with self.batch():
            for peak in replacements:
                self.put_peak(peak)

    def assign_hkl(self, scan_uid: str, number: int, assignment: tuple[str, int, int, int]) -> None:
        peak = self.peak(number, scan_uid)
        if peak is not None and assignment not in peak.hkl_assignments:
            self.update_peak(number, hkl_assignments=(*peak.hkl_assignments, assignment))

    def clear_hkl(self, scan_uid: str, number: int) -> None:
        self.update_peak(number, scan_uid=scan_uid, hkl_assignments=())

    def invalidate_phase(self, phase_uid: str) -> None:
        with self.batch():
            for peak in self.peaks:
                retained = tuple(entry for entry in peak.hkl_assignments if entry[0] != phase_uid)
                if retained != peak.hkl_assignments:
                    self.update_peak(peak.number, hkl_assignments=retained)

    def background_for(self, scan_uid: str, axis_name: str) -> Background | None:
        return self._backgrounds.get((scan_uid, axis_name))

    def set_background(self, scan_uid: str, background: Background) -> None:
        self._backgrounds[(scan_uid, background.axis_name)] = background
        self._changed(scan_uid)

    def clear_background(self, scan_uid: str, axis_name: str) -> None:
        if self._backgrounds.pop((scan_uid, axis_name), None) is not None:
            self._changed(scan_uid)

    def set_symmetric_only(self, scan_uid: str, number: int, symmetric: bool) -> None:
        """Forbid (or allow again) an asymmetric profile; takes effect at Do Fit."""
        peak = self.peak(number, scan_uid)
        if peak is not None and peak.symmetric_only != bool(symmetric):
            self.update_peak(number, scan_uid=scan_uid, symmetric_only=bool(symmetric))

    def invalidate_measurement(self, scan_uid: str) -> None:
        with self.batch():
            self.clear_peaks(scan_uid)
            for uid, axis_name in tuple(self._backgrounds):
                if uid == scan_uid:
                    self.clear_background(uid, axis_name)
            for uid, axis_name in tuple(self._line_settings):
                if uid == scan_uid:
                    del self._line_settings[(uid, axis_name)]
            for uid, axis_name in tuple(self._smoothing):
                if uid == scan_uid:
                    del self._smoothing[(uid, axis_name)]
                    self._changed(uid)

    def invalidate_document(self, uid: str) -> None:
        with self.batch():
            self.invalidate_measurement(uid)
            self.invalidate_phase(uid)
