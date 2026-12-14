"""Qt-free operations on accepted measurement analysis results.

Do Fit and background recalculation both refine the background and every
accepted peak of one measurement axis together (services.joint_fit). Results
are committed only after a converged refinement; otherwise the previous
accepted results stay unchanged and AnalysisFitError explains why.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..models.analysis import (
    ASYMMETRY_RANGE, Background, CompanionProposal, MeasurementAnalysis, SessionPeak,
)
from ..models.background import BackgroundAnchors, FittedBackground
from ..models.scan import Scan1D
from .background_steps import StepCandidate, detect_steps
from .joint_fit import (
    ComponentSeed, FitCancelled, FittedComponent, JointFitError, JointFitProgress,
    JointFitResult, LevelHint, joint_fit, line_shape, shape, voigt_fwhm, widths_for_fwhm,
)
from .smoothing import smooth
from .spectral_lines import (
    Companion, companion_slope, is_two_theta_axis, pair_by_position,
)

ASYMMETRY_EVIDENCE = 3.0   # antisymmetric residual needed to try a split profile, in σ
ASYMMETRY_SIGNIFICANCE = 3.0  # |ratio − 1| needed to keep it, in its standard error
PROFILE_REACH = 8.0        # stored profile window around a peak, in FWHM
WIDTH_GROWTH = 5.0         # FWHM may reach this many times the accepted FWHM


class AnalysisFitError(ValueError):
    """The refinement did not converge or failed; nothing was committed."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class FitProgress:
    percent: int
    phase: str = "refine"
    profile_changes: int = 0
    struggling: bool = False


@dataclass(frozen=True)
class BackgroundSettings:
    """The user's background choices for one measurement axis."""

    spacing: float
    steps: tuple[tuple[float, float], ...] = ()       # accepted: position, width
    rejected_steps: tuple[float, ...] = ()
    excluded: tuple[tuple[float, float], ...] = ()
    ignored: tuple[tuple[float, float], ...] = ()

    def with_interval(self, kind: str, low: float, high: float) -> BackgroundSettings:
        low, high = sorted((float(low), float(high)))
        if high <= low:
            return self
        if kind == "excluded":
            return replace(self, excluded=(*self.excluded, (low, high)))
        if kind == "ignored":
            return replace(self, ignored=(*self.ignored, (low, high)))
        raise ValueError(f"Unknown interval kind: {kind}")


def settings_for(background: Background | None, spacing: float) -> BackgroundSettings:
    """Current settings; an older anchor background contributes its exclusions."""
    if isinstance(background, FittedBackground):
        return BackgroundSettings(spacing, tuple((p, w) for p, w, _h in background.steps),
                                  background.rejected_steps, background.excluded,
                                  background.ignored)
    if isinstance(background, BackgroundAnchors):
        return BackgroundSettings(spacing, excluded=background.excluded)
    return BackgroundSettings(spacing)


# ------------------------------------------------------------------ steps

def suggest_steps(scan: Scan1D, settings: BackgroundSettings, *,
                  wavelength: float | None) -> list[StepCandidate]:
    """Detected steps, without those already accepted or rejected nearby."""
    x = np.asarray(scan.x, dtype=float)
    y = np.asarray(scan.y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[valid], kind="stable")
    x, y = x[valid][order], y[valid][order]
    if x.size < 50 or np.any(np.diff(x) <= 0):
        return []
    angular = scan.axis_name.lower().replace(" ", "") in {"2theta", "2θ", "twotheta"}
    from .detector_noise import detector_noise
    signal = detector_noise(x, y, scan.metadata.get("powder_optics"), scan.axis_name)
    found = detect_steps(x, y, period=signal.period if signal else None, wavelength=wavelength if angular else None,
                         ignored=settings.ignored)
    known = [p for p, _w in settings.steps] + list(settings.rejected_steps)
    return [c for c in found if all(abs(c.position - p) > 0.05 for p in known)
            and not _inside(c.position, settings.ignored)]


def _inside(position: float, intervals) -> bool:
    return any(min(a, b) <= position <= max(a, b) for a, b in intervals)


# -------------------------------------------------------------------- fit

def _seed(peak: SessionPeak, *, asymmetric: bool,
          companion: Companion | None = None) -> ComponentSeed:
    sigma, gamma = peak.source_sigma, peak.source_gamma
    if not (sigma > 0 and gamma > 0):
        sigma, gamma = widths_for_fwhm(max(float(peak.source_fwhm), 1e-6))
    ratio = None
    if asymmetric:
        ratio = float(np.clip(peak.asymmetry or 1.0, *ASYMMETRY_RANGE))
    elif peak.asymmetry is not None:
        # Re-express the stored split profile as an equal-FWHM symmetric seed.
        scale = (1.0 + peak.asymmetry) / 2.0
        sigma, gamma = sigma * scale, gamma * scale
    return ComponentSeed(float(peak.source_center), max(float(peak.source_height), 1e-12),
                         float(sigma), float(gamma), peak.number, ratio,
                         width_limit(peak) / 3.0, companion)


def width_limit(peak: SessionPeak) -> float:
    """Largest FWHM for this peak: fixed at acceptance, else 5 × current FWHM.

    The fit bounds σ and γ by a third of it: a symmetric Voigt then stays
    within about 1.2 times the limit (a split profile may exceed it by its ratio).
    """
    if peak.max_fwhm is not None:
        return float(peak.max_fwhm)
    return WIDTH_GROWTH * max(float(peak.source_fwhm), 1e-6)


def _hints(peaks) -> tuple[LevelHint, ...]:
    return tuple(LevelHint(float(p.source_center), float(p.hint_level),
                           max(float(p.source_height), 1e-12))
                 for p in peaks if p.hint_level is not None)


def _run(x, y, seeds, settings, hints, background, cancelled=None, progress=None):
    # A step inside an ignored interval has no data on either side.
    settings = replace(settings, steps=tuple(step for step in settings.steps
                                             if not _inside(step[0], settings.ignored)))
    try:
        result = joint_fit(x, y, seeds, spacing=settings.spacing, hints=hints,
                           excluded=settings.excluded, steps=settings.steps,
                           ignored=settings.ignored, background=background,
                           cancelled=cancelled, progress=progress)
    except FitCancelled as exc:
        raise AnalysisFitError("cancelled") from exc
    except JointFitError as exc:
        raise AnalysisFitError("fit_failed", str(exc)) from exc
    if not result.converged:
        raise AnalysisFitError("fit_limit", result.message)
    return result


def _asymmetry_evidence(x, y, result: JointFitResult, component: FittedComponent) -> float:
    """Score test for a split profile: residual projected on d(model)/d(log ratio).

    The fitted symmetric residual is already orthogonal to changes of centre
    and width, so a large projection on the asymmetry direction means the
    extra parameter would explain real structure, in standard deviations.
    """
    low = high = component.center
    if component.companion is not None and np.isfinite(component.companion_center):
        low, high = sorted((component.center, component.companion_center))
    window = (x >= low - 4.0 * component.fwhm) & (x <= high + 4.0 * component.fwhm)
    if np.count_nonzero(window) < 8:
        return 0.0
    xs = x[window]
    model = result.model(xs)
    a, k = result.noise
    weight = 1.0 / np.maximum(a + k * np.maximum(model, 0.0), 1e-300)
    c, sigma, gamma, h = component.center, component.sigma, component.gamma, component.height
    companion = component.companion
    base = line_shape(xs, c, sigma, gamma, 1.0, companion)

    def derivative(**change):
        values = dict(center=c, sigma=sigma, gamma=gamma, ratio=1.0)
        name, delta = next(iter(change.items()))
        values[name] = values[name] + delta
        return h * (line_shape(xs, values["center"], values["sigma"], values["gamma"],
                               values["ratio"], companion) - base) / delta

    direction = derivative(ratio=1e-4)
    # Remove what a shift, width change, height or local background could explain.
    u = (xs - c) / max(component.fwhm, 1e-12)
    others = np.column_stack([base, derivative(center=1e-6 * max(component.fwhm, 1e-9)),
                              derivative(sigma=1e-6 * max(sigma, 1e-12)),
                              derivative(gamma=1e-6 * max(gamma, 1e-12)),
                              np.ones_like(xs), u])
    root = np.sqrt(weight)
    coefficients, *_ = np.linalg.lstsq(others * root[:, None], direction * root, rcond=None)
    direction = direction - others @ coefficients
    norm = float(np.sum(weight * direction ** 2))
    if not norm > 0:
        return 0.0
    return float(abs(np.sum(weight * (y[window] - model) * direction)) / np.sqrt(norm))


def _significant(component: FittedComponent) -> bool:
    if component.asymmetry is None:
        return False
    error = component.errors.get("asymmetry", np.inf)
    inside = ASYMMETRY_RANGE[0] * 1.02 < component.asymmetry < ASYMMETRY_RANGE[1] / 1.02
    return inside and abs(component.asymmetry - 1.0) >= ASYMMETRY_SIGNIFICANCE * error


def _refine(x, y, peaks, settings, hints, background, cancelled=None, progress=None,
            companion: Companion | None = None):
    """Joint fit with automatic choice of split profiles; returns the result.

    Peaks keep their current profile type in the first pass. A split profile
    that is no longer significant becomes symmetric; a symmetric peak with a
    significant antisymmetric residual is tried as a split profile. A repeated
    Do Fit on unchanged data therefore needs a single pass.
    """
    fixed = {p.number for p in peaks if p.symmetric_only}
    seeds = [_seed(p, asymmetric=p.asymmetry is not None and p.number not in fixed,
                   companion=companion if p.kind == "primary" else None)
             for p in peaks]
    last_progress = None

    def report(update: FitProgress) -> None:
        nonlocal last_progress
        if progress is not None and update != last_progress:
            last_progress = update
            progress(update)

    def for_round(index: int, changes: int = 0):
        if progress is None:
            return None

        def inner(update: JointFitProgress) -> None:
            # The number of reweighting passes is not known in advance.
            # Advance more cautiously as a round takes longer. A new
            # profile round adds work and rescales earlier progress.
            portion = (0.95 if update.uncertainty else
                       0.9 * update.passes / (update.passes + 3.))
            percent = round(95 * (index + portion) / (index + 1))
            phase = "uncertainty" if update.uncertainty else "refine"
            report(FitProgress(percent, phase, changes, update.struggling))

        inner(JointFitProgress(0.))
        return inner

    result = _run(x, y, seeds, settings, hints, background, cancelled, for_round(0))
    if not peaks:
        return result
    # The asymmetry rounds keep the width limits of the first round: each
    # round would otherwise allow five times the previous width, and a narrow
    # peak could grow into a broad band that takes over the background.
    limits = {seed.key: seed.widest if seed.widest is not None
              else WIDTH_GROWTH * voigt_fwhm(seed.sigma, seed.gamma) / 3.0 for seed in seeds}
    for _round in range(2):
        report(FitProgress(95, "profiles"))
        drop = {c.key for c in result.components
                if c.asymmetry is not None and not _significant(c)}
        add = {c.key for c in result.components
               if c.asymmetry is None and c.key not in fixed
               and _asymmetry_evidence(x, y, result, c) >= ASYMMETRY_EVIDENCE}
        if not drop and not add:
            return result
        trial_seeds = [replace(_symmetric_seed(c) if c.key in drop else
                               replace(c.seed(), asymmetry=1.0) if c.key in add else c.seed(),
                               widest=limits[c.key])
                       for c in result.components]
        try:
            trial = _run(x, y, trial_seeds, settings, hints, result.background(x), cancelled,
                         for_round(_round + 1, len(add | drop)))
        except AnalysisFitError as exc:
            if exc.code == "cancelled":
                raise
            return result
        if add and not any(_significant(c) for c in trial.components if c.key in add) \
                and not drop:
            return result
        result = trial
    return result


def _symmetric_seed(component: FittedComponent) -> ComponentSeed:
    scale = (1.0 + (component.asymmetry or 1.0)) / 2.0
    return ComponentSeed(component.center, component.height, component.sigma * scale,
                         component.gamma * scale, component.key, None,
                         companion=component.companion)


def _stored_peak(peak: SessionPeak, component: FittedComponent, x: np.ndarray,
                 result: JointFitResult) -> SessionPeak:
    ratio = component.asymmetry or 1.0
    right = component.fwhm * 2.0 / (1.0 + ratio)
    left = right * ratio
    step = float(np.median(np.diff(x)))
    low = component.center - max(PROFILE_REACH * left, 15 * step)
    high = component.center + max(PROFILE_REACH * right, 15 * step)
    window = x[(x >= low) & (x <= high)]
    if window.size < 2:
        window = np.array([max(low, x[0]), min(high, x[-1])])
    errors = {name: value for name, value in component.errors.items()
              if name in {"center", "height", "fwhm", "area", "asymmetry"}
              and np.isfinite(value)}
    return replace(
        peak, source_center=component.center, source_x=window,
        source_background=result.background(window),
        source_profile=component.height * shape(window, component.center, component.sigma,
                                                component.gamma, ratio),
        source_height=component.height, source_area=component.area,
        source_fwhm=component.fwhm, source_sigma=component.sigma,
        source_gamma=component.gamma, refined=True, errors=errors,
        asymmetry=component.asymmetry, max_fwhm=width_limit(peak),
    )


def _linked_values(parent: SessionPeak, component: FittedComponent, x: np.ndarray,
                   result: JointFitResult) -> dict | None:
    """Fields of the Kα2 line of a fitted doublet, or None when it is not diffracted."""
    companion = component.companion
    center = component.companion_center
    if companion is None or center is None or not np.isfinite(center):
        return None
    ratio = component.asymmetry or 1.0
    right = component.fwhm * 2.0 / (1.0 + ratio)
    step = float(np.median(np.diff(x)))
    low = center - max(PROFILE_REACH * right * ratio, 15 * step)
    high = center + max(PROFILE_REACH * right, 15 * step)
    window = x[(x >= low) & (x <= high)]
    if window.size < 2:
        window = np.array([max(low, x[0]), min(high, x[-1])])
    scale = companion.intensity_ratio
    slope = companion_slope(component.center, companion.wavelength_ratio)
    errors = {}
    for name, factor in (("center", slope), ("height", scale), ("area", scale), ("fwhm", 1.0)):
        value = component.errors.get(name)
        if value is not None and np.isfinite(value):
            errors[name] = float(abs(factor) * value)
    height = scale * component.height
    return dict(
        source_center=float(center), source_x=window, source_background=result.background(window),
        source_profile=height * shape(window, center, component.sigma, component.gamma, ratio),
        source_height=float(height), source_area=float(scale * component.area),
        source_fwhm=float(component.fwhm), source_sigma=float(component.sigma),
        source_gamma=float(component.gamma), refined=True, errors=errors,
        asymmetry=component.asymmetry, kind="ka2", parent_number=parent.number,
        linked=True, filled=parent.filled)


def _arrays(scan: Scan1D):
    x = np.asarray(scan.x, dtype=float)
    y = np.asarray(scan.y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[valid], kind="stable")
    x, y = x[valid][order], y[valid][order]
    keep = np.r_[True, np.diff(x) > 0]
    return x[keep], y[keep]


# Peak fields the refinement reads or writes; other fields (fill, hkl,
# companions) may change while a fit runs and are kept at commit.
_FIT_FIELDS = ("source_center", "source_height", "source_fwhm", "source_sigma",
               "source_gamma", "asymmetry", "symmetric_only", "hint_level", "refined",
               "max_fwhm")
_RESULT_FIELDS = ("source_center", "source_x", "source_background", "source_profile",
                  "source_height", "source_area", "source_fwhm", "source_sigma",
                  "source_gamma", "refined", "errors", "asymmetry", "max_fwhm", "smoothed")


def _fit_signature(peaks, background, smoothing=None) -> tuple:
    return (tuple((p.number, *(getattr(p, name) for name in _FIT_FIELDS)) for p in peaks),
            id(background), smoothing)


@dataclass(frozen=True)
class FitJob:
    """Everything a refinement needs, copied so it can run in another thread."""

    uid: str
    axis_name: str
    x: np.ndarray
    y: np.ndarray
    peaks: tuple[SessionPeak, ...]
    settings: BackgroundSettings
    start: np.ndarray | None
    signature: tuple
    # Kα2 of every primary peak (doublets); None: single lines.
    companion: Companion | None = None
    # Linked Kα2 rows (and free Kα2 rows to link) by parent number.
    linked: tuple[tuple[int, int], ...] = ()
    # Linked rows no longer modelled: removed at commit.
    stale_linked: tuple[int, ...] = ()
    # ``y`` is the smoothed curve (SmoothingSettings.fit): results are marked.
    smoothed: bool = False


@dataclass(frozen=True)
class FitOutcome:
    job: FitJob
    result: JointFitResult
    background: FittedBackground
    peaks: tuple[SessionPeak, ...]
    # Kα2 lines of the doublets: (row number, fields) to update, fields of
    # new rows, and linked row numbers to remove.
    linked: tuple[tuple[int, dict], ...] = ()
    added: tuple[dict, ...] = ()
    removed: tuple[int, ...] = ()


def prepare_fit(analysis: MeasurementAnalysis, uid: str, scan: Scan1D, *,
                settings: BackgroundSettings, restart: bool = False,
                require_peaks: bool = False, companion: Companion | None = None) -> FitJob:
    """Snapshot the inputs of a refinement (call in the owning thread).

    With ``companion`` every primary peak is a Kα1 + Kα2 doublet: its Kα2
    row (an existing linked row, else a free Kα2 row with that parent, else a
    new row) is recomputed from it. Without, linked rows are removed.
    """
    if not is_two_theta_axis(scan.axis_name):
        companion = None
    current_peaks = tuple(sorted(analysis.peaks_for(uid, scan.axis_name),
                                 key=lambda p: p.source_center))
    primaries = {p.number for p in current_peaks if p.kind == "primary"}
    linked: dict[int, int] = {}
    stale: list[int] = []
    for peak in current_peaks:
        if peak.linked:
            if companion is not None and peak.parent_number in primaries \
                    and peak.parent_number not in linked:
                linked[peak.parent_number] = peak.number
            else:
                stale.append(peak.number)
    if companion is not None:
        for peak in current_peaks:
            if (peak.kind == "ka2" and not peak.linked and peak.parent_number in primaries
                    and peak.parent_number not in linked):
                linked[peak.parent_number] = peak.number
    modelled = set(linked.values()) | set(stale)
    peaks = tuple(p for p in current_peaks if p.number not in modelled)
    if require_peaks and not peaks:
        raise AnalysisFitError("no_peaks")
    x, y = _arrays(scan)
    smoothing = analysis.smoothing_for(uid, scan.axis_name)
    smoothing = smoothing if smoothing is not None and smoothing.fit else None
    if smoothing is not None:
        y = smooth(y, smoothing)
    current = analysis.background_for(uid, scan.axis_name)
    start = None
    if (not restart and isinstance(current, FittedBackground)
            and settings_for(current, settings.spacing) == settings):
        start = current.values(x)
    return FitJob(uid, scan.axis_name, x, y, peaks, settings, start,
                  _fit_signature(current_peaks, current, smoothing), companion,
                  tuple(sorted(linked.items())), tuple(stale), smoothing is not None)


def run_fit(job: FitJob, *, cancelled=None, progress=None) -> FitOutcome:
    """Run a prepared refinement; touches no shared state, safe in a worker.

    ``cancelled`` is polled during the fit; AnalysisFitError("cancelled") is
    raised when it returns True.
    """
    result = _refine(job.x, job.y, list(job.peaks), job.settings, _hints(job.peaks),
                     job.start, cancelled, progress, job.companion)
    settings = job.settings
    background = FittedBackground(
        job.axis_name, float(settings.spacing), result.knots, result.coefficients,
        result.steps, tuple(settings.rejected_steps), tuple(settings.excluded),
        tuple(settings.ignored))
    by_key = {c.key: c for c in result.components}
    smoothed = job.smoothed
    peaks = tuple(replace(_stored_peak(p, by_key[p.number], job.x, result), smoothed=smoothed)
                  for p in job.peaks)
    rows = dict(job.linked)
    linked, added, removed = [], [], list(job.stale_linked)
    for peak in job.peaks:
        if job.companion is None or peak.kind != "primary":
            continue
        values = _linked_values(peak, by_key[peak.number], job.x, result)
        if values is not None:
            values["smoothed"] = smoothed
        number = rows.get(peak.number)
        if values is None:
            if number is not None:
                removed.append(number)
        elif number is None:
            added.append(values)
        else:
            linked.append((number, values))
    if progress is not None:
        progress(FitProgress(99, "apply"))
    return FitOutcome(job, result, background, peaks, tuple(linked), tuple(added),
                      tuple(removed))


def commit_fit(analysis: MeasurementAnalysis, outcome: FitOutcome) -> None:
    """Apply a finished refinement once, if its inputs are still current.

    Raises AnalysisFitError("stale") when peaks or the background changed in
    a way the refinement depends on; fill, hkl and companion edits made while
    it ran are kept.
    """
    job = outcome.job
    current_peaks = tuple(sorted(analysis.peaks_for(job.uid, job.axis_name),
                                 key=lambda p: p.source_center))
    current_background = analysis.background_for(job.uid, job.axis_name)
    smoothing = analysis.smoothing_for(job.uid, job.axis_name)
    smoothing = smoothing if smoothing is not None and smoothing.fit else None
    if _fit_signature(current_peaks, current_background, smoothing) != job.signature:
        raise AnalysisFitError("stale")
    by_number = {p.number: p for p in current_peaks}
    updated = [replace(by_number[p.number], **{name: getattr(p, name) for name in _RESULT_FIELDS})
               for p in outcome.peaks]
    # A row converted to a linked Kα2 keeps its fill and hkl; a row that was
    # linked (and was removed meanwhile, unlikely) is skipped.
    removed = set(outcome.removed)
    for number, values in outcome.linked:
        if number in by_number:
            updated.append(replace(by_number[number], max_fwhm=None, **values))
        else:
            removed.discard(number)
    analysis.commit_fit(updated, scan_uid=job.uid, axis_name=job.axis_name,
                        background=outcome.background, added=outcome.added,
                        removed=tuple(sorted(removed)))


def fit_measurement(analysis: MeasurementAnalysis, uid: str, scan: Scan1D, *,
                    settings: BackgroundSettings, restart: bool = False,
                    companion: Companion | None = None) -> JointFitResult:
    """Refine the background and every accepted peak of ``scan``'s active axis.

    ``restart`` starts from a fresh background estimate (background
    recalculation); otherwise the current refined background is the start.
    Commits the result once; raises AnalysisFitError without changing anything.
    """
    outcome = run_fit(prepare_fit(analysis, uid, scan, settings=settings, restart=restart,
                                  companion=companion))
    commit_fit(analysis, outcome)
    return outcome.result


def prepare_refit(analysis: MeasurementAnalysis, uid: str, scan: Scan1D, *,
                  spacing: float, settings: BackgroundSettings | None = None,
                  companion: Companion | None = None) -> FitJob:
    """Prepare Do Fit (requires accepted peaks)."""
    if settings is None:
        settings = settings_for(analysis.background_for(uid, scan.axis_name), spacing)
    return prepare_fit(analysis, uid, scan, settings=settings, require_peaks=True,
                       companion=companion)


def prepare_background(analysis: MeasurementAnalysis, uid: str, scan: Scan1D,
                       spacing: float, settings: BackgroundSettings | None = None,
                       companion: Companion | None = None) -> FitJob:
    """Prepare a background recalculation from a fresh first estimate."""
    if settings is None:
        settings = settings_for(analysis.background_for(uid, scan.axis_name), spacing)
    return prepare_fit(analysis, uid, scan, settings=replace(settings, spacing=float(spacing)),
                       restart=True, companion=companion)


def refit_analysis(analysis: MeasurementAnalysis, uid: str, scan: Scan1D, *,
                   spacing: float, settings: BackgroundSettings | None = None,
                   companion: Companion | None = None) -> JointFitResult:
    """Do Fit: refine the accepted peaks together with the background."""
    outcome = run_fit(prepare_refit(analysis, uid, scan, spacing=spacing, settings=settings,
                                    companion=companion))
    commit_fit(analysis, outcome)
    return outcome.result


def recalculate_background(analysis: MeasurementAnalysis, uid: str, scan: Scan1D,
                           spacing: float, settings: BackgroundSettings | None = None,
                           companion: Companion | None = None) -> JointFitResult:
    """Fresh background estimate from the data minus accepted peaks, then refine.

    User intent (drawn levels, steps, intervals) is kept; accepted peaks are
    refined with the background, so a broad assigned peak is not absorbed.
    """
    outcome = run_fit(prepare_background(analysis, uid, scan, spacing, settings, companion))
    commit_fit(analysis, outcome)
    return outcome.result


def find_companion_pairs(table_peaks: tuple[SessionPeak, ...], kind: str, *,
                         primary_wavelength: float, wavelength: float,
                         x_scale: float = 1.0, x_shift: float = 0.0) -> list[CompanionProposal]:
    """Suggest non-conflicting positional matches between already accepted peaks."""
    primary = [peak for peak in table_peaks if peak.kind == "primary"]
    linked_parents = {peak.parent_number for peak in table_peaks if peak.kind == kind}
    centers = {peak.number: peak.source_center * x_scale + x_shift for peak in primary}
    items = [(peak.number, centers[peak.number], peak.source_fwhm * abs(x_scale))
             for peak in primary]
    # A row that already has this companion is no parent, but may still be
    # another row's companion. No spectra are fitted or added here.
    pairs = pair_by_position(items, wavelength / primary_wavelength,
                             parents=set(centers) - linked_parents)
    return [CompanionProposal(pair.parent, centers[pair.parent], pair.predicted, pair.measured,
                              pair.child) for pair in pairs]


__all__ = ["AnalysisFitError", "BackgroundSettings", "FitJob", "FitOutcome",
           "WIDTH_GROWTH", "settings_for", "width_limit", "suggest_steps", "prepare_fit",
           "prepare_refit", "prepare_background", "run_fit", "commit_fit",
           "fit_measurement", "refit_analysis", "recalculate_background",
           "find_companion_pairs"]
