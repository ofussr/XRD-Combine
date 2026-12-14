"""Thread-pool tasks used by the Viewer page; they never touch widgets."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from PySide6.QtCore import QObject, QRunnable, Signal
from ...services.phase_scan import calculate_scan_reflections
from ...services.diffraction import calculate_reflections
from ...services.analysis import FitProgress, run_fit
from ...services.timings import TimingRecorder


class _PhaseReflectionSignals(QObject):
    finished = Signal(object, object, object, object)


class _PhaseReflectionTask(QRunnable):
    """Calculate one phase without blocking the Qt event loop."""

    def __init__(
        self,
        uid,
        key,
        structure,
        factors,
        radiations,
        limits,
        crystal=None,
        geometry=None,
        orientation=None,
        cancel_event=None,
        *,
        anomalous=True,
    ) -> None:
        super().__init__()
        self.anomalous = anomalous
        self.uid = uid
        self.key = key
        self.structure = structure
        self.factors = factors
        self.radiations = radiations
        self.limits = limits
        self.crystal = crystal
        self.geometry = geometry
        self.orientation = orientation
        self.cancel_event = cancel_event
        self.signals = _PhaseReflectionSignals()

    def run(self) -> None:
        try:
            if self.geometry is not None:
                rows = calculate_scan_reflections(
                    self.crystal, self.structure, self.factors, self.radiations,
                    self.geometry, self.orientation, self.limits, self.cancel_event,
                )
            else:
                rows = calculate_reflections(
                    self.structure, self.factors, self.radiations,
                    min_two_theta=max(0.0, float(self.limits[0])),
                    max_two_theta=min(179.9, float(self.limits[1])),
                    min_intensity=0.1,
                    anomalous=self.anomalous,
                )
            error = None
        except Exception as exc:
            rows = []
            error = exc
        self.signals.finished.emit(self.uid, self.key, rows, error)


class _AnalysisSignals(QObject):
    finished = Signal(object, object, object)
    progress = Signal(object, object)


class _AnalysisTask(QRunnable):
    """Run one prepared peak/background refinement outside the Qt event loop."""

    def __init__(self, token: int, job, cancel_event: Event, timings: TimingRecorder,
                 operation: str) -> None:
        super().__init__()
        self.token, self.job, self.cancel_event = token, job, cancel_event
        self.timings, self.operation = timings, operation
        self.signals = _AnalysisSignals()

    def run(self) -> None:
        try:
            with self.timings.operation(self.operation, points=self.job.x.size,
                                        peaks=len(self.job.peaks), steps=len(self.job.settings.steps)):
                options = {}
                if self.operation == "fit.do_fit":
                    options["progress"] = self._report_progress
                outcome = run_fit(self.job, cancelled=self.cancel_event.is_set, **options)
            error = None
        except Exception as exc:  # reported on the GUI thread
            outcome, error = None, exc
        self.signals.finished.emit(self.token, outcome, error)

    def _report_progress(self, progress: FitProgress) -> None:
        if not self.cancel_event.is_set():
            self.signals.progress.emit(self.token, progress)


@dataclass
class _RunningAnalysis:
    token: int
    cancel_event: Event
    title: str
    scan: object
    success_text: str
    progress: FitProgress | None
