"""Opt-in wall-clock timings, with independent traces for concurrent jobs."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from threading import Lock
from time import perf_counter_ns


@dataclass(frozen=True)
class StageTiming:
    name: str
    calls: int
    nanoseconds: int


@dataclass(frozen=True)
class TimingEntry:
    operation: str
    status: str
    nanoseconds: int
    counts: tuple[tuple[str, int], ...]
    stages: tuple[StageTiming, ...]


class _Trace:
    def __init__(self, counts: dict[str, int]):
        self.counts = counts
        self.status = "completed"
        self.stages: dict[str, tuple[int, int]] = {}

    def add(self, name: str, duration: int) -> None:
        calls, total = self.stages.get(name, (0, 0))
        self.stages[name] = calls + 1, total + duration


_active: ContextVar[_Trace | None] = ContextVar("operation_timing", default=None)


class TimingRecorder:
    """One bounded, in-memory history per application window."""

    def __init__(self, limit: int = 100):
        self.enabled = False
        self._entries: deque[TimingEntry] = deque(maxlen=limit)
        self._lock = Lock()

    @contextmanager
    def operation(self, name: str, **counts: int):
        """Trace one computation from its starting thread, excluding UI waits."""
        if not self.enabled:
            yield None
            return
        trace = _Trace(counts)
        token = _active.set(trace)
        start = perf_counter_ns()
        try:
            yield trace.counts
        except BaseException as error:
            trace.status = getattr(error, "code", type(error).__name__)
            raise
        finally:
            elapsed = perf_counter_ns() - start
            _active.reset(token)
            entry = TimingEntry(
                name, trace.status, elapsed, tuple(trace.counts.items()),
                tuple(StageTiming(key, calls, total)
                      for key, (calls, total) in trace.stages.items()),
            )
            with self._lock:
                self._entries.append(entry)

    def entries(self) -> tuple[TimingEntry, ...]:
        """Get a stable snapshot in completion order for the Debug dialog."""
        with self._lock:
            return tuple(self._entries)


def set_operation_status(status: str) -> None:
    """Describe a completed operation whose result has a more specific status."""
    trace = _active.get()
    if trace is not None:
        trace.status = status


@contextmanager
def stage(name: str):
    trace = _active.get()
    if trace is None:
        yield
        return
    start = perf_counter_ns()
    try:
        yield
    finally:
        trace.add(name, perf_counter_ns() - start)


def timed_stage(name: str):
    """Wrap substantial numerical work; read no clock when disabled."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _active.get() is None:
                return function(*args, **kwargs)
            with stage(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate
