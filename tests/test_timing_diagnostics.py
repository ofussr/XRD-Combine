"""Debug measurements follow computation across threads, never UI waits."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui
from xrd_workbench.models.project import VIEWER
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.analysis import AnalysisFitError
from xrd_workbench.services.timings import TimingRecorder, stage


def test_concurrent_traces_keep_stages_separate_even_when_one_fails():
    recorder = TimingRecorder()
    recorder.enabled = True
    barrier = Barrier(2, timeout=5)

    def perform(name):
        try:
            with recorder.operation(name, points=648):
                with stage(f"work.{name}"):
                    barrier.wait()
                    if name == "limited":
                        raise AnalysisFitError("fit_limit", "limit")
                with stage("work.after"):
                    pass
        except AnalysisFitError:
            pass

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(perform, ["ok", "limited"]))

    entries = {entry.operation: entry for entry in recorder.entries()}
    assert entries["ok"].status == "completed"
    assert entries["limited"].status == "fit_limit"
    assert {s.name for s in entries["ok"].stages} == {"work.ok", "work.after"}
    assert {s.name for s in entries["limited"].stages} == {"work.limited"}


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
def test_debug_switch_controls_actual_search_and_worker_capture(ui, monkeypatch):
    from PySide6.QtWidgets import QDialog, QPlainTextEdit
    from xrd_workbench.ui_qt.debug_dialog import DebugDialog
    from xrd_workbench.ui_qt.full_peak_search_dialog import FullPeakSearchDialog

    x = np.linspace(20., 24., 801)
    y = 52. + 300. * np.exp(-.5 * ((x - 21.3) / .026) ** 2)
    doc = ui.store.add_scan(Scan1D("timings", x, y, ui.root / "timings.xy"))
    ui.store.assign(doc.uid, VIEWER, True)
    viewer = ui.viewer
    recorder = ui.window.debug_features.timings
    viewer.full_peak_search_button.click()
    viewer.findChild(FullPeakSearchDialog).reject()
    assert recorder.entries() == ()
    assert not recorder.enabled

    def toggle_on(dialog):
        dialog.timing_check.setChecked(True)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(DebugDialog, "exec", toggle_on)
    ui.window.open_debug()
    assert not recorder.enabled

    def accept_on(dialog):
        dialog.timing_check.setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(DebugDialog, "exec", accept_on)
    ui.window.open_debug()
    assert recorder.enabled
    viewer.activate_peak_search()
    viewer._fit_voigt_bounds(viewer._selected_item(), 21.1, 21.5)
    region, = recorder.entries()
    assert region.operation == "peaks.selected_region"
    assert dict(region.counts)["candidates"] == 1

    viewer.full_peak_search_button.click()
    viewer._full_peak_review.dialog.accept()
    viewer.peak_do_fit_button.click()
    assert viewer._analysis_thread_pool.waitForDone(10000)
    ui.app.processEvents()
    assert not viewer.analysis_running()
    _, search, fit = recorder.entries()
    assert search.operation == "peaks.whole_scan"
    assert dict(search.counts) == {"points": 801, "candidates": 1}
    assert fit.operation == "fit.do_fit"
    assert dict(fit.counts) == {"points": 801, "peaks": 1, "steps": 0}
    assert fit.status == "completed"
    assert {"fit.nonlinear_solver", "fit.jacobian", "fit.voigt_derivatives",
            "fit.profiles", "fit.covariance"}.issubset(
        s.name for s in fit.stages
    )
    assert all(0 <= s.nanoseconds <= fit.nanoseconds for s in fit.stages)
    assert viewer.analysis.peaks_for(doc.uid, "2Theta")[0].refined

    def check_report(dialog):
        report = dialog.findChild(QPlainTextEdit)
        assert report.isReadOnly()
        assert "fit.do_fit:" in report.toPlainText()
        assert "points=801, peaks=1, steps=0" in report.toPlainText()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", check_report)
    debug = DebugDialog(ui.window.plot_renderer_controller, timings=recorder)
    debug._show_timings()
    debug.close()
