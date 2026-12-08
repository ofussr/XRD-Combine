import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path
import tempfile
from threading import Event, get_ident
from time import monotonic
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSettings, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

from xrd_workbench.indexing.models import IndexingCancelled
from xrd_workbench.localization import set_language
from xrd_workbench.models.project import ProjectStore, VIEWER, CELL_PHASE
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.ui_qt.debug_dialog import DebugDialog
from xrd_workbench.ui_qt.main_window import MainWindow
from xrd_workbench.models.analysis import SessionPeak
from xrd_workbench.ui_qt.project_panel import CellPhaseDialog
from xrd_workbench.ui_qt.theme import ThemeController
from indexing_fixtures import NIST_SI_ANGLES, NIST_SI_WAVELENGTH


class IndexingQtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.settings = QSettings(str(Path(self.folder.name) / 'settings.ini'), QSettings.Format.IniFormat)
        self._build()

    def _build(self):
        self.theme = ThemeController(self.application, self.settings)
        self.store = ProjectStore()
        self.window = MainWindow(store=self.store, theme_controller=self.theme)
        self.window._confirm_exit = lambda: True
        self.viewer = self.window.pages[VIEWER]
        set_language('en')
        self.window.retranslate()
        self.window.show()
        x = np.linspace(20, 145, 800)
        self.document = self.store.add_scan(Scan1D('Si reference', x, np.ones_like(x), Path('reference.xy')))
        self.store.assign(self.document.uid, VIEWER, True)
        self.viewer.select_uid(self.document.uid)
        with self.store.analysis.batch():
            for peak in [SessionPeak(10 + i, self.document.uid, '2Theta', angle,
            np.array([angle]), np.zeros(1), np.ones(1), 1, 1, .1) for i, angle in enumerate(NIST_SI_ANGLES)]:
                self.store.analysis.put_peak(peak)
        self.viewer.open_peak_table()
        self.table = self.viewer._peak_table_dialogs[self.document.uid]
        self.application.processEvents()

    def tearDown(self):
        self._dispose()
        set_language('en')
        self.folder.cleanup()

    def _dispose(self):
        self.window.close()
        self.viewer._phase_thread_pool.waitForDone(5000)
        self.window.deleteLater()
        self.theme.set_mode('system', persist=False)
        self.theme.deleteLater()
        self.application.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.application.processEvents()

    def wait_until(self, predicate, seconds=10):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            self.application.processEvents()
            if predicate():
                return
            QTest.qWait(10)
        self.fail('Timed out waiting for indexing')

    def open_indexing(self):
        # The way a user opens it: the Index cell button of the peak table.
        self.assertTrue(self.table.index_button.isVisible())
        self.assertTrue(self.table.index_button.isEnabled())
        self.table.index_button.click()
        self.application.processEvents()
        return self.viewer._indexing_dialogs[self.document.uid]

    def test_correction_preview_is_indexed_shown_and_invalidates(self):
        item = self.viewer.items[self.document.uid]
        self.assertIn("No correction", self.table.correction_label.text())
        item.x_scale, item.x_shift = 1.01, -.2
        self.viewer._refresh_peak_table()
        self.assertIn("not applied", self.table.correction_label.text())
        shown = sorted(float(self.table.table.item(row, 2).text().split()[0])
                       for row in range(self.table.table.rowCount()))
        dialog = self.open_indexing()
        sent = sorted(peak.position for peak in dialog.peaks)
        np.testing.assert_allclose(sent, shown, atol=1e-5)
        self.assertIn("not applied", dialog.correction_label.text())
        item.x_shift = -.1
        self.viewer._refresh_peak_table()
        self.assertFalse(dialog.run_button.isEnabled())

    def configure_silicon(self, dialog):
        for system, check in dialog.system_checks.items():
            check.setChecked(system == 'cubic')
        dialog.min_length.setValue(5.3)
        dialog.max_length.setValue(5.5)
        dialog.position_error.setValue(.002)
        dialog.wavelength.setValue(NIST_SI_WAVELENGTH)

    def test_indexing_is_available_without_debug_in_a_clean_profile(self):
        self.assertIsNone(self.settings.value('debug/indexation_enabled'))
        dialog = self.open_indexing()
        self.assertIs(self.viewer._indexing_dialogs[self.document.uid], dialog)
        self.assertTrue(dialog.isVisible())
        self.assertTrue(dialog.run_button.isEnabled())
        # The Debug dialog no longer has an indexing switch; other settings stay.
        debug = DebugDialog(self.window.plot_renderer_controller, self.window)
        self.assertFalse(hasattr(debug, 'indexation_check'))
        self.assertTrue(hasattr(debug, 'oit_rotate_check'))
        debug.close()
        for language in ('ru', 'fr', 'en'):
            set_language(language)
            self.window.retranslate()
            self.assertNotIn('xperiment', dialog.note.text())
            self.assertNotIn('кспериментал', dialog.note.text())
            self.assertNotIn('xpérimental', dialog.note.text())

    def test_old_saved_debug_switch_no_longer_hides_indexing(self):
        for saved in (False, 'false', True):
            self._dispose()
            self.settings.setValue('debug/indexation_enabled', saved)
            self.settings.sync()
            self._build()
            self.assertFalse(self.table.index_button.isHidden(), saved)
            dialog = self.open_indexing()
            self.assertTrue(dialog.isVisible(), saved)
            # The old value is ignored, not erased with the other settings.
            self.assertIsNotNone(self.settings.value('debug/indexation_enabled'))

    def test_index_button_needs_primary_peaks_and_an_idle_table(self):
        self.table.set_busy(True)
        self.assertFalse(self.table.index_button.isEnabled())
        self.table.set_busy(False)
        self.assertTrue(self.table.index_button.isEnabled())
        primary = self.store.analysis.peaks[0]
        with self.store.analysis.batch():
            for peak in self.store.analysis.peaks:
                self.store.analysis.put_peak(replace(peak, kind='ka2', parent_number=primary.number)
                                             if peak.number != primary.number else peak)
        self.viewer._refresh_peak_table()
        self.assertTrue(self.table.index_button.isEnabled())     # one primary peak is left
        self.store.analysis.clear_peaks(self.document.uid)
        self.viewer._refresh_peak_table()
        self.assertFalse(self.table.index_button.isEnabled())

    def test_snapshot_uses_table_coordinates_primary_peaks_and_explicit_error(self):
        # 3.0.3a4: indexing receives the positions shown in the peak table,
        # including a correction preview; the d display mode is not applied.
        item = self.viewer.items[self.document.uid]
        item.x_shift, item.x_scale, item.y_factor = 10, 2, 3
        self.viewer.viewer_state.plot.x_display_mode = 'd'
        self.store.analysis.put_peak(replace(self.store.analysis.peaks[0], number=999, kind='ka2'))
        dialog = self.open_indexing()
        self.assertEqual(len(dialog.peaks), 11)
        self.assertEqual(dialog.peaks[0].position, NIST_SI_ANGLES[0] * 2 + 10)
        self.assertEqual(dialog.peaks[0].peak_id, 10)
        self.assertIsNone(dialog.peaks[0].uncertainty)
        self.assertEqual(dialog.peaks[0].intensity, 3)
        dialog.position_error.setValue(.001)
        self.assertEqual(dialog._request().peaks[0].uncertainty, .001)
        self.assertEqual(dialog.input_kind, 'two_theta')
        for language in ('ru', 'fr', 'en'):
            set_language(language)
            self.window.retranslate()
            self.assertNotIn('qt.', dialog.windowTitle())

    def test_real_background_indexing_create_phase_and_hkl_transfer(self):
        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        self.assertIsNotNone(dialog.result, dialog.status.text())
        self.assertEqual(len(dialog.result.candidates[0].indexed_lines), 11)
        self.assertTrue(dialog.create_button.isEnabled())
        # Exact label is checked through the setting, avoiding formatting coupling.
        def accept(editor):
            from xrd_workbench.space_groups import setting_from_user_text
            self.assertEqual(setting_from_user_text(editor.group_combo.currentText()).number, 221)
            self.assertEqual({sys for sys, check in editor.system_checks.items()
                              if check.isChecked()}, {"cubic"})
            self.assertAlmostEqual(editor.cell_inputs[0].value(), 5.431144, places=4)
            centred = setting_from_user_text("Fd-3m [2]")
            row = editor.group_combo.findText(centred.label)
            self.assertGreaterEqual(row, 0)
            editor.group_combo.setCurrentIndex(row)
            editor._accept()
            return QDialog.DialogCode.Accepted
        with patch.object(CellPhaseDialog, 'exec', accept):
            dialog._create_phase()
        phases = [p for p in self.store.documents.values() if p.kind == CELL_PHASE]
        self.assertEqual(len(phases), 1)
        self.assertEqual(phases[0].payload.setting.number, 227)
        self.assertIn(phases[0], self.store.assigned_documents(VIEWER))
        assignments = [p.hkl_assignments for p in self.store.analysis.peaks]
        self.assertTrue(all(len(values) == 1 and values[0][0] == phases[0].uid for values in assignments))

    def test_debug_timings_capture_boultif_louer_without_changing_results(self):
        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        recorder = self.window.debug_features.timings
        self.assertFalse(recorder.enabled)

        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        without_timings = dialog.result
        self.assertIsNotNone(without_timings, dialog.status.text())
        self.assertEqual(recorder.entries(), ())

        recorder.enabled = True
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        self.assertEqual(dialog.result, without_timings)
        with_timings, = recorder.entries()
        self.assertEqual(with_timings.operation, "indexing.boultif_louer")
        self.assertEqual(with_timings.status, without_timings.diagnostics["search_status"])
        self.assertEqual(dict(with_timings.counts)["peaks"], 11)
        self.assertEqual(dict(with_timings.counts)["candidates"], len(without_timings.candidates))
        self.assertGreater(dict(with_timings.counts)["domains"], 0)
        self.assertTrue({"boultif_louer.search.cubic", "boultif_louer.subdivide_domains",
                         "boultif_louer.test_candidates", "indexing.prepare_candidates"}
                        <= {entry.name for entry in with_timings.stages})

    def test_debug_timings_capture_visser_stages(self):
        from xrd_workbench.indexing.indexing_visser import VisserSettings
        from xrd_workbench.indexing.models import IndexingRequest, Peak
        from xrd_workbench.services.timings import TimingRecorder
        from xrd_workbench.ui_qt.indexing_dialog import _run_indexing_worker

        recorder = TimingRecorder()
        recorder.enabled = True
        peaks = tuple(Peak(angle, uncertainty=.002) for angle in NIST_SI_ANGLES)
        request = IndexingRequest(
            peaks, "visser", "two_theta", NIST_SI_WAVELENGTH,
            VisserSettings(best_zones=3, max_cell_length=15.),
        )
        result = _run_indexing_worker(request, Event(), None, recorder)
        self.assertTrue(result.candidates)
        visser, = recorder.entries()
        self.assertEqual(visser.operation, "indexing.visser")
        self.assertEqual(visser.status, "zone_search")
        self.assertGreater(dict(visser.counts)["lattices"], 0)
        self.assertTrue({"visser.find_zones", "visser.combine_zones", "visser.test_lattices",
                         "indexing.prepare_candidates"} <= {entry.name for entry in visser.stages})
        self.assertTrue(all(0 <= entry.nanoseconds <= visser.nanoseconds
                            for entry in visser.stages))

    def test_debug_timings_keep_the_domain_limit_as_the_result_status(self):
        from xrd_workbench.indexing import dichotomy

        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        recorder = self.window.debug_features.timings
        recorder.enabled = True

        def exhaust_budget(*args, stats, **kwargs):
            stats.boxes += 1000
            raise dichotomy.SearchAborted()

        with patch.object(dichotomy, "search", side_effect=exhaust_budget):
            dialog.start()
            self.wait_until(lambda: dialog._future is None)
        self.assertIsNotNone(dialog.result, dialog.status.text())
        self.assertEqual(dialog.result.diagnostics["search_status"], "domain_limit")
        timing, = recorder.entries()
        self.assertEqual(timing.status, "domain_limit")
        self.assertEqual(dict(timing.counts)["domains"], 1000)

    def test_report_records_completed_search_and_rejects_stale_results(self):
        dialog = self.open_indexing()
        self.assertFalse(dialog.report_button.isEnabled())
        self.configure_silicon(dialog)
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        self.assertTrue(dialog.report_button.isEnabled(), dialog.status.text())
        result = dialog.result
        path = Path(self.folder.name) / "отчёт.txt"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            dialog.report_button.click()
        report = path.read_text(encoding="utf-8")
        for text in ("Si reference", "2θ (°)", "1.540", "Candidates:", "11/11", "Selected candidate: 1",
                     "ΔQ", "Δ2θ", "Indexed", '"search_status"', '"settings"'):
            self.assertIn(text, report)
        first = result.candidates[0]
        self.assertIn(f"{first.indexed_lines[0].h} {first.indexed_lines[0].k} {first.indexed_lines[0].l}", report)

        with patch('xrd_workbench.ui_qt.indexing_dialog.run_indexing',
                   return_value=replace(result, candidates=())):
            dialog.start()
            self.wait_until(lambda: dialog._future is None)
        self.assertTrue(dialog.report_button.isEnabled())
        self.assertFalse(dialog.create_button.isEnabled())
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            dialog.report_button.click()
        empty_report = path.read_text(encoding="utf-8")
        self.assertIn("Candidates: 0.", empty_report)
        self.assertIn('"settings"', empty_report)
        self.assertNotIn("Selected candidate:", empty_report)

        def invalidate_while_choosing_path(*args):
            dialog.invalidate()
            return str(path), ""

        with patch.object(QFileDialog, "getSaveFileName", side_effect=invalidate_while_choosing_path):
            dialog.report_button.click()
        self.assertFalse(dialog.report_button.isEnabled())
        self.assertEqual(path.read_text(encoding="utf-8"), empty_report)

    def populated_results(self):
        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        self.assertIsNotNone(dialog.result, dialog.status.text())
        # Reuse a real result to populate several rows. Their different ranks
        # are a layout fixture, not a claim of four distinct silicon lattices.
        candidate = dialog.result.candidates[0]
        dialog.result = replace(dialog.result, candidates=tuple(
            replace(candidate, rank=rank) for rank in range(1, 5)))
        dialog._display_result()
        return dialog

    def test_populated_results_remain_readable_in_normal_and_small_windows(self):
        dialog = self.populated_results()
        dialog.candidate_table.selectRow(2)
        for language, indexed_text, status_start in (
                ('en', 'Indexed', 'Candidates:'),
                ('fr', 'Indexé', 'Solutions :'),
                ('ru', 'Индексирован', 'Кандидатов:')):
            set_language(language)
            self.window.retranslate()
            self.assertEqual(dialog.candidate_table.currentRow(), 2)
            self.assertEqual(dialog.line_table.item(0, 6).text(), indexed_text)
            self.assertTrue(dialog.status.text().startswith(status_start))
            for method in ('boultif_louer', 'visser'):
                dialog.method_combo.setCurrentIndex(dialog.method_combo.findData(method))
                for width, height in ((1120, 760), (900, 560)):
                    with self.subTest(language=language, method=method, size=(width, height)):
                        dialog.resize(width, height)
                        self.application.processEvents()
                        self.assertLessEqual(dialog.width(), width)
                        self.assertLessEqual(dialog.height(), height)
                        self.assertFalse(dialog.settings_box.isVisible())
                        self.assertTrue(dialog.candidate_table.isVisible())
                        self.assertTrue(dialog.line_table.isVisible())
                        # Header and horizontal scrollbar consume real space:
                        # measure the table viewports, not the outer widgets.
                        self.assertGreaterEqual(dialog.candidate_table.viewport().height(),
                                                sum(dialog.candidate_table.rowHeight(i) for i in range(4)))
                        self.assertGreaterEqual(dialog.line_table.viewport().height(),
                                                sum(dialog.line_table.rowHeight(i) for i in range(6)))

    def test_result_divider_can_be_dragged_and_input_fields_stay_compact(self):
        dialog = self.populated_results()
        dialog.resize(900, 560)
        self.application.processEvents()
        candidates_height = dialog.candidate_table.height()
        lines_height = dialog.line_table.height()
        handle = dialog.results_splitter.handle(1)
        start = handle.rect().center()
        finish = start + QPoint(0, 60)
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(handle, finish, delay=20)
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=finish)
        self.application.processEvents()
        self.assertGreater(dialog.candidate_table.height(), candidates_height + 30)
        self.assertLess(dialog.line_table.height(), lines_height - 30)
        dialog.tabs.setCurrentIndex(0)
        self.application.processEvents()
        self.assertTrue(dialog.settings_box.isVisible())
        self.assertTrue(dialog.peak_table.isVisible())
        self.assertFalse(dialog.candidate_table.isVisible())
        self.assertLessEqual(dialog.position_error.width(),
                             dialog.position_error.sizeHint().width() * 1.5)
        self.assertLessEqual(dialog.search_count.width(), dialog.search_count.sizeHint().width() * 1.5)

    def test_event_loop_cancel_remove_and_close_do_not_touch_worker_qt(self):
        dialog = self.open_indexing()
        worker_started, worker_stopped = Event(), Event()
        thread_ids = []
        def waiting(request, cancel, progress=None):
            thread_ids.append(get_ident())
            worker_started.set()
            cancel.wait(5)
            worker_stopped.set()
            raise IndexingCancelled()
        ticks = []
        timer = QTimer(self.window)
        timer.setInterval(5)
        timer.timeout.connect(lambda: ticks.append(1))
        timer.start()
        with patch('xrd_workbench.ui_qt.indexing_dialog.run_indexing', waiting):
            dialog.start()
            self.wait_until(worker_started.is_set)
            # The GUI event loop keeps running while the worker waits.
            self.wait_until(lambda: len(ticks) > 3, seconds=2)
            self.assertNotEqual(thread_ids[0], get_ident())
            start = monotonic()
            # Removing the measurement from the Viewer closes its indexing window.
            self.store.assign(self.document.uid, VIEWER, False)
            self.application.processEvents()
            self.assertLess(monotonic() - start, 1)
            self.wait_until(worker_stopped.is_set)
        timer.stop()
        self.assertFalse(self.viewer._indexing_dialogs)
        self.assertTrue(dialog._closed)

    def test_control_states_during_run_cancel_and_error(self):
        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        self.assertTrue(dialog.create_button.isEnabled())
        recorder = self.window.debug_features.timings
        recorder.enabled = True
        started = Event()
        def waiting(request, cancel, progress=None):
            started.set()
            cancel.wait(5)
            raise IndexingCancelled()
        with patch('xrd_workbench.ui_qt.indexing_dialog.run_indexing', waiting):
            dialog.start()
            self.wait_until(started.is_set)
            # One action at a time: only Cancel is available while searching.
            self.assertFalse(dialog.run_button.isEnabled())
            self.assertFalse(dialog.create_button.isEnabled())
            self.assertFalse(dialog.report_button.isEnabled())
            self.assertFalse(dialog.settings_box.isEnabled())
            self.assertFalse(dialog.peak_table.isEnabled())
            self.assertTrue(dialog.cancel_button.isEnabled())
            self.assertEqual(dialog.candidate_table.rowCount(), 0)
            dialog.cancel_button.click()
            self.wait_until(lambda: dialog._future is None)
        self.assertEqual(recorder.entries()[-1].status, "cancelled")
        self.assertIn("Cancelled", dialog.status.text())
        self.assertIn("not completed", dialog.status.text())
        self.assertIsNone(dialog.result)
        self.assertEqual(dialog.candidate_table.rowCount(), 0)
        self.assertFalse(dialog.create_button.isEnabled())
        self.assertTrue(dialog.run_button.isEnabled() and dialog.settings_box.isEnabled())
        from xrd_workbench.indexing.models import IndexingError
        def failing(request, cancel, progress=None):
            raise IndexingError("too_few_lines", required=8, actual=3)
        with patch('xrd_workbench.ui_qt.indexing_dialog.run_indexing', failing):
            dialog.start()
            self.wait_until(lambda: dialog._future is None)
        self.assertIsNone(dialog.result)
        self.assertEqual(recorder.entries()[-1].status, "too_few_lines")
        self.assertNotIn("Candidates", dialog.status.text())
        self.assertIn("8", dialog.status.text())
        self.assertFalse(dialog.create_button.isEnabled())

    def test_zero_window_follows_the_estimate_switch(self):
        dialog = self.open_indexing()
        dialog.zero_check.setChecked(False)
        self.assertFalse(dialog.zero_range.isEnabled())
        dialog.zero_check.setChecked(True)
        self.assertTrue(dialog.zero_range.isEnabled())
        dialog.method_combo.setCurrentIndex(dialog.method_combo.findData("visser"))
        self.assertFalse(dialog.zero_range.isEnabled())

    def test_unexpected_search_error_is_visible_and_cannot_create_a_phase(self):
        from xrd_workbench.indexing import indexing_boultif_louer, indexing_visser
        dialog = self.open_indexing()
        for method, module, point in (
                ('boultif_louer', indexing_boultif_louer, 'reduced_direct'),
                ('visser', indexing_visser, 'conventional_cell')):
            dialog.method_combo.setCurrentIndex(dialog.method_combo.findData(method))
            dialog.min_length.setValue(.5)
            dialog.max_length.setValue(50)
            if method == 'boultif_louer':
                self.configure_silicon(dialog)
            with patch.object(module, point, side_effect=RuntimeError('injected numerical bug')):
                dialog.start()
                self.wait_until(lambda: dialog._future is None)
            with self.subTest(method=method):
                self.assertIn('Calculation failed:', dialog.status.text())
                self.assertIn('injected numerical bug', dialog.status.text())
                self.assertIsNone(dialog.result)
                self.assertEqual(dialog.candidate_table.rowCount(), 0)
                self.assertFalse(dialog.create_button.isEnabled())
                self.assertTrue(dialog.run_button.isEnabled())

    def test_tolerance_from_fit_errors_and_kalpha_doublet_choice(self):
        # 3.0.3a6: tolerance = max(3σ, 0.01°) from Do Fit errors; with a Kα
        # doublet and no Kα2 companions the weighted Kα mean is proposed.
        self.viewer.radiation_settings.select_preset("cu_ka12")
        peaks = self.store.analysis.peaks
        with self.store.analysis.batch():
            self.store.analysis.put_peak(replace(peaks[0], errors={"center": 0.004}))
            self.store.analysis.put_peak(replace(peaks[1], errors={"center": 0.0001}))
        dialog = self.open_indexing()
        self.assertAlmostEqual(dialog.wavelength.value(), (1.54056 + 0.5 * 1.54443) / 1.5, places=6)
        self.assertFalse(dialog.wavelength.isEnabled())
        self.assertTrue(dialog.wavelength_note.isVisibleTo(dialog))
        dialog.wavelength_choice.setCurrentIndex(0)
        self.assertAlmostEqual(dialog.wavelength.value(), 1.54056, places=6)
        self.assertTrue(dialog.fit_tolerance.isEnabled())
        dialog.fit_tolerance.setChecked(True)
        rows = {peak.peak_id: row for row, peak in enumerate(dialog.peaks)}
        self.assertAlmostEqual(float(dialog.peak_table.item(rows[peaks[0].number], 3).text()), 0.012)
        self.assertAlmostEqual(float(dialog.peak_table.item(rows[peaks[1].number], 3).text()), 0.01)
        self.assertEqual(dialog.peak_table.item(rows[peaks[2].number], 3).text(), "")
        request = dialog._request()
        self.assertAlmostEqual(request.peaks[rows[peaks[0].number]].uncertainty, 0.012)
        self.assertEqual(request.peaks[rows[peaks[2].number]].uncertainty, dialog.position_error.value())
        dialog.fit_tolerance.setChecked(False)
        self.assertEqual(dialog.peak_table.item(rows[peaks[0].number], 3).text(), "")

    def test_kalpha2_companions_select_kalpha1_and_progress_is_readable(self):
        from xrd_workbench.ui_qt.indexing_dialog import progress_text
        self.viewer.radiation_settings.select_preset("cu_ka12")
        first = self.store.analysis.peaks[0]
        self.store.analysis.put_peak(replace(first, number=999, kind='ka2', parent_number=first.number))
        dialog = self.open_indexing()
        self.assertEqual(dialog.ka2_companions, 1)
        self.assertAlmostEqual(dialog.wavelength.value(), 1.54056, places=6)
        info = dict(stage="search", system="triclinic", zero=0.05, volume=(9.0, 409.0),
                    shell=(1, 7), case=(3, 17), boxes=123456)
        for language in ('ru', 'fr', 'en'):
            set_language(language)
            self.window.retranslate()
            text = progress_text(info)
            self.assertIn("409", text)
            self.assertIn("3/17", text)

    def test_changed_peaks_invalidate_results_before_phase_creation(self):
        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        self.store.analysis.put_peak(replace(self.store.analysis.peaks[0], source_center=29))
        self.viewer._refresh_peak_table()
        self.assertFalse(dialog.create_button.isEnabled())
        with patch.object(CellPhaseDialog, 'exec') as editor:
            dialog._create_phase()
            editor.assert_not_called()

    def test_edited_cell_does_not_receive_old_hkl(self):
        dialog = self.open_indexing()
        self.configure_silicon(dialog)
        dialog.start()
        self.wait_until(lambda: dialog._future is None)
        def accept(editor):
            editor.cell_inputs[0].setValue(6)
            editor._accept()
            return QDialog.DialogCode.Accepted
        with patch.object(CellPhaseDialog, 'exec', accept):
            dialog._create_phase()
        self.assertEqual(sum(p.kind == CELL_PHASE for p in self.store.documents.values()), 1)
        self.assertTrue(all(not p.hkl_assignments for p in self.store.analysis.peaks))


    def test_duplicated_viewer_indexes_with_its_own_radiation_and_closes_safely(self):
        copy = self.window.create_workspace(self.window.current_workspace(), duplicate=True)
        page = self.window.pages[copy]
        self.assertIsNot(page, self.viewer)
        page.radiation_settings.select_preset("cu_ka12")
        page.select_uid(self.document.uid)
        page.open_peak_table()
        table = page._peak_table_dialogs[self.document.uid]
        self.assertTrue(table.index_button.isVisible() and table.index_button.isEnabled())
        table.index_button.click()
        self.application.processEvents()
        dialog = page._indexing_dialogs[self.document.uid]
        self.assertNotIn(self.document.uid, self.viewer._indexing_dialogs)
        self.assertEqual(len(dialog.radiation_lines), 2)       # Kα1 + Kα2 of the copy
        started, stopped = Event(), Event()
        def waiting(request, cancel, progress=None):
            started.set()
            cancel.wait(5)
            stopped.set()
            raise IndexingCancelled()
        with patch('xrd_workbench.ui_qt.indexing_dialog.run_indexing', waiting):
            dialog.start()
            self.wait_until(started.is_set)
            start = monotonic()
            self.window._confirm_close_workspace = lambda uid: True
            self.assertTrue(self.window.close_workspace(copy))
            self.assertLess(monotonic() - start, 1)
            self.wait_until(stopped.is_set)
        self.assertTrue(dialog._closed)
        # The original Viewer still indexes.
        self.assertTrue(self.open_indexing().isVisible())


class SearchStatusTextTests(unittest.TestCase):
    """The result line states what the search covered, in every language."""

    @staticmethod
    def result(status, runs=(), count=1):
        from types import SimpleNamespace
        return SimpleNamespace(candidates=(None,) * count,
                               diagnostics={"search_status": status, "system_runs": list(runs)})

    def tearDown(self):
        set_language('en')

    def test_each_status_in_each_language(self):
        from xrd_workbench.ui_qt.indexing_dialog import search_status_text
        stopped = {"crystal_system": "cubic", "status": "stopped_after_solution",
                   "complete_up_to_volume": 416.0}
        limited = {"crystal_system": "triclinic", "status": "domain_limit",
                   "complete_up_to_volume": 812.4}
        cases = {
            "completed": self.result("completed"),
            "stopped": self.result("stopped_after_solution", [stopped]),
            "limit": self.result("domain_limit", [limited], count=0),
            "mixed": self.result("domain_limit", [stopped, limited]),
            "visser": self.result("zone_search"),
        }
        for language in ('en', 'fr', 'ru'):
            set_language(language)
            texts = {key: search_status_text(value) for key, value in cases.items()}
            self.assertEqual(len(set(texts.values())), len(texts), language)
            self.assertIn("812", texts["limit"])
            self.assertIn("812", texts["mixed"])
            self.assertIn(" 0.", texts["limit"].split(".")[0] + ".")
            for key in ("stopped", "limit", "mixed", "visser"):
                self.assertNotEqual(texts[key], texts["completed"])
        set_language('en')
        self.assertIn("not searched", search_status_text(cases["stopped"]))
        self.assertIn("not excluded", search_status_text(cases["limit"]))
        self.assertIn("first credible solution", search_status_text(cases["mixed"]))
        self.assertIn("does not claim completeness", search_status_text(cases["visser"]))
        self.assertIn("completed", search_status_text(cases["completed"]))

    def test_diagnostics_text_starts_with_the_search_status(self):
        import json
        from xrd_workbench.ui_qt.indexing_dialog import diagnostics_text
        text = diagnostics_text({"input_line_count": 20, "system_runs": [], "coverage": ["cubic: x"],
                                 "search_status": "completed", "exhaustive_search": True})
        self.assertEqual(list(json.loads(text))[:3], ["search_status", "exhaustive_search", "coverage"])

