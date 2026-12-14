"""Test groups for running only the area touched by an iteration.

Every test file belongs to exactly one group below; pytest marks its tests
with that group and, when the file drives the Qt interface, with ``qt``.

    python -m pytest tests -m "base or diffraction"
    python -m pytest tests -m "peaks and not qt"
    python -m pytest tests                      # everything, before a release

A file missing from GROUPS is marked ``ungrouped`` and reported, so a new
test cannot silently fall out of every selection.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

if os.name == "nt":
    # Offscreen Qt on Windows does not find the system fonts and falls back to
    # a much wider face; layout tests then fail only on Windows. Set before
    # any test module creates a QApplication (also see qt_test_support).
    os.environ.setdefault("QT_QPA_FONTDIR",
                          os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

GROUPS: dict[str, tuple[str, ...]] = {
    "base": (
        "test_architecture.py", "test_localization.py",
    ),
    "diffraction": (
        "test_core.py", "test_diffraction_service.py", "test_cif_symmetry.py", "test_cif_reading.py", "test_qt_powder.py", "test_whole_pattern.py", "test_quantitative.py", "test_qpa_iucr.py", "test_anomalous_dispersion.py",
        "test_cell_refinement.py", "test_phase_assignment.py",
        "test_qt_reflections_and_log.py",
    ),
    "peaks": (
        "test_analysis.py", "test_background.py", "test_full_peak_search.py", "test_detector_noise.py", "test_qt_graph_export.py",
        "test_joint_fit.py", "test_peak_search.py", "test_fit_sessions.py",
        "test_powder_chain.py", "test_spectral_lines.py", "test_smoothing.py", "test_qt_smoothing.py",
        "test_reference_peaks.py", "test_correction_service.py",
        "test_substrate_calibration.py", "test_substrate_compare.py",
    ),
    "indexing": (
        "test_indexing_boultif_louer.py", "test_indexing_common.py",
        "test_indexing_errors.py", "test_indexing_lattice.py",
        "test_indexing_qt.py", "test_indexing_visser.py",
    ),
    "phase_scan": (
        "test_phase_scan.py", "test_qt_phase_scan.py",
    ),
    "poles": (
        "test_orientation_geometry.py", "test_pole_migration.py", "test_pole_ranges.py", "test_pole_state.py",
        "test_qt_pole_state.py", "test_qt_pole_tools.py",
    ),
    "rsm": (
        "test_rsm.py",
    ),
    "structures": (
        "test_structure_hatching.py", "test_structure_preparation.py",
        "test_structure_scene.py",
    ),
    "files": (
        "test_bruker_raw_geometry.py", "test_bruker_raw_tool.py", "test_angular_intake.py", "test_scan_axes.py",
        "test_file_associations.py", "test_qt_file_open.py",
    ),
    "project": (
        "test_sessions.py", "test_pdcif.py", "test_qt_pdcif.py", "test_qt_sessions.py", "test_workspace_instances.py",
        "test_workspace_state.py", "test_qt_workspace_close.py",
        "test_qt_workspace_instances.py", "test_qt_workspace_state.py",
        "test_viewer_model.py", "test_viewer_state.py", "test_qt_viewer_state.py",
    ),
    "shell": (
        "test_about_window.py", "test_qt_completion.py", "test_qt_iteration_302.py",
        "test_qt_render_policy.py", "test_qt_shell.py", "test_single_instance.py",
        "test_startup_splash.py", "test_startup_splash_wayland.py",
        "test_timing_diagnostics.py",
    ),
}

GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}
# A file drives the interface when it uses one of these.
QT_MARKERS = ("PySide6", "qt_test_support", "qt_workbench_harness", "pole_controller_harness")
UNGROUPED = "ungrouped"

_ungrouped_files: set[str] = set()
_qt_files: dict[Path, bool] = {}


def pytest_configure(config) -> None:
    for group in (*GROUPS, UNGROUPED):
        config.addinivalue_line("markers", f"{group}: test group (tests/conftest.py)")
    config.addinivalue_line("markers", "qt: drives the Qt interface")


def _uses_qt(path: Path) -> bool:
    if path not in _qt_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        _qt_files[path] = any(marker in text for marker in QT_MARKERS)
    return _qt_files[path]


def pytest_collection_modifyitems(config, items) -> None:
    for item in items:
        path = Path(str(item.fspath))
        group = GROUP_OF.get(path.name)
        if group is None:
            group = UNGROUPED
            _ungrouped_files.add(path.name)
        item.add_marker(getattr(pytest.mark, group))
        if _uses_qt(path):
            item.add_marker(pytest.mark.qt)


def pytest_terminal_summary(terminalreporter) -> None:
    if _ungrouped_files:
        terminalreporter.write_sep("=", "test files without a group", yellow=True)
        for name in sorted(_ungrouped_files):
            terminalreporter.write_line(f"{name}: add it to GROUPS in tests/conftest.py")


# A modal dialog nobody answers would block a Qt test forever (an error box
# shown by the code under test, for instance). Close one that stays open
# longer than this and fail the test with its text. Tests that answer their
# own dialogs do so well within the limit.
MODAL_LIMIT_MS = 10_000


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if item.get_closest_marker("qt") is None:
        yield
        return
    try:
        from PySide6.QtCore import QElapsedTimer, QTimer
        from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
    except ImportError:
        yield
        return
    app = QApplication.instance()
    if app is None:
        yield
        return
    closed: list[str] = []
    seen = {"widget": None, "clock": QElapsedTimer()}

    def watch() -> None:
        modal = QApplication.activeModalWidget()
        if modal is None or modal is not seen["widget"]:
            seen["widget"] = modal
            seen["clock"].start()
            return
        if seen["clock"].elapsed() < MODAL_LIMIT_MS:
            return
        text = modal.windowTitle()
        if isinstance(modal, QMessageBox):
            text = f"{text}: {modal.text()} {modal.informativeText()}".strip()
        closed.append(f"{type(modal).__name__} {text}")
        if isinstance(modal, QDialog):
            modal.reject()
        else:
            modal.close()
        seen["widget"] = None

    timer = QTimer()
    timer.setInterval(250)
    timer.timeout.connect(watch)
    timer.start()
    try:
        yield
    finally:
        timer.stop()
    if closed:
        pytest.fail("modal dialog left open, closed after "
                    f"{MODAL_LIMIT_MS // 1000} s: " + "; ".join(closed), pytrace=False)
