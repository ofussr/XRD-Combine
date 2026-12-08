"""User workflow regressions for shared reflections and clipped log curves."""
from pathlib import Path

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui
from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.models.project import STRUCTURES, VIEWER
from xrd_workbench.models.scan import Scan1D

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")


def load_structure(ui):
    path = next(Path(__file__).parent.rglob("silicon.cif"))
    document = ui.store.add_cif_document(path, load_cif_document(path))
    ui.store.assign(document.uid, STRUCTURES, True)
    return ui.window.pages[STRUCTURES]


def test_pattern_and_table_share_reflections_when_inputs_match(ui, monkeypatch):
    from xrd_workbench.ui_qt import structures_page as module
    real = module.calculate_reflections
    calls = []

    def count(*args):
        calls.append(args[2:])
        return real(*args)

    monkeypatch.setattr(module, "calculate_reflections", count)
    workspace = load_structure(ui)
    pattern, table = workspace.calculated_pattern, workspace.reflection_table
    assert len(calls) == 1
    assert pattern.rows and pattern.rows == table.rows

    table.maximum_edit.setText("60")
    table.calculate()
    assert len(calls) == 2
    assert all(row.two_theta <= 60 for row in table.rows)
    assert any(row.two_theta > 60 for row in pattern.rows)
    pattern.maximum_edit.setText("60")
    pattern.calculate()
    assert len(calls) == 2 and pattern.rows == table.rows

    workspace.radiation_selector.combo.setCurrentIndex(
        workspace.radiation_selector.combo.findData("cu_ka12")
    )
    assert len(calls) == 3
    assert {row.radiation for row in table.rows} == {"Cu Kα1", "Cu Kα2"}
    assert table.rows == pattern.rows


def test_reflection_menu_prefills_clicked_row_without_saving(ui, monkeypatch):
    from PySide6.QtWidgets import QMenu
    from xrd_workbench.services.reference_peaks import read_reference_peaks, write_reference_peaks
    from xrd_workbench.ui_qt import reference_peaks
    from xrd_workbench.ui_qt.structures_page import ROW_INDEX_ROLE

    dst = ui.root / "peaks.json"
    write_reference_peaks(dst, {"Existing": 20.0})
    monkeypatch.setattr(reference_peaks, "reference_peak_path", lambda: dst)
    workspace = load_structure(ui)
    workspace.tabs.setCurrentWidget(workspace.reflection_table)
    ui.window.sections.setCurrentWidget(workspace)
    ui.app.processEvents()
    page = workspace.reflection_table
    page.sort_table(3)
    tree = page.table
    tree.setCurrentItem(tree.topLevelItem(0))
    clicked = tree.topLevelItem(1)
    row = page.rows[clicked.data(0, ROW_INDEX_ROLE)]
    expected = f"{page.structure.name} {row.hkl} ({row.radiation})"
    position = tree.visualItemRect(clicked).center()

    def open_from_menu():
        tree.customContextMenuRequested.emit(position)
        menu = next(menu for menu in tree.findChildren(QMenu) if menu.isVisible())
        menu.actions()[0].trigger()
        menu.close()
        return next(dialog for dialog in page.findChildren(reference_peaks.ReferencePeaksDialog)
                    if dialog.isVisible())

    dialog = open_from_menu()
    name, value = dialog.name_edit.text(), dialog.value_edit.text()
    assert name == expected and float(value) == pytest.approx(row.two_theta)
    assert read_reference_peaks(dst) == {"Existing": 20.0}

    dialog.reject()
    write_reference_peaks(dst, {"Existing": 20.0, name: float(value)})
    dialog = open_from_menu()
    assert not dialog.name_edit.text() and not dialog.value_edit.text()
    assert dialog.table.currentItem().text(0) == name
    dialog.reject()


@pytest.mark.parametrize("renderer", ["matplotlib", "pyqtgraph"])
def test_log_curve_runs_out_of_view_and_has_no_floor_inside_plot(ui, renderer):
    x = np.arange(20., 25.)
    y = np.array([4.0, -2.0, 0.0, 30.0, 40.0])
    scan = ui.store.add_scan(Scan1D("signed", x, y.copy(), ui.root / "signed.xy"))
    ui.store.assign(scan.uid, VIEWER, True)
    ui.window.change_plot_renderer(renderer)
    viewer = ui.viewer
    viewer.scale_combo.setCurrentIndex(viewer.scale_combo.findData("log"))
    viewer.reset_limits()
    ui.app.processEvents()

    for lower in (1.0, 0.001):
        viewer._set_limits((19.0, 26.0), (lower, 100.0))
        if renderer == "matplotlib":
            axis = viewer.scan_axis
            line = next(line for line in axis.lines if line.get_label() == "signed")
            assert line.get_clip_on()
            np.testing.assert_array_equal(line.get_ydata(), y)
            display = line.get_transform().transform_path(line.get_path()).vertices[:, 1]
            edge = axis.bbox.ymin
        else:
            plot = viewer.pyqtgraph_plot
            curve = next(curve for curve in plot.scan_plot_item.listDataItems()
                         if curve.name() == "signed")
            _x, display = curve.getData()
            edge = plot.scan_view_box.viewRange()[1][0]
        assert np.isfinite(display[1:3]).all()
        assert (display[1:3] < edge).all()
        assert display[0] > edge and display[3] > edge

    viewer.scale_combo.setCurrentIndex(viewer.scale_combo.findData("linear"))
    np.testing.assert_array_equal(viewer._visible_plot_arrays()[0][2], y)
    np.testing.assert_array_equal(scan.payload.y, y)
