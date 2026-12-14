"""Transient hkl location and d/2theta range controls on native pole figures."""

import math

import numpy as np
import pytest

from qt_test_support import PYSIDE_AVAILABLE, QApplication
from pole_fixtures import phase
from xrd_workbench.localization import set_language, tr

pytestmark = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason='PySide6 is unavailable')


@pytest.fixture
def page():
    from PySide6.QtCore import QEvent
    from xrd_workbench.ui_qt.calculated_pole import CalculatedPolePage
    app = QApplication.instance() or QApplication([])
    set_language('en')
    widget = CalculatedPolePage()
    widget.resize(1180, 820)
    widget.show()
    widget.load_document(phase('cubic', (4,4,4,90,90,90)))
    app.processEvents()
    yield widget
    widget._hkl_highlight_timer.stop()
    widget.close()
    widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    set_language('en')


def locate(page, hkl):
    for edit, value in zip(page.find_hkl_edits, hkl):
        edit.setText(str(value))
    page.find_hkl_button.click()


def use_range_mode(page, mode):
    index = page.range_mode_combo.findData(mode)
    page.range_mode_combo.setCurrentIndex(index)
    page.range_mode_combo.activated.emit(index)


@pytest.mark.parametrize('projection', ['stereographic', 'equal_area'])
def test_hkl_outside_range_has_transient_outline_in_current_orientation(page, projection):
    page.projection_var.set(projection)
    page.d_lower_var.set('3.9')
    page.d_upper_var.set('4.1')
    page.rebuild_reflections()
    page.rotation_vars[2].set('27')
    page.apply_exact_rotation()
    before = list(page.reflections)
    selection = page.selected_hkl
    orientation = page.user_rotation.copy()
    assert all(row.hkl != (3,1,1) for row in before)
    locate(page, (3,1,1))
    points = page._highlighted_poles()
    assert len(points) == 1
    direction = page.user_rotation @ page.base_rotation @ page.crystal.reciprocal_vector((3,1,1))
    direction /= np.linalg.norm(direction)
    if direction[2] < 0:
        direction = -direction
    np.testing.assert_allclose(points[0].direction, direction, atol=1e-12)
    assert page.reflections == before
    assert page.selected_hkl == selection
    assert page.get_d_range() == (3.9,4.1)
    np.testing.assert_array_equal(page.user_rotation, orientation)
    rings = [item for item in page.pyqtgraph_plot.plot_item.items if item.zValue() >= 8]
    assert len(rings) == 2
    page._clear_hkl_highlight()
    assert not page._highlighted_poles()
    assert not [item for item in page.pyqtgraph_plot.plot_item.items if item.zValue() >= 8]


def test_locator_timer_restarts_on_new_hkl_and_expires(page):
    from PySide6.QtTest import QTest
    locate(page, (1,1,1))
    QTest.qWait(1100)
    locate(page, (3,1,1))
    QTest.qWait(1100)
    assert page._hkl_highlight[2] == (3,1,1)
    assert page._hkl_highlight_timer.isActive()
    QTest.qWait(1100)
    assert page._hkl_highlight is None


def test_locator_uses_overlay_orientation_and_clears_when_layer_removed(page):
    page.load_overlay_document(phase('overlay', (5,5,5,90,90,90)))
    page.overlay_rotation_vars[0].set('39')
    page.apply_overlay_exact_rotation()
    page.find_phase_combo.setCurrentIndex(page.find_phase_combo.findData(1))
    locate(page, (1,1,2))
    point = page._highlighted_poles()[0]
    direction = page.overlay_layer.orientation @ page.overlay_layer.crystal.reciprocal_vector((1,1,2))
    direction /= np.linalg.norm(direction)
    if direction[2] < 0:
        direction = -direction
    np.testing.assert_allclose(point.direction, direction, atol=1e-12)
    page.remove_overlay()
    assert page._hkl_highlight is None
    assert page.find_phase_combo.count() == 1
    locate(page, (1,1,1))
    page.load_document(phase('replacement'))
    assert page._hkl_highlight is None


def test_invalid_hkl_preserves_plot_and_reports_error(page, monkeypatch):
    from xrd_workbench.ui_qt import calculated_pole
    errors = []
    monkeypatch.setattr(calculated_pole, 'show_error', lambda *args, **kw:errors.append(args))
    before = list(page.reflections)
    for hkl in ((0,0,0), ('1.5',0,1)):
        locate(page, hkl)
    assert len(errors) == 2
    assert page._hkl_highlight is None
    assert page.reflections == before


def test_range_mode_round_trip_preserves_reflections_and_orientation(page):
    before = {row.hkl for row in page.reflections}
    orientation = page.user_rotation.copy()
    use_range_mode(page, 'two_theta')
    assert not page.range_angle_controls.isHidden()
    assert page.range_d_controls.isHidden()
    assert '2θ =' in page._plot_title()
    assert {row.hkl for row in page.reflections} == before
    use_range_mode(page, 'd')
    assert page.get_d_range() == pytest.approx((1,13))
    assert {row.hkl for row in page.reflections} == before
    np.testing.assert_array_equal(page.user_rotation, orientation)


def test_angular_bounds_follow_wavelength_and_support_zero_lower_limit(page):
    use_range_mode(page, 'two_theta')
    page.two_theta_lower_var.set('20')
    page.two_theta_upper_var.set('80')
    page.rebuild_reflections()
    assert all(20 <= row.two_theta <= 80 for row in page.reflections)
    before = page.get_d_range()
    page.wavelength_var.set('.8')
    page.radiation_changed()
    assert page.two_theta_lower_var.get() == '20'
    assert page.two_theta_upper_var.get() == '80'
    assert page.get_d_range()[0] < before[0]
    assert all(20 <= row.two_theta <= 80 for row in page.reflections)
    page.two_theta_lower_var.set('0')
    page.rebuild_reflections()
    assert math.isinf(page.get_d_range()[1])
    use_range_mode(page, 'd')
    assert math.isinf(page.get_d_range()[1])


def test_invalid_ranges_and_switch_are_non_destructive(page, monkeypatch):
    from xrd_workbench.ui_qt import calculated_pole
    errors = []
    monkeypatch.setattr(calculated_pole, 'show_error', lambda *args, **kw:errors.append(args))
    before = list(page.reflections)
    page.d_lower_var.set('nan')
    use_range_mode(page, 'two_theta')
    assert page.range_mode_var.get() == 'd'
    assert page.reflections == before
    page.d_lower_var.set('.1')
    page.d_upper_var.set('.2')
    use_range_mode(page, 'two_theta')
    assert page.range_mode_var.get() == 'd'
    assert page.reflections == before
    page.d_lower_var.set('1')
    page.d_upper_var.set('13')
    use_range_mode(page, 'two_theta')
    for lower, upper in (('80','20'), ('0','181'), ('nan','80')):
        page.two_theta_lower_var.set(lower)
        page.two_theta_upper_var.set(upper)
        page.rebuild_reflections()
        assert page.reflections == before
    assert len(errors) == 5


def test_new_controls_retranslate_without_changing_search_or_ranges(page):
    use_range_mode(page, 'two_theta')
    locate(page, (3,1,1))
    bounds = page.get_d_range()
    highlight = page._hkl_highlight
    for language in ('ru','fr','en'):
        set_language(language)
        page.retranslate()
        assert page.find_hkl_section.toggle.text().endswith(tr('pole.find_hkl'))
        assert page.range_mode_var.get() == 'two_theta'
        assert page.get_d_range() == bounds
        assert page._hkl_highlight == highlight


def test_step_then_combo_and_signed_manual_entry(page):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    def choose(hkl):
        index = list(page.center_map.values()).index(hkl)
        page.center_combo.setCurrentIndex(index)
        page.center_combo.activated.emit(index)
    choose((1, 0, 1))
    first = page.center_hkl_editor.fields[0]
    first.stepUp()
    assert page.read_center() == (2, 0, 1)
    choose((1, 1, 0))
    assert page.center_hkl_editor.text() == '1 1 0'
    assert page.center_hkl == page.read_center() == (1, 1, 0)
    first.stepUp()
    page.apply_center()
    assert page.center_hkl == (2, 1, 0)
    choose((1, 1, 0))
    k = page.center_hkl_editor.fields[1]
    k.selectAll()
    QTest.keyClicks(k, '-1')
    QTest.keyClick(k, Qt.Key.Key_Return)
    assert page.center_hkl == (1, -1, 0)
    assert page.center_combo.currentIndex() == -1
    page.refresh_center_list()
    assert page.center_combo.currentIndex() == -1
    page.find_hkl_editor.fields[0].stepUp()
    page.find_hkl_button.click()
    assert page._hkl_highlight[2] == (1, 0, 1)
    page.load_overlay_document(phase('second'))
    page.overlay_hkl_editor.setText('1 3 4')
    page.overlay_hkl_editor.fields[0].stepUp()
    page.apply_overlay_center()
    assert page.overlay_layer.center_hkl == (2, 3, 4)


def test_current_view_and_very_small_rotation(page):
    page.apply_center()
    assert page.info_text.toPlainText()
    page.center_hkl_editor.setText('25 3 14')
    page.apply_center()
    text = page.view_label.text()
    assert not page.info_text.toPlainText()
    assert '(25 3 14)' in text and 'color:' in text and '≈' not in text
    page.relative_rotation_vars[0].set('0.0001')
    page.apply_relative_rotation()
    text = page.view_label.text()
    assert '(7 1 4)' in text and '≈' in text and '1.20°' in text and 'color:' not in text
    assert page.center_hkl_editor.text() == '25 3 14'
    page.apply_center()
    assert '(25 3 14)' in page.view_label.text() and 'color:' in page.view_label.text()


def test_preview_reuses_grid_scatter_and_trace_then_lays_out_once(page, monkeypatch):
    from unittest.mock import Mock
    page.labels_var.set(True)
    page.label_leaders_var.set(True)
    page.add_zone_pole(0, (1, 0, 0))
    page.add_zone_pole(0, (0, 1, 0))
    plot = page.pyqtgraph_plot
    original = list(plot._grid), plot._batches[3.], plot._trace
    labels = Mock(wraps=page._pyqtgraph_labels)
    monkeypatch.setattr(page, '_pyqtgraph_labels', labels)
    page._pyqtgraph_drag_started(.1, .2)
    assert plot._labels and all(not item.isVisible() for item in plot._labels + plot._leaders)
    page._pyqtgraph_drag_moved(.2, .3)
    page.redraw(preview=True)
    assert labels.call_count == 0
    assert (plot._grid, plot._batches[3.], plot._trace) == original
    assert plot._trace.isVisible() and all(item.isVisible() for item in plot._grid)
    rotation = page.user_rotation.copy()
    page._pyqtgraph_drag_finished(.35, .4)
    assert not np.allclose(page.user_rotation, rotation)
    QApplication.processEvents()
    assert labels.call_count == 1 and not page._frames.timer.isActive()
    assert plot._labels and all(item.isVisible() for item in plot._labels)
    page.zone_check.click()
    assert not plot._trace.isVisible()
    page.zone_check.click()
    assert plot._trace is original[2] and plot._trace.isVisible()
    assert page.export_widgets()[0] is plot.graphics
    assert not plot.graphics.grab().isNull()


def test_independent_and_joint_axis_and_zone_controls(page, monkeypatch):
    from xrd_workbench.ui_qt import pole_tools
    errors = []
    monkeypatch.setattr(pole_tools, 'show_error', lambda *args, **kwargs: errors.append(args))
    page.load_overlay_document(phase('second'))
    page.add_zone_pole(1, (1, 0, 0))
    page.add_zone_pole(0, (0, 1, 0))
    page.add_zone_pole(1, (-2, 0, 0))
    assert len(errors) == 2 and page.zone_poles == [(1, (1, 0, 0))]
    page.find_phase_combo.setCurrentIndex(1)
    page.find_hkl_editor.setText('0 1 0')
    page.zone_button.click()
    assert '[0 0 1]' in page.tool_label.text()
    page.find_hkl_editor.setText('11 7 9')
    page.axis_button.click()
    axis = page._axis_vector()
    assert page.rotation_axis == (1, (11, 7, 9))
    primary = page.user_rotation.copy()
    overlay = page.overlay_layer.orientation.copy()
    page._pyqtgraph_drag_started(.1, .2)
    page._pyqtgraph_drag_finished(.45, .2)
    np.testing.assert_allclose(page._axis_vector(), axis, atol=1e-12)
    np.testing.assert_array_equal(page.user_rotation, primary)
    assert not np.allclose(page.overlay_layer.orientation, overlay)
    assert page.view_label.text().count('color:') == 1
    page.joint_rotation_var.set(True)
    page.joint_rotation_changed()
    relation = (page.user_rotation @ page.base_rotation).T @ page.overlay_layer.orientation
    page._pyqtgraph_drag_started(.1, .2)
    page._pyqtgraph_drag_finished(.3, .4)
    np.testing.assert_allclose(page._axis_vector(), axis, atol=1e-12)
    np.testing.assert_allclose((page.user_rotation @ page.base_rotation).T @ page.overlay_layer.orientation,
                               relation, atol=1e-12)
    assert 'color:' not in page.view_label.text()
    page.axis_check.click()
    assert page._axis_vector() is None
    page.remove_overlay()
    assert not page.zone_poles and page.rotation_axis is None
    assert not page.pyqtgraph_plot._trace.isVisible()


def test_physical_right_click_and_coincident_menu(page):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    page.load_overlay_document(phase('second', (4, 4, 4, 90, 90, 90)))
    plot = page.pyqtgraph_plot
    QApplication.processEvents()
    point = plot.plot_widget.mapFromScene(plot.view_box.mapViewToScene(QPointF(0., 0.)))
    QTest.mouseClick(plot.plot_widget.viewport(), Qt.MouseButton.RightButton, pos=point)
    QApplication.processEvents()
    menu = page._selection_menu
    assert menu is not None
    choices = [action for action in menu.actions() if action.menu()]
    assert any('cubic' in action.text() for action in choices)
    second = next(action for action in choices if 'second' in action.text())
    second.menu().actions()[0].trigger()
    assert page.rotation_axis[0] == 1
    menu.close()
    page._pole_context_menu(2., 2.)
    page._selection_menu.actions()[0].trigger()
    assert page._axis_vector() is None
    page._selection_menu.close()


def test_embedded_view_axis_twist(page):
    from xrd_workbench.services.pole_figure import pole_display_orientation, rotation_x
    page.set_axis(0, (1, 2, 3))
    axis = page._axis_vector()
    page.rotate_structure_from_mouse(pole_display_orientation(rotation_x(15) @ page.base_rotation))
    page.finish_structure_rotation()
    np.testing.assert_allclose(page._axis_vector(), axis, atol=1e-12)
    assert not np.allclose(page.user_rotation, np.eye(3))


def test_zone_export_and_projection_change(page, tmp_path):
    from xrd_workbench.ui_qt.plot_export import write_plot
    page.add_zone_pole(0, (1, 1, 0))
    page.add_zone_pole(0, (0, 1, 1))
    trace = page.pyqtgraph_plot._trace
    before = trace.xData.copy()
    page.projection_var.set('equal_area')
    page.redraw()
    assert trace is page.pyqtgraph_plot._trace
    assert not np.allclose(before, trace.xData)
    for extension in ['png', 'svg', 'pdf']:
        target = tmp_path / ('poles.' + extension)
        write_plot(page.export_widgets(), target)
        assert target.stat().st_size > 1000
    assert '#df8300' in (tmp_path / 'poles.svg').read_text(encoding='utf-8').lower()


def test_right_drag_pans_without_menu(page):
    from PySide6.QtCore import QPointF, QPoint, Qt
    from PySide6.QtTest import QTest
    plot = page.pyqtgraph_plot
    widget = plot.plot_widget.viewport()
    before = plot.view_box.viewRange()
    center = plot.plot_widget.mapFromScene(plot.view_box.mapViewToScene(QPointF(0., 0.)))
    QTest.mousePress(widget, Qt.MouseButton.RightButton, pos=center)
    QTest.mouseMove(widget, center + QPoint(40, 35), delay=30)
    QTest.mouseMove(widget, center + QPoint(50, 45), delay=30)
    QTest.mouseRelease(widget, Qt.MouseButton.RightButton, pos=center + QPoint(50, 45))
    QApplication.processEvents()
    assert page._selection_menu is None
    assert not np.allclose(plot.view_box.viewRange(), before)
