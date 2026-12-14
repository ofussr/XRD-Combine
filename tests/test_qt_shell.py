from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xrd_workbench.models.diffraction import DiffractionStructure
from xrd_workbench.models.project import SCAN, STRUCTURES, VIEWER, ProjectStore
from xrd_workbench.models.scan import Scan1D


ROOT = Path(__file__).resolve().parents[1]
from qt_test_support import PYSIDE_AVAILABLE, QApplication, Qt


class QtBootstrapTests(unittest.TestCase):
    def test_unit_cell_gui_configures_opengl_before_qapplication(self) -> None:
        source = (ROOT / "xrd_workbench" / "ui_qt" / "app.py").read_text(
            encoding="utf-8"
        )
        configure_call = source.index("configure_qt_opengl()")
        application_call = source.index("QApplication.instance()")
        self.assertLess(configure_call, application_call)

    def test_version_is_available_without_pyside6(self) -> None:
        result = subprocess.run(
            [sys.executable, "-c", """
import importlib.abc
import runpy
import sys
class NoGui(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'PySide6', 'tkinter', 'unit_cell_gui'}:
            raise ImportError('GUI imports are forbidden for --version')
sys.meta_path.insert(0, NoGui())
sys.argv = ['run_xrd_combine.py', '--version']
runpy.run_path('run_xrd_combine.py', run_name='__main__')
"""],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        from xrd_workbench.version import APP_VERSION
        self.assertEqual(result.stdout.strip(), APP_VERSION)

    def test_command_line_accepts_paths_with_spaces(self) -> None:
        from xrd_workbench.ui_qt.app import _parser

        arguments = _parser().parse_args(
            [r"C:\XRD data\measurement.xrdml", r"C:\XRD data\phase.cif"]
        )
        self.assertEqual(
            arguments.paths,
            [r"C:\XRD data\measurement.xrdml", r"C:\XRD data\phase.cif"],
        )


@unittest.skipUnless(PYSIDE_AVAILABLE, "PySide6 QtWidgets runtime is unavailable")
class QtWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_close_requires_confirmation_and_cancel_keeps_window_open(self) -> None:
        from xrd_workbench.ui_qt.main_window import MainWindow

        window = MainWindow()
        window.show()
        self.application.processEvents()
        with patch.object(window, "_needs_close_confirmation", return_value=True), \
                patch.object(window, "_confirm_exit", return_value=False):
            self.assertFalse(window.close())
            self.assertTrue(window.isVisible())
        with patch.object(window, "_needs_close_confirmation", return_value=True), \
                patch.object(window, "_confirm_exit", return_value=True):
            self.assertTrue(window.close())

    def test_project_drawer_and_workspace_assignments(self) -> None:
        from xrd_workbench.ui_qt.main_window import MainWindow

        store = ProjectStore()
        window = MainWindow(store=store)
        window.show()
        self.application.processEvents()

        scan = Scan1D(
            name="test scan",
            x=[10.0, 11.0],
            y=[20.0, 21.0],
            source=Path("test.xy"),
            axis_name="2Theta",
        )
        document = store.add_scan(scan)
        store.assign(document.uid, VIEWER, True)
        self.application.processEvents()
        self.assertEqual(window.pages[VIEWER].documents.count(), 1)

        phase_payload = SimpleNamespace(
            name="test cell",
            source=Path("test-cell.cell"),
            diffraction=DiffractionStructure(
                name="test cell",
                cell=(4.0, 4.0, 4.0, 90.0, 90.0, 90.0),
                atoms=[],
                symmetry_operations=["x,y,z"],
                cell_only=True,
                space_group="P 1",
            ),
        )
        phase = store.add_cell_phase(phase_payload)
        store.assign(phase.uid, VIEWER, True)
        self.application.processEvents()
        viewer = window.pages[VIEWER]
        self.assertEqual(viewer.documents.count(), 2)
        self.assertEqual(viewer.plot_renderer, "pyqtgraph")
        self.assertEqual(viewer.viewer_state.plot.intensity_scale, "log")
        self.assertEqual(viewer.viewer_state.plot.phase_layout, "overlay")
        self.assertFalse(viewer.phase_section.isHidden())
        self.assertFalse(viewer.pyqtgraph_plot.phase_visible)
        from xrd_workbench.localization import tr
        self.assertEqual(window.project_panel.object_count.text(),
                         tr("qt.project_objects_count", count=2))

        window.toggle_project_panel()
        self.application.processEvents()
        self.assertTrue(window.project_panel.isHidden())
        self.assertFalse(window.project_rail.isHidden())
        self.assertFalse(window.project_panel.object_count.isVisible())
        self.assertEqual(window.centralWidget().geometry().bottom(), window.rect().bottom())
        window.toggle_project_panel()
        self.assertFalse(window.project_panel.isHidden())
        self.assertTrue(window.project_rail.isHidden())

        window.sections.setCurrentIndex(1)
        self.application.processEvents()
        self.assertEqual(window.current_workspace(), STRUCTURES)
        self.assertFalse(store.compatible(SCAN, STRUCTURES))
        window.close()

    def test_viewer_correction_adds_a_shifted_scan_and_preserves_view(self) -> None:
        from xrd_workbench.ui_qt.main_window import MainWindow

        store = ProjectStore()
        window = MainWindow(store=store)
        scan = Scan1D(
            name="correction test",
            x=[10.0, 11.0, 12.0],
            y=[20.0, 50.0, 25.0],
            source=Path("correction-test.xy"),
            axis_name="2Theta",
        )
        document = store.add_scan(scan)
        store.assign(document.uid, VIEWER, True)
        self.application.processEvents()

        viewer = window.pages[VIEWER]
        viewer.documents.setCurrentItem(viewer.documents.topLevelItem(0))
        self.application.processEvents()
        viewer.processing_x_spin.setValue(0.25)
        viewer.processing_y_spin.setValue(-2.0)
        viewer.processing_factor_spin.setValue(2.0)
        self.application.processEvents()
        viewer.pyqtgraph_plot.set_scan_range((10.4, 11.4), (25.0, 80.0))
        viewer.apply_processing_result()
        self.application.processEvents()

        self.assertEqual(len(store.documents), 2)
        derived = list(store.documents.values())[-1]
        self.assertEqual(derived.parent_uid, document.uid)
        self.assertTrue(derived.name.endswith(" shifted"))
        self.assertAlmostEqual(float(derived.payload.x[0]), 10.25)
        self.assertAlmostEqual(float(derived.payload.y[0]), 38.0)
        self.assertEqual(viewer.items[document.uid].x_shift, 0.0)
        self.assertAlmostEqual(viewer.pyqtgraph_plot.scan_limits()[0][0], 10.4)
        self.assertAlmostEqual(viewer.pyqtgraph_plot.scan_limits()[0][1], 11.4)
        window.close()

    def test_viewer_commands_and_single_modal_comparison(self) -> None:
        from xrd_workbench.ui_qt.main_window import MainWindow

        store = ProjectStore()
        window = MainWindow(store=store)
        documents = []
        for index in range(2):
            scan = Scan1D(
                name=f"comparison {index + 1}",
                x=[10.0, 11.0, 12.0],
                y=[20.0, 30.0, 25.0],
                source=Path(f"comparison-{index + 1}.xy"),
                axis_name="2Theta",
            )
            document = store.add_scan(scan)
            store.assign(document.uid, VIEWER, True)
            documents.append(document)
        self.application.processEvents()

        viewer = window.pages[VIEWER]
        viewer.viewer_state.items[documents[0].uid].visible = False
        viewer.show_all()
        self.assertTrue(
            all(item.visible for item in viewer.viewer_state.items.values())
        )

        viewer.select_uid(documents[0].uid)
        with patch(
            "xrd_workbench.ui_qt.viewer.documents.QInputDialog.getText",
            return_value=("renamed scan", True),
        ):
            viewer.rename_selected()
        self.assertEqual(store.documents[documents[0].uid].name, "renamed scan")
        self.assertEqual(store.documents[documents[0].uid].payload.name, "renamed scan")

        viewer.remove_selected()
        self.assertFalse(store.is_assigned(documents[0].uid, VIEWER))
        self.assertIn(documents[0].uid, store.documents)

        self.assertTrue(viewer.comparison_button.isEnabled())
        self.assertTrue(viewer.data_section.isAncestorOf(viewer.comparison_button))
        viewer.data_section.set_expanded(True)
        viewer.comparison_button.click()
        self.application.processEvents()
        comparison = window.comparison_dialog
        self.assertIsNotNone(comparison)
        self.assertTrue(comparison.isModal())
        self.assertEqual(len(comparison.page.items), 1)
        window.open_comparison()
        self.assertIs(window.comparison_dialog, comparison)
        comparison.close()
        self.application.processEvents()
        self.assertIsNone(window.comparison_dialog)

        viewer.clear_all()
        self.assertFalse(store.assigned_documents(VIEWER))
        self.assertEqual(len(store.documents), 2)
        window.close()

    def test_structures_calculation_table_and_viewer_shortcut(self) -> None:
        from xrd_workbench.ui_qt.main_window import MainWindow

        store = ProjectStore()
        window = MainWindow(store=store)
        payload = SimpleNamespace(
            name="cell phase",
            source=Path("cell-phase.cell"),
            diffraction=DiffractionStructure(
                name="cell phase",
                cell=(4.0, 4.0, 4.0, 90.0, 90.0, 90.0),
                atoms=[],
                symmetry_operations=["x,y,z"],
                cell_only=True,
                space_group="P 1",
            ),
        )
        document = store.add_cell_phase(payload)
        store.assign(document.uid, STRUCTURES, True)
        self.application.processEvents()

        structures = window.pages[STRUCTURES]
        self.assertEqual(structures.active_uid, document.uid)
        self.assertTrue(structures.calculated_pattern.rows)
        self.assertTrue(structures.calculated_pattern.sticks_radio.isChecked())
        self.assertEqual(
            structures.reflection_table.table.topLevelItemCount(),
            len(structures.reflection_table.rows),
        )
        self.assertTrue(
            all(row.intensity is None for row in structures.reflection_table.rows)
        )
        first = structures.reflection_table.table.topLevelItem(0)
        structures.reflection_table.table.setCurrentItem(first)
        self.application.processEvents()
        selected_row = structures.reflection_table.rows[
            int(first.data(0, Qt.ItemDataRole.UserRole))
        ]
        for h, k, l in selected_row.equivalents:
            self.assertIn(
                f"({h} {k} {l})",
                structures.reflection_table.details.toPlainText(),
            )

        viewer = window.pages[VIEWER]
        radiation_index = viewer.radiation_selector.combo.findData("cu_ka12")
        viewer.radiation_selector.combo.setCurrentIndex(radiation_index)
        self.application.processEvents()
        self.assertEqual(
            structures.radiation_selector.combo.currentData(),
            "cu_ka1",
        )
        self.assertEqual({row.radiation for row in structures.reflection_table.rows}, {"Cu Kα1"})
        structures.radiation_selector.combo.setCurrentIndex(
            structures.radiation_selector.combo.findData("cu_ka12"))
        self.application.processEvents()
        self.assertEqual(
            {row.radiation for row in structures.reflection_table.rows},
            {"Cu Kα1", "Cu Kα2"},
        )

        store.assign(document.uid, VIEWER, True)
        self.application.processEvents()
        viewer.select_uid(document.uid)
        self.assertTrue(viewer.table_button.isEnabled())
        viewer.table_button.click()
        self.application.processEvents()
        self.assertEqual(window.current_workspace(), STRUCTURES)
        self.assertEqual(structures.tabs.currentIndex(), 2)
        window.close()

    def test_native_structure_viewer_loads_sites_polyhedra_and_controls(self) -> None:
        from xrd_workbench.cif_document import load_cif_document
        from xrd_workbench.ui_qt.main_window import MainWindow

        cif = """data_qt_structure
_chemical_formula_sum 'Nb0.4 Ta0.6 O3'
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_space_group_symop_operation_xyz
'x,y,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Nb1 Nb 0.5 0.5 0.5 0.4
Ta1 Ta 0.5 0.5 0.5 0.6
O1 O 0.25 0.5 0.5 1
O2 O 0.75 0.5 0.5 1
O3 O 0.5 0.25 0.5 1
O4 O 0.5 0.75 0.5 1
O5 O 0.5 0.5 0.25 1
O6 O 0.5 0.5 0.75 1
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.cif"
            path.write_text(cif, encoding="utf-8")
            payload = load_cif_document(path)
            store = ProjectStore()
            document = store.add_cif_document(path, payload)
            window = MainWindow(store=store)
            store.assign(document.uid, STRUCTURES, True)
            window.sections.setCurrentIndex(1)
            from PySide6.QtTest import QTest
            from time import monotonic
            deadline = monotonic() + 5.0
            while window.structure_preparation.busy and monotonic() < deadline:
                QTest.qWait(10)
            self.assertFalse(window.structure_preparation.busy)
            self.application.processEvents()

            page = window.pages[STRUCTURES].structure_viewer
            self.assertIs(page.crystal, payload.crystal)
            self.assertIs(page.canvas.scene, page.scene)
            self.assertFalse(page.orientation_section.content.isVisible())
            self.assertFalse(page.display_section.content.isVisible())
            self.assertFalse(page.atoms_section.content.isVisible())
            self.assertFalse(page.polyhedra_section.content.isVisible())
            self.assertEqual(page.polyhedron_tree.topLevelItemCount(), 1)
            centre_group = page.polyhedron_tree.topLevelItem(0)
            self.assertEqual(centre_group.text(0), "Nb/Ta")
            self.assertEqual(centre_group.childCount(), 1)
            self.assertEqual(centre_group.child(0).text(0), "Nb1/Ta1")
            self.assertEqual(
                {page.atom_tree.topLevelItem(index).text(0) for index in range(3)},
                {"Nb", "O", "Ta"},
            )
            self.assertEqual(len(page.scene.polyhedra), 1)
            self.assertEqual(page.scene.polyhedra[0].coordination_number, 6)

            page.absolute_inputs[0].setValue(25.0)
            page.apply_exact_rotation()
            self.assertAlmostEqual(page.absolute_inputs[0].value(), 25.0)
            self.assertFalse(page.polyhedra_check.isChecked())
            self.assertFalse(page.canvas.show_polyhedra)
            page.polyhedra_check.setChecked(True)
            page.style_combo.setCurrentIndex(1)
            self.assertTrue(page.hatching_check.isEnabled())
            self.assertTrue(page.grip_slider.isEnabled())
            polyhedron_row = next(iter(page.polyhedron_site_rows.values()))
            self.assertFalse(polyhedron_row[1].isEnabled())
            self.assertFalse(polyhedron_row[2].isEnabled())
            page.grip_slider.setValue(125)
            self.assertEqual(page.canvas.hatch_grip, 125)
            page.atom_size_slider.setValue(150)
            self.assertAlmostEqual(page.canvas.atom_scale, 1.5)
            self.assertTrue(page.external_atoms_check.isChecked())
            page.atoms_check.setChecked(False)
            self.assertFalse(page.external_atoms_check.isEnabled())
            self.assertTrue(page.basis_check.isEnabled())
            window.close()


if __name__ == "__main__":
    unittest.main()
