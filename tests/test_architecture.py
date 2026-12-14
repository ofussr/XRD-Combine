from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from xrd_workbench.io import read_xrdml
from xrd_workbench.models.data_errors import XRDDataError
from xrd_workbench.models.project import CIF, POLE_DATA, SCAN, ProjectStore
from xrd_workbench.models.radiation import RadiationSettings, validate_radiation_lines
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.project_files import ProjectFileService


ROOT = Path(__file__).resolve().parents[1]
CORE_PACKAGES = (
    ROOT / "xrd_workbench" / "models",
    ROOT / "xrd_workbench" / "services",
    ROOT / "xrd_workbench" / "io",
    ROOT / "xrd_workbench" / "localization",
    ROOT / "xrd_workbench" / "indexing",
)
FORBIDDEN_CORE_IMPORTS = ("tkinter", "PySide6", "matplotlib", "pyqtgraph")



def absolute_imports(path: Path) -> list[tuple[int, str]]:
    """Imported modules of a package file, relative imports resolved."""
    package = path.relative_to(ROOT).with_suffix("").parts[:-1]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *(node.module.split(".") if node.module else ())))
            result.append((node.lineno, module))
            result.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names)
    return result


def imported_names(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            result.append((node.lineno, node.module))
    return result


class ArchitectureTests(unittest.TestCase):
    def test_project_objects_can_be_renamed_without_changing_source(self) -> None:
        store = ProjectStore()
        scan = Scan1D(
            "original",
            np.array([10.0, 11.0]),
            np.array([2.0, 3.0]),
            Path("original.xy"),
            axis_name="2Theta",
        )
        document = store.add_scan(scan)
        source = document.source
        events = []
        store.subscribe(lambda event, current, workspace: events.append(event))

        renamed = store.rename(document.uid, "renamed")

        self.assertIs(renamed, document)
        self.assertEqual(document.name, "renamed")
        self.assertEqual(scan.name, "renamed")
        self.assertEqual(document.source, source)
        self.assertEqual(events, ["renamed"])
        with self.assertRaises(ValueError):
            store.rename(document.uid, "   ")

    def test_qt_package_entry_point_is_lazy(self) -> None:
        code = (
            "import sys; import xrd_workbench.ui_qt; "
            "loaded = ('tkinter' in sys.modules or "
            "any(name.startswith('PySide6') for name in sys.modules)); "
            "raise SystemExit(1 if loaded else 0)"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 0)

    def test_tkinter_interface_is_not_shipped(self) -> None:
        package = ROOT / "xrd_workbench"
        violations = [
            f"{path.relative_to(ROOT)}:{line}: {name}"
            for path in package.rglob("*.py")
            for line, name in imported_names(path)
            if name.startswith("tkinter")
        ]
        self.assertEqual(violations, [])

    def test_core_packages_do_not_import_gui_toolkits(self) -> None:
        violations = []
        for package in CORE_PACKAGES:
            for path in package.rglob("*.py"):
                for line, name in imported_names(path):
                    if name.startswith(FORBIDDEN_CORE_IMPORTS):
                        violations.append(f"{path.name}:{line}: {name}")
        self.assertEqual(violations, [])

    def test_core_packages_and_tools_do_not_import_the_interface(self) -> None:
        """Readers and services never reach the interface; only tools may, lazily."""
        violations = []
        for package in CORE_PACKAGES:
            for path in package.rglob("*.py"):
                for line, name in absolute_imports(path):
                    if name.startswith(("xrd_workbench.ui_qt", "xrd_workbench.tools")):
                        violations.append(f"{path.relative_to(ROOT)}:{line}: {name}")
        self.assertEqual(violations, [])
        self.assertFalse((ROOT / "xrd_workbench" / "bruker_raw.py").exists())

    def test_bruker_raw_tool_loads_no_interface_until_plotting(self) -> None:
        code = (
            "import sys; import xrd_workbench.io.bruker_raw; "
            "import xrd_workbench.io.bruker_raw_export; import xrd_workbench.tools.bruker_raw; "
            "loaded = [name for name in sys.modules if name.startswith("
            "('PySide6', 'pyqtgraph', 'matplotlib', 'xrd_workbench.ui_qt'))]; "
            "raise SystemExit(1 if loaded else 0)"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 0)

    def test_importing_core_packages_does_not_load_gui_toolkits(self) -> None:
        code = (
            "import sys; import xrd_workbench.models; import xrd_workbench.services; "
            "import xrd_workbench.io; import xrd_workbench.localization; "
            "loaded = ('tkinter' in sys.modules or "
            "any(name.startswith('PySide6') for name in sys.modules) or "
            "any(name.startswith('matplotlib') for name in sys.modules)); "
            "raise SystemExit(1 if loaded else 0)"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 0)

    def test_file_service_uses_injected_readers_and_pure_store(self) -> None:
        cif_payload = SimpleNamespace(name="phase")
        pole_payload = SimpleNamespace(is_pole_figure=True)
        cif_loads: list[Path] = []

        def load_cif(path: Path):
            cif_loads.append(path)
            return cif_payload

        scan = SimpleNamespace(
            name="scan",
            source=Path("scan.raw"),
            metadata={"range_index": 0},
        )
        service = ProjectFileService(
            load_cif_document=load_cif,
            read_bruker_raw=lambda _path: pole_payload,
            read_raw_scans=lambda _path, raw: [scan],
            read_scan_file=lambda _path: [],
        )
        store = ProjectStore()

        cif_document = service.load_path(store, "phase.cif")[0]
        same_cif_document = service.load_path(store, "phase.cif")[0]
        raw_documents = service.load_path(store, "scan.raw")

        self.assertEqual(cif_document.kind, CIF)
        self.assertIs(same_cif_document, cif_document)
        self.assertEqual(len(cif_loads), 1)
        self.assertEqual([item.kind for item in raw_documents], [POLE_DATA, SCAN])
        self.assertEqual(raw_documents[1].parent_uid, raw_documents[0].uid)

    def test_radiation_model_validates_without_localisation(self) -> None:
        settings = RadiationSettings()
        self.assertEqual(settings.lines(), [("Cu Kα1", 1.54056, 1.0)])
        settings.select_custom([("line", 1.0, 0.5)])
        self.assertEqual(settings.lines(), [("line", 1.0, 0.5)])
        with self.assertRaises(ValueError):
            validate_radiation_lines([])
        with self.assertRaises(ValueError):
            validate_radiation_lines([("line", -1.0, 1.0)])

    def test_scan_model_uses_structured_errors(self) -> None:
        with self.assertRaises(XRDDataError) as caught:
            Scan1D("short", np.array([1.0]), np.array([2.0]), Path("short.xy"))
        self.assertEqual(caught.exception.code, "scan_too_short")

    def test_core_xrdml_reader_returns_gui_independent_scan(self) -> None:
        xml = """\
<xrdMeasurements>
  <xrdMeasurement><scan><dataPoints>
    <positions axis="2Theta"><startPosition>20</startPosition><endPosition>22</endPosition></positions>
    <counts>1 2 3</counts>
  </dataPoints></scan></xrdMeasurement>
</xrdMeasurements>
"""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "architecture_test.xrdml"
            source.write_text(xml, encoding="utf-8")
            scan = read_xrdml(source)[0]
        self.assertIs(type(scan), Scan1D)
        np.testing.assert_allclose(scan.x, [20.0, 21.0, 22.0])


if __name__ == "__main__":
    unittest.main()


def test_all_interface_modules_use_native_plots():
    for path in (ROOT / 'xrd_workbench' / 'ui_qt').rglob('*.py'):
        source = path.read_text(encoding="utf-8").lower()
        assert "matplotlib" not in source, path
        assert "plot_toolbar" not in source, path
        assert "plot_renderer ==" not in source, path
    assert "matplotlib" not in (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
