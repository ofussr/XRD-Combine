"""Run the real pole controllers with simple control widgets.

Only the Qt imports and the control-panel builders are substituted. All
controller, calculation, projection and drawing methods come from the shipped
source, and each page draws on its real PyQtGraph plot. Native control-panel
integration is tested separately.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import qt_test_support  # noqa: F401  (offscreen platform and fonts)
from PySide6.QtWidgets import QApplication
from xrd_workbench.localization import tr

APPLICATION = QApplication.instance() or QApplication([])

ROOT = Path(__file__).resolve().parents[1] / 'xrd_workbench' / 'ui_qt'


class Widget:
    def __init__(self, *args):
        self.enabled = True
        self.text = ''
        self.values = []
        self.title_source = ''
        self.visible = True
        self.index = -1

    def isChecked(self): return getattr(self, "checked", False)
    def setChecked(self, value): self.checked = value
    def setText(self, text): self.text = text
    def setPlainText(self, text): self.text = text
    def setEnabled(self, value): self.enabled = value
    def setVisible(self, value): self.visible = value
    def set_expanded(self, value): self.visible = value
    def set_title(self, value): self.text = value
    def currentText(self): return self.text
    def setCurrentText(self, value): self.text = value
    def clear(self): self.text = ''; self.values = []; self.index = -1
    def blockSignals(self, value): pass
    def addItem(self, text, data): self.values.append((text, data))
    def currentData(self): return self.values[self.index][1] if 0 <= self.index < len(self.values) else None
    def setCurrentIndex(self, index): self.index = index
    def findData(self, data): return next((i for i, item in enumerate(self.values) if item[1] == data), -1)
    def setFocus(self): pass


class Timer:
    def __init__(self, *args, **kwargs):
        self.timeout = SimpleNamespace(connect=lambda callback: None)
        self.active = False
    def setSingleShot(self, value): pass
    def start(self, *args): self.active = True
    def stop(self): self.active = False
    def request(self): self.active = True
    def cancel(self): self.active = False


class Ui:
    def _init_ui_helpers(self): pass
    def retranslate_controls(self): pass


class StructureView(Widget):
    """Presentation boundary only; native Qt rendering has separate tests."""
    def __init__(self):
        super().__init__()
        self.document = None
        self.display_section = Widget()
        self.canvas = SimpleNamespace(show_basis=True, show_polyhedra=False)
        self.canvas.set_display_options = self._set_display_options

    def _set_display_options(self, **changes):
        for name, value in changes.items():
            setattr(self.canvas, name, value)

    def sync_document(self, document, orientation):
        self.document = document
        self.canvas.orientation = orientation.copy()

    def refresh_atom_styles(self): pass
    def retranslate(self): pass


def configure(widget, **kwargs):
    if 'state' in kwargs: widget.enabled = kwargs['state'] != 'disabled'
    if 'text' in kwargs: widget.text = kwargs['text']
    if 'values' in kwargs: widget.values = kwargs['values']


def fail_dialog(title, message, **kwargs):
    raise AssertionError(f'{title}: {message}')


def load_controller(filename):
    namespace = {'__package__': 'xrd_workbench.ui_qt', '__name__': 'pole_harness_' + filename,
                 'QWidget': Widget, 'PoleUi': Ui, 'FrameScheduler': Timer, 'QTimer': Timer,
                 'configure': configure, 'show_error': fail_dialog, 'show_info': lambda *a, **kw: None}
    value_tree = ast.parse((ROOT / 'pole_widgets.py').read_text(encoding="utf-8"))
    value = next(node for node in value_tree.body if isinstance(node, ast.ClassDef) and node.name == 'Value')
    exec(compile(ast.Module(body=[value], type_ignores=[]), 'pole_widgets.py', 'exec'), {'tr': tr}, namespace)
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and (node.module.startswith('PySide6') or
        node.module in ('hkl_editor', 'pole_widgets', 'pole_structure', 'radiation', 'experimental_pole', 'calculated_pole')))]
    exec(compile(tree, str(ROOT / filename), 'exec'), namespace)
    return namespace


def _calculated_layout(self):
    for name in ('overlay_combo', 'add_overlay_button', 'open_overlay_button',
                 'remove_overlay_button', 'd_colour_radio', 'intensity_colour_radio',
                 'label_leaders_check', 'basis_check', 'drag_help_label', 'center_section',
                 'rotation_section', 'relative_rotation_section', 'overlay_section',
                 'overlay_settings', 'center_prompt', 'range_button', 'center_combo', 'info_text',
                 'find_phase_combo', 'find_hkl_button', 'range_d_controls', 'range_angle_controls'):
        setattr(self, name, Widget())
    self._phase_sources = [None, None]
    self._automatic_view = [False, False]
    self.rotation_axis = None
    self.zone_poles = []
    for name in ('axis_check', 'zone_check', 'axis_button', 'zone_button', 'view_label', 'tool_label'):
        setattr(self, name, Widget())
    self.structure_viewer = StructureView()
    self._build_plot()


def _experimental_layout(self):
    for name in ('angle_section', 'fill_colour_button', 'save_button', 'reset_zoom_button', 'lower_entry', 'upper_entry', 'below_label'):
        setattr(self, name, Widget())
    self.scale_buttons = [Widget() for _ in range(3)]
    self.below_buttons = [Widget() for _ in range(2)]
    self.angle_entries = {key: Widget() for key in ('first', 'step', 'last')}
    self._build_plot()


_calculated = load_controller('calculated_pole.py')
Calculated = _calculated['CalculatedPolePage']
Calculated._build_layout = _calculated_layout
_experimental = load_controller('experimental_pole.py')
Experimental = _experimental['ExperimentalPolePage']
Experimental._build_interface = _experimental_layout


def workspace(store, radiation, file_service):
    namespace = load_controller('pole_figures.py')
    page = namespace['PolesPage'].__new__(namespace['PolesPage'])
    page.store, page.radiation_settings, page.file_service = store, radiation, file_service
    page._raw_token = None
    page._calculated_token = None
    page._initializing = False
    page._radiation_signature = tuple(radiation.lines())
    page._refreshing = False
    page.radiation_selector = SimpleNamespace(sync_from_settings=lambda: None)
    page.tabs = SimpleNamespace(setCurrentIndex=lambda index: None)
    page.experimental = Experimental(on_open_raw=page.open_raw, state=store.poles.experimental)
    page.calculated = Calculated(radiation.lines, state=store.poles.calculated, on_open_cif=page.open_cif,
                                on_add_overlay=page.add_overlay, on_remove_overlay=page.remove_overlay,
                                overlay_documents_provider=page.structure_documents)
    store.subscribe(lambda *_: page.refresh_documents())
    return page
