"""Main window of XRD Combine."""

from __future__ import annotations

from pathlib import Path
from collections import deque
from contextlib import contextmanager
import sys

from PySide6.QtCore import QEvent, QObject, QRect, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..atom_styles import (
    custom_colours,
    export_custom_colours,
    import_custom_colours,
    palette as atom_palette,
    reset_custom_colours,
    set_palette as set_atom_palette,
)
from ..application_resources import resource_path
from ..io.bruker_raw import read_bruker_raw
from ..cif_document import load_cif_document
from ..io import read_raw_scans, read_scan_file
from ..localization import (
    LANGUAGES,
    get_language,
    load_language,
    localised,
    set_language,
    tr,
)
from ..models.project import (
    CELL_PHASE,
    CIF,
    POLES,
    POLE_DATA,
    RSM_DATA,
    RSM, RIETVELD,
    SCAN,
    STRUCTURES,
    VIEWER,
    ProjectStore,
)
from ..models.radiation import RadiationSettings
from ..models.scan import Scan1D, clone_scan
from ..models.viewer import is_two_theta
from ..services.project_files import ProjectFileService, SUPPORTED_SUFFIXES
from ..version import APP_VERSION
from .pole_figures import PolesPage
from .rsm_page import RSMPage
from .rietveld_page import RietveldPage
from .comparison import ComparisonDialog
from .project_panel import ProjectPanel
from .structures_page import StructuresPage
from .structure_preparation import LoadingStructureDialog, StructurePreparation
from .viewer_page import ViewerPage
from .reference_peaks import ReferencePeaksDialog
from .debug_dialog import DebugDialog
from .anomalous_scattering import AnomalousScatteringSetting
from .debug_features import DebugFeatures
from .theme import THEME_KEYS, application_theme
from .session_actions import SessionActions
from .saved_records import PreservedTab, SavedRecordsDialog, saved_records
from .file_drop import SourceFileDrop
from .import_messages import import_warning_messages, import_error_text
from .new_year_overlay import NewYearOverlay


class _LogoInput(QObject):
    def __init__(self, dialog):
        super().__init__(dialog)
        self.activated = False

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.Type.MouseButtonDblClick
                and event.button() == Qt.MouseButton.LeftButton):
            self.activated = True
            self.parent().accept()
            return True
        return super().eventFilter(watched, event)


class MainWindow(SessionActions, QMainWindow):
    """Qt main window that owns the shared project and application pages."""

    WORKSPACES = (VIEWER, STRUCTURES, POLES, RSM, RIETVELD)
    PROJECT_PANEL_WIDTH_KEY = "project_data/panel_width"

    def __init__(
        self,
        initial_paths: list[str] | None = None,
        *,
        store: ProjectStore | None = None,
        file_service: ProjectFileService | None = None,
        theme_controller=None,
    ) -> None:
        super().__init__()
        self._window_refresh_generation = 0
        self._screen_window_handle = None
        self._replaying_native_resize = False
        self._surface_refresh_timers = []
        for delay in (0, 80, 250):
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(delay)
            timer.timeout.connect(self._refresh_window_surface)
            self._surface_refresh_timers.append(timer)
        set_language(load_language())
        self.theme_controller = theme_controller or application_theme()
        settings = getattr(self.theme_controller, "settings", None)
        self.project = store or ProjectStore()
        self._saved_workspace_results = {}
        self.debug_features = DebugFeatures(settings, self)
        self.anomalous_setting = AnomalousScatteringSetting(
            settings, self)
        self.structure_preparation = StructurePreparation(self.project, self)
        self.structure_loading_dialog = LoadingStructureDialog(self)
        self.structure_preparation.busy_changed.connect(
            self.structure_loading_dialog.set_busy
        )
        self.structure_preparation.failed.connect(self._structure_preparation_failed)
        self.radiation_settings = self.project.instance(VIEWER).radiation
        self._last_workspaces = {}
        self.file_service = file_service or ProjectFileService(
            load_cif_document=load_cif_document,
            read_bruker_raw=read_bruker_raw,
            read_raw_scans=read_raw_scans,
            read_scan_file=read_scan_file,
        )
        self._drawer_visible = True
        self._project_path = None
        self._external_file_requests = deque()
        self._external_import_busy = False
        self._import_refresh = None
        self._closed = False
        self._external_import_timer = QTimer(self)
        self._external_import_timer.setSingleShot(True)
        self._external_import_timer.timeout.connect(self._import_external_files)
        self.comparison_dialog: ComparisonDialog | None = None

        self.resize(1280, 800)
        self.setMinimumSize(900, 600)
        self._build_central_widget()
        self._build_menu()
        self.project.subscribe(self._project_event)
        self.retranslate()
        self.source_file_drop = SourceFileDrop(self)
        self.theme_controller.changed.connect(self._sync_theme_actions)

        self.structure_preparation.prepare_project()

        if initial_paths:
            self.open_external_files(initial_paths, activate=False)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._bind_screen_change()
        self._normalise_managed_window_geometry()
        self._schedule_window_surface_refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "sections"):
            self._normalise_managed_window_geometry()
            self._schedule_window_surface_refresh()

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        if hasattr(self, "_window_refresh_generation"):
            self._schedule_window_surface_refresh()

    def nativeEvent(self, event_type, message):
        """Replay Windows client-size changes that Qt occasionally loses.

        With mixed-DPI monitors Windows can resize the native frame while the
        QWidget backing store keeps the previous normal-window rectangle.  A
        delayed replay of the real client size makes Qt reconcile the native
        frame and its QWidget hierarchy without recreating the window.
        """

        if (
            sys.platform == "win32"
            and not getattr(self, "_replaying_native_resize", False)
            and hasattr(self, "_window_refresh_generation")
        ):
            try:
                from ctypes import wintypes

                native_message = wintypes.MSG.from_address(int(message))
                if native_message.message in {
                    0x0005,  # WM_SIZE
                    0x0047,  # WM_WINDOWPOSCHANGED
                    0x007E,  # WM_DISPLAYCHANGE
                    0x02E0,  # WM_DPICHANGED
                }:
                    self._schedule_window_surface_refresh()
            except (ImportError, OSError, TypeError, ValueError):
                # The normal Qt event path remains available if a particular
                # Python/Windows runtime does not expose MSG as an address.
                pass
        return super().nativeEvent(event_type, message)

    def event(self, event) -> bool:
        result = super().event(event)
        event_type = event.type()
        refresh_types = {
            QEvent.Type.ScreenChangeInternal,
            QEvent.Type.WindowStateChange,
        }
        device_pixel_ratio_change = getattr(
            QEvent.Type,
            "DevicePixelRatioChange",
            None,
        )
        if device_pixel_ratio_change is not None:
            refresh_types.add(device_pixel_ratio_change)
        if event_type in refresh_types and hasattr(
            self,
            "_window_refresh_generation",
        ):
            self._bind_screen_change()
            self._schedule_window_surface_refresh()
        return result

    def _bind_screen_change(self) -> None:
        handle = self.windowHandle()
        if handle is None or handle is self._screen_window_handle:
            return
        previous = self._screen_window_handle
        if previous is not None:
            for signal_name in (
                "screenChanged",
                "widthChanged",
                "heightChanged",
                "xChanged",
                "yChanged",
            ):
                try:
                    getattr(previous, signal_name).disconnect(
                        self._window_geometry_changed
                    )
                except (AttributeError, RuntimeError, TypeError):
                    pass
        for signal_name in (
            "screenChanged",
            "widthChanged",
            "heightChanged",
            "xChanged",
            "yChanged",
        ):
            getattr(handle, signal_name).connect(self._window_geometry_changed)
        self._screen_window_handle = handle

    def _window_geometry_changed(self, *_args) -> None:
        self._schedule_window_surface_refresh()

    def _schedule_window_surface_refresh(self) -> None:
        """Repair stale backing-store geometry after Windows screen changes."""

        self._window_refresh_generation += 1
        for timer in self._surface_refresh_timers:
            timer.start()

    def _normalise_managed_window_geometry(self) -> None:
        """Place QMainWindow bands in local, never screen, coordinates."""

        central = self.centralWidget()
        if central is None:
            return

        window_rect = self.rect()
        menu = self.menuBar()
        menu_height = menu.sizeHint().height() if menu.isVisible() else 0

        menu_geometry = QRect(0, 0, window_rect.width(), menu_height)
        central_geometry = QRect(
            0,
            menu_height,
            window_rect.width(),
            max(0, window_rect.height() - menu_height),
        )
        if menu.geometry() != menu_geometry:
            menu.setGeometry(menu_geometry)
        if central.geometry() != central_geometry:
            central.setGeometry(central_geometry)

        central_layout = central.layout()
        if central_layout is not None:
            central_layout.invalidate()
            central_layout.setGeometry(central.rect())
            central_layout.activate()
        for child in central.findChildren(QWidget):
            child_layout = child.layout()
            if child_layout is not None:
                child_layout.invalidate()
                child_layout.activate()

    def _replay_windows_client_size(self) -> None:
        """Send Qt the current Win32 client size without changing window state."""

        if sys.platform != "win32" or self.isMinimized():
            return
        try:
            from ctypes import byref, windll
            from ctypes import wintypes

            rectangle = wintypes.RECT()
            window_id = int(self.winId())
            if not windll.user32.GetClientRect(
                wintypes.HWND(window_id),
                byref(rectangle),
            ):
                return
            width = max(0, rectangle.right - rectangle.left)
            height = max(0, rectangle.bottom - rectangle.top)
            if not width or not height or width > 0xFFFF or height > 0xFFFF:
                return
            size_state = 2 if self.isMaximized() else 0
            size_parameter = width | (height << 16)
            self._replaying_native_resize = True
            try:
                windll.user32.SendMessageW(
                    wintypes.HWND(window_id),
                    0x0005,  # WM_SIZE
                    size_state,
                    size_parameter,
                )
            finally:
                self._replaying_native_resize = False
        except (AttributeError, ImportError, OSError, TypeError, ValueError):
            return

    def _refresh_window_surface(self, generation: int | None = None) -> None:
        if generation is not None and generation != self._window_refresh_generation:
            return
        if not self.isVisible():
            return
        self._replay_windows_client_size()
        updates_enabled = self.updatesEnabled()
        if updates_enabled:
            self.setUpdatesEnabled(False)
        self._normalise_managed_window_geometry()
        central = self.centralWidget()
        if central is not None:
            central.updateGeometry()
        if updates_enabled:
            self.setUpdatesEnabled(True)
        if central is not None:
            central.update()
            for child in central.findChildren(QWidget):
                if child.isVisible():
                    child.update()
        self.update()
        self.repaint()
        handle = self.windowHandle()
        if handle is not None:
            handle.requestUpdate()

    def _build_central_widget(self, *, install=True):
        central = QWidget()
        body = QHBoxLayout(central)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        panel_settings = getattr(self.theme_controller, "settings", None)
        self.project_panel = ProjectPanel(
            self.project,
            self.current_workspace,
            settings=panel_settings,
        )
        self.project_panel.collapse_requested.connect(self.toggle_project_panel)
        self.project_panel.paths_requested.connect(self.import_paths)

        self.project_rail = QWidget()
        self.project_rail.setFixedWidth(44)
        rail_layout = QVBoxLayout(self.project_rail)
        rail_layout.setContentsMargins(5, 8, 5, 8)
        rail_layout.setSpacing(6)
        self.expand_button = QPushButton(">")
        self.expand_button.setFixedSize(34, 34)
        self.expand_button.clicked.connect(self.toggle_project_panel)
        self.add_button = QPushButton("+")
        self.add_button.setFixedSize(34, 34)
        self.add_button.clicked.connect(self.project_panel.open_files)
        rail_layout.addWidget(self.expand_button)
        rail_layout.addWidget(self.add_button)
        rail_layout.addStretch(1)
        self.project_rail.hide()
        body.addWidget(self.project_rail)

        self.sections = QTabWidget()
        self.pages = {
            uid: self._make_workspace_page(uid, defer_phase_jobs=not install)
            for uid in self.project.instances
        }
        for uid, page in self.pages.items():
            index = self.sections.addTab(page, "")
            self.sections.tabBar().setTabData(index, uid)
        self.sections.tabBar().setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sections.tabBar().customContextMenuRequested.connect(self._workspace_menu)
        self.sections.setMovable(True)
        self.sections.tabBar().tabMoved.connect(self._workspace_order_changed)
        self.sections.currentChanged.connect(self._workspace_changed)
        for workspace, page in self.pages.items():
            if isinstance(page, PreservedTab):
                continue
            page.radiation_selector.radiation_changed.connect(
                lambda source=workspace: self._sync_radiation_pages(source))
        self.project_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.project_splitter.setChildrenCollapsible(False)
        self.project_splitter.addWidget(self.project_panel)
        self.project_splitter.addWidget(self.sections)
        self.project_splitter.setStretchFactor(0, 0)
        self.project_splitter.setStretchFactor(1, 1)
        self._project_panel_width = self._saved_project_panel_width()
        self.project_splitter.setSizes([self._project_panel_width, 1000])
        self.project_splitter.splitterMoved.connect(
            self._project_splitter_moved
        )
        body.addWidget(self.project_splitter, 1)

        NewYearOverlay(central)
        if install:
            self.setCentralWidget(central)
        return central

    def _build_menu(self) -> None:
        self.menuBar().clear()

        file_menu = self.menuBar().addMenu(tr("text.file"))
        open_action = QAction(tr("text.open_measurements"), self)
        open_action.triggered.connect(self.project_panel.open_files)
        file_menu.addAction(open_action)
        cif_action = QAction(tr("text.add_cif"), self)
        cif_action.triggered.connect(self.project_panel.open_cif)
        file_menu.addAction(cif_action)
        phase_action = QAction(tr("text.new_cell_phase"), self)
        phase_action.triggered.connect(self.project_panel.new_cell_phase)
        file_menu.addAction(phase_action)
        file_menu.addSeparator()
        self.add_example_actions(file_menu)
        file_menu.addSeparator()
        self.add_session_actions(file_menu)
        if any(saved_records(self.project)):
            file_menu.addAction(tr("session.saved_records"),
                                lambda: SavedRecordsDialog(self.project, self).exec())
        file_menu.addSeparator()
        exit_action = QAction(tr("text.exit"), self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        edit_menu = self.menuBar().addMenu(tr("text.edit"))
        self.reference_peaks_action = QAction(tr("text.reference_peaks_for_correction"), self)
        self.reference_peaks_action.triggered.connect(self.open_reference_peaks)
        edit_menu.addAction(self.reference_peaks_action)
        theme_menu = edit_menu.addMenu(tr("qt.application_theme"))
        self.theme_actions = {}
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        for mode, key in THEME_KEYS.items():
            action = QAction(tr(key), self)
            action.setCheckable(True)
            action.setChecked(mode == self.theme_controller.mode)
            action.triggered.connect(lambda checked=False, mode=mode: self.change_theme(mode))
            self._theme_group.addAction(action)
            theme_menu.addAction(action)
            self.theme_actions[mode] = action
        language_menu = edit_menu.addMenu(tr("text.language"))
        language_group = QActionGroup(self)
        language_group.setExclusive(True)
        for code, label in LANGUAGES.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(code == get_language())
            action.triggered.connect(
                lambda checked=False, language=code: self.change_language(language)
            )
            language_group.addAction(action)
            language_menu.addAction(action)
        self._language_group = language_group

        atom_menu = edit_menu.addMenu(tr("text.atom_colours"))
        atom_group = QActionGroup(self)
        atom_group.setExclusive(True)
        for code, label in (
            ("jmol", "Jmol"),
            ("cpk", "CPK"),
            ("molcas_gv", "MOLCAS GV"),
        ):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(code == atom_palette())
            action.triggered.connect(
                lambda checked=False, value=code: self.change_atom_palette(value)
            )
            atom_group.addAction(action)
            atom_menu.addAction(action)
        atom_menu.addSeparator()
        import_colours = QAction(tr("text.import_custom_colours"), self)
        import_colours.triggered.connect(self.import_atom_colours)
        atom_menu.addAction(import_colours)
        export_colours = QAction(tr("text.export_custom_colours"), self)
        export_colours.triggered.connect(self.export_atom_colours)
        atom_menu.addAction(export_colours)
        reset_colours = QAction(tr("text.reset_custom_colours"), self)
        reset_colours.triggered.connect(self.reset_atom_colours)
        atom_menu.addAction(reset_colours)
        self._atom_group = atom_group

        section_menu = self.menuBar().addMenu(tr("text.section"))
        for kind, key in zip(self.WORKSPACES,
            ("text.viewer", "text.structures", "text.pole_figures", "qt.rsm_maps", "text.rietveld")
        ):
            action = QAction(tr(key), self)
            action.triggered.connect(
                lambda checked=False, target=kind: self._activate_workspace(self._target_workspace(target))
            )
            section_menu.addAction(action)

        help_menu = self.menuBar().addMenu(tr("text.help"))
        about_action = QAction(tr("text.about"), self)
        about_action.triggered.connect(self.about)
        help_menu.addAction(about_action)

    def current_workspace(self) -> str:
        index = self.sections.currentIndex() if hasattr(self, "sections") else 0
        uid = self.sections.tabBar().tabData(index) if hasattr(self, 'sections') and index >= 0 else None
        return uid if uid in self.project.instances else next(iter(self.project.instances))

    def _target_workspace(self, kind):
        current = self.current_workspace()
        if self.project.instance(current).kind == kind:
            return current
        previous = self._last_workspaces.get(kind)
        return previous if previous in self.pages else self.project.instance(kind).uid

    def _activate_workspace(self, uid):
        self.sections.setCurrentWidget(self.pages[uid])

    def _workspace_menu(self, position):
        index = self.sections.tabBar().tabAt(position)
        if index < 0:
            return
        uid = self.sections.tabBar().tabData(index)
        if self.project.instance(uid).opaque is not None:
            return
        menu = QMenu(self)
        menu.addAction(tr('workspace.duplicate'), lambda: self.create_workspace(uid, duplicate=True))
        menu.addAction(tr('workspace.new'), lambda: self.create_workspace(uid))
        menu.addSeparator()
        close = menu.addAction(tr('workspace.close'), lambda: self.close_workspace(uid))
        close.setEnabled(self.project.can_close_instance(uid))
        if not close.isEnabled():
            close.setToolTip(tr('workspace.close_last'))
        menu.setToolTipsVisible(True)
        menu.exec(self.sections.tabBar().mapToGlobal(position))
        menu.deleteLater()

    def open_refinement(self, viewer, item, phases):
        target = self._target_workspace(RIETVELD)
        tab = self.project.instance(target)
        if tab.assigned or tab.session_fields.get("results"):
            target = self.create_workspace(target)
            if target is None:
                return
        self.pages[target].receive(viewer, item, phases)
        self._activate_workspace(target)
        self.project_panel.refresh()

    def create_workspace(self, source, *, duplicate=False):
        if len(self.project.instances) >= 256:
            QMessageBox.warning(self, 'XRD Combine', tr('workspace.limit'))
            return None
        instance = self.project.create_instance(source, duplicate=duplicate)
        try:
            page = self._make_workspace_page(instance.uid)
        except Exception:
            self.project.instances.pop(instance.uid)
            raise
        self.pages[instance.uid] = page
        index = list(self.project.instances).index(instance.uid)
        self.sections.insertTab(index, page, '')
        self.sections.tabBar().setTabData(index, instance.uid)
        self._update_workspace_titles()
        self._activate_workspace(instance.uid)
        return instance.uid

    def close_workspace(self, uid):
        if uid not in self.project.instances or not self.project.can_close_instance(uid):
            return False
        signature = self._workspace_results_signature(uid)
        if (signature is not None and signature != self._saved_workspace_results.get(uid)
                and not self._confirm_close_workspace(uid)):
            return False
        page = self.pages[uid]
        index = self.sections.indexOf(page)
        kind = self.project.instance(uid).kind
        blocked = self.sections.blockSignals(True)
        self.sections.removeTab(index)
        self._retire_workspace_page(page, kind)
        self.project.close_instance(uid)
        self.pages.pop(uid)
        self._saved_workspace_results.pop(uid, None)
        if self._last_workspaces.get(kind) == uid:
            self._last_workspaces.pop(kind)
        self.sections.setCurrentWidget(self.pages[self.project.active_instance])
        self.sections.blockSignals(blocked)
        self._update_workspace_titles()
        self._workspace_changed(self.sections.currentIndex())
        return True

    def _confirm_close_workspace(self, uid):
        title = self.sections.tabText(self.sections.indexOf(self.pages[uid]))
        dialog = QMessageBox(self)
        dialog.setWindowTitle(tr('workspace.close'))
        dialog.setText(tr('workspace.close_unsaved', title=title))
        close = dialog.addButton(tr('workspace.close'), QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton(tr('text.cancel'), QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        return dialog.clickedButton() is close

    def _workspace_order_changed(self, *_args):
        order = [self.sections.tabBar().tabData(index) for index in range(self.sections.count())]
        self.project.instances = type(self.project.instances)((uid, self.project.instances[uid]) for uid in order)
        self._update_workspace_titles()

    def _update_workspace_titles(self):
        counts = {}
        for index in range(self.sections.count()):
            uid = self.sections.tabBar().tabData(index)
            kind = self.project.instance(uid).kind
            counts[kind] = counts.get(kind, 0) + 1
            title = tr(self.pages[uid].title_key)
            self.sections.setTabText(index, title if counts[kind] == 1 else f'{title} {counts[kind]}')

    def _saved_project_panel_width(self) -> int:
        settings = getattr(self.theme_controller, "settings", None)
        saved = settings.value(self.PROJECT_PANEL_WIDTH_KEY, 330) if settings else 330
        try:
            return max(220, min(900, int(saved)))
        except (TypeError, ValueError):
            return 330

    def _project_splitter_moved(self, *_args) -> None:
        if not self._drawer_visible:
            return
        sizes = self.project_splitter.sizes()
        if not sizes or sizes[0] < self.project_panel.minimumWidth():
            return
        self._project_panel_width = int(sizes[0])
        settings = getattr(self.theme_controller, "settings", None)
        if settings is not None:
            settings.setValue(
                self.PROJECT_PANEL_WIDTH_KEY,
                self._project_panel_width,
            )

    def toggle_project_panel(self) -> None:
        if self._drawer_visible:
            sizes = self.project_splitter.sizes()
            if sizes and sizes[0] >= self.project_panel.minimumWidth():
                self._project_panel_width = int(sizes[0])
        self._drawer_visible = not self._drawer_visible
        self.project_panel.setVisible(self._drawer_visible)
        self.project_rail.setVisible(not self._drawer_visible)
        if self._drawer_visible:
            total = max(sum(self.project_splitter.sizes()), self.width() - 44)
            self.project_splitter.setSizes(
                [self._project_panel_width, max(1, total - self._project_panel_width)]
            )

    def change_language(self, language: str) -> None:
        set_language(language, persist=True)
        self.retranslate()

    def change_theme(self, mode: str) -> None:
        try:
            self.theme_controller.set_mode(mode)
        except OSError:
            QMessageBox.warning(self, tr("qt.application_theme"), tr("qt.theme_save_error"))
            self._sync_theme_actions()

    def _sync_theme_actions(self, _mode=None) -> None:
        for mode, action in self.theme_actions.items():
            action.setChecked(mode == self.theme_controller.mode)

    def open_debug(self) -> None:
        dialog = DebugDialog(self,
                             weighted_blended_oit_when_rotate=self.debug_features.weighted_blended_oit_when_rotate,
                             weighted_blended_oit=self.debug_features.weighted_blended_oit,
                             timings=self.debug_features.timings)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.debug_features.timings.enabled = dialog.timing_check.isChecked()
            try:
                self.debug_features.set_render_policy(**dialog.selected_render_policy())
            except OSError as error:
                QMessageBox.warning(self, tr("qt.debug"), str(error))

    def open_reference_peaks(self) -> None:
        ReferencePeaksDialog(self).exec()

    def _refresh_atom_styles(self) -> None:
        for uid, page in self.pages.items():
            if self.project.instance(uid).kind in (STRUCTURES, POLES):
                page.refresh_atom_styles()

    def change_atom_palette(self, value: str) -> None:
        try:
            set_atom_palette(value)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("text.atom_colours"), str(error))
            return
        self._refresh_atom_styles()

    def import_atom_colours(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self,
            tr("text.import_custom_colours"),
            "",
            "Text files (*.txt *.dat *.ini);;" + tr("text.all_files") + " (*)",
        )
        if not path:
            return
        try:
            colours = import_custom_colours(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("text.atom_colours"), str(error))
            return
        self._refresh_atom_styles()
        QMessageBox.information(
            self,
            tr("text.atom_colours"),
            tr("qt.atom_colours_imported", count=len(colours)),
        )

    def export_atom_colours(self) -> None:
        if not custom_colours():
            QMessageBox.information(
                self,
                tr("text.atom_colours"),
                tr("qt.no_custom_atom_colours"),
            )
            return
        path, _selected = QFileDialog.getSaveFileName(
            self,
            tr("text.export_custom_colours"),
            "xrd_combine_atom_colours.txt",
            "Text files (*.txt);;" + tr("text.all_files") + " (*)",
        )
        if not path:
            return
        try:
            export_custom_colours(path)
        except OSError as error:
            QMessageBox.warning(self, tr("text.save_error"), str(error))

    def reset_atom_colours(self) -> None:
        try:
            reset_custom_colours()
        except OSError as error:
            QMessageBox.warning(self, tr("text.atom_colours"), str(error))
            return
        self._refresh_atom_styles()

    def retranslate(self) -> None:
        self.setWindowTitle(f"XRD Combine — {APP_VERSION}")
        self.structure_loading_dialog.retranslate()
        self._build_menu()
        self.project_panel.retranslate()
        for page in self.pages.values():
            page.retranslate()
        self._update_workspace_titles()
        if self.comparison_dialog is not None:
            self.comparison_dialog.setWindowTitle(tr("text.substrate_comparison"))
            self.comparison_dialog.page.retranslate()

    def _workspace_changed(self, _index: int) -> None:
        uid = self.current_workspace()
        instance = self.project.instance(uid)
        self.project.active_instance = uid
        self._last_workspaces[instance.kind] = uid
        self.radiation_settings = instance.radiation
        self.project_panel.refresh()
        self.pages[uid].refresh_documents()
        if getattr(self, 'session_actions', None):
            self.session_actions['reset_tab'].setEnabled(instance.opaque is None)

    def _make_workspace_page(self, workspace, *, defer_phase_jobs=False):
        context = self.project.context(workspace)
        if context.instance.opaque is not None:
            return PreservedTab(context.instance.opaque)
        radiation = context.instance.radiation
        import_paths = lambda paths: self.import_paths(paths, workspace=workspace)
        factories = {
            VIEWER: lambda: ViewerPage(
                context,
                radiation,
                on_open_comparison=self.open_comparison,
                on_open_reflection_table=self.open_reflection_table,
                on_open_structure=self.open_structure,
                on_open_poles=self.open_calculated_poles,
                on_import_paths=import_paths,
                debug_features=self.debug_features,
                defer_phase_jobs=defer_phase_jobs,
                anomalous_setting=self.anomalous_setting,
            ),
            STRUCTURES: lambda: StructuresPage(
                context,
                radiation,
                on_import_paths=import_paths,
                scene_preparer=self.structure_preparation,
                anomalous_setting=self.anomalous_setting,
            ),
            POLES: lambda: PolesPage(
                context,
                radiation,
                self.file_service,
                scene_preparer=self.structure_preparation,
                anomalous_setting=self.anomalous_setting,
            ),
            RIETVELD: lambda: RietveldPage(context, radiation),
            RSM: lambda: RSMPage(
                context,
                radiation,
                self.file_service,
            ),
        }
        from .structure_canvas_state import StatefulCrystalCanvas
        page = factories[context.instance.kind]()
        for canvas in page.findChildren(StatefulCrystalCanvas):
            canvas.set_render_policy(self.debug_features)
        return page

    def _sync_radiation_pages(self, source):
        # Each page handles its own selector; no other instance is changed.
        if source == self.current_workspace():
            self.radiation_settings = self.project.instance(source).radiation

    def _sync_viewer_radiation(self) -> None:
        viewer = self.pages[self._target_workspace(VIEWER)]
        viewer.radiation_selector.sync_from_settings()
        viewer._radiation_changed()

    def open_external_files(self, paths, *, activate=True):
        """Queue source files from drops or subsequent OS launches on the UI thread."""
        if self._closed:
            return
        if activate:
            if self.isMinimized():
                self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
            self.show()
            self.raise_()
            self.activateWindow()
            modal = QApplication.activeModalWidget()
            if modal is not None:
                modal.raise_()
                modal.activateWindow()
        if paths:
            # Capture the destination now; changing tabs while a dialog is open
            # must not redirect a pending file request to another workspace.
            self._external_file_requests.append((list(paths), self.current_workspace()))
            if not self._external_import_busy:
                self._external_import_timer.start(0)

    def _import_external_files(self):
        if self._closed or not self._external_file_requests or self._external_import_busy:
            return
        if QApplication.activeModalWidget() is not None:
            self._external_import_timer.start(250)
            return
        paths, workspace = self._external_file_requests.popleft()
        self._external_import_busy = True
        try:
            if workspace in self.project.instances:
                self.import_paths(paths, workspace=workspace)
        finally:
            self._external_import_busy = False
            if self._external_file_requests:
                self._external_import_timer.start(0)

    def import_paths(self, paths, *, workspace=None) -> list:
        workspace = workspace or self.current_workspace()
        kind = self.project.instance(workspace).kind
        loaded = []
        errors: list[str] = []
        instance = self.project.instance(workspace)
        before = set(instance.assigned)
        pd_warnings = []
        with self._batch_import_refresh():
            for value in paths:
                try:
                    if Path(value).suffix.lower() not in SUPPORTED_SUFFIXES:
                        raise ValueError(tr("qt.source_files_only"))
                    documents = self.file_service.load_path(self.project, value)
                    for document in documents:
                        loaded.append(document)
                        parent = self.project.documents.get(document.parent_uid)
                        parent_grid = (document.kind == SCAN and parent is not None
                            and self.project.is_assigned(parent.uid, workspace)
                            and ((kind == POLES and parent.kind == POLE_DATA)
                                 or (kind == RSM and parent.kind == RSM_DATA)))
                        if not parent_grid and self.project.can_assign(document.uid, workspace):
                            self.project.assign(document.uid, workspace, True, additive=kind == RIETVELD)
                except Exception as exc:
                    errors.append(f"{Path(value).name}: {import_error_text(exc)}")
            from ..services.pdcif import initialize_series, phase_selection, select_radiation
            newly_assigned = instance.assigned - before
            scans = [doc.payload for doc in loaded if doc.kind == SCAN and doc.uid in newly_assigned]
            if kind == RIETVELD:
                initialize_series(instance.state, self.project.documents, newly_assigned)
                if len(scans) == 1 and not instance.state.patterns:
                    phases = [self.project.documents[k] for k in instance.state.phase_uids]
                    keep = {p.uid for p in phase_selection(scans[0], phases)}
                    for phase in phases:
                        if phase.uid in newly_assigned and phase.uid not in keep:
                            self.project.assign(phase.uid, workspace, False)
            if kind in (VIEWER, RIETVELD) and any("pdcif" in s.metadata for s in scans):
                if select_radiation(scans, instance.radiation, empty=not before):
                    pd_warnings.append(localised(
                        "pdCIF wavelengths or weights differ or are ambiguous. Check the tab radiation.",
                        "Longueurs d’onde ou poids pdCIF ambigus ou différents. Vérifiez le rayonnement.",
                        "Длины волн или их веса в pdCIF различаются либо заданы неоднозначно. Проверьте излучение вкладки."))
                elif not before:
                    self.pages[workspace].radiation_selector.sync_from_settings()
        warnings = pd_warnings + import_warning_messages(loaded)
        if errors or warnings:
            QMessageBox.warning(
                self,
                tr("qt.some_files_failed") if errors else localised('Import warning', 'Avertissement d’import', 'Предупреждение при импорте'),
                "\n\n".join((errors + warnings)[:12]),
            )
        return loaded

    @contextmanager
    def _batch_import_refresh(self):
        # Let the store and its other listeners process each document. Launch
        # reflection jobs only when the complete phase list is available.
        if self._import_refresh is not None:
            yield
            return
        pending = self._import_refresh = set()
        try:
            yield
        finally:
            self._import_refresh = None
            for uid, page in list(self.pages.items()):
                if uid in pending:
                    page.refresh_documents()

    def _project_event(self, _event, _document, _workspace) -> None:
        for uid, page in self.pages.items():
            if _workspace is None or uid == _workspace:
                if self._import_refresh is not None:
                    self._import_refresh.add(uid)
                else:
                    page.refresh_documents()

    def _structure_preparation_failed(self, document, error) -> None:
        QMessageBox.warning(
            self, tr("text.could_not_open_cif"),
            f"{Path(document.source).name}: {error}",
        )

    def _comparison_documents(self):
        return [
            document
            for document in self.project.assigned_documents(self._target_workspace(VIEWER), kind=SCAN)
            if is_two_theta(document.payload.axis_name)
        ]

    def open_comparison(self) -> None:
        """Open the one application-modal substrate-comparison window."""

        if self.comparison_dialog is not None:
            self.comparison_dialog.show()
            self.comparison_dialog.raise_()
            self.comparison_dialog.activateWindow()
            return
        documents = self._comparison_documents()
        if not documents:
            QMessageBox.information(
                self,
                localised("Comparison", "Comparaison", "Сравнение"),
                localised(
                    "Assign at least one 2θ measurement to Viewer first.",
                    "Affectez d’abord au moins une mesure 2θ à la section Visualisation.",
                    "Сначала подключите к разделу «Просмотр» хотя бы одно измерение 2θ.",
                ),
            )
            return
        dialog = ComparisonDialog(
            [document.payload for document in documents],
            self,
            on_send_viewer=self.send_to_viewer,
            on_send_correction=self.send_to_correction,
        )
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.finished.connect(self._comparison_closed)
        self.comparison_dialog = dialog
        dialog.open()

    def _comparison_closed(self, _result: int = 0) -> None:
        self.comparison_dialog = None

    def _document_for_scan(self, scan: Scan1D):
        document = next(
            (
                current
                for current in self.project.documents.values()
                if current.kind == SCAN and current.payload is scan
            ),
            None,
        )
        if document is None:
            document = self.project.add_scan(clone_scan(scan), derived=True)
        return document

    def send_to_viewer(self, scan: Scan1D) -> None:
        document = self._document_for_scan(scan)
        target = self._target_workspace(VIEWER)
        self.project.assign(document.uid, target, True)
        self._activate_workspace(target)
        viewer = self.pages[target]
        viewer.refresh_documents()
        viewer.select_uid(document.uid)

    def send_to_correction(self, scan: Scan1D) -> None:
        document = self._document_for_scan(scan)
        target = self._target_workspace(VIEWER)
        self.project.assign(document.uid, target, True)
        self._activate_workspace(target)
        viewer = self.pages[target]
        viewer.refresh_documents()
        viewer.select_uid(document.uid, open_processing=True)

    def open_reflection_table(self, uid: str) -> None:
        document = self.project.documents.get(uid)
        if document is None or document.kind not in {CIF, CELL_PHASE}:
            return
        target = self._target_workspace(STRUCTURES)
        self.project.assign(uid, target, True)
        self._activate_workspace(target)
        structures = self.pages[target]
        structures.refresh_documents()
        structures.select_reflection_table()

    def open_structure(self, uid: str) -> None:
        document = self.project.documents.get(uid)
        if document is None or document.kind not in {CIF, CELL_PHASE}:
            return
        target = self._target_workspace(STRUCTURES)
        self.project.assign(uid, target, True)
        self._activate_workspace(target)
        self.pages[target].refresh_documents()
        self.pages[target].tabs.setCurrentIndex(0)

    def open_calculated_poles(self, uid: str) -> None:
        document = self.project.documents.get(uid)
        if document is None or document.kind not in {CIF, CELL_PHASE}:
            return
        target = self._target_workspace(POLES)
        self._activate_workspace(target)
        self.pages[target].open_cif(uid)

    def about(self) -> None:
        message = QMessageBox(self)
        message.setWindowTitle("XRD Combine")
        logo_path = resource_path("xrd_combine.png")
        logo_loaded = False
        if logo_path is not None:
            logo = QPixmap(str(logo_path))
            if not logo.isNull():
                message.setIconPixmap(
                    logo.scaled(
                        128,
                        128,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                logo_loaded = True
        if not logo_loaded:
            message.setIcon(QMessageBox.Icon.Information)
        message.setText(f"XRD Combine {APP_VERSION}")
        message.setInformativeText(
            "Mikhail Mirushchenko\nmiruschenko98@gmail.com"
        )
        notices = Path(__file__).resolve().parents[2] / "THIRD_PARTY_NOTICES.txt"
        try:
            message.setDetailedText(notices.read_text(encoding="utf-8"))
        except OSError:
            pass
        message.setStandardButtons(QMessageBox.StandardButton.Ok)
        debug_button = message.addButton(
            tr("qt.debug"),
            QMessageBox.ButtonRole.ActionRole,
        )
        logo_input = None
        if logo_loaded:
            for label in message.findChildren(QLabel):
                if isinstance(label, QLabel) and not label.pixmap().isNull():
                    logo_input = _LogoInput(message)
                    label.installEventFilter(logo_input)
                    break
        message.exec()
        if logo_input is not None and logo_input.activated:
            from .WolfCat import open_wolfcat

            open_wolfcat(self)
        elif message.clickedButton() is debug_button:
            self.open_debug()
        message.deleteLater()

    def _needs_close_confirmation(self) -> bool:
        app = QApplication.instance()
        return bool(self.isVisible() and app is not None
                    and app.platformName() != "offscreen")

    def _confirm_exit(self) -> bool:
        dialog = QMessageBox(self)
        dialog.setWindowTitle(localised(
            "Close XRD Combine", "Fermer XRD Combine", "Закрыть XRD Combine"))
        dialog.setText(localised(
            "Close the application?", "Fermer l’application ?", "Закрыть программу?"))
        exit_button = dialog.addButton(
            tr("text.exit"), QMessageBox.ButtonRole.AcceptRole)
        cancel_button = dialog.addButton(
            tr("text.cancel"), QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        return dialog.clickedButton() is exit_button

    def closeEvent(self, event) -> None:
        if self._needs_close_confirmation() and not self._confirm_exit():
            event.ignore()
            return
        if self.comparison_dialog is not None:
            self.comparison_dialog.close()
            self.comparison_dialog = None
        auxiliary = getattr(self, "_wc_window", None)
        if auxiliary is not None:
            auxiliary.close()
        self.structure_preparation.close()
        for uid, page in self.pages.items():
            if self.project.instance(uid).kind == RIETVELD:
                page.shutdown()
            if self.project.instance(uid).kind == VIEWER:
                page.close_indexing()
                page.close_phase_calculations()
        self.project.unsubscribe(self._project_event)
        self._closed = True
        self._external_import_timer.stop()
        self._external_file_requests.clear()
        self.source_file_drop.close()
        super().closeEvent(event)


__all__ = ["MainWindow"]
