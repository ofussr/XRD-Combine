"""PySide6 viewer for one-dimensional measurements and calculated phases."""

from __future__ import annotations

from .anomalous_scattering import AnomalousScatteringSetting
from dataclasses import replace
import weakref
from typing import Callable
from PySide6.QtCore import QEvent, QThreadPool
from PySide6.QtWidgets import QWidget
from ..models.diffraction import ReflectionRow
from ..models.project import VIEWER
from ..models.radiation import RadiationSettings
from ..services.timings import TimingRecorder
from .peak_table import PeakTableDialog
from .viewer.common import PendingPeakFit, _FullPeakReview
from .viewer.dialogs import PeakTargetDialog, SubstrateCorrectionDialog  # noqa: F401
from .viewer.workers import _RunningAnalysis
from .viewer.ui_build import ViewerUiMixin
from .viewer.documents import ViewerDocumentsMixin
from .viewer.processing import ViewerProcessingMixin
from .viewer.peaks import ViewerPeaksMixin
from .viewer.analysis import ViewerAnalysisMixin
from .viewer.background import ViewerBackgroundMixin
from .viewer.phases import ViewerPhasesMixin
from .viewer.plotting import ViewerPlottingMixin
from .viewer.smoothing import ViewerSmoothingMixin

# Names historically imported from this module.
from .collapsible import CollapsibleSection  # noqa: F401
from .viewer.common import DocumentTree, _reference_peak_path  # noqa: F401


class ViewerPage(
    ViewerUiMixin,
    ViewerDocumentsMixin,
    ViewerProcessingMixin,
    ViewerPeaksMixin,
    ViewerAnalysisMixin,
    ViewerBackgroundMixin,
    ViewerPhasesMixin,
    ViewerPlottingMixin,
    ViewerSmoothingMixin,
    QWidget,
):
    """Experimental-scan viewer backed by the GUI-independent ViewerState."""

    title_key = "text.viewer"

    def __init__(
        self,
        store,
        radiation_settings: RadiationSettings,
        parent=None,
        *,
        on_open_comparison=None,
        on_open_reflection_table=None,
        on_open_structure=None,
        on_open_poles=None,
        on_import_paths=None,
        debug_features=None,
        anomalous_setting=None,
        defer_phase_jobs=False,
    ) -> None:
        super().__init__(parent)
        self.anomalous_setting = (anomalous_setting if anomalous_setting is not None
                                  else AnomalousScatteringSetting(parent=self))
        self.workspace = VIEWER
        self.store = store
        self.radiation_settings = radiation_settings
        self.on_open_comparison = on_open_comparison
        self.on_open_reflection_table = on_open_reflection_table
        self.on_open_structure = on_open_structure
        self.on_open_poles = on_open_poles
        self.on_import_paths = on_import_paths
        self.debug_features = debug_features
        self._timings = debug_features.timings if debug_features is not None else TimingRecorder()
        self._indexing_dialogs = {}
        self._phase_assignment_dialogs = {}
        self._cell_refinement_dialogs = {}
        self.plot_renderer = "pyqtgraph"
        self.pyqtgraph_plot = None
        self.viewer_state = self.store.viewer
        self.items = self.viewer_state.items

        self._refreshing_tree = False
        self._refreshing_axis = False
        self._refreshing_lines = False
        self._syncing_scrollbars = False
        self._drawing = False
        self._has_drawn_data = False
        self._selected_point: tuple[str, str, object] | None = None
        self._row_cache: dict[str, tuple[tuple, list[ReflectionRow]]] = {}
        self._pending_row_jobs: set[tuple[str, tuple]] = set()
        self._pending_row_events = {}
        self._deferred_phase_jobs = [] if defer_phase_jobs else None
        self._desired_row_keys = {}
        self._phase_row_errors = {}
        self._phase_row_error = ""
        self._phase_thread_pool = QThreadPool(self)
        self._phase_thread_pool.setMaxThreadCount(1)
        # Peak/background refinements: one at a time per Viewer, never on the GUI thread.
        self._analysis_thread_pool = QThreadPool(self)
        self._analysis_thread_pool.setMaxThreadCount(1)
        self._analysis_jobs: dict[str, _RunningAnalysis] = {}
        self._analysis_token = 0
        self._factors = None
        self._syncing_x_limits = False
        self._syncing_processing = False
        self._processing_x_limit = 1.0
        self._processing_y_limit = 1.0
        self._fit_uid: str | None = None
        self._fit_callback: Callable[[float, float], None] | None = None
        self._peak_search_active = False
        self._manual_peak_active = False
        # Number of the peak being redrawn explicitly; None: a drawn peak is added.
        self._redraw_number: int | None = None
        self._pending_peak_fit: PendingPeakFit | None = None
        self._full_peak_review: _FullPeakReview | None = None
        self.analysis = self.store.analysis
        self._scan_payloads: dict[str, object] = {}
        self._phase_payloads: dict[str, object] = {}
        self._restoring_state = True
        self._peak_table_dialog: PeakTableDialog | None = None
        self._peak_table_dialogs: dict[str, PeakTableDialog] = {}
        self._background_selection_uid: str | None = None
        self._background_selection_kind = "excluded"
        self._step_preview: tuple[str, tuple[float, ...]] | None = None
        self._substrate_dialog: SubstrateCorrectionDialog | None = None

        self._build_ui()
        self._connect_plot_events()
        self.retranslate()
        self.refresh_documents()
        for edit, value in zip((self.x_min_edit, self.x_max_edit, self.y_min_edit, self.y_max_edit),
                               self.viewer_state.plot.manual_limits):
            edit.setText('' if value is None else format(value, '.10g'))
        viewport = self.viewer_state.plot.viewport
        phase_viewport = self.viewer_state.plot.phase_viewport
        if viewport is not None:
            self._set_limits(viewport.x, viewport.y)
        if phase_viewport is not None and self._phase_plot_visible() and not self.viewer_state.plot.axes_linked:
            self.pyqtgraph_plot.set_phase_range(phase_viewport.x, phase_viewport.y)
        self._restoring_state = False
        self._record_viewport()
        # The project outlives its widgets. The model must not keep this page alive.
        page_ref = weakref.ref(self)

        def analysis_changed(uids):
            page = page_ref()
            if page is not None:
                page._analysis_changed(uids)

        self._analysis_listener = analysis_changed
        self.analysis.subscribe(analysis_changed)
        analysis = self.analysis
        self.destroyed.connect(lambda _object: analysis.unsubscribe(analysis_changed))

    def _column_resized(self, *_args):
        self.viewer_state.column_widths = tuple(self.documents.columnWidth(i) for i in range(4))

    @property
    def _axes_linked(self) -> bool:
        return self.viewer_state.plot.axes_linked

    def _profile_fwhm_changed(self, value: float) -> None:
        self.viewer_state.plot.profile_fwhm = value
        self._draw(preserve_view=True)

    def _result_mode_changed(self, replace: bool) -> None:
        self.viewer_state.result_mode = "replace" if replace else "add"

    def _analysis_changed(self, uids: frozenset[str]) -> None:
        if not (uids & (self.items.keys() | self.store.assignments[VIEWER]
                         | self._scan_payloads.keys() | self._phase_payloads.keys())):
            return
        if self._full_peak_review is not None and self._full_peak_review.uid in uids:
            self._close_full_peak_review()
        if self._pending_peak_fit is not None and self._pending_peak_fit.uid in uids:
            self._discard_peak_preview()
        documents_changed = (self._scan_payloads.keys() | self._phase_payloads.keys()) != self.items.keys()
        for uid, item in self.items.items():
            document = self.store.documents.get(uid)
            if document is None:
                documents_changed = True
            elif item.scan is not None:
                documents_changed |= self._scan_payloads.get(uid) is not document.payload
            else:
                documents_changed |= self._phase_payloads.get(uid) is not document.payload
        if documents_changed:
            self.refresh_documents(draw=False)
        else:
            self._refresh_peak_table()
            self._update_buttons()
        self._update_background_controls()
        self._draw(preserve_view=True)

    def eventFilter(self, watched, event):
        if watched is self.plot_stack and event.type() == QEvent.Type.Resize:
            self._position_peak_preview_bar()
        return super().eventFilter(watched, event)

    def hideEvent(self, event) -> None:
        self._close_full_peak_review()
        self._close_smoothing_window()
        super().hideEvent(event)
