"""One independent whole-pattern workspace per measurement or ordered series."""
from copy import deepcopy
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..localization import localised as tr3
from ..models.project import CIF, RIETVELD
from .powder_dialog import PowderDialog, _fields
from .radiation import RadiationSelector


class RietveldPage(QWidget):
    workspace = RIETVELD
    title_key = "text.rietveld"

    def __init__(self, store, radiation):
        super().__init__()
        self.store = store
        self.state = store.instance.state
        self.radiation_settings = radiation
        self.radiation_selector = RadiationSelector(radiation)
        self.radiation_selector.radiation_changed.connect(self.refresh_documents)
        self.editor = self.series = self._key = None
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(8, 6, 8, 6)
        top = QHBoxLayout()
        self.body.addLayout(top)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        top.addWidget(self.title, 3)
        top.addWidget(self.radiation_selector, 2)
        self.empty = QLabel()
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.body.addWidget(self.empty, 1)
        self.retranslate()

    def receive(self, viewer, item, phases):
        """Called only on an empty tab. Preserve working scans and source coordinates."""
        dst = self.store.instance
        src = viewer.store.instance
        if callable(src):
            src = src(viewer.workspace)
        state = self.state
        scans = item if isinstance(item, (list, tuple)) else [item]
        from ..services.pdcif import initialize_series, phase_selection
        if len(scans) == 1:
            selected = phase_selection(scans[0].scan, [self.store.documents[p.uid] for p in phases])
            phases = [p for p in phases if p.uid in {d.uid for d in selected}]
        for doc in [*scans, *phases]:
            dst.assigned.add(doc.uid)
            if doc.uid in src.overrides:
                dst.overrides[doc.uid] = deepcopy(src.overrides[doc.uid])
        for phase in phases:
            state.sync_document(self.store.documents[phase.uid])
        for scan in scans:
            state.add_scan(scan.uid)
            row = state.patterns[-1] if state.patterns else state
            row.x_scale, row.x_shift = scan.x_scale, scan.x_shift
            axis = scan.scan.axis_name
            row.background = deepcopy(viewer.analysis.background_for(scan.uid, axis))
            row.peaks = [(float(p.source_center), float(p.source_fwhm))
                         for p in viewer.analysis.peaks_for(scan.uid, axis)
                         if p.kind == "primary" and p.source_fwhm > 0]
        initialize_series(state, self.store.documents, set(state.scans))
        vars(self.radiation_settings).update(deepcopy(vars(viewer.radiation_settings)))
        self.radiation_selector.sync_from_settings()
        for row in _fields(viewer).get("results", []):
            if [r["uid"] for r in row.get("references", [])] in [[uid, *state.phase_uids] for uid in state.scans]:
                dst.session_fields.setdefault("results", []).append(deepcopy(row))
        self.refresh_documents()

    @property
    def items(self):
        return {uid: SimpleNamespace(name=doc.name, is_phase=True,
                                     structure=SimpleNamespace(cell_only=False))
                for uid, doc in self.store.documents.items() if doc.kind == CIF}

    def _identity(self):
        state = self.state
        docs = self.store.documents
        ids = [*sorted(state.scans), *state.phase_uids]
        return (tuple((uid, id(docs[uid].payload), docs[uid].name) for uid in ids if uid in docs),
                state.x_scale, state.x_shift, tuple(self.radiation_settings.lines()))

    def attach_phase(self, i, uid):
        instance = self.store.instance
        instance.assigned.remove(self.state.phase_uids[i])
        instance.assigned.add(uid)
        self.state.phase_uids[i] = uid
        self.state.reset_model()
        self._key = self._identity()
        window = self.window()
        if hasattr(window, 'project_panel'):
            window.project_panel.refresh()

    def retranslate(self):
        self.radiation_selector.retranslate()
        self.empty.setText(tr3(
            "Select 2θ scans and at least one CIF or indexed cell in Project data.\n"
            "You can also send the measurement and visible phases from Viewer.",
            "Choisissez des mesures 2θ et au moins un CIF ou une maille indexée dans le projet.\n"
            "Vous pouvez aussi transférer la mesure et les phases visibles depuis la visionneuse.",
            "Выберите в данных проекта измерения 2θ и хотя бы один CIF или проиндексированную ячейку.\n"
            "Можно также перенести измерение и видимые фазы из просмотрщика."))
        self._key = None
        self.refresh_documents()

    def shutdown(self):
        if self.series is not None:
            self.series.retire()
        if self.editor is not None:
            self.editor.retired = True
            self.editor.stop()

    def refresh_documents(self):
        key = self._identity()
        if self._key == key:
            if self.editor:
                select = self.editor.attach
                choices = [(uid, obj.name) for uid, obj in self.items.items()]
                if choices != [(select.itemData(i), select.itemText(i)) for i in range(select.count())]:
                    previous = select.currentData()
                    select.clear()
                    for uid, name in choices:
                        select.addItem(name, uid)
                    select.setCurrentIndex(max(0, select.findData(previous)))
            return
        self._key = key
        self.radiation_selector.setEnabled(True)
        if self.series is not None:
            self.series.retire()
            self.body.removeWidget(self.series)
            self.series.hide()
            self.series.deleteLater()
            self.series = None
        if self.editor is not None:
            self.shutdown()
            self.body.removeWidget(self.editor)
            self.editor.hide()
            self.editor.deleteLater()
            self.editor = None
        docs = self.store.documents
        state = self.state
        doc = docs.get(state.scan_uid)
        self.title.setText(doc.name if doc else "Rietveld · Pawley · Le Bail")
        ready = bool(doc and state.phase_uids and all(uid in docs for uid in state.phase_uids))
        self.empty.setVisible(not ready)
        if not ready:
            return
        if state.patterns:
            from .powder_series import SeriesPanel
            self.title.setText(tr3("Series", "Série", "Серия")+f" · {len(state.patterns)}")
            self.series = SeriesPanel(self)
            self.body.addWidget(self.series, 1)
            return
        scan = SimpleNamespace(uid=doc.uid, name=doc.name, scan=doc.payload,
                               x_scale=state.x_scale, x_shift=state.x_shift)
        self.editor = PowderDialog(self, scan, [docs[uid] for uid in state.phase_uids], state=state)
        self.body.addWidget(self.editor, 1)
        self.editor.show()
