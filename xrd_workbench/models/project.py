"""GUI-independent project documents, assignments and history."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import uuid
import copy

from .analysis import MeasurementAnalysis
from .session_data import SessionData
from .viewer import ViewerState
from .pole_state import PolesState
from .rsm_state import RSMState
from .rietveld_state import RietveldState
from .structures_state import StructuresState
from .radiation import RadiationSettings


VIEWER = "viewer"
STRUCTURES = "structures"
POLES = "poles"
RSM = "rsm"
RIETVELD = "rietveld"
WORKSPACES = (VIEWER, STRUCTURES, POLES, RSM, RIETVELD)

SCAN = "scan"
CIF = "cif"
POLE_DATA = "pole_data"
RSM_DATA = "rsm_data"
CELL_PHASE = "cell_phase"


@dataclass
class ProjectDocument:
    uid: str
    kind: str
    name: str
    source: Path
    payload: Any
    parent_uid: str | None = None
    history: list[Any] = field(default_factory=list)
    source_digest: str | None = None


ProjectListener = Callable[[str, ProjectDocument | None, str | None], None]


def workspace_state(kind):
    return {VIEWER: ViewerState, STRUCTURES: StructuresState,
            POLES: PolesState, RSM: RSMState, RIETVELD: RietveldState}[kind]()


@dataclass
class WorkspaceInstance:
    uid: str
    kind: str
    state: Any
    assigned: set[str] = field(default_factory=set)
    radiation: RadiationSettings = field(default_factory=RadiationSettings)
    analysis: MeasurementAnalysis = field(default_factory=MeasurementAnalysis)
    overrides: dict[str, ProjectDocument] = field(default_factory=dict)
    session_fields: dict = field(default_factory=dict)
    file_fields: dict = field(default_factory=dict)
    opaque: dict | None = None

    def detach(self, uid):
        if self.kind == RIETVELD:
            self.state.remove(uid, assigned=self.assigned)
        else:
            self.state.remove(uid)
        self.overrides.pop(uid, None)


def copy_instance(instance, documents, *, uid=None):
    """Copy accepted workspace data, sharing only project source payloads."""
    memo = {}
    for document in documents.values():
        for value in (document, document.payload, getattr(document.payload, 'crystal', None),
                      getattr(document.payload, 'diffraction', None)):
            if value is not None:
                memo[id(value)] = value
    overrides = copy.deepcopy(instance.overrides)
    for key, document in instance.overrides.items():
        memo[id(document)] = overrides[key]
        memo[id(document.payload)] = overrides[key].payload
    result = WorkspaceInstance(uid or instance.uid, instance.kind,
        copy.deepcopy(instance.state, memo), instance.assigned.copy(),
        copy.deepcopy(instance.radiation), overrides=overrides,
        session_fields=copy.deepcopy(instance.session_fields),
        file_fields=copy.deepcopy(instance.file_fields),
        opaque=copy.deepcopy(instance.opaque))
    for peak in instance.analysis.peaks:
        result.analysis.put_peak(peak)
    for source, background in instance.analysis.backgrounds:
        result.analysis.set_background(source, background)
    for source, axis, settings in instance.analysis.line_settings:
        result.analysis.set_line_settings(source, axis, settings)
    for source, axis, smoothing in instance.analysis.smoothings:
        result.analysis.set_smoothing(source, axis, smoothing)
    result.analysis.reserve_peak_numbers(instance.analysis.next_peak_number)
    return result


class WorkspaceContext:
    """Project API scoped to one workspace; source documents remain shared."""

    def __init__(self, project, uid):
        object.__setattr__(self, 'project', project)
        object.__setattr__(self, 'uid', uid)

    @property
    def instance(self):
        return self.project.instances[self.uid]

    @property
    def documents(self):
        return {**self.project.documents, **self.instance.overrides}

    @property
    def assignments(self):
        return {kind: self.instance.assigned if kind == self.instance.kind else set()
                for kind in WORKSPACES}

    @property
    def analysis(self):
        return self.instance.analysis

    def __getattr__(self, name):
        if name in WORKSPACES:
            return self.instance.state if name == self.instance.kind else getattr(self.project, name)
        return getattr(self.project, name)

    def __setattr__(self, name, value):
        if name == self.instance.kind:
            self.instance.state = value
        else:
            object.__setattr__(self, name, value)

    def _target(self, workspace):
        return self.uid if workspace == self.instance.kind else workspace

    def _workspace_state(self, workspace):
        return self.project._workspace_state(self._target(workspace))

    def assign(self, uid, workspace, enabled=True, *, additive=False):
        return self.project.assign(uid, self._target(workspace), enabled, additive=additive)

    def is_assigned(self, uid, workspace):
        return self.project.is_assigned(uid, self._target(workspace))

    def can_assign(self, uid, workspace):
        return self.project.can_assign(uid, self._target(workspace))

    def assignment_error(self, uid, workspace):
        return self.project.assignment_error(uid, self._target(workspace))

    def assigned_documents(self, workspace, *, kind=None):
        return self.project.assigned_documents(self._target(workspace), kind=kind)

    def replace_scan(self, uid, scan):
        return self.project.replace_working_scan(uid, self.uid, scan)


class ProjectStore:
    """Store project objects once and track their workspace assignments."""

    def __init__(self) -> None:
        self.instances = OrderedDict((kind, WorkspaceInstance(kind, kind, workspace_state(kind)))
                                     for kind in WORKSPACES)
        self.active_instance = VIEWER
        self.session = SessionData()
        self.documents: OrderedDict[str, ProjectDocument] = OrderedDict()
        self._source_keys: dict[tuple[str, str, int], str] = {}
        self._listeners: list[ProjectListener] = []

    def _workspace_state(self, workspace: str):
        return self.instance(workspace).state

    def instance(self, uid):
        if uid in self.instances:
            return self.instances[uid]
        for item in self.instances.values():
            if item.kind == uid:
                return item
        raise KeyError(f'Unknown workspace: {uid}')

    def context(self, uid):
        return WorkspaceContext(self, self.instance(uid).uid)

    @property
    def assignments(self):
        return {uid: instance.assigned for uid, instance in self.instances.items()}

    @property
    def analysis(self):
        return self.instance(VIEWER).analysis

    viewer = property(lambda self: self.instance(VIEWER).state,
                      lambda self, value: setattr(self.instance(VIEWER), 'state', value))
    structures = property(lambda self: self.instance(STRUCTURES).state,
                          lambda self, value: setattr(self.instance(STRUCTURES), 'state', value))
    poles = property(lambda self: self.instance(POLES).state,
                     lambda self, value: setattr(self.instance(POLES), 'state', value))
    rietveld = property(lambda self: self.instance(RIETVELD).state,
                        lambda self, value: setattr(self.instance(RIETVELD), 'state', value))
    rsm = property(lambda self: self.instance(RSM).state,
                   lambda self, value: setattr(self.instance(RSM), 'state', value))

    def create_instance(self, source, *, duplicate=False):
        if len(self.instances) >= 256:
            raise ValueError('A project supports at most 256 workspace instances')
        previous = self.instance(source)
        if previous.opaque is not None:
            raise ValueError('This tab requires a newer version of XRD Combine')
        uid = uuid.uuid4().hex
        item = (copy_instance(previous, self.documents, uid=uid) if duplicate else
                WorkspaceInstance(uid, previous.kind, workspace_state(previous.kind)))
        entries = list(self.instances.items())
        index = list(self.instances).index(previous.uid) + 1
        entries.insert(index, (uid, item))
        self.instances = OrderedDict(entries)
        return item

    def replace_working_scan(self, uid, workspace, scan):
        from dataclasses import replace
        item = self.instance(workspace)
        if item.kind != VIEWER or uid not in item.assigned or self.documents[uid].kind != SCAN:
            raise ValueError('The scan is not assigned to this Viewer')
        document = replace(self.documents[uid], payload=scan, name=scan.name)
        item.overrides[uid] = document
        item.state.sync_document(document)
        item.analysis.invalidate_measurement(uid)
        self._emit('replaced', document, item.uid)
        return document

    def can_close_instance(self, uid):
        item = self.instances[uid]
        return item.opaque is None and sum(other.kind == item.kind for other in self.instances.values()) > 1

    def close_instance(self, uid):
        """Discard one workspace, retaining a creation entry point for each kind."""
        if not self.can_close_instance(uid):
            raise ValueError('The last workspace of each kind must remain open')
        order = list(self.instances)
        index = order.index(uid)
        if self.active_instance == uid:
            self.active_instance = order[index + 1] if index + 1 < len(order) else order[index - 1]
        return self.instances.pop(uid)

    def _sync_assigned_states(self, document: ProjectDocument) -> None:
        for item in self.instances.values():
            if document.uid in item.assigned:
                item.overrides.pop(document.uid, None)
                item.state.sync_document(document)

    def subscribe(self, listener: ProjectListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: ProjectListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _emit(
        self,
        event: str,
        document: ProjectDocument | None,
        workspace: str | None = None,
    ) -> None:
        for listener in tuple(self._listeners):
            listener(event, document, workspace)

    @staticmethod
    def compatible(kind: str, workspace: str) -> bool:
        return kind in {
            VIEWER: {SCAN, CIF, CELL_PHASE},
            STRUCTURES: {CIF, CELL_PHASE},
            POLES: {CIF, CELL_PHASE, POLE_DATA, SCAN},
            RSM: {CIF, SCAN, RSM_DATA},
            RIETVELD: {SCAN, CIF, CELL_PHASE},
        }.get(workspace, set())

    def assignment_error(self, uid, workspace):
        workspace = self.instance(workspace).kind
        document = self.documents[uid]
        if not self.compatible(document.kind, workspace):
            return ValueError(f"{document.kind} is not compatible with {workspace}")
        if document.kind == SCAN:
            from .scan_admission import scan_assignment_error
            return scan_assignment_error(document.payload, workspace)
        return None

    def can_assign(self, uid, workspace):
        return self.assignment_error(uid, workspace) is None

    def _existing(self, key: tuple[str, str, int]) -> ProjectDocument | None:
        uid = self._source_keys.get(key)
        return self.documents.get(uid) if uid is not None else None

    def restore_document(self, document: ProjectDocument, *, source_index: int | None = None) -> None:
        """Register a validated saved identity in a staged project."""
        if document.uid in self.documents:
            raise ValueError('Duplicate document identity')
        self.documents[document.uid] = document
        if source_index is not None:
            key = (document.kind, str(document.source.resolve()), source_index)
            self._source_keys.setdefault(key, document.uid)
        self._emit('added', document)

    def source_document(
        self,
        kind: str,
        source: str | Path,
        index: int = 0,
    ) -> ProjectDocument | None:
        """Return an already loaded source without invoking a format reader."""

        return self._existing((kind, str(Path(source).resolve()), index))

    def _add(
        self,
        *,
        kind: str,
        name: str,
        source: str | Path,
        payload: Any,
        parent_uid: str | None = None,
        source_key: tuple[str, str, int] | None = None,
    ) -> ProjectDocument:
        if source_key is not None:
            existing = self._existing(source_key)
            if existing is not None:
                return existing
        document = ProjectDocument(
            uid=uuid.uuid4().hex,
            kind=kind,
            name=name,
            source=Path(source),
            payload=payload,
            parent_uid=parent_uid,
            source_digest=getattr(payload, 'metadata', {}).get('source_digest'),
        )
        self.documents[document.uid] = document
        if source_key is not None:
            self._source_keys[source_key] = document.uid
        self._emit("added", document)
        return document

    def add_cif_document(self, source: str | Path, payload: Any) -> ProjectDocument:
        source = Path(source)
        key = (CIF, str(source.resolve()), getattr(payload, "block_index", 0))
        return self._add(
            kind=CIF,
            name=payload.name,
            source=source,
            payload=payload,
            source_key=key,
        )

    def add_pole_document(self, source: str | Path, payload: Any) -> ProjectDocument:
        source = Path(source)
        if not getattr(payload, "is_pole_figure", False):
            raise ValueError("RAW file is not a pole-figure measurement")
        key = (POLE_DATA, str(source.resolve()), 0)
        return self._add(
            kind=POLE_DATA,
            name=source.stem,
            source=source,
            payload=payload,
            source_key=key,
        )

    def add_rsm_document(self, source: str | Path, payload: Any) -> ProjectDocument:
        """Keep a complete RAW, including unfinished ranges, as one map source."""
        source = Path(source)
        key = (RSM_DATA, str(source.resolve()), 0)
        return self._add(
            kind=RSM_DATA,
            name=source.stem,
            source=source,
            payload=payload,
            source_key=key,
        )

    def add_scan(
        self,
        scan: Any,
        *,
        derived: bool = False,
        parent_uid: str | None = None,
    ) -> ProjectDocument:
        index = int(
            scan.metadata.get(
                "scan_index",
                scan.metadata.get("range_index", 0),
            )
            or 0
        )
        source = Path(scan.source)
        key = (SCAN, str(source.resolve()), index)
        return self._add(
            kind=SCAN,
            name=scan.name,
            source=source,
            payload=scan,
            parent_uid=parent_uid,
            source_key=None if derived else key,
        )

    def add_cell_phase(self, payload: Any) -> ProjectDocument:
        return self._add(
            kind=CELL_PHASE,
            name=payload.name,
            source=payload.source,
            payload=payload,
        )

    def replace_cell_phase(self, uid: str, payload: Any) -> ProjectDocument:
        document = self.documents[uid]
        if document.kind != CELL_PHASE:
            raise TypeError("Only cell-phase documents can be replaced")
        document.history.append(document.payload)
        document.name = payload.name
        document.source = Path(payload.source)
        document.payload = payload
        self._sync_assigned_states(document)
        for item in self.instances.values():
            if item.kind == RSM:
                item.state.invalidate_phase(uid)
            item.analysis.invalidate_phase(uid)
        self._emit("replaced", document)
        return document

    def assign(
        self,
        uid: str,
        workspace: str,
        enabled: bool = True,
        *,
        additive: bool = False,
    ) -> None:
        item = self.instance(workspace)
        workspace_id, workspace = item.uid, item.kind
        document = self.documents[uid]
        if enabled:
            error = self.assignment_error(uid, workspace)
            if error is not None:
                raise error
        assigned = item.assigned
        changed = False
        if enabled:
            exclusive_kinds: set[str] = set()
            if workspace in {STRUCTURES, POLES, RSM} and document.kind in {CIF, CELL_PHASE}:
                if workspace == POLES and additive:
                    structural = [
                        other_uid
                        for other_uid in assigned
                        if self.documents.get(other_uid) is not None
                        and self.documents[other_uid].kind in {CIF, CELL_PHASE}
                    ]
                    if uid not in assigned and len(structural) >= 2:
                        raise ValueError(
                            "A calculated pole figure supports at most two phases"
                        )
                else:
                    exclusive_kinds = {CIF, CELL_PHASE}
            elif workspace == POLES and document.kind in {POLE_DATA, SCAN}:
                exclusive_kinds = {POLE_DATA, SCAN} if document.kind == POLE_DATA else {POLE_DATA}
            elif workspace == RIETVELD and document.kind == SCAN and not additive:
                exclusive_kinds = {SCAN}
            elif workspace == RSM and document.kind in {SCAN, RSM_DATA}:
                from .phase_scan import angular_axis
                rocking = document.kind == SCAN and angular_axis(document.payload.axis_name) == 'omega'
                for other_uid in tuple(assigned):
                    other = self.documents[other_uid]
                    if other.kind not in {SCAN, RSM_DATA}:
                        continue
                    other_rocking = other.kind == SCAN and angular_axis(other.payload.axis_name) == 'omega'
                    if rocking != other_rocking:
                        assigned.remove(other_uid)
                        item.state.remove(other_uid)
                        self._emit('unassigned', other, workspace_id)
            if (workspace == RIETVELD and SCAN in exclusive_kinds
                    and uid not in assigned and item.state.patterns):
                # A new replacement scan starts with the whole phase catalogue.
                item.state.patterns.clear()
                item.state.series_options.clear()
                item.state.clear_scan()
            for other_uid in tuple(assigned):
                other = self.documents.get(other_uid)
                if (
                    other_uid != uid
                    and other is not None
                    and other.kind in exclusive_kinds
                ):
                    assigned.remove(other_uid)
                    item.detach(other_uid)
                    self._emit("unassigned", other, workspace_id)
            if uid not in assigned:
                assigned.add(uid)
                if workspace == RIETVELD and additive and document.kind == SCAN:
                    item.state.add_scan(uid)
                else:
                    item.state.sync_document(document)
                changed = True
        elif uid in assigned:
            assigned.remove(uid)
            item.detach(uid)
            if workspace == VIEWER and document.kind == SCAN:
                item.analysis.invalidate_measurement(uid)
            changed = True
        if changed:
            self._emit("assigned" if enabled else "unassigned", document, workspace_id)

    def is_assigned(self, uid: str, workspace: str) -> bool:
        return uid in self.instance(workspace).assigned

    def assigned_documents(
        self,
        workspace: str,
        *,
        kind: str | None = None,
    ) -> list[ProjectDocument]:
        item = self.instance(workspace)
        assigned = item.assigned
        return [
            item.overrides.get(uid, document)
            for uid, document in self.documents.items()
            if uid in assigned and (kind is None or document.kind == kind)
        ]

    def replace_scan(self, uid: str, scan: Any) -> ProjectDocument:
        document = self.documents[uid]
        if document.kind != SCAN:
            raise TypeError("Only scan documents can be replaced")
        document.history.append(document.payload)
        document.payload = scan
        document.name = scan.name
        document.source = Path(scan.source)
        self._sync_assigned_states(document)
        for item in self.instances.values():
            item.analysis.invalidate_measurement(uid)
        self._emit("replaced", document)
        return document

    def rename(self, uid: str, name: str) -> ProjectDocument:
        """Rename one project object without changing its source or data."""

        document = self.documents[uid]
        cleaned = str(name).strip()
        if not cleaned:
            raise ValueError("A project object name cannot be empty")
        document.name = cleaned
        if document.kind == SCAN:
            document.payload.name = cleaned
        for item in self.instances.values():
            if item.kind == VIEWER and uid in item.assigned:
                current = item.overrides.get(uid, document)
                current.name = cleaned
                item.state.sync_document(current)
        self._emit("renamed", document)
        return document

    def referenced_by_saved_data(self, uid):
        return uid in self.session.dependencies(self.instances.values())

    def remove(self, uid: str) -> None:
        if self.referenced_by_saved_data(uid):
            raise ValueError('This source is referenced by saved data')
        document = self.documents.pop(uid)
        self.session.document_fields.pop(uid, None)
        # Derived curves keep their own payload and replayable recipe; their
        # provenance must not point at a document that no longer exists.
        for child in self.documents.values():
            if child.parent_uid == uid:
                child.parent_uid = None
        for item in self.instances.values():
            if item.opaque is not None:
                continue
            item.detach(uid)
            if item.kind == RSM:
                item.state.invalidate_phase(uid, removed=True)
            item.analysis.invalidate_document(uid)
        for workspace, assigned in self.assignments.items():
            if uid in assigned:
                assigned.remove(uid)
                self._emit("unassigned", document, workspace)
        for key, value in tuple(self._source_keys.items()):
            if value == uid:
                self._source_keys.pop(key, None)
        self._emit("removed", document)

    def clear(self) -> None:
        if any(self.referenced_by_saved_data(uid) for uid in self.documents):
            raise ValueError("This project contains referenced sources")
        for uid in tuple(self.documents):
            self.remove(uid)
