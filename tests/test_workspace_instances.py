"""Independent workspace instances, correction replay and legacy migration."""
import json
from pathlib import Path

import numpy as np
import pytest

from test_analysis import peak_values
from test_sessions import project, files
from xrd_workbench.io.session_codec import encode, SessionFormatError
from xrd_workbench.models.project import WORKSPACES, VIEWER, STRUCTURES, POLES, RSM
from xrd_workbench.models.correction import CorrectionRequest
from xrd_workbench.services.correction import apply_correction
from xrd_workbench.services.sessions import write_session, load_session, merge_tab, snapshot
from xrd_workbench.services.workspace_reset import default_workspace


@pytest.mark.parametrize('kind', WORKSPACES)
def test_close_model_protects_last_kind_and_updates_active_identity(project, kind, tmp_path):
    store, service, *_ = project
    with pytest.raises(ValueError):
        store.close_instance(kind)
    copy = store.create_instance(kind, duplicate=True)
    store.active_instance = kind
    before = dict(store.documents)
    removed = store.close_instance(kind)
    assert removed.kind == kind and store.active_instance == copy.uid
    assert store.documents == before
    with pytest.raises(ValueError):
        store.close_instance(copy.uid)
    path = tmp_path/'closed.xrdproject'
    write_session(path, store, copy.radiation)
    restored = load_session(path, service).store
    assert list(restored.instances) == list(store.instances)
    assert restored.active_instance == copy.uid


@pytest.mark.parametrize('kind', WORKSPACES)
def test_duplicate_and_new_preserve_distinct_owners(project, kind):
    store, _, *_ = project
    original = store.instance(kind)
    original.radiation.select_preset('co_ka12')
    duplicate = store.create_instance(kind, duplicate=True)
    empty = store.create_instance(kind)
    assert duplicate.uid != original.uid
    assert duplicate.assigned == original.assigned and duplicate.assigned is not original.assigned
    assert encode(duplicate.state) == encode(original.state)
    assert duplicate.radiation.profile_key == 'co_ka12'
    duplicate.radiation.select_preset('cu_ka12')
    assert original.radiation.profile_key == 'co_ka12'
    assert not empty.assigned and empty.radiation.profile_key == 'cu_ka1'
    if kind == VIEWER:
        source = next(iter(original.state.items))
        duplicate.state.items[source].x_shift = 9
        assert original.state.items[source].x_shift != 9
        duplicate.analysis.clear_peaks()
        assert original.analysis.peaks
    elif kind == STRUCTURES:
        duplicate.state.viewer.camera.zoom = 9
        assert original.state.viewer.camera.zoom != 9
    elif kind == POLES:
        duplicate.state.calculated.user_rotation[0, 0] = 9
        assert original.state.calculated.user_rotation[0, 0] != 9
    elif kind == 'rietveld':
        duplicate.state.x_shift = .05
        assert original.state.x_shift == 0.
    else:
        duplicate.state.calculated.targets['hkl'] = (3, 2, 1)
        assert original.state.calculated.targets['hkl'] != (3, 2, 1)


def test_local_replace_replay_reset_and_unassign(project, tmp_path):
    store, service, source, *_ = project
    store.analysis.add_peak(source.uid, '2Theta', **peak_values())
    original_x, original_y = source.payload.x.copy(), source.payload.y.copy()
    second = store.create_instance(VIEWER, duplicate=True)
    context = store.context(second.uid)
    for request in (CorrectionRequest(.3, 1.02, 2, 1.5), CorrectionRequest(-.1, .98, -1, 2)):
        context.replace_scan(source.uid, apply_correction(context.viewer.items[source.uid].scan, request))
    expected = context.viewer.items[source.uid].scan
    np.testing.assert_array_equal(source.payload.x, original_x)
    np.testing.assert_array_equal(source.payload.y, original_y)
    np.testing.assert_array_equal(store.viewer.items[source.uid].scan.x, original_x)
    assert store.analysis.peaks_for(source.uid) and not context.analysis.peaks_for(source.uid)
    context.analysis.add_peak(source.uid, '2Theta', **peak_values())
    second.radiation.select_preset('co_ka1')
    third = store.create_instance(second.uid, duplicate=True)
    assert third.overrides[source.uid].payload is not second.overrides[source.uid].payload
    third.radiation.select_preset('cu_ka12')
    store.active_instance = third.uid
    path = tmp_path/'multiple.xrdproject'
    write_session(path, store, store.instance(VIEWER).radiation)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data['schema_version'] == 8
    assert len({doc['uid'] for doc in data['documents']}) == len(store.documents)
    restored = load_session(path, service).store
    assert list(restored.instances) == list(store.instances)
    assert restored.active_instance == third.uid
    for uid in (second.uid, third.uid):
        scan = restored.context(uid).viewer.items[source.uid].scan
        np.testing.assert_allclose(scan.x, expected.x)
        np.testing.assert_allclose(scan.y, expected.y)
        assert len(scan.metadata['processing_steps']) == 2
        assert restored.context(uid).analysis.peaks_for(source.uid)
    assert restored.instance(second.uid).radiation.profile_key == 'co_ka1'
    assert restored.instance(third.uid).radiation.profile_key == 'cu_ka12'
    reset = default_workspace(restored.context(second.uid), VIEWER)
    np.testing.assert_allclose(reset.items[source.uid].scan.x, expected.x)
    assert reset.items[source.uid].x_shift == 0
    restored.assign(source.uid, second.uid, False)
    assert source.uid not in restored.instance(second.uid).overrides
    assert not restored.context(second.uid).analysis.peaks_for(source.uid)
    assert restored.context(third.uid).analysis.peaks_for(source.uid)
    assert restored.analysis.peaks_for(source.uid)


def test_tab_load_replaces_only_requested_duplicate(project, tmp_path):
    store, service, source, *_ = project
    second = store.create_instance(VIEWER, duplicate=True)
    second.state.items[source.uid].x_shift = .7
    second.radiation.select_preset('co_ka1')
    path = tmp_path/'second.xrdtab'
    write_session(path, store, second.radiation, scope=second.uid)
    second.state.items[source.uid].x_shift = 4
    before = snapshot(store, store.instance(VIEWER).radiation, tmp_path/'before.xrdproject')
    incoming = load_session(path, service)
    merged = merge_tab(store, incoming, target=second.uid).store
    assert len(merged.instances) == len(store.instances)
    assert merged.context(second.uid).viewer.items[source.uid].x_shift == .7
    after = snapshot(merged, merged.instance(VIEWER).radiation, tmp_path/'before.xrdproject')
    assert [tab for tab in before['tabs'] if tab['id'] != second.uid] == [tab for tab in after['tabs'] if tab['id'] != second.uid]
    assert store.context(second.uid).viewer.items[source.uid].x_shift == 4


@pytest.mark.parametrize('fault', ['duplicate', 'active', 'type', 'working', 'radiation'])
def test_bad_instance_manifest_is_rejected_before_source_loading(project, tmp_path, fault):
    store, service, source, *_ = project
    data = snapshot(store, store.instance(VIEWER).radiation, tmp_path/'bad.xrdproject')
    if fault == 'duplicate':
        data['tabs'][1]['id'] = data['tabs'][0]['id']
    elif fault == 'active':
        data['active_tab'] = 'missing'
    elif fault == 'type':
        data['tabs'][0]['kind'] = RSM
    elif fault == 'working':
        data['tabs'][0]['working_scans'] = [{'uid': source.uid, 'name': 'bad', 'axis_name': '2Theta', 'steps': [{'x_shift': 1}]}]
    else:
        data['tabs'][0]['radiation']['fields']['profile_key'] = 'invalid'
    path = tmp_path/'bad.xrdproject'
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SessionFormatError):
        load_session(path, service)


@pytest.mark.parametrize('name', ['project.xrdproject', 'viewer.xrdtab', 'structures.xrdtab', 'poles.xrdtab', 'rsm.xrdtab'])
def test_real_302_files_migrate_and_resave(tmp_path, name):
    root = Path(__file__).parent/'fixtures'/'sessions_v1'
    loaded = load_session(root/name, files())
    assert len(loaded.store.instances) == len(WORKSPACES)
    for instance in loaded.store.instances.values():
        assert instance.radiation.profile_key == 'co_ka12'
    loaded.store.instance(VIEWER).radiation.select_preset('cu_ka1')
    assert loaded.store.instance(STRUCTURES).radiation.profile_key == 'co_ka12'
    target = tmp_path/name
    scope = 'project' if loaded.scope == 'project' else loaded.scope
    write_session(target, loaded.store, loaded.radiation, scope=scope)
    assert json.loads(target.read_text(encoding="utf-8"))['schema_version'] == 8
    reopened = load_session(target, files())
    if scope == 'project':
        assert reopened.store.active_instance == POLES
        assert len(reopened.store.analysis.peaks) == 2
        for uid, doc in loaded.store.documents.items():
            if doc.kind == 'scan':
                np.testing.assert_allclose(reopened.store.documents[uid].payload.x, doc.payload.x)
                np.testing.assert_allclose(reopened.store.documents[uid].payload.y, doc.payload.y)
