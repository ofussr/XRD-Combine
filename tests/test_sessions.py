"""Portable file sessions: scientific reconstruction and failure isolation."""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pole_fixtures import CIF_TEXT
from test_bruker_raw_geometry import make_v3_range, write_v3
from xrd_workbench.io.bruker_raw import read_bruker_raw
from xrd_workbench.cell_phase import create_cell_phase_document
from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.io import read_raw_scans, read_scan_file
from xrd_workbench.io.session_codec import SessionFormatError, encode
from xrd_workbench.models.background import BackgroundAnchors
from xrd_workbench.models.data_errors import XRDDataError
from xrd_workbench.models.correction import CorrectionRequest
from xrd_workbench.models.phase_scan import AngleRange, PhaseOrientation
from xrd_workbench.models.project import ProjectStore, VIEWER, STRUCTURES, POLES, RSM
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.models.scan import assign_text_axis
from xrd_workbench.models.viewer import ViewerViewport
from xrd_workbench.services.correction import apply_correction
from xrd_workbench.services.experimental_pole import load_experimental_pole
from xrd_workbench.services.project_files import ProjectFileService
from xrd_workbench.services.sessions import (write_session, load_session, read_manifest,
    merge_tab, snapshot, SessionCancelled)
from xrd_workbench.space_groups import BY_HALL_NUMBER


def files():
    return ProjectFileService(load_cif_document=load_cif_document, read_bruker_raw=read_bruker_raw,
        read_raw_scans=read_raw_scans, read_scan_file=read_scan_file)


@pytest.mark.parametrize('suffix', ['xy', 'cif', 'raw'])
def test_import_snapshot_rejects_changed_source_before_project_events(tmp_path, suffix):
    path = tmp_path/f'changing.{suffix}'
    store, service = ProjectStore(), files()
    if suffix == 'xy':
        path.write_text('20 100\n21 200\n', encoding="utf-8")
        original = service._read_scan_file
        def reader(snapshot):
            result = original(snapshot)
            path.write_text('20 1000\n21 2000\n', encoding="utf-8")
            return result
        service._read_scan_file = reader
    elif suffix == 'cif':
        path.write_text(CIF_TEXT, encoding="utf-8")
        original = service._load_cif_document
        def reader(snapshot):
            result = original(snapshot)
            path.write_text(CIF_TEXT.replace('5.431', '8.123'), encoding="utf-8")
            return result
        service._load_cif_document = reader
    else:
        write_v3(path, [make_v3_range(axis_code=5, theta=20, two_theta=40, chi=chi) for chi in (10,20)])
        original = service._read_bruker_raw
        def reader(snapshot):
            result = original(snapshot)
            write_v3(path, [make_v3_range(axis_code=5, theta=20, two_theta=40, chi=chi, values=(10,20,30)) for chi in (10,20)])
            return result
        service._read_bruker_raw = reader
    events = []
    store.subscribe(lambda *args: events.append(args))
    with pytest.raises(XRDDataError) as caught:
        service.load_path(store, path)
    assert caught.value.code == 'source_changed'
    assert not store.documents and not events


def test_snapshot_import_records_original_paths_and_exact_bytes(project):
    import hashlib
    store, _service, scan, phase, _cell, _derived = project
    for doc in (scan, phase):
        assert doc.source_digest == hashlib.sha256(doc.source.read_bytes()).hexdigest()
        assert doc.payload.source == doc.source
    assert phase.payload.data.source == phase.source
    assert phase.payload.crystal.cif.source == phase.source


def test_session_rejects_source_mutation_during_reconstruction(project, tmp_path):
    store, service, scan, *_ = project
    target = tmp_path/'mutation.xrdproject'
    write_session(target, store, RadiationSettings())
    previous_peaks = store.analysis.peaks
    original = service._read_scan_file
    def reader(snapshot):
        result = original(snapshot)
        np.savetxt(scan.source, np.c_[scan.payload.x, np.full(scan.payload.x.size, 1000.)])
        return result
    service._read_scan_file = reader
    with pytest.raises(SessionFormatError, match='changed during import'):
        load_session(target, service)
    assert store.analysis.peaks == previous_peaks


def test_oversized_session_numbers_produce_format_errors(project, tmp_path):
    from xrd_workbench.io.session_codec import decode
    store, service, *_ = project
    target = tmp_path/'huge.xrdproject'
    for value in (10**400, -(10**400)):
        data = snapshot(store, RadiationSettings(), target)
        data['tabs'][0]['state']['fields']['plot']['fields']['vertical_offset'] = value
        target.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(SessionFormatError):
            load_session(target, service)
        with pytest.raises(SessionFormatError):
            decode({'array': [value, 1]})
    target.write_text('{"number": ' + '1'*5000 + '}', encoding="utf-8")
    with pytest.raises(SessionFormatError):
        read_manifest(target)


def test_reimport_changed_source_keeps_fingerprint_and_requires_analysis_reset(project, tmp_path):
    store, service, scan, _phase, _cell, derived = project
    original_y, original_digest = scan.payload.y.copy(), scan.source_digest
    original_peaks = store.analysis.peaks
    np.savetxt(scan.source, np.c_[scan.payload.x, np.full(original_y.size, 1000.)])
    repeated = service.load_path(store, scan.source)[0]
    assert repeated is scan
    np.testing.assert_array_equal(scan.payload.y, original_y)
    assert scan.source_digest == original_digest
    assert scan.payload.metadata['source_digest'] == original_digest
    assert store.analysis.peaks == original_peaks
    target = tmp_path/'reimport.xrdproject'
    write_session(target, store, RadiationSettings())
    with pytest.raises(SessionFormatError, match='changed:'):
        load_session(target, files())
    issues = []
    def accept_changed(issue):
        issues.append(issue.reason)
        return issue.path, True
    loaded = load_session(target, files(), resolver=accept_changed)
    assert issues == ['changed']
    np.testing.assert_array_equal(loaded.store.documents[scan.uid].payload.y, np.full(original_y.size, 1000.))
    assert not loaded.store.analysis.peaks_for(derived.uid)
    assert loaded.warnings


@pytest.mark.parametrize('parent_kind', ['pole', 'rsm'])
def test_raw_reimport_keeps_parent_and_child_fingerprints(tmp_path, parent_kind):
    source = tmp_path/'repeat.raw'
    def contents(values):
        return [make_v3_range(axis_code=5 if parent_kind == 'pole' else 3,
            theta=20, two_theta=40+i, chi=10+i, values=values) for i in range(2)]
    write_v3(source, contents((1., 2., 3.)))
    store, service = ProjectStore(), files()
    documents = service.load_path(store, source)
    assert documents[0].kind == ('pole_data' if parent_kind == 'pole' else 'rsm_data')
    fingerprints = {doc.uid: doc.source_digest for doc in documents}
    payloads = {doc.uid: doc.payload for doc in documents}
    write_v3(source, contents((10., 20., 30.)))
    repeated = service.load_path(store, source)
    assert [doc.uid for doc in repeated] == [doc.uid for doc in documents]
    for doc in repeated:
        assert doc.source_digest == fingerprints[doc.uid]
        assert doc.payload is payloads[doc.uid]


def test_removing_parent_preserves_derived_data_analysis_and_saveability(project, tmp_path):
    store, service, scan, _phase, _cell, derived = project
    y, peak_count = derived.payload.y.copy(), len(store.analysis.peaks_for(derived.uid))
    store.remove(scan.uid)
    assert derived.parent_uid is None
    assert len(store.analysis.peaks_for(derived.uid)) == peak_count
    target = tmp_path/'detached.xrdproject'
    write_session(target, store, RadiationSettings())
    loaded = load_session(target, service).store
    assert scan.uid not in loaded.documents
    assert loaded.documents[derived.uid].parent_uid is None
    np.testing.assert_allclose(loaded.documents[derived.uid].payload.y, y)
    assert len(loaded.analysis.peaks_for(derived.uid)) == peak_count


def test_removing_raw_parent_leaves_saveable_independent_child_scans(tmp_path):
    source = tmp_path/'parent.raw'
    write_v3(source, [make_v3_range(axis_code=5, theta=20, two_theta=40, chi=chi) for chi in (10, 20)])
    store, service = ProjectStore(), files()
    parent, *children = service.load_path(store, source)
    assert parent.kind == 'pole_data'
    store.remove(parent.uid)
    for child in children:
        assert child.parent_uid is None
        store.assign(child.uid, VIEWER)
    target = tmp_path/'raw-children.xrdproject'
    write_session(target, store, RadiationSettings())
    restored = load_session(target, service).store
    assert set(restored.documents) == {child.uid for child in children}
    for child in children:
        assert restored.documents[child.uid].parent_uid is None
        np.testing.assert_array_equal(restored.documents[child.uid].payload.y, child.payload.y)


def test_session_file_rejects_invalid_background_before_restoring_analysis(project, tmp_path):
    store, service, *_ = project
    target = tmp_path/'bad-background.xrdproject'
    data = snapshot(store, RadiationSettings(), target)
    for fields in ({'local_levels': ((28., 0., 1., 0.),)},
                   {'local_levels': ((28., 1., 1., -1.),)},
                   {'fit_correction_x': np.array([29., 27.]), 'fit_correction_y': np.array([1., 2.])}):
        modified = copy.deepcopy(data)
        # Background records are (document UID, BackgroundAnchors) pairs.
        background = modified['tabs'][0]['analysis']['backgrounds'][0]['tuple'][1]
        background['fields'].update({key: encode(value) for key, value in fields.items()})
        target.write_text(json.dumps(modified), encoding="utf-8")
        with pytest.raises(SessionFormatError):
            load_session(target, service)


@pytest.fixture
def project(tmp_path):
    path = tmp_path / 'источники'
    path.mkdir()
    xy, cif = path/'scan.xy', path/'silicon.cif'
    np.savetxt(xy, np.c_[np.linspace(20, 60, 101), np.linspace(10, 40, 101)])
    cif.write_text(CIF_TEXT, encoding="utf-8")
    store, service = ProjectStore(), files()
    scan = service.load_path(store, xy)[0]
    assign_text_axis(scan.payload, '2Theta', assumed=False)
    phase = service.load_path(store, cif)[0]
    cell = store.add_cell_phase(create_cell_phase_document('ручная ячейка', BY_HALL_NUMBER[1], (4, 4, 4, 90, 90, 90)))
    for doc in (scan, phase, cell):
        store.assign(doc.uid, VIEWER)
    store.assign(phase.uid, STRUCTURES)
    store.assign(phase.uid, POLES)
    store.assign(cell.uid, POLES, additive=True)
    store.assign(scan.uid, RSM)
    store.assign(phase.uid, RSM)
    # A derived curve and in-place corrections must replay exactly.
    derived = store.add_scan(apply_correction(scan.payload, CorrectionRequest(.2, 1.03, -2, 1.5)), derived=True, parent_uid=scan.uid)
    store.assign(derived.uid, VIEWER)
    store.replace_scan(derived.uid, apply_correction(derived.payload, CorrectionRequest(-.1, .97, 4, 2)))
    item = store.viewer.items[derived.uid]
    item.visible, item.colour, item.x_shift = False, '#123456', .11
    store.viewer.selected_uid = derived.uid
    store.viewer.plot.intensity_scale = 'linear'
    store.viewer.plot.viewport = ViewerViewport((22, 35), (1, 90))
    store.viewer.phase_scan.reference_uid = scan.uid
    store.viewer.phase_scan.phase_uid = phase.uid
    store.viewer.phase_scan.angles[(scan.uid, '2Theta')] = {'chi': AngleRange(44.8, 45.2)}
    store.viewer.phase_scan.set_orientation(phase.uid, PhaseOrientation((1, 1, 1), (1, -1, 0), 12.3))
    x = np.linspace(27, 29, 9)
    first = store.analysis.add_peak(derived.uid, '2Theta', source_center=28, source_x=x,
        source_background=x*.1, source_profile=np.exp(-(x-28)**2), source_height=8, source_area=12,
        source_fwhm=.3, hkl_assignments=((phase.uid, 1, 1, 1),))
    store.analysis.add_peak(derived.uid, '2Theta', source_center=28.5, source_x=x,
        source_background=x*.1, source_profile=np.exp(-(x-28.5)**2), source_height=4, source_area=6,
        source_fwhm=.3, kind='ka2', parent_number=first.number)
    store.analysis.set_background(derived.uid, BackgroundAnchors('2Theta', .5, x, x*.1,
                                                                 local_levels=((28., .5, 0.2, 0.),)))
    store.analysis.reserve_peak_numbers(51)
    store.structures.viewer.camera.zoom = 1.8
    store.structures.viewer.atom_component_visibility = {'Si1:Si': False}
    store.structures.viewer.view_name = 'a*'
    store.structures.pattern.viewport = ((21, 45), (0, 100))
    store.poles.calculated.selected_hkl = (2, 2, 0)
    store.poles.calculated.preview.camera.pan = (.1, -.2)
    store.rsm.experimental.manual_angles = (9, .1, 12)
    store.rsm.experimental.derived_angle = 'last'
    store.rsm.experimental.phase_uid = cell.uid
    store.rsm.experimental.overlay_enabled = True
    store.rsm.calculated.has_calculated = True
    store.rsm.calculated.targets['hkl'] = (2, 2, 0)
    store.rsm.calculated.viewports['angular'] = ((30, 31), (60, 61))
    return store, service, scan, phase, cell, derived


def test_project_round_trip_replays_data_and_analysis_without_sources(project, tmp_path):
    store, service, scan, phase, cell, derived = project
    target = tmp_path/'work.xrdproject'
    write_session(target, store, RadiationSettings(), application={'workspace': POLES})
    text = target.read_text(encoding="utf-8")
    assert 'Si1 Si' not in text and 'raw_range_data' not in text and '_base_y' not in text
    restored = load_session(target, service).store
    assert restored.assignments == store.assignments
    assert list(restored.documents) == list(store.documents)
    np.testing.assert_allclose(restored.documents[derived.uid].payload.x, derived.payload.x)
    np.testing.assert_allclose(restored.documents[derived.uid].payload.y, derived.payload.y)
    assert restored.documents[derived.uid].parent_uid == scan.uid
    assert restored.source_document('scan', scan.source).uid == scan.uid
    assert restored.viewer.items[derived.uid].visible is False
    assert restored.viewer.items[derived.uid].x_shift == .11
    assert restored.viewer.plot.viewport == store.viewer.plot.viewport
    assert restored.viewer.phase_scan.angles == store.viewer.phase_scan.angles
    assert restored.viewer.phase_scan.orientations == store.viewer.phase_scan.orientations
    assert restored.structures.viewer.camera.zoom == 1.8
    assert restored.structures.viewer.view_name == 'a*'
    assert restored.poles.calculated.overlay_layer.document is restored.documents[cell.uid].payload
    assert restored.rsm.experimental.overlay_enabled
    assert restored.rsm.experimental.manual_angles == (9, .1, 12)
    assert restored.rsm.calculated.request_key is not None
    assert restored.analysis.next_peak_number == 51
    assert restored.analysis.peaks[1].parent_number == restored.analysis.peaks[0].number
    assert restored.analysis.peaks[0].hkl_assignments == ((phase.uid, 1, 1, 1),)
    assert not restored.analysis.peaks[0].source_profile.flags.writeable
    np.testing.assert_allclose(restored.analysis.background_for(derived.uid, '2Theta').values(np.array([28.])), [3.])


@pytest.mark.parametrize('scope', [VIEWER, STRUCTURES, POLES, RSM])
def test_tab_import_replaces_only_its_workspace_and_reuses_verified_sources(project, tmp_path, scope):
    store, service, *docs = project
    target = tmp_path/'tab.xrdtab'
    write_session(target, store, RadiationSettings(), scope=scope)
    incoming = load_session(target, service)
    before = {ws: encode(getattr(store, ws)) for ws in store.assignments}
    merged = merge_tab(store, incoming).store
    for ws in store.assignments:
        assert merged.assignments[ws] == store.assignments[ws]
        assert encode(getattr(merged, ws)) == before[ws]
    assert len(merged.documents) == len(store.documents)
    assert len(merged.analysis.peaks) == 2
    # Reassigning the merged workspace cannot change the original live model.
    uid = next(iter(merged.assignments[scope]))
    merged.assign(uid, scope, False)
    assert uid in store.assignments[scope]


def test_folder_move_relative_sources_work_with_originals_removed(project, tmp_path):
    store, service, *_ = project
    source = tmp_path/'work.xrdproject'
    write_session(source, store, RadiationSettings())
    moved = tmp_path/'moved'
    moved.mkdir()
    shutil.move(str(tmp_path/'источники'), moved/'источники')
    shutil.move(str(source), moved/source.name)
    loaded = load_session(moved/source.name, service)
    assert len(loaded.store.documents) == len(store.documents)
    assert all(doc.source.parent == moved/'источники' for doc in loaded.store.documents.values() if doc.kind != 'cell_phase')


def test_missing_source_skip_relink_and_cancel(project, tmp_path):
    store, service, scan, phase, cell, derived = project
    target = tmp_path/'work.xrdproject'
    write_session(target, store, RadiationSettings())
    relocated = tmp_path/'renamed.xy'
    scan.source.rename(relocated)
    loaded = load_session(target, service, resolver=lambda issue: None)
    assert scan.uid not in loaded.store.documents and derived.uid not in loaded.store.documents
    assert not loaded.store.analysis.peaks
    assert loaded.warnings
    linked = load_session(target, service, resolver=lambda issue: relocated)
    assert linked.store.documents[scan.uid].source == relocated
    assert len(linked.store.analysis.peaks) == 2
    def cancel(issue):
        raise SessionCancelled()
    with pytest.raises(SessionCancelled):
        load_session(target, service, resolver=cancel)
    assert len(store.analysis.peaks) == 2


def test_changed_source_requires_choice_and_discards_stale_results(project, tmp_path):
    store, service, scan, phase, cell, derived = project
    target = tmp_path/'work.xrdproject'
    write_session(target, store, RadiationSettings())
    np.savetxt(scan.source, np.c_[np.linspace(20, 60, 101), np.full(101, 100.)])
    issues = []
    def use_changed(issue):
        issues.append(issue.reason)
        return issue.path, True
    loaded = load_session(target, service, resolver=use_changed)
    assert issues == ['changed'] # Both original and derivative share one source.
    assert not loaded.store.analysis.peaks
    assert loaded.store.viewer.items[derived.uid].x_shift == 0
    assert (scan.uid, '2Theta') not in loaded.store.viewer.phase_scan.angles
    assert loaded.store.rsm.experimental.manual_angles is None
    assert len(store.analysis.peaks) == 2


@pytest.mark.parametrize('format', ['raw', 'xrdml'])
def test_multi_axis_correction_replays_per_axis(tmp_path, format):
    raw = tmp_path/f'map.{format}'
    if format == 'raw':
        write_v3(raw, [make_v3_range(axis_code=3, theta=20, two_theta=40), make_v3_range(axis_code=3, theta=20, two_theta=41)])
    else:
        from test_core import ROCKING_XRDML
        raw.write_text(ROCKING_XRDML, encoding="utf-8")
    store, service = ProjectStore(), files()
    docs = service.load_path(store, raw)
    scan = next(doc for doc in docs if doc.kind == 'scan')
    corrected = apply_correction(scan.payload, CorrectionRequest(.3, 1.01, -1, 3))
    axes = corrected.available_axes
    if '2Theta' in axes:
        corrected.use_axis('2Theta')
    corrected = apply_correction(corrected, CorrectionRequest(-.2, 1, 2, .5))
    store.replace_scan(scan.uid, corrected)
    store.assign(scan.uid, VIEWER)
    for doc in docs:
        if doc.kind == 'rsm_data':
            store.assign(doc.uid, RSM)
    target = tmp_path/'raw.xrdproject'
    write_session(target, store, RadiationSettings())
    restored = load_session(target, service).store.documents[scan.uid].payload
    for axis, values in corrected.metadata['axes'].items():
        np.testing.assert_allclose(restored.metadata['axes'][axis], values)
    np.testing.assert_allclose(restored.y, corrected.y)


def test_exported_xy_pole_fallback_round_trip(tmp_path):
    raw = tmp_path/'missing.raw'
    for index in range(3):
        np.savetxt(tmp_path/f'missing_exported_{index}.xy', [[0, 1], [90, 3], [180, 2], [360, 1]])
    store, service = ProjectStore(), files()
    doc = store.add_pole_document(raw, load_experimental_pole(raw))
    store.assign(doc.uid, POLES)
    store.poles.experimental.manual_angles = (0, 10, 20)
    target = tmp_path/'pole.xrdproject'
    write_session(target, store, RadiationSettings())
    restored = load_session(target, service).store.poles.experimental
    assert restored.manual_angles == (0, 10, 20)
    assert restored.measurement.raw is None and len(restored.measurement.scans) == 3
    original = tmp_path/'missing_exported_0.xy'
    renamed = tmp_path/'renamed_export.xy'
    original.rename(renamed)
    loaded = load_session(target, service, resolver=lambda issue: renamed)
    assert loaded.store.poles.experimental.measurement.source_files[0] == renamed
    write_session(target, loaded.store, loaded.radiation)
    assert load_session(target, service).store.poles.experimental.manual_angles == (0, 10, 20)


@pytest.mark.parametrize('fault', ['schema', 'model', 'viewport', 'parent', 'assignment', 'application', 'recipe'])
def test_bad_manifest_never_replaces_existing_save(project, tmp_path, fault):
    store, service, scan, phase, cell, derived = project
    path = tmp_path/'bad.xrdproject'
    data = snapshot(store, RadiationSettings(), path)
    if fault == 'schema':
        data['schema_version'] = 999
    elif fault == 'model':
        data['tabs'][0]['state']['model'] = 'os.system'
    elif fault == 'viewport':
        data['tabs'][3]['state']['fields']['calculated']['fields']['viewports']['angular'] = encode(((3, 2), (0, 1)))
    elif fault == 'parent':
        data['documents'][0]['parent_uid'] = data['documents'][0]['uid']
    elif fault == 'assignment':
        data['tabs'][1]['assignments'] = [scan.uid]
    elif fault == 'application':
        data['application'] = {'language': 'unknown'}
    else:
        data['documents'][0]['recipe']['steps'] = [{'axis_name': 'X', 'y_factor': -1}]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SessionFormatError):
        load_session(path, service)
    assert len(store.analysis.peaks) == 2
    path.write_text('previous save', encoding="utf-8")
    store.viewer.items[scan.uid].x_scale = -1
    with pytest.raises(SessionFormatError):
        write_session(path, store, RadiationSettings())
    assert path.read_text(encoding="utf-8") == 'previous save'
    assert not list(tmp_path.glob('*.tmp'))


def test_unbounded_angular_pole_range_and_unreadable_source(project, tmp_path):
    store, service, scan, phase, cell, derived = project
    store.poles.calculated.range_mode = 'two_theta'
    store.poles.calculated.two_theta_range = (0., 60.)
    store.poles.calculated.d_range = (1.54056, float('inf'))
    path = tmp_path/'angular.xrdproject'
    write_session(path, store, RadiationSettings())
    assert 'Infinity' not in path.read_text(encoding="utf-8")
    restored = load_session(path, service)
    assert restored.store.poles.calculated.d_range[1] == float('inf')
    store.poles.calculated.d_range = (1.54056, 1.54056)
    store.poles.calculated.two_theta_range = (60., 60.)
    write_session(path, store, RadiationSettings())
    assert load_session(path, service).store.poles.calculated.d_range == (1.54056, 1.54056)
    scan.source.write_text('unreadable scan', encoding="utf-8")
    reasons = []
    def skip_unreadable(issue):
        reasons.append(issue.reason)
        return (issue.path, True) if issue.reason == 'changed' else None
    loaded = load_session(path, service, resolver=skip_unreadable)
    assert reasons == ['changed', 'unreadable']
    assert scan.uid not in loaded.store.documents and derived.uid not in loaded.store.documents


def test_line_settings_and_linked_companions_round_trip(project, tmp_path):
    from xrd_workbench.models.analysis import LineSettings
    store, service, _scan, _phase, _cell, derived = project
    first, companion = store.analysis.peaks_for(derived.uid)
    store.analysis.update_peak(companion.number, linked=True)
    store.analysis.set_line_settings(derived.uid, '2Theta',
                                     LineSettings(alpha2=True, alpha2_ratio=.47, beta=True))
    target = tmp_path/'lines.xrdproject'
    write_session(target, store, RadiationSettings())
    restored = load_session(target, service).store
    assert restored.analysis.line_settings_for(derived.uid, '2Theta') == LineSettings(True, .47, True)
    assert restored.analysis.peak(companion.number).linked
    assert not restored.analysis.peak(first.number).linked


def test_schema_4_project_opens_with_line_settings_off(project, tmp_path):
    from xrd_workbench.models.analysis import LineSettings
    store, service, _scan, _phase, _cell, derived = project
    target = tmp_path/'old.xrdproject'
    write_session(target, store, RadiationSettings())
    data = json.loads(target.read_text(encoding="utf-8"))
    for tab in data['tabs']:
        tab['analysis'].pop('line_settings', None)
        for peak in tab['analysis']['peaks']:
            peak['fields'].pop('linked', None)
    for entry in data['tabs'] + data['documents']:
        entry.pop('version', None)
        entry.pop('source_format', None)
    data['schema_version'] = 4
    data['tabs'] = [t for t in data['tabs'] if t['kind'] != 'rietveld']
    target.write_text(json.dumps(data), encoding="utf-8")
    restored = load_session(target, service).store
    assert restored.analysis.line_settings_for(derived.uid, '2Theta') == LineSettings()
    assert not any(peak.linked for peak in restored.analysis.peaks)


def test_assigned_d_axis_is_saved_with_its_wavelength(tmp_path):
    from xrd_workbench.services.scan_axes import assign_measurement_axis
    path = tmp_path / 'd.xy'
    d = np.linspace(4.0, 1.2, 141)
    np.savetxt(path, np.c_[d, np.linspace(10, 40, 141)])
    store, service = ProjectStore(), files()
    doc = service.load_path(store, path)[0]
    store.assign(doc.uid, VIEWER)
    assign_measurement_axis(store.analysis, doc.uid, doc.payload, 'd', wavelength=1.54056)
    target = tmp_path / 'd.xrdproject'
    write_session(target, store, RadiationSettings())
    scan = load_session(target, service).store.documents[doc.uid].payload
    assert scan.axis_name == '2Theta' and set(scan.available_axes) == {'d', '2Theta'}
    np.testing.assert_allclose(np.sort(scan.metadata['axes']['d']), np.sort(d))


def test_smoothing_and_smoothed_fits_round_trip(project, tmp_path):
    from xrd_workbench.models.analysis import SmoothingSettings
    store, service, _scan, _phase, _cell, derived = project
    first, _companion = store.analysis.peaks_for(derived.uid)
    store.analysis.update_peak(first.number, smoothed=True)
    settings = SmoothingSettings("fourier", band=(0.0, 0.4), cuts=((0.55, 0.6),), fit=True)
    store.analysis.set_smoothing(derived.uid, '2Theta', settings)
    target = tmp_path/'smooth.xrdproject'
    write_session(target, store, RadiationSettings())
    assert json.loads(target.read_text(encoding="utf-8"))['schema_version'] == 8
    restored = load_session(target, service).store
    assert restored.analysis.smoothing_for(derived.uid, '2Theta') == settings
    assert restored.analysis.peak(first.number).smoothed


def test_schema_5_project_opens_without_smoothing(project, tmp_path):
    store, service, _scan, _phase, _cell, derived = project
    target = tmp_path/'five.xrdproject'
    write_session(target, store, RadiationSettings())
    data = json.loads(target.read_text(encoding="utf-8"))
    for entry in data['tabs'] + data['documents']:
        entry.pop('version', None)
        entry.pop('source_format', None)
    data['schema_version'] = 5
    data['tabs'] = [t for t in data['tabs'] if t['kind'] != 'rietveld']
    for tab in data['tabs']:
        tab['analysis'].pop('smoothing', None)
        for peak in tab['analysis']['peaks']:
            peak['fields'].pop('smoothed', None)
    target.write_text(json.dumps(data), encoding="utf-8")
    restored = load_session(target, service).store
    assert restored.analysis.smoothing_for(derived.uid, '2Theta') is None


def _drop_field(node, name):
    if isinstance(node, dict):
        if isinstance(node.get('fields'), dict):
            node['fields'].pop(name, None)
        for item in node.values():
            _drop_field(item, name)
    elif isinstance(node, list):
        for item in node:
            _drop_field(item, name)


def _set_field(node, name, value):
    if isinstance(node, dict):
        if isinstance(node.get('fields'), dict) and name in node['fields']:
            node['fields'][name] = value
        for item in node.values():
            _set_field(item, name, value)
    elif isinstance(node, list):
        for item in node:
            _set_field(item, name, value)


def test_below_range_colour_choice_is_saved_and_old_projects_keep_background(tmp_path):
    raw = tmp_path/'missing.raw'
    for index in range(3):
        np.savetxt(tmp_path/f'missing_exported_{index}.xy', [[0, 1], [90, 3], [180, 2], [360, 1]])
    store, service = ProjectStore(), files()
    doc = store.add_pole_document(raw, load_experimental_pole(raw))
    store.assign(doc.uid, POLES)
    assert store.poles.experimental.below_range == 'background'
    store.poles.experimental.below_range = 'scale'
    target = tmp_path/'pole.xrdproject'
    write_session(target, store, RadiationSettings())
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data['schema_version'] == 8
    assert load_session(target, service).store.poles.experimental.below_range == 'scale'

    older = copy.deepcopy(data)
    for entry in older['tabs'] + older['documents']:
        entry.pop('version', None)
        entry.pop('source_format', None)
    older['schema_version'] = 6
    older['tabs'] = [t for t in older['tabs'] if t['kind'] != 'rietveld']
    _drop_field(older, 'below_range')
    target.write_text(json.dumps(older), encoding="utf-8")
    assert load_session(target, service).store.poles.experimental.below_range == 'background'

    _set_field(data, 'below_range', 'grey')
    target.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SessionFormatError):
        load_session(target, service)


def test_preserve_optional_records_and_references(project, tmp_path):
    store, service, scan, phase, cell, derived = project
    path = tmp_path / 'future.xrdproject'
    data = snapshot(store, RadiationSettings(), path)
    doc = {'uid': 'vendor', 'kind': 'vendor.multi', 'version': 4, 'name': 'Vendor',
           'source_format': 'vendor-v5', 'data': {'bytes': 'YWJjZA=='}}
    data['documents'].insert(1, doc)
    tab = {'id': 'compare', 'kind': 'two_phases', 'version': 1,
           'references': [{'role': 'first', 'uid': phase.uid}, {'role': 'second', 'uid': cell.uid}],
           'data': {'model': 'not a typed model', 'fields': {}}}
    data['tabs'].insert(2, tab)
    data['active_tab'] = tab['id']
    data['extensions'] = {'future': {'version': 31, 'data': [None, False, {'tuple': 'literal'}]}}
    data['tabs'][0]['extensions'] = {'viewer.display': {'version': 1, 'data': {'unknown': [1, 3]}}}
    data['results'] = [{'id': 'fit', 'version': 3, 'kind': 'rietveld', 'data': {'values': [0, -0.5]},
                        'references': [{'uid': 'vendor', 'role': 'input'}, {'uid': scan.uid, 'role': 'x'}]}]
    path.write_text(json.dumps(data), encoding='utf-8')
    restored = load_session(path, service).store
    with pytest.raises(ValueError, match='referenced'):
        restored.remove(phase.uid)
    restored.viewer.items[scan.uid].visible = False
    write_session(path, restored, RadiationSettings())
    new = read_manifest(path)
    assert new['extensions'] == data['extensions'] and new['results'] == data['results']
    assert new['tabs'][0]['extensions'] == data['tabs'][0]['extensions']
    assert new['documents'][1] == doc and new['tabs'][2] == tab
    assert new['active_tab'] == 'compare'
    assert not load_session(path, service).store.viewer.items[scan.uid].visible
    tab_path = tmp_path / 'pair.xrdtab'
    write_session(tab_path, restored, RadiationSettings(), scope='compare')
    saved = read_manifest(tab_path)
    assert saved['tabs'] == [tab] and {v['uid'] for v in saved['documents']} == {phase.uid, cell.uid}
    merged = merge_tab(ProjectStore(), load_session(tab_path, service))
    assert merged.store.instance('compare').opaque == tab


def test_future_tab_fields_survive_merge_and_reexport(project, tmp_path):
    store, service, scan, phase, cell, derived = project
    path = tmp_path / 'test.xrdtab'
    data = snapshot(store, RadiationSettings(), path, scope=VIEWER)
    data['extensions'] = {'file.info': {'version': 1, 'data': True}}
    data['tabs'][0]['extensions'] = {'note': {'version': 5, 'data': {phase.uid: scan.uid}}}
    data['tabs'][0]['results'] = [{'id': 'r1', 'kind': 'trial', 'version': 1, 'data': [3],
                                   'references': [{'uid': phase.uid, 'role': 'phase'}]}]
    path.write_text(json.dumps(data), encoding='utf-8')
    store.session.fields = {'extensions': {'project': {'version': 2, 'data': 'Keep'}}}
    merged = merge_tab(store, load_session(path, service))
    whole = tmp_path / 'full.xrdproject'
    write_session(whole, merged.store, RadiationSettings())
    assert read_manifest(whole)['extensions'] == store.session.fields['extensions']
    restored = load_session(whole, service).store
    write_session(path, restored, RadiationSettings(), scope=VIEWER)
    saved = read_manifest(path)
    assert saved['extensions'] == data['extensions']
    assert saved['tabs'][0]['extensions'] == data['tabs'][0]['extensions']
    assert saved['tabs'][0]['results'] == data['tabs'][0]['results']


@pytest.mark.parametrize('bad', ['required', 'tab', 'source', 'invalid', 'broken', 'duplicate', 'numbers'])
def test_invalid_or_required_data_rejected_before_loading(project, tmp_path, bad):
    store, service, *_ = project
    target = tmp_path / 'invalid.xrdproject'
    data = snapshot(store, RadiationSettings(), target)
    if bad == 'required':
        data['required_features'] = ['analysis.future.v4']
    elif bad == 'tab':
        data['tabs'][1]['required_features'] = ['preview.v99']
    elif bad == 'source':
        data['documents'][0]['version'] = 999
    elif bad == 'invalid':
        data['extensions'] = {'bad': {'version': True, 'data': []}}
    elif bad == 'broken':
        data['results'] = [{'id': 'r', 'kind': 'xyz', 'version': 1, 'data': {},
                            'references': [{'uid': 'missing', 'role': 'sample'}]}]
    elif bad == 'duplicate':
        data['tabs'].append(data['tabs'][0])
    else:
        data['extensions'] = {'huge': {'version': 1, 'data': 'overflow'}}
    target.write_text(json.dumps(data).replace('"overflow"', '1e1000'), encoding='utf-8')
    before = target.read_bytes()
    with pytest.raises(SessionFormatError):
        load_session(target, service)
    assert target.read_bytes() == before


def test_real_schema_seven_with_old_plot_settings(project, tmp_path):
    store, service, *_ = project
    path = tmp_path / 'old.xrdproject'
    data = snapshot(store, RadiationSettings(), path, application={'renderer': 'matplotlib'})
    data['schema_version'] = 7
    data['tabs'] = [t for t in data['tabs'] if t['kind'] != 'rietveld']
    data['application']['renderer'] = 'matplotlib'
    for doc in data['documents']:
        doc.pop('version')
        doc.pop('source_format', None)
    for tab in data['tabs']:
        tab.pop('version')
    fields = next(t for t in data['tabs'] if t['kind'] == POLES)['state']['fields']['calculated']['fields']
    fields['matplotlib_view'] = encode(((-1., 1.), (-2., 2.)))
    fields['pyqtgraph_view'] = None
    path.write_text(json.dumps(data), encoding='utf-8')
    old = load_session(path, service)
    assert old.store.poles.calculated.pyqtgraph_view == ((-1., 1.), (-2., 2.))
    write_session(path, old.store, old.radiation)
    assert 'matplotlib' not in path.read_text(encoding='utf-8')
