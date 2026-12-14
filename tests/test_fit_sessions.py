"""Saving and reloading refined analysis (session schema 3) and older files."""
import json

import numpy as np
import pytest

from test_sessions import project, files  # noqa: F401  (pytest fixtures)
from xrd_workbench.models.background import BackgroundAnchors, FittedBackground
from xrd_workbench.models.project import VIEWER
from xrd_workbench.services.analysis import (
    BackgroundSettings, recalculate_background, refit_analysis,
)
from xrd_workbench.services.sessions import SCHEMA_VERSION, load_session, write_session


def _add_peak(store, uid, x, **extra):
    return store.analysis.add_peak(
        uid, '2Theta', source_center=float(x[len(x) // 2]), source_x=x[:3],
        source_background=np.zeros(3), source_profile=np.zeros(3), source_height=10.0,
        source_area=3.0, source_fwhm=.3, **extra)


def test_refined_analysis_round_trips(project, tmp_path):
    store, service, source, *_ = project
    scan = source.payload
    peak = _add_peak(store, source.uid, scan.x, refined=False, hint_level=1.0)
    settings = BackgroundSettings(.5, rejected_steps=(float(scan.x[10]),),
                                  ignored=((float(scan.x[5]), float(scan.x[8])),))
    recalculate_background(store.analysis, source.uid, scan, .5, settings=settings)
    store.analysis.set_symmetric_only(source.uid, peak.number, True)
    saved = store.analysis.peak(peak.number)
    background = store.analysis.background_for(source.uid, '2Theta')
    assert isinstance(background, FittedBackground) and saved.refined
    path = tmp_path / 'refined.xrdproject'
    write_session(path, store, store.instance(VIEWER).radiation)
    assert json.loads(path.read_text(encoding="utf-8"))['schema_version'] == 8
    restored = load_session(path, service).store
    peak2 = restored.analysis.peak(peak.number)
    assert peak2.refined and peak2.symmetric_only and peak2.hint_level == 1.0
    assert peak2.errors == saved.errors
    assert saved.max_fwhm is not None and peak2.max_fwhm == saved.max_fwhm
    back2 = restored.analysis.background_for(source.uid, '2Theta')
    assert isinstance(back2, FittedBackground)
    assert back2.rejected_steps == settings.rejected_steps and back2.ignored == settings.ignored
    np.testing.assert_allclose(back2.values(scan.x), background.values(scan.x))


def test_schema_2_file_keeps_its_anchor_background_until_recalculated(project, tmp_path):
    store, service, source, *_ = project
    scan = source.payload
    legacy = BackgroundAnchors('2Theta', .5, scan.x[[0, -1]], np.array([2.0, 3.0]),
                               local_levels=((float(scan.x[len(scan.x) // 2]), .5, .4, 0.),))
    store.analysis.set_background(source.uid, legacy)
    _add_peak(store, source.uid, scan.x)
    path = tmp_path / 'old.xrdproject'
    write_session(path, store, store.instance(VIEWER).radiation)
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data['tabs'] + data['documents']:
        entry.pop('version', None)
        entry.pop('source_format', None)
    data['tabs'] = [t for t in data['tabs'] if t['kind'] != 'rietveld']
    data['schema_version'] = 2      # as written by 3.0.3a1/a2
    path.write_text(json.dumps(data), encoding="utf-8")
    restored = load_session(path, service).store
    background = restored.analysis.background_for(source.uid, '2Theta')
    assert type(background) is BackgroundAnchors
    np.testing.assert_allclose(background.values(scan.x), legacy.values(scan.x))
    peak = restored.analysis.peaks_for(source.uid)[0]
    assert peak.refined and peak.errors == {} and peak.asymmetry is None
    refit_analysis(restored.analysis, source.uid, restored.documents[source.uid].payload,
                   spacing=.5)
    assert isinstance(restored.analysis.background_for(source.uid, '2Theta'), FittedBackground)


def test_newer_schema_is_rejected(project, tmp_path):
    store, service, *_ = project
    path = tmp_path / 'future.xrdproject'
    write_session(path, store, store.instance(VIEWER).radiation)
    data = json.loads(path.read_text(encoding="utf-8"))
    data['schema_version'] = SCHEMA_VERSION + 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(Exception):
        load_session(path, service)
