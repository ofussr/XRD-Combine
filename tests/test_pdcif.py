"""Small self-contained powder CIFs. No external measurements or parser dependencies."""
import json
import numpy as np
import pytest

from pole_fixtures import CIF_TEXT
from test_sessions import files
from xrd_workbench.io import read_cif_blocks, read_cif_data, read_pdcif, read_scan_file
from xrd_workbench.io.session_codec import SessionFormatError
from xrd_workbench.models.correction import CorrectionRequest
from xrd_workbench.models.data_errors import XRDDataError
from xrd_workbench.models.project import CIF, SCAN, ProjectStore, RIETVELD, VIEWER
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.services.correction import apply_correction
from xrd_workbench.services.pdcif import apply_weights, initialize_series, phase_selection, select_radiation
from xrd_workbench.services.sessions import load_session, write_session
from xrd_workbench.services.whole_pattern import _validated_input


def source(tmp_path, text, suffix=".cif"):
    path = tmp_path / ("пример" + suffix)
    path.write_text(text, encoding="utf-8-sig")
    return path


PROFILE = """data_a
_pd_block_id sample#1
_diffrn_radiation_wavelength 1.54
loop_
_pd_phase_id
_pd_phase_block_id
_pd_phase_mass_%
1 Si#a 100.0(1)
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_d_spacing
_pd_refln_phase_id
1 1 1 3.14 1
loop_
_pd_meas_2theta_scan
_pd_proc_intensity_total
_pd_proc_ls_weight
_pd_calc_intensity_total
_pd_proc_intensity_bkg_calc
25 150 0.25 149 5
24 140 1 141 4
23 130 0 128 3
22 120 . 117 2
21 ? 9 109 1
20 100 4 99 0
19 90 1 90 0
"""
PHASE = CIF_TEXT + "_pd_block_id Si#a # a comment\n_pd_phase_name 'Phase A'\n"
SECOND = PROFILE.replace("data_a", "data_b").replace("#1", "#2").replace("Si#a", "Si#b")
PHASE2 = PHASE.replace("data_Si", "data_other").replace("Si#a", "Si#b").replace("Phase A", "Phase B")


def test_basic_structure_and_split_api(tmp_path):
    p = source(tmp_path, CIF_TEXT + "_pd_meas_2theta_range_min 10\n_pd_proc_ls_prof_wR_factor .05\n")
    assert [doc.kind for doc in files().load_path(ProjectStore(), p)] == [CIF]
    with pytest.raises(XRDDataError, match="No powder"):
        read_scan_file(p)
    p = source(tmp_path, PHASE + PROFILE)
    assert [b.block_name for b in read_cif_blocks(p)] == ["Si", "a"]
    with pytest.raises(XRDDataError) as error:
        read_cif_data(p)
    assert error.value.code == "cif_multiple_blocks"


def test_single_mixed_block_and_reverse_link(tmp_path):
    for text in (PHASE + PROFILE[PROFILE.index("loop_\n_refln"):],
                 PHASE + "_pd_block_diffractogram_id sample#1\n" +
                 PROFILE[:PROFILE.index("loop_")] + PROFILE[PROFILE.index("loop_\n_refln"):]):
        phase, scan = files().load_path(ProjectStore(), source(tmp_path, text))
        assert phase.payload.crystal.atoms and phase.payload.diffraction.atoms
        assert scan.payload.metadata["pdcif"]["phase_ids"] == ["Si#a"]


@pytest.mark.parametrize("suffix", [".CIF", ".pdCIF"])
def test_sorted_columns_and_weights(tmp_path, suffix):
    scan, = read_scan_file(source(tmp_path, PROFILE, suffix))
    info = scan.metadata["pdcif"]
    assert info["missing"] == ["Si#a"]
    assert info["omitted"] == 1
    assert info["phases"][0]["mass"] == "100.0(1)"
    assert info["reflections"][0]["hkl"] == ("1", "1", "1")
    np.testing.assert_array_equal(scan.x, [19, 20, 22, 23, 24, 25])
    np.testing.assert_array_equal(info["difference"], [0, 1, 3, 2, -1, 1])
    np.testing.assert_array_equal(info["background"], [0, 0, 2, 3, 4, 5])
    np.testing.assert_array_equal(info["sigma"], [1, .5, 0, 0, 1, 2])
    opts = {"excluded": [(20, 20)]}
    apply_weights(scan, scan.x + 1, opts)
    assert opts["excluded"] == [(20, 20), (23, 24)]
    _, _, use, weights = _validated_input(scan.x + 1, scan.y, **opts)
    np.testing.assert_array_equal(use, [False, True, False, False, True, True])
    np.testing.assert_array_equal(weights, [2, 1, .5])
    corrected = apply_correction(scan, CorrectionRequest(x_shift=.2, y_factor=3, y_shift=1))
    copied = corrected.metadata["pdcif"]
    np.testing.assert_array_equal(copied["sigma"], info["sigma"]*3)
    np.testing.assert_allclose(corrected.y - copied["calculated"], copied["difference"])


def test_dotted_cif_and_point_join(tmp_path):
    p = source(tmp_path, """data_dual
loop_
_pd_meas.diffractogram_id
_pd_meas.point_id
_pd_meas.2theta_scan
a 1 20
b 1 30
b 2 31
a 2 21
loop_
_pd_proc.diffractogram_id
_pd_proc.point_id
_pd_proc.intensity_total
b 2 104.0(4)
b 1 3.55e1(12)
a 2 12.4(6)
a 1 8(1)
loop_
_pd_calc.diffractogram_id
_pd_calc.point_id
_pd_calc.intensity_total
b 1 34
a 2 12
a 1 7
b 2 103
""")
    a, b = read_pdcif(p)
    np.testing.assert_allclose(a.metadata["pdcif"]["sigma"], [1, .6])
    np.testing.assert_allclose(b.metadata["pdcif"]["sigma"], [1.2, .4])
    np.testing.assert_allclose(b.metadata["pdcif"]["difference"], [1.5, 1])
    np.testing.assert_allclose(a.y, [8, 12.4])
    assert (a.name, b.name) == ("a", "b")


def test_two_grids_no_borrowing(tmp_path):
    p = source(tmp_path, """data_two
_pd_meas_2theta_range_min 10
_pd_meas_2theta_range_max 11
_pd_meas_2theta_range_inc .5
_pd_meas_step_count_time 2
_pd_proc_2theta_range_min 20
_pd_proc_2theta_range_max 22
_pd_proc_2theta_range_inc 1
loop_
_pd_meas_counts_total
10 20 30
loop_
_pd_proc_intensity_total
_pd_calc_intensity_total
_pd_proc_intensity_total_su
1 2 .3
3 4 .5
5 7 .1
""")
    raw, proc = read_pdcif(p)
    np.testing.assert_allclose(raw.x, [10, 10.5, 11])
    np.testing.assert_allclose(proc.x, [20, 21, 22])
    assert raw.metadata["pdcif"]["count_time"] == 2
    assert "calculated" not in raw.metadata["pdcif"]
    assert raw.metadata["pdcif"]["sigma"] is None
    np.testing.assert_allclose(proc.metadata["pdcif"]["sigma"], [.3, .5, .1])


@pytest.mark.parametrize("bad", [
    "loop_\n_pd_meas_counts_total\n1 2 3",
    "_pd_meas_2theta_range_min 1\n_pd_meas_2theta_range_inc 1\n"
    "_pd_meas_2theta_range_max 5\nloop_\n_pd_meas_counts_total\n1 2 3",
    "loop_\n_pd_meas_2theta_scan\n_pd_meas_counts_total\n_pd_proc_ls_weight\n1 2 1 2 3 -1",
    "loop_\n_pd_data.point_id\n_pd_meas.2theta_scan\n_pd_proc.intensity_total\n1 2 1 1 3 2",
    "loop_\n_pd_meas_2theta_scan\n_pd_meas_counts_total\n1 ? 2 .",
])
def test_bad_scan_does_not_partially_import(tmp_path, bad):
    store = ProjectStore()
    with pytest.raises(ValueError):
        files().load_path(store, source(tmp_path, PHASE+"data_bad\n"+bad))
    assert not store.documents


@pytest.mark.parametrize("axis,name", [("_pd_meas_time_of_flight", "TOF"),
    ("_pd_proc_recip_len_Q", "Q"), ("_pd_proc_d_spacing", "d"),
    ("_pd_meas_position", "Position"), ("_pd_proc_energy_incident", "Energy")])
def test_non_angle_axis_is_not_two_theta(tmp_path, axis, name):
    store = ProjectStore()
    doc, = files().load_path(store, source(tmp_path, f"data_x\nloop_\n{axis}\n_pd_meas_counts_total\n1 2 3 4"))
    assert doc.payload.axis_name == name
    assert store.can_assign(doc.uid, VIEWER) and not store.can_assign(doc.uid, RIETVELD)


@pytest.mark.parametrize("text", [
    PROFILE.replace("_pd_block_id", "_diffrn_radiation_probe neutron\n_pd_block_id"),
    "data_c\nloop_\n_pd_meas_2theta_scan\n_pd_calc_intensity_total\n1 2 3 4",
    "data_c\nloop_\n_pd_meas_2theta_scan\n_pd_proc_intensity_total\n_pd_proc_ls_weight\n1 2 0 3 4 0",
])
def test_view_only_profiles(tmp_path, text):
    store = ProjectStore()
    doc, = files().load_path(store, source(tmp_path, text))
    assert store.can_assign(doc.uid, VIEWER) and not store.can_assign(doc.uid, RIETVELD)
    with pytest.raises(ValueError):
        apply_weights(doc.payload, doc.payload.x, {})


def test_multiblock_reopen_and_reorder(tmp_path):
    p = source(tmp_path, PROFILE + PHASE2 + PHASE + SECOND)
    store, service = ProjectStore(), files()
    docs = service.load_path(store, p)
    assert len(docs) == 4 and [d.kind for d in docs] == [CIF, CIF, SCAN, SCAN]
    assert all(a is b for a, b in zip(docs, service.load_path(store, p)))
    assert phase_selection(docs[2].payload, docs[:2])[0] is docs[1]
    for doc in docs:
        store.assign(doc.uid, RIETVELD, additive=True)
    state = store.instance(RIETVELD).state
    initialize_series(state, store.documents, set(state.scans))
    assert [r.phase_uids for r in state.patterns] == [[docs[1].uid], [docs[0].uid]]
    saved = tmp_path/"scan.xrdproject"
    write_session(saved, store, RadiationSettings())
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert all(d["required_features"] == ["pdcif.v1"] for d in data["documents"])
    assert "intensity_bkg_calc" not in saved.read_text(encoding="utf-8")
    again = load_session(saved, service).store
    assert [r.phase_uids for r in again.instance(RIETVELD).state.patterns] == [
        [docs[1].uid], [docs[0].uid]]
    p.write_text(SECOND+PHASE+PHASE2+PROFILE, encoding="utf-8")
    reordered = load_session(saved, service, resolver=lambda issue: (p, True)).store
    assert reordered.documents[docs[2].uid].payload.metadata["pdcif"]["block_id"] == "sample#1"
    assert reordered.documents[docs[1].uid].payload.block_id == "Si#a"
    assert len(service.load_path(reordered, p)) == len(reordered.documents) == 4
    data["documents"][2]["recipe"]["profile_id"] = 2
    saved.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SessionFormatError):
        load_session(saved, service)


def test_repeated_complete_sequences_and_ambiguous_link(tmp_path):
    docs = files().load_path(ProjectStore(), source(tmp_path, (PHASE + PROFILE)*2))
    assert len(set(d.uid for d in docs)) == 4
    assert phase_selection(docs[3].payload, docs[:2])[0] is docs[1]
    with pytest.raises(XRDDataError, match="Ambiguous"):
        read_pdcif(source(tmp_path, PHASE + PHASE + PROFILE))


def test_custom_wavelength_and_protected_existing_tab(tmp_path):
    a, = read_pdcif(source(tmp_path, PROFILE))
    settings = RadiationSettings()
    assert select_radiation([a], settings, empty=False)
    assert settings.profile_key == "cu_ka1"
    assert not select_radiation([a], settings, empty=True)
    assert settings.lines()[0][1] == 1.54
    assert select_radiation([a, read_pdcif(source(tmp_path, SECOND.replace("1.54", "1.2")))[0]],
                            settings, empty=True)
    assert settings.lines()[0][1] == 1.54


@pytest.mark.parametrize("axis", ["_pd_proc_recip_len_Q", "_pd_proc_d_spacing"])
def test_monochromatic_conversion_tracks_error_bars(tmp_path, axis):
    from xrd_workbench.models.viewer import d_to_two_theta
    two = [2*np.pi/d if axis.endswith("Q") else d for d in (1., 2.)]
    p = source(tmp_path, f"""data_mono
_diffrn_radiation_wavelength 1
loop_
{axis}
_pd_proc_intensity_total
_pd_calc_intensity_total
_pd_proc_ls_weight
{two[0]} 10 8 1
{two[1]} 21 20 4
""")
    scan, = read_pdcif(p)
    assert scan.axis_name == "2Theta"
    np.testing.assert_allclose(scan.x, d_to_two_theta([2., 1.], 1))
    np.testing.assert_allclose(scan.y, [21, 10])
    info = scan.metadata["pdcif"]
    np.testing.assert_allclose(info["columns"][axis.lower()], two[::-1])
    np.testing.assert_allclose(info["sigma"], [.5, 1])
    np.testing.assert_allclose(info["difference"], [1, 2])


def test_damaged_phase_keeps_profile_and_warning(tmp_path):
    p = source(tmp_path, PHASE.replace("_cell_length_a 5.431", "_cell_length_a -1") + PROFILE)
    doc, = files().load_path(ProjectStore(), p)
    info = doc.payload.metadata["pdcif"]
    assert doc.kind == SCAN and info["missing"] == ["Si#a"]
    assert info["phase_warnings"] and not info["phase_ids"]


def test_relocate_legacy_worked_example(tmp_path):
    from xrd_workbench.application_resources import example_project
    data = json.loads(example_project("solved").read_text(encoding="utf-8"))
    for doc in data["documents"]:
        ref = doc["source"]
        ref["absolute"] = str(tmp_path / "old" / "examples" / "refinement" / ref["relative"])
        ref["relative"] = None
    scan = data["documents"][0]
    scan["source"]["absolute"] = scan["source"]["absolute"].replace(".pdcif", ".xrdml")
    scan["source"]["sha256"] = "764c0f55eda673d4da1b08d06989cd97329c2ee55c04c24d13f54d09c5f5aa07"
    scan["recipe"].pop("profile_id")
    scan["recipe"]["index"] = 1
    scan["source_format"] = "XRDML"
    scan.pop("required_features")
    saved = tmp_path/"legacy.xrdproject"
    saved.write_text(json.dumps(data), encoding="utf-8")
    store = load_session(saved, files()).store
    assert len(store.instance(RIETVELD).session_fields["results"]) == 7
    assert store.documents[scan["uid"]].source.suffix == ".pdcif"
    write_session(saved, store, RadiationSettings())
    again = load_session(saved, files()).store
    assert len(again.documents) == 3
    assert again.documents[scan["uid"]].payload.y.size == 5001


def test_phase_ids_are_local_to_each_file(tmp_path):
    store = ProjectStore()
    rows = []
    service = files()
    state = store.instance(RIETVELD).state
    for i in range(2):
        p = tmp_path / f"series{i}.cif"
        p.write_text(PHASE+PROFILE, encoding="utf-8")
        phase, scan = service.load_path(store, p)
        for doc in (phase, scan):
            store.assign(doc.uid, RIETVELD, additive=True)
        initialize_series(state, store.documents, {phase.uid, scan.uid})
        rows.append([phase.uid])
    assert [row.phase_uids for row in state.patterns] == rows
