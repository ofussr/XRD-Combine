"""Distribution of measured peaks between displayed phases."""

import math

import pytest

from xrd_workbench.models.diffraction import ReflectionRow
from xrd_workbench.services.phase_assignment import (
    AMBIGUOUS, OVERLAP, UNEXPLAINED, UNIQUE, MatchSettings, MeasuredPeak,
    PhaseReflections, axis_kind, match_peaks, phase_name_from_cif, to_two_theta,
    width_to_two_theta,
)

WAVELENGTH = 1.54056


def row(two_theta, hkl, intensity=100.0):
    d = WAVELENGTH / (2 * math.sin(math.radians(two_theta / 2)))
    label = f"({hkl[0]} {hkl[1]} {hkl[2]})"
    return ReflectionRow(label, d, two_theta, "Kα1", WAVELENGTH, 1.0, 1, None, intensity, (hkl,))


def peak(number, two_theta, fwhm=0.1, error=0.002):
    return MeasuredPeak(number, two_theta, fwhm, error)


A = PhaseReflections("a", "Alpha", (row(30.0, (1, 1, 1)), row(50.0, (2, 2, 0)),
                                    row(60.0, (3, 1, 1), 40.0)))
B = PhaseReflections("b", "Beta", (row(35.0, (1, 0, 0)), row(50.02, (1, 1, 0)),
                                   row(70.0, (2, 0, 0), 30.0)))


def test_four_cases_characteristic_shared_and_foreign_peaks():
    result = match_peaks([peak(1, 30.01), peak(2, 35.0), peak(3, 50.01), peak(4, 42.0)], [A, B])
    status = {m.peak.number: m.status for m in result.matches}
    assert status == {1: UNIQUE, 2: UNIQUE, 3: OVERLAP, 4: UNEXPLAINED}
    shared = next(m for m in result.matches if m.peak.number == 3)
    assert {c.phase_uid for c in shared.candidates} == {"a", "b"}
    first = next(m for m in result.matches if m.peak.number == 1).candidates[0]
    assert first.hkl == (1, 1, 1) and first.delta == pytest.approx(0.01)
    assert first.significance(peak(1, 30.01)) == pytest.approx(5.0)
    assert result.families("a") == ("{1 1 1}", "{2 2 0}")
    assert result.families("b") == ("{1 0 0}", "{1 1 0}")


def test_reflection_goes_to_the_nearest_of_two_peaks():
    result = match_peaks([peak(1, 29.97), peak(2, 30.01)], [A])
    status = {m.peak.number: m.status for m in result.matches}
    assert status == {1: UNEXPLAINED, 2: UNIQUE}


def test_several_families_of_one_phase_are_ambiguous_not_overlap():
    close = PhaseReflections("c", "Gamma", (row(40.0, (2, 1, 0)), row(40.03, (1, 1, 2))))
    result = match_peaks([peak(1, 40.015)], [close])
    assert result.matches[0].status == AMBIGUOUS


def test_tolerance_uses_largest_of_sigma_fwhm_and_floor():
    settings = MatchSettings(fwhm_fraction=0.5, sigma_factor=3.0, minimum_tolerance=0.02)
    assert settings.tolerance(peak(1, 30, fwhm=0.1, error=0.001)) == pytest.approx(0.05)
    assert settings.tolerance(peak(1, 30, fwhm=0.01, error=0.001)) == pytest.approx(0.02)
    assert settings.tolerance(peak(1, 30, fwhm=0.01, error=0.02)) == pytest.approx(0.06)
    assert settings.tolerance(MeasuredPeak(1, 30, 0.1, None)) == pytest.approx(0.05)


def test_weak_reflections_below_threshold_are_ignored_and_cell_phases_kept():
    weak = PhaseReflections("w", "Weak", (row(30.0, (1, 1, 1)), row(45.0, (2, 0, 0), 0.5)))
    result = match_peaks([peak(1, 45.0)], [weak], MatchSettings(minimum_intensity=1.0))
    assert result.matches[0].status == UNEXPLAINED
    cell_only = PhaseReflections("c", "Cell", (row(45.0, (2, 0, 0), None),))
    result = match_peaks([peak(1, 45.0)], [cell_only], MatchSettings(minimum_intensity=1.0))
    assert result.matches[0].status == UNIQUE


def test_common_shift_is_reported_only_when_it_exceeds_the_scatter():
    phase = PhaseReflections("s", "Shifted", tuple(row(t, (i, 0, 0)) for i, t in
                                                   enumerate((25.0, 35.0, 45.0, 55.0), 1)))
    shifted = [peak(i, t - 0.04) for i, t in enumerate((25.0, 35.0, 45.0, 55.0), 1)]
    hint = match_peaks(shifted, [phase]).shift
    assert hint is not None and hint.shift == pytest.approx(-0.04) and hint.count == 4
    scattered = [peak(i, t + d) for i, (t, d) in
                 enumerate(zip((25.0, 35.0, 45.0, 55.0), (0.03, -0.03, 0.02, -0.02)), 1)]
    assert match_peaks(scattered, [phase]).shift is None


def test_unexplained_alpha2_companion_is_hinted():
    ratio = 1.54443 / WAVELENGTH
    alpha2 = math.degrees(2 * math.asin(ratio * math.sin(math.radians(25.0))))
    result = match_peaks([peak(1, 50.0), peak(2, alpha2)], [A], alpha2_ratio=ratio)
    assert {m.peak.number: m.status for m in result.matches} == {1: UNIQUE, 2: UNEXPLAINED}
    assert result.alpha2_hints == {2: 1}


def test_axis_conversions():
    assert axis_kind("2Theta") == "two_theta"
    assert axis_kind("Theta") == "theta"
    assert axis_kind("d") == "d"
    assert axis_kind("Omega") is None
    assert to_two_theta(15.0, "theta", WAVELENGTH) == 30.0
    d = WAVELENGTH / (2 * math.sin(math.radians(15.0)))
    assert to_two_theta(d, "d", WAVELENGTH) == pytest.approx(30.0)
    width_d = 0.001
    expected = math.degrees(2 * math.tan(math.radians(15.0)) * width_d / d)
    assert width_to_two_theta(width_d, d, "d", WAVELENGTH) == pytest.approx(expected)
    assert width_to_two_theta(0.05, 15.0, "theta", WAVELENGTH) == pytest.approx(0.1)


class _Cif:
    def __init__(self, values):
        self.values = values

    def get(self, name, default=None):
        return self.values.get(name, default)


def test_phase_name_from_cif_prefers_declared_names():
    assert phase_name_from_cif(_Cif({"_chemical_name_mineral": "Rutile",
                                     "_chemical_name_common": "titania"})) == "Rutile"
    assert phase_name_from_cif(_Cif({"_chemical_name_common": "  Silicon \n powder "})) == \
        "Silicon powder"
    assert phase_name_from_cif(_Cif({"_chemical_name_mineral": "?"})) is None
    assert phase_name_from_cif(None) is None


# ------------------------------------------------------------------ Qt workflow
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch

from qt_test_support import PYSIDE_AVAILABLE
from qt_workbench_harness import ui  # noqa: F401  (fixture)
from xrd_workbench.models.diffraction import DiffractionStructure
from xrd_workbench.models.project import VIEWER
from xrd_workbench.models.scan import Scan1D

qt = pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")


def cubic_phase(ui, name, a):
    structure = DiffractionStructure(name, (a, a, a, 90, 90, 90), [], ["x,y,z"], cell_only=True)
    doc = ui.store.add_cell_phase(SimpleNamespace(name=name, source=ui.root / f"{name}.cell",
                                                  diffraction=structure, crystal=None))
    ui.store.assign(doc.uid, VIEWER, True)
    return doc


def scan_with_peaks(ui, centres, *, refined=True):
    x = np.linspace(10, 80, 701)
    doc = ui.store.add_scan(Scan1D("mixture", x, np.ones_like(x), ui.root / "mixture.xy",
                                   axis_name="2Theta"))
    ui.store.assign(doc.uid, VIEWER, True)
    analysis = ui.viewer.analysis
    numbers = []
    for centre in centres:
        support = np.array([centre - .1, centre, centre + .1])
        numbers.append(analysis.add_peak(
            doc.uid, "2Theta", source_center=centre, source_x=support,
            source_background=np.zeros(3), source_profile=np.array([50., 100., 50.]),
            source_height=100., source_area=10., source_fwhm=.1, refined=refined,
            errors={"center": .002} if refined else {}).number)
    ui.viewer.select_uid(doc.uid)
    ui.app.processEvents()
    return doc, numbers


def two_theta(ui, d):
    wavelength = ui.viewer.radiation_settings.lines()[0][1]
    return math.degrees(2 * math.asin(wavelength / (2 * d)))


@qt
def test_distribution_proposes_and_assigns_unique_peaks(ui):
    first = cubic_phase(ui, "Alpha", 4.0)
    second = cubic_phase(ui, "Beta", 4.4)
    # Alpha (1 1 1), Beta (1 1 0), and a foreign peak at 48°.
    centres = [two_theta(ui, 4.0 / math.sqrt(3)), two_theta(ui, 4.4 / math.sqrt(2)), 48.0]
    scan, numbers = scan_with_peaks(ui, centres)
    ui.viewer.open_peak_table()
    table = ui.viewer._peak_table_dialogs[scan.uid]
    assert table.phases_button.isEnabled()
    table.phases_button.click()
    dialog = ui.viewer._phase_assignment_dialogs[scan.uid]
    assert dialog.wait_until_ready()
    status = {m.peak.number: m.status for m in dialog.result.matches}
    assert status == {numbers[0]: UNIQUE, numbers[1]: UNIQUE, numbers[2]: UNEXPLAINED}
    assert sorted(dialog.checked_assignments()) == sorted([
        (numbers[0], first.uid, 1, 1, 1), (numbers[1], second.uid, 1, 1, 0)])
    assert "Unexplained, peak 3" in dialog.report_text()
    dialog.assign_button.click()
    analysis = ui.viewer.analysis
    assert analysis.peak(numbers[0], scan.uid).hkl_assignments == ((first.uid, 1, 1, 1),)
    assert analysis.peak(numbers[1], scan.uid).hkl_assignments == ((second.uid, 1, 1, 0),)
    assert analysis.peak(numbers[2], scan.uid).hkl_assignments == ()
    # Already assigned proposals are shown but no longer offered.
    assert dialog.checked_assignments() == []
    assert not dialog.assign_button.isEnabled()
    rows = dialog.report_rows()
    assert rows[0][1] == "mixture" and any("Alpha" in str(r) for r in rows)


@qt
def test_hidden_phases_are_ignored_and_changed_peaks_block_assignment(ui):
    shown = cubic_phase(ui, "Alpha", 4.0)
    hidden = cubic_phase(ui, "Beta", 4.4)
    ui.viewer.items[hidden.uid].visible = False
    scan, numbers = scan_with_peaks(ui, [two_theta(ui, 4.0 / math.sqrt(3))])
    ui.viewer.open_phase_assignment(scan.uid)
    dialog = ui.viewer._phase_assignment_dialogs[scan.uid]
    dialog.wait_until_ready()
    assert [p.uid for p in dialog.result.phases] == [shown.uid]
    ui.viewer.analysis.update_peak(numbers[0], scan_uid=scan.uid, source_center=30.0)
    ui.app.processEvents()
    assert not dialog.assign_button.isEnabled()
    dialog._valid = True  # even if forced, the page re-checks before applying
    dialog.assign_requested.emit([(numbers[0], shown.uid, 1, 1, 1)])
    assert ui.viewer.analysis.peak(numbers[0], scan.uid).hkl_assignments == ()


@qt
def test_unrefined_peaks_require_do_fit(ui):
    cubic_phase(ui, "Alpha", 4.0)
    scan, _numbers = scan_with_peaks(ui, [38.0], refined=False)
    ui.viewer.open_peak_table()
    assert not ui.viewer._peak_table_dialogs[scan.uid].phases_button.isEnabled()
    with patch("xrd_workbench.ui_qt.viewer.analysis.QMessageBox.information") as message:
        ui.viewer.open_phase_assignment(scan.uid)
    assert message.called and scan.uid not in ui.viewer._phase_assignment_dialogs


CIF = """data_test
_chemical_formula_sum 'Si'
{name}_cell_length_a 4.0
_cell_length_b 4.0
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
'x,y,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 0 0 0
"""


@qt
def test_phase_name_comes_from_cif_or_is_asked_once(ui):
    named = ui.root / "named.cif"
    named.write_text(CIF.format(name="_chemical_name_mineral 'Testite'\n"), encoding="utf-8")
    plain = ui.root / "plain.cif"
    plain.write_text(CIF.format(name=""), encoding="utf-8")
    docs = ui.window.import_paths([str(named), str(plain)], workspace=VIEWER)
    by_source = {doc.source.name: doc for doc in docs}
    scan, _numbers = scan_with_peaks(ui, [two_theta(ui, 4.0 / math.sqrt(3))])
    with patch("xrd_workbench.ui_qt.viewer.analysis.QInputDialog.getText",
               return_value=("Silicon test", True)) as ask:
        ui.viewer.open_phase_assignment(scan.uid)
    assert ask.call_count == 1
    assert ui.store.documents[by_source["named.cif"].uid].name == "Testite"
    assert ui.store.documents[by_source["plain.cif"].uid].name == "Silicon test"
    dialog = ui.viewer._phase_assignment_dialogs[scan.uid]
    dialog.wait_until_ready()
    assert {p.name for p in dialog.result.phases} == {"Testite", "Silicon test"}
    dialog.close()
    ui.app.processEvents()
    with patch("xrd_workbench.ui_qt.viewer.analysis.QInputDialog.getText") as ask:
        ui.viewer.open_phase_assignment(scan.uid)
    assert not ask.called


def _accept_cell_phase_dialog(dialog):
    dialog._accept()
    return dialog.result()


@qt
def test_cell_refinement_creates_cell_phase_and_moves_hkl(ui):
    from PySide6.QtWidgets import QMessageBox
    alpha = cubic_phase(ui, "Alpha", 4.0)
    hkls = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0)]
    refined_a = 4.01
    centres = [two_theta(ui, refined_a / math.sqrt(h * h + k * k + l * l)) for h, k, l in hkls]
    scan, numbers = scan_with_peaks(ui, centres)
    ui.viewer.open_phase_assignment(scan.uid)
    assignment = ui.viewer._phase_assignment_dialogs[scan.uid]
    assignment.wait_until_ready()
    assignment.fwhm_spin.setValue(3.0)          # ±0.3°: the CIF cell is 0.25 % too small
    assert all(m.status == UNIQUE for m in assignment.result.matches)
    # The first peak is already assigned by hand: it is used as given.
    ui.viewer.analysis.assign_hkl(scan.uid, numbers[0], (alpha.uid, 0, 0, 1))
    ui.app.processEvents()
    assert assignment.current_phase_uid() == alpha.uid
    assert assignment.refine_button.isEnabled()
    with patch("xrd_workbench.ui_qt.viewer.analysis.QMessageBox.question",
               return_value=QMessageBox.StandardButton.No) as asked:
        assignment.refine_button.click()
    refinement = ui.viewer._cell_refinement_dialogs[scan.uid]
    assert asked.called == (assignment.result.shift is not None)
    assert not refinement.zero_check.isChecked()
    assert [r.hkl for r in refinement.rows] == [(0, 0, 1), *hkls[1:]]
    result = refinement.refinement
    assert result.cell[0] == pytest.approx(refined_a, abs=1e-6)
    assert result.cell[1] == result.cell[0] == result.cell[2]   # cubic metric, P1 operations
    assert not refinement.rules_from_group
    assert not refinement.cif_button.isEnabled()                 # not a CIF file
    # Unticking a reflection refines again on the rest.
    refinement.set_checked(4, False)
    assert len(refinement.refinement.observations) == 4

    with patch("xrd_workbench.ui_qt.project_panel.CellPhaseDialog.exec",
               _accept_cell_phase_dialog):
        refinement.create_button.click()
    created = [d for d in ui.store.documents.values() if d.name == "Alpha (refined)"]
    assert len(created) == 1
    new_uid = created[0].uid
    assert created[0].payload.cell[0] == pytest.approx(refined_a, abs=1e-6)
    assert created[0].payload.setting.number == 221
    analysis = ui.viewer.analysis
    assert analysis.peak(numbers[0], scan.uid).hkl_assignments == ((new_uid, 0, 0, 1),)
    assert analysis.peak(numbers[1], scan.uid).hkl_assignments == ((new_uid, 1, 1, 0),)
    assert analysis.peak(numbers[4], scan.uid).hkl_assignments == ()   # unticked
    # The new phase is shown: both windows now refuse to act on stale data.
    assert not refinement.create_button.isEnabled()
    assert not assignment.refine_button.isEnabled()


@qt
def test_common_shift_offers_zero_refinement(ui):
    from PySide6.QtWidgets import QMessageBox
    cubic_phase(ui, "Alpha", 4.0)
    hkls = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1)]
    centres = [two_theta(ui, 4.0 / math.sqrt(h * h + k * k + l * l)) + 0.04 for h, k, l in hkls]
    scan, _numbers = scan_with_peaks(ui, centres)
    ui.viewer.open_phase_assignment(scan.uid)
    assignment = ui.viewer._phase_assignment_dialogs[scan.uid]
    assignment.wait_until_ready()
    assert assignment.result.shift is not None
    with patch("xrd_workbench.ui_qt.viewer.analysis.QMessageBox.question",
               return_value=QMessageBox.StandardButton.Yes):
        assignment.refine_button.click()
    refinement = ui.viewer._cell_refinement_dialogs[scan.uid]
    assert refinement.zero_check.isChecked()
    result = refinement.refinement
    assert result.zero_refined
    assert result.zero == pytest.approx(0.04, abs=1e-6)
    assert result.cell[0] == pytest.approx(4.0, abs=1e-6)
    assert "Zero shift" in refinement.summary_text()


@qt
def test_multi_cif_import_starts_one_complete_frame(ui, monkeypatch):
    from qt_workbench_harness import settle
    from PySide6.QtWidgets import QMessageBox
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    paths = []
    for i in range(2):
        p = ui.root / f"phase{i}.cif"
        p.write_text(CIF.format(name=f"_chemical_name_mineral 'Test{i}'\n"), encoding="utf-8")
        paths.append(str(p))
    paths.insert(1, str(ui.root / "missing.cif"))
    frames = []
    draw = ui.viewer._draw

    def trace(*args, **kwargs):
        frames.append((set(ui.viewer._phase_payloads), len(ui.viewer._pending_row_jobs)))
        return draw(*args, **kwargs)

    monkeypatch.setattr(ui.viewer, "_draw", trace)
    docs = ui.window.import_paths(paths, workspace=VIEWER)
    ids = {doc.uid for doc in docs}
    assert len(ids) == 2 and len(warnings) == 1
    assert frames == [(ids, 0)]
    settle(ui)
    assert ids <= ui.viewer._row_cache.keys()
    ui.store.assign(docs[0].uid, VIEWER, False)
    assert set(ui.viewer._phase_payloads) == {docs[1].uid}
