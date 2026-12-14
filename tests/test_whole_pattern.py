"""Verification with independently summed profiles, including heavily overlapping phases."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.special import voigt_profile

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.cell_phase import create_cell_phase_document
from xrd_workbench.space_groups import setting_from_user_text
from xrd_workbench.services.whole_pattern import (
    Geometry, Instrument, Link, Phase, Restraint, attach_structure, indexed_phase,
    parameters, refine, stages,
)
from xrd_workbench.services.joint_fit import FitCancelled
from xrd_workbench.services.powder_model import PhaseModel, unit_profile, widths
from xrd_workbench.services.quantitative import crystal_cell_mass
from xrd_workbench.services.diffraction import integrated_intensities
from xrd_workbench.io.reflections import scattering_factor_path, read_scattering_factors
from qpa_pipeline import CIFS, LINES
from indexing_fixtures import two_theta_lines
from xrd_workbench.indexing.indexing_boultif_louer import BoultifLouerSettings
from xrd_workbench.indexing.models import Peak, IndexingRequest
from xrd_workbench.indexing.service import run_indexing

X = np.arange(22., 98., .025)
INST = Instrument(U=0., W=.012, X=0., Y=0.)
BG = 130 + .7*X
SIGMA = np.sqrt(.012/(8*np.log(2)))


def phase(tmp_path, name, text=None):
    f = tmp_path / (name+".cif")
    f.write_text(text or CIFS[name], encoding="utf-8")
    return Phase(load_cif_document(f))


def pattern(p, shift=0, lines=LINES, inst=INST):
    factors = read_scattering_factors(scattering_factor_path())
    rows = integrated_intensities(p.document.diffraction, factors, lines, 15, 105)
    y = np.zeros_like(X)
    for row in rows:
        t = np.radians(row.two_theta/2)
        sigma = np.sqrt((inst.U*np.tan(t)**2+inst.V*np.tan(t)+inst.W)/(8*np.log(2)))
        gamma = (inst.X/np.cos(t)+inst.Y*np.tan(t))/2
        y += row.intensity * voigt_profile(X-row.two_theta-shift, sigma, gamma)
    return y


def test_overlapping_weights_and_signed_background(tmp_path):
    a = phase(tmp_path, "fluorite")
    b = phase(tmp_path, "b", CIFS["fluorite"].replace("5.4649", "5.467"))
    products = [crystal_cell_mass(p.document.crystal) for p in (a, b)]
    scales = [w/(m.mass*m.volume) for w, m in zip((.35, .65), products)]
    y = 400-BG + sum(s*pattern(p) for s, p in zip(scales, (a, b)))
    fit = refine(X, y, [a, b], LINES, instrument=INST, background_degree=1)
    assert fit.converged and fit.fractions == pytest.approx((.35, .65), abs=1e-8)
    np.testing.assert_allclose(fit.amplitudes, scales, rtol=1e-8)
    np.testing.assert_allclose(fit.background, 400-BG, atol=1e-6)
    assert fit.rwp < 1e-8 and fit.fraction_esd is not None
    assert fit.rank == len(fit.names) and fit.gof == pytest.approx(fit.rwp/fit.rexp)
    assert np.allclose(fit.calculated, fit.background + sum(fit.phase_curves))
    both = refine(X, y, [a, a], LINES, instrument=INST)
    assert both.fractions is None and "rank_deficient" in both.warnings


def test_caglioti_and_instrument(tmp_path):
    p = phase(tmp_path, "zincite")
    inst = Instrument(U=.011, W=.007, V=-.003, X=.012, Y=.022)
    y = BG + .001*pattern(p, .017, inst=inst)
    fit = stages(X, y, [p], LINES, [["zero", "W"], ["zero", "U", "V", "W", "X", "Y"]],
                 instrument=Instrument(X=.02, Y=.01), background_degree=2)
    assert fit.converged and len(fit.history) == 2
    assert fit.parameters["zero"] == pytest.approx(.017, abs=.0001)
    for k in ("U", "V", "W", "X", "Y"):
        assert fit.parameters[k] == pytest.approx(getattr(inst, k), abs=.0004)
    assert fit.rwp < .002
    # A configured Kβ line contributes once and shares the phase scale.
    lines = (*LINES, ("Cu Kβ", 1.39222, .08))
    scan = BG + .008*pattern(p, lines=lines)
    beta = refine(X, scan, [p], lines, instrument=INST)
    assert beta.rwp < 1e-8 and beta.amplitudes[0] == pytest.approx(.008)
    assert {t[0] for t in beta.ticks[0]} == {line[0] for line in lines}


def test_structure_and_site_symmetry(tmp_path):
    p = phase(tmp_path, "zincite")
    b = phase(tmp_path, "b", CIFS["zincite"].replace("0.88015", "0.88615").replace("0.732", "1.03"))
    y = BG + .01*pattern(b)
    params = parameters([p])
    assert "p0.O1.z" in params and "p0.O1.x" not in params
    before = p.document.crystal.atoms[-1].fractional.copy()
    fit = refine(X, y, [p], LINES, vary=["p0.O1.z", "p0.O1.B"], instrument=INST)
    assert fit.parameters["p0.O1.z"] == pytest.approx(.88615, abs=1e-6)
    assert fit.parameters["p0.O1.B"] == pytest.approx(1.03, abs=1e-5)
    assert fit.rwp < 1e-7
    np.testing.assert_equal(before, p.document.crystal.atoms[-1].fractional)
    assert "p0.O1.B" in fit.esd
    with pytest.raises(ValueError, match="symmetry-fixed"):
        refine(X, y, [p], LINES, vary=["p0.O1.x"])


@pytest.mark.parametrize("method", ["le_bail", "pawley"])
def test_structure_free(method):
    cell = (4.8, 4.8, 4.8, 90., 90., 90.)
    p = Phase(create_cell_phase_document("cube", setting_from_user_text("Pm-3m"), cell))
    q = np.unique((np.indices((6, 6, 6))**2).sum(axis=0))
    y = BG.copy()
    for n in q[(q > 0) & (q < 25)]:
        c = 2*np.rad2deg(np.arcsin(1.54056*np.sqrt(n)/(2*cell[0])))
        if X.min() < c < X.max():
            y += 40*n*voigt_profile(X-c-.02, SIGMA, 0.)
    fit = refine(X, y, [p], LINES[:1], mode=method, instrument=INST,
                 background_degree=1, vary=["zero"])
    assert fit.converged and fit.fractions is None and fit.rwp < 1e-5
    assert fit.parameters["zero"] == pytest.approx(.02, abs=1e-6)
    with pytest.raises(ValueError, match="atomic model"):
        refine(X, y, [p], LINES)


def test_weighting_and_cancellation(tmp_path):
    p = phase(tmp_path, "fluorite")
    y = BG + .002*pattern(p)
    y[10] += 1e6
    fit = refine(X, y, [p], LINES, sigma=np.ones_like(y), instrument=INST,
                 excluded=[(X[9], X[12])])
    assert fit.rwp < 1e-9 and not fit.used[10] and fit.residual[10] > 999999
    with pytest.raises(FitCancelled):
        refine(X, y, [p], LINES, cancel=lambda: True)
    with pytest.raises(ValueError):
        refine(X, y, [p], LINES, sigma=-y)
    with pytest.raises(ValueError):
        refine(X[::-1], y, [p], LINES)


def test_profile_has_unit_area_and_physical_broadening():
    x = np.arange(-100., 100., .001)
    for ratio in (.5, 1., 2.):
        assert np.trapezoid(unit_profile(x, .05, .01, ratio), x) == pytest.approx(1, abs=.0002)
    sigma, gamma = widths(np.array([60.]), 1.54056, INST, 20., .001)
    assert sigma[0] == pytest.approx(SIGMA)
    assert 2*gamma[0] == pytest.approx(np.degrees(.9*1.54056/200/np.cos(np.pi/6)+.004*np.tan(np.pi/6)))


def test_indexed_measurement_to_compatible_atomic_model(tmp_path):
    from xrd_workbench.services.full_peak_search import search_full_scan, BackgroundSettings
    from xrd_workbench.services.cell_refinement import refine_cell, Observation, rules_from_metric
    cell = (5., 5., 5., 90., 90., 90.)
    cif = """data_A
_cell_length_a 4.99
_cell_length_b 4.99
_cell_length_c 4.99
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_A_ Au 0 0 0
""".replace("_A_", "Au1")
    model = phase(tmp_path, "A", cif)
    measured = phase(tmp_path, "B", cif.replace("4.99", "5.0"))
    single = LINES[:1]
    y = BG + .005*pattern(measured, lines=single)
    found = search_full_scan(X, y, axis_name="2Theta", settings=BackgroundSettings(.3))
    # Exercise both isolated and end-to-end entry points.
    for lines in (two_theta_lines(cell, count=20), [p.center for p in found]):
        peaks = tuple(Peak(v, uncertainty=.02, peak_id=i) for i, v in enumerate(lines))
        settings = BoultifLouerSettings(systems=("cubic",))
        result = run_indexing(IndexingRequest(peaks, "boultif_louer", "two_theta",
                                             single[0][1], settings))
        candidate = result.candidates[0]
        assert candidate.cell.a == pytest.approx(5., abs=.002)
    empty = indexed_phase(candidate)
    indexed = [Observation(row.peak_id, (row.h, row.k, row.l), row.observed_position, .002)
               for row in candidate.indexed_lines]
    result = refine_cell(candidate.cell.as_tuple(), rules_from_metric(cell), indexed, single[0][1])
    fit = refine(X, y, [replace(empty, cell=result.cell)], single,
                 mode="pawley", instrument=INST, vary=["p0.a"])
    assert fit.cells[0] == pytest.approx(cell, abs=1e-5)
    loaded = attach_structure(replace(empty, cell=fit.cells[0]), model.document)
    final = refine(X, y, [loaded], single, instrument=INST, vary=["p0.a"])
    assert final.fractions == (1.,) and final.rwp < 1e-6
    from xrd_workbench.services.powder_series import Pattern
    from tools.validate_roundtrip import check_profile
    replay = check_profile(Pattern(X, y, [loaded], single, (0,), {}), final)
    assert replay["cifs"] == 1 and replay["relative_l2"] < 1e-9
    with pytest.raises(ValueError):
        attach_structure(empty, phase(tmp_path, "fluorite").document)


def test_tied_occupancy_and_geometry(tmp_path):
    text = CIFS["fluorite"].replace("_atom_site_B_iso_or_equiv", "_atom_site_B_iso_or_equiv\n_atom_site_occupancy")
    text = text.replace("0.41\n", "0.41 0.6\nSr1 Sr 0 0 0 0.41 0.4\n").replace("0.62\n", "0.62 1\n")
    text = text.replace("_chemical_formula_sum 'Ca F2'", "")
    a = phase(tmp_path, "A", text)
    b = phase(tmp_path, "B", text.replace("0.41 0.6", "0.41 0.7").replace("0.41 0.4", "0.41 0.3"))
    tie = Link("p0.Sr1.occ", "p0.Ca1.occ", -1, 1)
    restraint = Restraint({"p0.Ca1.occ": 1, "p0.Sr1.occ": 1}, 1, .01)
    geometry = Geometry(0, (0, 0), ((0, 0, 0), (0, 1, 0)), 5.4649, .02)
    fit = refine(X, BG+.02*pattern(b), [a], LINES, instrument=INST, vary=[tie.source],
                 links=[tie], restraints=[restraint, geometry])
    assert fit.parameters[tie.source] == pytest.approx(.7, abs=1e-5)
    assert fit.parameters[tie.target] == pytest.approx(.3, abs=1e-5)
    assert fit.esd[tie.target] == pytest.approx(fit.esd[tie.source])
    assert sum(o.occupancy for o in fit.atoms[0] if o.element=="Sr") == pytest.approx(1.2)
    with pytest.raises(ValueError, match="linked target"):
        refine(X, BG, [a], LINES, vary=[tie.target], links=[tie])


def test_texture_and_size_recovery(tmp_path):
    p = phase(tmp_path, "zincite")
    truth = replace(p, march=.83, size_nm=82., strain=.0009)
    model = PhaseModel(truth, 0, "rietveld")
    model.prepare(X, LINES, read_scattering_factors(scattering_factor_path()), None, 8.)
    profile, _ = model.columns(X, {k: v.value for k, v in model.params.items()}, INST)
    fit = refine(X, BG+.002*profile[:, 0], [replace(p, size_nm=115.)], LINES, instrument=INST,
                 vary=["p0.march", "p0.size_nm", "p0.strain"])
    assert fit.rwp < 1e-6
    assert fit.parameters["p0.march"] == pytest.approx(.83)
    assert fit.parameters["p0.size_nm"] == pytest.approx(82.)
    assert fit.parameters["p0.strain"] == pytest.approx(.0009)


def test_scale_cannot_identify_all_occupancies(tmp_path):
    p = phase(tmp_path, "fluorite")
    y = BG + .002*pattern(p)
    for keys in [("p0.Ca1.occ", "p0.F1.occ"), ("Y", "p0.strain")]:
        fit = refine(X, y, [p], LINES, instrument=INST, vary=keys,
                     initial={"p0.Ca1.occ": .75, "p0.F1.occ": .75})
        assert "rank_deficient" in fit.warnings
        assert fit.fractions is None and fit.covariance is None


def test_restrained_parameter_validation_and_narrow_bounds(tmp_path):
    p = phase(tmp_path, "fluorite")
    y = BG + .002*pattern(p)
    with pytest.raises(ValueError, match="atom"):
        refine(X, y, [p], LINES, restraints=[Geometry(0, (-1, 0), ((0, 0, 0),)*2, 2., .1)])
    with pytest.raises(ValueError, match="restraint"):
        refine(X, y, [p], LINES, restraints=[Restraint({"missing": 1.}, 3., .2)])
    fit = refine(X, y, [p], LINES, instrument=INST, vary=["p0.a"],
                 bounds={"p0.a": (5.46489999, 5.46490001)})
    assert fit.converged
    assert fit.rwp < 1e-7


def test_absolute_friedel_pair_and_extinction():
    from xrd_workbench.models.diffraction import DiffractionAtom
    from xrd_workbench.models.structure_factors import structure_factors_squared, absent_mask
    atoms = [DiffractionAtom("A", 0., 0., 0., .6, .39), DiffractionAtom("B", .25, 0., 0., .7, .8)]
    labels = [[1, 0, 0], [-1, 0, 0]]
    coeff = {"A": ([2.], 5., [1.2]), "B": ([3.], 4., [.3])}
    dispersion = {"A": (-1., .4), "B": (-.8, .2)}
    s2 = 1/16
    f = .6*(4 + 2*np.exp(-1.2*s2) + .4j)*np.exp(-.39*s2)
    g = .7*(3.2 + 3*np.exp(-.3*s2) + .2j)*np.exp(-.8*s2)
    expected = [abs(f+1j*g)**2, abs(f-1j*g)**2]
    assert abs(expected[0]-expected[1]) > .1
    assert structure_factors_squared(labels, [2., 2.], atoms, coeff, dispersion) == pytest.approx(expected)
    sym = [(np.eye(3), np.full(3, shift)) for shift in (0., .5)]
    assert absent_mask([*labels, [1, 1, 0], [1, 1, 1], [2, 0, 0]], sym).tolist() == [True, True, False, True, False]


def test_absolute_multiplicity_lp_and_march(tmp_path):
    p = phase(tmp_path, "fluorite")
    model = PhaseModel(p, 0, "rietveld")
    # Use a non-tabulated wavelength and only the four Ca atoms with f=1.
    factors = {"Ca": ([0.], 1., [0.]), "F": ([0.], 0., [0.])}
    model.prepare(X, [("test", 1.53, .74)], factors, 35., 8.)
    z = {k: v.value for k, v in model.params.items()}
    z["Ca1.B"] = 0.
    z["march"] = .83
    (centers, areas, idx), = model.reflections(z)
    i, = np.flatnonzero((model.rep[idx]**2).sum(axis=1) == 4)
    t = np.arcsin(1.53 / 5.4649)
    lp = (1 + np.cos(np.deg2rad(35))**2*np.cos(2*t)**2)/(np.sin(t)**2*np.cos(t))
    # Six signed (200) vectors, two parallel and four normal to the March axis.
    assert centers[i] == pytest.approx(np.rad2deg(2*t))
    assert areas[i] == pytest.approx(.74*16*lp*(2*.83**-3 + 4*.83**1.5))


def test_slit_geometry_shift_and_viewer_background(tmp_path):
    from xrd_workbench.services.powder_corrections import Footprint, displacement_coefficient
    slit = Footprint(150, 1., 15)
    assert slit.illuminated(80.) == 1.
    assert slit.illuminated(0.) == 0.
    assert slit.illuminated(10.) == pytest.approx(np.degrees(np.arctan(
        150*15*np.sin(np.radians(5))/(150**2-7.5**2))))
    with pytest.raises(ValueError):
        Footprint(100, 0, 12)
    p = phase(tmp_path, "fluorite")
    coeff = displacement_coefficient(.12, 150)
    assert coeff == pytest.approx(-.091673247)
    model = PhaseModel(p, 0, "rietveld")
    model.prepare(X, LINES, read_scattering_factors(scattering_factor_path()), None, 8.)
    model.footprint = Footprint(150, 3., 12)
    values = {k: v.value for k, v in model.params.items()}
    signal, marks = model.columns(X, values, replace(INST, zero=.023, displacement=coeff))
    for (_, x, _, _), (a, _, _) in zip(marks, model.reflections(values)):
        assert x == pytest.approx(a + .023 - np.rad2deg(2*.12/150)*np.cos(np.deg2rad(a/2)))
    hint = 80*np.cos(X*.57)
    y = BG + hint + .004*signal[:, 0]
    fit = refine(X, y, [p], LINES, instrument=INST, vary=["zero", "displacement"],
                 footprint=model.footprint, background_hint=hint, background_degree=1)
    assert fit.parameters["zero"] == pytest.approx(.023, abs=1.e-6)
    assert fit.parameters["displacement"] == pytest.approx(coeff, abs=1.e-6)
    assert fit.rwp < 1.e-7 and np.allclose(fit.background, BG+hint)
    assert fit.condition > 1 and fit.correlated and "high_correlation" in fit.warnings
    with pytest.raises(ValueError, match="background curve"):
        refine(X, y, [p], LINES, background_hint=hint[:-1])


def test_harmonic_symmetry_positivity_and_recovery(tmp_path):
    from xrd_workbench.services.powder_corrections import TextureBasis
    p = phase(tmp_path, "fluorite")
    with pytest.raises(ValueError, match="invariant"):
        parameters([replace(p, harmonic_order=2)])
    h = replace(p, harmonic_order=4)
    model = PhaseModel(h, 0, "rietveld")
    assert model.harmonics.names == ("H40c",)
    basis = model.harmonics
    vectors = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    assert np.ptp(basis.design(vectors)) < 1.e-10
    sym = [(np.diag(s), np.zeros(3)) for s in ((1,1,1), (-1,-1,1), (1,-1,-1), (-1,1,-1))]
    ortho = TextureBasis(sym, (4., 5., 6., 90, 90, 90), 4)
    assert len(ortho.names) == 5
    with pytest.raises(ValueError, match="texture density"):
        basis.factors(basis.design(vectors), {"H40c": -2.})
    model.prepare(X, LINES, read_scattering_factors(scattering_factor_path()), None, 8.)
    values = {k: v.value for k, v in model.params.items()}
    y, _ = model.columns(X, values, INST)
    assert y[:, 0] == pytest.approx(pattern(p), abs=1.e-7, rel=1.e-11)
    values["H40c"] = .084
    signal, _ = model.columns(X, values, INST)
    fit = refine(X, BG+.003*signal[:, 0], [h], LINES, instrument=INST, vary=["p0.H40c"])
    assert fit.parameters["p0.H40c"] == pytest.approx(.084, abs=1.e-7)
    assert fit.rwp < 1.e-7


def test_spherical_microabsorption_and_limits(tmp_path):
    from xrd_workbench.services.powder_corrections import brindley
    uniform = brindley([.4, .6], [3, 5], [100, 100], [.5, 5])
    assert uniform.fractions == pytest.approx((.4, .6))
    assert uniform.tau == pytest.approx((1., 1.))
    # At zero contrast, d(tau)/d((mu_i-mu_mix)*D) = -3/4 by chord geometry.
    fine = brindley([.5, .5], [1., 1.], [100, 200], [.001, .001])
    assert (1-fine.tau[1])/(1.e-7*(200-fine.mixture_mu)) == pytest.approx(.75, abs=.0001)
    assert "negligible_microabsorption" in fine.warnings
    a = replace(phase(tmp_path, "fluorite"), mu_cm=300., diameter_um=4.)
    b = replace(phase(tmp_path, "zincite"), mu_cm=150., diameter_um=3.)
    y = BG+.002*pattern(a)+.002*pattern(b)
    fit = refine(X, y, [a, b], LINES, instrument=INST)
    assert "approximate_microabsorption" in fit.warnings and fit.fraction_esd
    assert fit.fractions[0] > fit.raw_fractions[0] and fit.absorption.tau[0] < 1
    restored = np.array(fit.fractions)*fit.absorption.tau
    assert restored/restored.sum() == pytest.approx(fit.raw_fractions)
    assert fit.rwp < 1.e-8 and sum(fit.fractions) == pytest.approx(1.)
    with pytest.raises(ValueError, match="every phase"):
        refine(X, y, [a, replace(b, mu_cm=None)], LINES)
    with pytest.raises(ValueError, match="inapplicable"):
        refine(X, y, [a, replace(b, diameter_um=100.)], LINES)
    with pytest.raises(ValueError, match="structural phases"):
        refine(X, y, [a, b], LINES, mode="pawley")


def test_cubic_march_null_derivative_and_unlisted_radiation(tmp_path):
    p = phase(tmp_path, "fluorite")
    fit = refine(X, BG+.002*pattern(p), [p], LINES, instrument=INST, vary=["p0.march"])
    assert "rank_deficient" in fit.warnings
    assert fit.covariance is None and not fit.esd and fit.fractions is None
    fit = refine(X, BG+.002*pattern(p), [p], [("custom", 1.539123, 1.)], instrument=INST)
    assert "untabulated_dispersion" in fit.warnings


def test_automatic_releases_only_requested_variables(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_refine, automatic_plan
    p = phase(tmp_path, "fluorite")
    default = automatic_plan([p])
    assert [step for step, _ in default] == [
        "linear", "positions", "width", "asymmetry", "gaussian", "lorentzian"]
    assert set(default[-1][1]) == {"zero", "p0.a", "W", "X", "U", "V", "Y", "asymmetry"}
    assert "V" not in automatic_plan([p], links=[Link("V", "U", -.2)])[-1][1]
    with pytest.raises(ValueError, match="linked"):
        automatic_plan([p], vary=["V"], links=[Link("V", "U")])
    callbacks = []
    fit = automatic_refine(X, BG+.002*pattern(p, shift=.012), [p], LINES,
                           instrument=INST, vary=["W", "zero"], initial={"W": .014},
                           on_stage=lambda i, total: callbacks.append((i, total)))
    assert callbacks == [(1, 3), (2, 3), (3, 3)]
    assert [r["vary"] for r in fit.history] == [[], ["zero"], ["zero", "W"]]
    assert all(r["accepted"] for r in fit.history)
    assert fit.evaluations == sum(row["evaluations"] for row in fit.history)
    assert fit.parameters["zero"] == pytest.approx(.012)
    assert fit.parameters["W"] == pytest.approx(.012)
    assert fit.rwp < 1e-6 and fit.parameters["X"] == 0


def test_automatic_does_not_promote_failed_trials(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_refine
    p = phase(tmp_path, "fluorite")
    y = BG+.002*pattern(p)
    fit = automatic_refine(X, y, [p], LINES, instrument=INST, vary=["p0.march"])
    assert fit.converged and "sequence_stopped" in fit.warnings
    assert "p0.march" not in fit.names and fit.history[-1]["reason"] == "rank_deficient"
    assert fit.history[-1]["accepted"] is False
    assert fit.history[0]["values"] == fit.parameters
    fit = automatic_refine(X, y, [p, p], LINES, instrument=INST)
    assert not fit.converged and len(fit.history) == 1 and not fit.fractions
    fit = automatic_refine(X, y, [p], LINES, instrument=INST, initial={"zero": .03},
                           vary=["zero", "X"], max_nfev=1)
    assert len(fit.history) == 2 and fit.history[-1]["reason"] == "not_converged"
    assert fit.converged and fit.parameters["zero"] == .03 and "zero" not in fit.names
    cancelled = []
    with pytest.raises(FitCancelled):
        automatic_refine(X, y, [p], LINES, instrument=INST, cancel=lambda: bool(cancelled),
                         on_stage=lambda i, n: cancelled.append(i) if i == 2 else None)
    assert cancelled == [2]


def test_automatic_extraction_does_not_report_fractions(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_refine
    p = phase(tmp_path, "fluorite")
    fit = automatic_refine(X, BG+.002*pattern(p, shift=.012), [p], LINES, instrument=INST,
                           mode="pawley", vary=["zero"])
    assert fit.converged and fit.history[-1]["accepted"] and fit.fractions is None
    assert fit.parameters["zero"] == pytest.approx(.012, abs=.0001)


def test_independent_signed_intensity_sum(tmp_path):
    from tools.check_powder_intensities import compare
    for name in CIFS:
        count, err = compare(phase(tmp_path, name).document)
        assert count >= 4 and err < 1e-8


def test_width_minimum_between_reflections(tmp_path):
    p = phase(tmp_path, "fluorite")
    # G^2 = (tan(theta) - 0.5)^2 - 1e-8, negative in a narrow gap.
    inst = Instrument(U=1., V=-1., W=.25-1e-8)
    with pytest.raises(ValueError, match="Gaussian width within scan"):
        refine(X, BG, [p], LINES, instrument=inst)
    # A vertex outside the requested range is harmless.
    assert refine(X, BG, [p], LINES, instrument=Instrument(U=.02, V=-.1, W=.125)).converged
    with pytest.raises(ValueError, match="Gaussian width within scan"):
        refine(X, BG, [p], LINES, instrument=Instrument(U=0, V=-.1, W=.1))


@pytest.mark.parametrize("angle,s,h", [(20., .035, .02), (160., .02, .035),
                                       (48., 0., .04), (12., .025, .025)])
def test_axial_profile_against_direct_quadrature(angle, s, h):
    from scipy.integrate import quad
    from xrd_workbench.services.powder_broadening import axial_kernel, axial_profile
    dx = np.array([-.15, -.034, .0, .04, .13])
    kernel = axial_kernel(angle, s, h, .055)
    assert sum(kernel[1]) == pytest.approx(1.)
    assert np.all((angle-90)*kernel[0] >= 0)
    # Integrate directly over the axial separation, without the solver substitution.
    def density(t, offset):
        phi = np.arccos(np.cos(np.radians(angle))*np.sqrt(1+t*t))
        window = min(1., (s+h-t)/(2*min(s, h))) if min(s, h) else 1.
        weight = window/((1+t*t)*np.sin(phi))
        return weight if offset is None else weight*voigt_profile(offset+angle-np.degrees(phi), .018, .006)

    def integral(offset):
        return quad(density, 0, s+h, args=(offset,), points=[abs(s-h)], epsabs=1e-12)[0]

    expected = np.array([integral(x) for x in dx])/integral(None)
    np.testing.assert_allclose(axial_profile(dx, .018, .006, kernel), expected, atol=1e-8)
    np.testing.assert_allclose(axial_profile(dx, .018, .006, axial_kernel(angle, h, s, .055)),
                               expected, atol=1e-8)
    for case in [(90., s, h), (angle, 0., 0.)]:
        np.testing.assert_array_equal(axial_profile(dx, .018, .006, axial_kernel(*case, .055)),
                                      voigt_profile(dx, .018, .006))
    shifts, weights = axial_kernel(1., .05, .06, .04)
    assert np.all((shifts >= -1) & (shifts <= 0)) and sum(weights) == pytest.approx(1.)


@pytest.mark.parametrize("group,count,gamma", [
    ("P1", 15, 90), ("P21/c", 9, 90), ("Pmmm", 6, 90), ("P4/m", 5, 90),
    ("P4/mmm", 4, 90), ("P-3", 5, 120), ("P-3m1", 4, 120), ("P6/mmm", 3, 120),
    ("Pm-3m", 2, 90)])
def test_stephens_basis(group, count, gamma):
    from xrd_workbench.services.powder_broadening import Stephens
    from xrd_workbench.services.powder_model import _reciprocal
    cell = (4., 4., 4., 90., 90., float(gamma))
    doc = create_cell_phase_document(group, setting_from_user_text(group), cell)
    metric = _reciprocal(cell)
    hkl = np.array([[1, 2, 3], [4, -2, 1], [1, 0, 0], [1, -3, -5]])
    q = np.sum((hkl @ metric)*hkl, axis=1)
    model = Stephens(doc.crystal.symmetry, metric)
    assert len(model.names) == count
    design = model.design(hkl)
    for rotation, _ in doc.crystal.symmetry:
        np.testing.assert_allclose(model.design(hkl @ rotation), design, atol=1e-9)
    np.testing.assert_allclose(model.variance(design, model.initial), 1e-6*q**2)
    with pytest.raises(ValueError, match="Negative Stephens"):
        model.variance(design, dict(model.initial, S400=-1.))


def test_stephens_refinement_and_accidental_degeneracy(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_refine
    p = replace(phase(tmp_path, "fluorite"), stephens=True)
    with pytest.raises(ValueError, match="structural"):
        parameters([p], mode="pawley")
    model = PhaseModel(p, 0, "rietveld")
    x = np.arange(20., 126., .025)
    model.prepare(x, LINES, read_scattering_factors(scattering_factor_path()), None, 8.)
    assert sum(np.sum(model.rep**2, axis=1) == 27) == 2  # 511 and 333
    values = {k: v.value for k, v in model.params.items()}
    values.update(S400=.0017, S220=.0008)
    # Use the line list but compute cubic variances and profiles independently.
    inst = Instrument(U=.002, V=-.001, W=.006, X=0., Y=0.)
    y = np.full_like(x, 50.)
    for angles, areas, indices in model.reflections(values):
        for angle, area, idx in zip(angles, areas, indices):
            u, v, w = model.rep[idx]**2
            variance = 1e-6*(.0017*(u*u+v*v+w*w)+.0008*(u*v+v*w+w*u))
            t = np.tan(np.radians(angle/2))
            sq = (inst.U*t*t + inst.V*t + inst.W)/(8*np.log(2))
            sq += variance*(np.degrees(t)*5.4649**2/(u+v+w))**2
            y += .002*area*voigt_profile(x-angle, np.sqrt(sq), 0.)
    fit = automatic_refine(x, y, [p], LINES, instrument=inst, profile_mode="fixed")
    assert fit.converged and fit.rwp < 1e-7
    for name in ("S400", "S220"):
        assert fit.parameters["p0."+name] == pytest.approx(values[name], rel=1e-5)
    bad = refine(x, y, [p], LINES, instrument=inst, vary=["U", "p0.S400", "p0.S220"])
    assert "stephens_u_degenerate" in bad.warnings and bad.fractions is None


def test_standard_and_profile_transfer(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_plan, automatic_refine
    p = phase(tmp_path, "fluorite")
    y = BG + .003*pattern(p, shift=.012)
    config = dict(profile_mode="calibrate", instrument=INST)
    plan = automatic_plan([p], **config)
    assert set(plan[-1][1]) == {"zero", "W", "X", "asymmetry", "U", "V", "Y"}
    fit = automatic_refine(X, y, [p], LINES, vary=["zero"], **config)
    assert fit.parameters["zero"] == pytest.approx(.012)
    assert fit.parameters["p0.a"] == pytest.approx(5.4649)
    for opts in [dict(vary=["p0.a"]), dict(initial={"displacement": .02}),
                 dict(initial={"p0.strain": .0006})]:
        with pytest.raises(ValueError, match="standard|specimen"):
            refine(X, y, [p], LINES, **config, **opts)
    with pytest.raises(ValueError, match="standard"):
        refine(X, y, [p, p], LINES, **config)
    for options in [dict(vary=["W"]), dict(links=[Link("X", "Y")])]:
        with pytest.raises(ValueError, match="locked"):
            refine(X, y, [p], LINES, profile_mode="fixed", **options)
    with pytest.raises(ValueError, match="split"):
        refine(X, y, [p], LINES, initial={"asymmetry": 1.2, "fcj_s": .02})
    with pytest.raises(ValueError, match="above zero"):
        refine(X, y, [p], LINES, vary=["fcj_s"])


def test_separated_phase_widths_and_nonidentifiable_models(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_refine, PROFILE_KEYS
    phases = [phase(tmp_path, k) for k in ("fluorite", "zincite")]
    inst = Instrument(U=.002, V=-.001, W=.006, X=.025, Y=.012)
    y = 90+.1*X
    for p, d, strain, weight in zip(phases, (68., 142.), (.0006, .0014), (.38, .62)):
        m = crystal_cell_mass(p.document.crystal)
        effective = replace(inst, Y=inst.Y+np.rad2deg(4*strain),
                            X=inst.X+np.rad2deg(.9*LINES[0][1]/(10*d)))
        y += 20*weight/(m.mass*m.volume)*pattern(p, inst=effective, lines=LINES[:1])
    seeds = [replace(p, size_nm=100.) for p in phases]
    result = automatic_refine(X, y, seeds, LINES[:1], instrument=inst,
                              profile_mode="fixed", background_degree=1)
    assert all(result.parameters[k] == getattr(inst, k) for k in PROFILE_KEYS)
    assert result.fractions == pytest.approx((.38, .62), abs=.0001)
    for i, d, e in [(0, 68., .0006), (1, 142., .0014)]:
        assert result.parameters[f"p{i}.size_nm"] == pytest.approx(d, rel=.003)
        assert result.parameters[f"p{i}.strain"] == pytest.approx(e, rel=.004)
    for name, key, warning in [("X", "size_nm", "size_x_degenerate"),
                               ("Y", "strain", "strain_y_degenerate")]:
        vary = [name, "p0."+key, "p1."+key]
        fit = refine(X, y, seeds, LINES[:1], instrument=inst, vary=vary, initial=result.parameters)
        assert warning in fit.warnings and "rank_deficient" in fit.warnings
        assert fit.covariance is None and fit.fractions is None
        auto = automatic_refine(X, y, seeds, LINES[:1], instrument=inst, vary=vary,
                                initial=result.parameters)
        assert auto.history[-1]["reason"] == "rank_deficient"
        assert warning in auto.history[-1]["warnings"] and "sequence_stopped" in auto.warnings
        assert auto.parameters == auto.history[-2]["values"]


def test_legacy_and_axial_instrument_files():
    from xrd_workbench.io.powder_result import read_instrument, instrument_record
    data = instrument_record(vars(replace(INST, displacement=.04, fcj_s=.02, fcj_h=.015)), LINES, "26.6")
    assert data["version"] == 2 and "displacement" not in data["instrument"]
    values, mono = read_instrument(data, LINES)
    assert values["fcj_s"] == .02 and values["fcj_h"] == .015 and mono == "26.6"
    with pytest.raises(ValueError, match="radiation"):
        read_instrument(data, LINES[:1])
    for change in (dict(fcj_h=float("nan")), dict(asymmetry=2.), dict(fcj_s=.21)):
        with pytest.raises(ValueError):
            read_instrument(dict(data, instrument={**data["instrument"], **change}), LINES)
    old = {k: v for k, v in data["instrument"].items() if not k.startswith("fcj_")}
    old["displacement"] = .033
    with pytest.raises(ValueError):
        read_instrument(dict(data, instrument=old), LINES)
    legacy, _ = read_instrument(dict(data, version=1, instrument=old), LINES)
    assert legacy == {
        k: v for k, v in vars(INST).items() if k != "displacement"}



def test_axial_calibration_link_and_identifiability(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_refine
    p = phase(tmp_path, "fluorite")
    model = PhaseModel(p, 0, "rietveld")
    model.prepare(X, LINES, read_scattering_factors(scattering_factor_path()), None, 8.)
    values = {k: spec.value for k, spec in model.params.items()}
    inst = replace(INST, fcj_s=.021, fcj_h=.021)
    y = BG+.003*model.columns(X, values, inst)[0][:, 0]
    fit = automatic_refine(X, y, [p], LINES, profile_mode="calibrate",
                           instrument=replace(INST, fcj_s=.017), links=[Link("fcj_h", "fcj_s")],
                           vary=["fcj_s"])
    assert fit.converged and fit.rwp < 1e-8
    assert fit.parameters["fcj_h"] == fit.parameters["fcj_s"] == pytest.approx(.021)
    bad = refine(X, y, [p], LINES, instrument=inst, vary=["fcj_s", "fcj_h"])
    assert "axial_ratios_degenerate" in bad.warnings and bad.fractions is None


def test_weak_strain_despite_full_rank(tmp_path):
    p = phase(tmp_path, "fluorite")
    y = np.random.default_rng(2).poisson(BG+.003*pattern(p))
    fit = refine(X, y, [p], LINES, instrument=INST, initial={"p0.strain": .00001},
                 vary=["p0.strain"], profile_mode="fixed")
    assert fit.converged and fit.rank == len(fit.names)
    assert 0 < fit.parameters["p0.strain"] < fit.esd["p0.strain"]
    assert "weak_strain" in fit.warnings


def ktn_text(ta=.5, nb=.5, ti=0.):
    return f"""data_perovskite
_cell_length_a 3.99
_cell_length_b 3.99
_cell_length_c 3.99
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_B_iso_or_equiv
K1 K 0 0 0 1 0.6
Ta1 Ta .5 .5 .5 {ta} 0.35
Nb1 Nb .5 .5 .5 {nb} 0.35
O1 O .5 .5 0 1 0.45
""" + (f"Ti1 Ti .5 .5 .5 {ti} 0.35\n" if ti else "")


def zinc_tensor(u11, u33, kind="U"):
    entries = [u11, u11, u33, u11/2, 0., 0.]
    tags = "".join(f"_atom_site_aniso_{kind}_{axis}\n" for axis in ("11", "22", "33", "12", "13", "23"))
    factor = 1 if kind == "U" else 8*np.pi**2
    return CIFS["zincite"]+"\nloop_\n_atom_site_aniso_label\n"+tags+"Zn1 "+" ".join(str(x*factor) for x in entries)+"\n"


@pytest.mark.parametrize("kind", ["U", "B"])
def test_full_cif_tensor_and_hexagonal_site(tmp_path, kind):
    from xrd_workbench.services.whole_pattern import automatic_refine
    p = phase(tmp_path, "zn", zinc_tensor(.006, .008, kind))
    target = phase(tmp_path, "goal", zinc_tensor(.004, .013, kind))
    model = PhaseModel(p, 0, "rietveld")
    assert set(model.tensors["Zn1"].names) == {"Zn1.U11", "Zn1.U33"}
    assert "Zn1.B" not in model.params and "O1.B" in model.params
    assert model.params["Zn1.U11"].value == pytest.approx(.006)
    y = BG+.002*pattern(target)
    result = automatic_refine(X, y, [p], LINES, instrument=INST, profile_mode="fixed",
                              vary=["p0.Zn1.U11", "p0.Zn1.U33"])
    assert result.rwp < 1e-8 and result.converged
    assert result.parameters["p0.Zn1.U11"] == pytest.approx(.004, abs=1e-8)
    assert result.parameters["p0.Zn1.U33"] == pytest.approx(.013, abs=1e-8)
    assert result.history[-1]["stage"] == "displacement_parameters"
    for atom in result.atoms[0]:
        if atom.label == "Zn1":
            assert atom.u_star[3] == pytest.approx(atom.u_star[0]/2)
    assert refine(X, y, [replace(target, adp="B")], LINES, instrument=INST).rwp > .001


def test_isotropic_equivalence_and_cubic_restrictions(tmp_path):
    p = phase(tmp_path, "zincite")
    for mode in ("U", "tensor"):
        m = replace(p, adp=mode)
        result = refine(X, BG+.002*pattern(p), [m], LINES, instrument=INST)
        assert result.rwp < 1e-8
        if mode == "U":
            assert result.parameters["p0.O1.Uiso"] == pytest.approx(.732/(8*np.pi**2))
    perovskite = replace(phase(tmp_path, "ktn", ktn_text()), adp="tensor")
    keys = parameters([perovskite])
    assert {k for k in keys if k.startswith("p0.Ta1.")} == {"p0.Ta1.occ", "p0.Ta1.U11"}
    assert {k for k in keys if k.startswith("p0.O1.U")} == {"p0.O1.U11", "p0.O1.U33"}


def test_general_tensor_rotations_and_nonphysical_values(tmp_path):
    from xrd_workbench.models.displacement import matrix
    cif = ktn_text().replace("H-M_alt", "Hall").replace("P m -3 m", "-P 2ybc").split("K1 K")[0]
    cif = cif.replace("beta 90", "beta 103")+"Fe1 Fe .13 .17 .27 1 .6\n"
    p = replace(phase(tmp_path, "iron", cif), adp="tensor")
    model = PhaseModel(p, 0, "rietveld")
    vals = {k: v.value for k, v in model.params.items()}
    assert len(model.tensors["Fe1"].names) == 6
    vals.update({"Fe1.U12": .002, "Fe1.U23": -.001})
    atoms = model.atoms(vals)
    assert len(atoms) == 4 and len({np.sign(a.u_star[3]) for a in atoms}) == 2
    for atom in atoms:
        assert np.min(np.linalg.eigvalsh(matrix(atom.u_star))) > 0
    with pytest.raises(ValueError, match="Nonphysical"):
        model.atoms({**vals, "Fe1.U12": .5})
    with pytest.raises(ValueError, match="collapse"):
        model.atoms({**vals, "Fe1.x": 0., "Fe1.y": 0., "Fe1.z": 0.})


@pytest.mark.parametrize("total", [1., .96])
def test_ta_nb_composition_and_vacancies(tmp_path, total):
    from xrd_workbench.services.whole_pattern import automatic_refine
    start = phase(tmp_path, "ktn", ktn_text())
    target = phase(tmp_path, "goal", ktn_text(.63, total-.63))
    y = BG+.002*pattern(target)
    a, b = "p0.Ta1.occ", "p0.Nb1.occ"
    fit = automatic_refine(X, y, [start], LINES, instrument=INST, profile_mode="fixed",
                           vary=[a], links=[Link(b, a, -1., total)])
    assert fit.converged and fit.history[-1]["stage"] == "occupancies"
    assert fit.parameters[a] == pytest.approx(.63, abs=1e-7)
    assert fit.parameters[a]+fit.parameters[b] == pytest.approx(total)
    assert fit.esd[a] == pytest.approx(fit.esd[b])
    assert fit.fractions == pytest.approx((1.,))
    with pytest.raises(ValueError, match="Excess site occupancy"):
        refine(X, y, [start], LINES, initial={a: .7})


def test_exact_three_component_balance_and_covariance(tmp_path):
    p = phase(tmp_path, "mix", ktn_text(.50, .30, .20))
    target = phase(tmp_path, "goal", ktn_text(.53, .25, .17))
    y = BG+.002*pattern(target)+.035*np.sin(X)
    a, b, c = ("p0."+site+".occ" for site in ("Ta1", "Nb1", "Ti1"))
    fit = refine(X, y, [p], LINES, instrument=INST, vary=[a, b],
                 links=[Link(c, a, -1., .95, (b,))])
    assert fit.converged and sum(fit.parameters[k] for k in (a, b, c)) == pytest.approx(.95)
    assert fit.esd[c]**2 == pytest.approx(np.sum(fit.covariance[-2:, -2:]), rel=1e-7, abs=1e-20)
    with pytest.raises(ValueError, match="cyclic"):
        refine(X, y, [p], LINES, links=[Link(c, a, -1., .95, (b,)), Link(b, c)])


def test_ordered_structural_steps_and_unobservable_origin(tmp_path):
    from xrd_workbench.services.whole_pattern import automatic_plan, automatic_refine
    p = phase(tmp_path, "zincite")
    keys = ["p0.O1.occ", "p0.O1.B", "p0.O1.z"]
    plan = automatic_plan([p], vary=keys)
    assert [stage for stage, _ in plan] == ["linear", "coordinates", "displacement_parameters", "occupancies"]
    assert plan[-1][1] == tuple(reversed(keys))
    target = phase(tmp_path, "goal", CIFS["zincite"].replace("0.88015", "0.88615").replace("0.732", "1.03"))
    y = BG+.01*pattern(target)
    result = automatic_refine(X, y, [p], LINES, instrument=INST, vary=keys[1:])
    assert result.rwp < 1e-7 and result.parameters["p0.O1.z"] == pytest.approx(.88615)
    free = refine(X, y, [p], LINES, instrument=INST, vary=["p0.O1.z", "p0.Zn1.z"])
    assert "rank_deficient" in free.warnings and free.fractions is None and not free.esd


def test_refined_cif_roundtrip_without_overwrite(tmp_path):
    from xrd_workbench.io.powder_result import record, fingerprint
    from xrd_workbench.io.refined_cif import write_refined_cif
    p = phase(tmp_path, "input", zinc_tensor(.004, .013))
    original = p.document.source.read_bytes()
    target = phase(tmp_path, "target", zinc_tensor(.005, .011))
    assert fingerprint(X, BG, [p.document], LINES) != fingerprint(X, BG, [target.document], LINES)
    fit = refine(X, BG+.004*pattern(target), [p], LINES, instrument=INST,
                 vary=["p0.Zn1.U11", "p0.Zn1.U33"])
    data = record(fit, X, BG, measurement=("a", "scan"), phases=[("b", "p", p.document)],
                  lines=LINES, config={})["data"]
    path = write_refined_cif(tmp_path/"refined.cif", p.document, data, 0)
    saved = Phase(load_cif_document(path))
    np.testing.assert_allclose(pattern(saved), pattern(target), rtol=1e-7, atol=1e-7)
    assert len(saved.document.data.loop_column("_atom_site_label")) == 2
    assert len(saved.document.data.loop_column("_atom_site_aniso_label")) == 1
    with pytest.raises(FileExistsError):
        write_refined_cif(p.document.source, p.document, data, 0)
    with pytest.raises(ValueError, match="full-rank"):
        write_refined_cif(tmp_path/"bad.cif", p.document, dict(data, converged=False), 0)
    assert p.document.source.read_bytes() == original and not (tmp_path/"bad.cif").exists()


def test_shared_site_single_variable_can_leave_boundary(tmp_path):
    p = phase(tmp_path, "mix", ktn_text())
    target = phase(tmp_path, "goal", ktn_text(.42, .5))
    a = "p0.Ta1.occ"
    fit = refine(X, BG+.002*pattern(target), [p], LINES, instrument=INST, vary=[a])
    assert fit.converged and fit.parameters[a] == pytest.approx(.42, abs=1e-7)
    assert a in fit.esd
    filled = refine(X, BG+.002*pattern(p), [p], LINES, instrument=INST, vary=[a])
    assert a in filled.bound_names and not filled.esd


def test_segmented_weighted_diagnostics():
    from xrd_workbench.services.powder_diagnostics import residual_statistics

    x = np.array([0, 1, 2, 3, 4, 9, 10.])
    used = x != 2
    residual = np.array([2., 2., np.nan, -1., -2., 3., 1.])
    # Three independent pairs after weighting, (1, 2), (-1, -2), (3, 1).
    stats = residual_statistics(x, used, residual, np.array([.5, 1, 1, 1, 1, 1]), .01)
    assert stats["pairs"] == 3 and not stats["structured"]
    assert stats["dw"] == pytest.approx(6/20)
    assert stats["lag1"] == pytest.approx(7/np.sqrt(11*9))
    x = np.arange(60.)
    assert residual_statistics(x, x >= 0, (-1.)**x, np.ones(60), .05)["structured"]
    assert not residual_statistics(x, x >= 0, np.zeros(60), np.ones(60), 0)["structured"]


def test_stability_keeps_solution_respects_limits_and_exclusions(tmp_path):
    from xrd_workbench.services.powder_diagnostics import check_stability

    phases = [phase(tmp_path, k) for k in ("fluorite", "zincite")]
    y = BG + sum(.001*pattern(p, .005) for p in phases)
    args = dict(instrument=INST, vary=["zero"], bounds={"zero": (-.01, .01)},
                excluded=[(27., 29.)], background_degree=1)
    y[(X >= 27) & (X <= 29)] = np.nan
    fit = refine(X, y, phases, LINES, **args)
    old = fit.parameters.copy()
    weights = np.array([row["product"] for row in fit.diagnostics["phases"]])
    assert weights/weights.sum() == pytest.approx(fit.raw_fractions)
    starts = []
    check = check_stability(fit, X, y, phases, LINES, on_check=lambda i, n: starts.append(i), **args)
    assert starts == [1, 2, 3, 4] and check["flags"] == []
    assert fit.parameters == old and fit.parameters["zero"] == pytest.approx(.005)
    assert check["spread"] == pytest.approx([0., 0.], abs=1.e-7)
    assert [s["initial"]["zero"] for s in check["restarts"]] == pytest.approx([-.003, .003])
    control = check["control"]
    hold = np.zeros_like(fit.used)
    for lo, hi in control["intervals"]:
        hold |= (X >= lo) & (X <= hi)
    assert hold.sum() == control["points"] and not np.any(hold & ~fit.used)
    assert control["full"]["held"] < 1.e-7 < control["simple"]["held"]
    # Alter only control intensities. Training must be identical.
    changed = y.copy()
    changed[hold] += 100
    trial = refine(X, changed, phases, LINES, **args)
    second = check_stability(trial, X, changed, phases, LINES, **args)["control"]
    for key in ("simple", "full"):
        assert second[key]["train"] == pytest.approx(control[key]["train"], abs=1.e-11)
        assert second[key]["held"] > control[key]["held"]
    hint = check_stability(fit, X, y, phases, LINES, background_hint=BG, **args)
    assert hint["control"]["skipped"] == "external_background"
    with pytest.raises(FitCancelled):
        check_stability(fit, X, y, phases, LINES, cancel=lambda: True, **args)


def test_control_detects_opposite_peak_shift(tmp_path):
    from xrd_workbench.services.powder_diagnostics import check_stability, _control_mask

    phases = [phase(tmp_path, "fluorite")]
    hold = _control_mask(X, np.ones(X.shape, bool))
    y = BG+.003*np.where(hold, pattern(phases[0], -.02), pattern(phases[0], .02))
    options = dict(instrument=INST, background_degree=1, vary=["zero"])
    fit = refine(X, y, phases, LINES, **options)
    check = check_stability(fit, X, y, phases, LINES, **options)
    assert "control_worse" in check["flags"]
    linear = refine(X, y, phases, LINES, instrument=INST)
    assert check_stability(linear, X, y, phases, LINES)["skipped"] == "linear_only"
    singular = refine(X, y, phases*2, LINES, instrument=INST)
    assert check_stability(singular, X, y, phases*2, LINES)["skipped"] == "no_solution"


def test_stability_at_boundary_and_unusable_trial(tmp_path, monkeypatch):
    from xrd_workbench.services import whole_pattern
    from xrd_workbench.services.powder_diagnostics import check_stability

    phases = [phase(tmp_path, k) for k in ("fluorite", "zincite")]
    y = BG + sum(.001*pattern(p, .005) for p in phases)
    args = dict(instrument=INST, vary=["zero"], bounds={"zero": (0., .1)}, background_degree=1)
    fit = refine(X, y, phases, LINES, **args)
    old = fit.fractions
    check = check_stability(fit, X, y, phases, LINES, **args)
    assert [r["initial"]["zero"] for r in check["restarts"]] == pytest.approx([.0075, .015])
    assert all(r["ok"] for r in check["restarts"])

    def unsuitable(*unused, **kwargs):
        if kwargs["initial"]["zero"] < .01:
            raise ValueError("Incompatible trial")
        return replace(fit, fractions=(old[0]+.02, old[1]-.02), objective=0.)

    monkeypatch.setattr(whole_pattern, "refine", unsuitable)
    report = check_stability(fit, X, y, phases, LINES, **args)
    assert set(report["flags"]) >= {"incomplete_restarts", "unstable_fractions", "control_failed"}
    assert report["restarts"][0]["reason"] == "Incompatible trial"
    assert fit.fractions == old and fit.converged


def test_series_common_weights_shared_shift_and_order(tmp_path):
    from xrd_workbench.services.powder_series import Pattern, refine_series
    phases = [phase(tmp_path, k) for k in ("fluorite", "zincite")]
    cells = [crystal_cell_mass(p.document.crystal) for p in phases]
    scales = [w*1000/(c.mass*c.volume) for w,c in zip((.35,.65), cells)]
    signal = sum(s*pattern(p,.012) for s,p in zip(scales, phases))
    options = dict(instrument=INST, background_degree=1, vary=["zero"])
    scans = [Pattern(X, BG+signal, phases, LINES, (0,1), options),
             Pattern(X, 2*BG+4*signal, phases[::-1], LINES, (1,0), options)]
    fit = refine_series(scans, shared=["zero"], common_fractions=True)
    stats = fit.statistics
    assert stats["rank"] == 8 and stats["dof"] == 2*len(X)-8
    assert stats["names"].count("*.zero") == 1
    assert stats["rwp"] < 1e-6
    assert fit.fits[0].fractions == pytest.approx((.35,.65), abs=1e-6)
    assert fit.fits[1].fractions == pytest.approx((.65,.35), abs=1e-6)
    np.testing.assert_allclose(fit.fits[1].amplitudes[::-1], np.array(scales)*4, rtol=1e-6)
    rng = np.random.default_rng(42)
    noisy = [replace(s, y=s.y+rng.normal(0.,2.,len(X))) for s in scans]
    pair = refine_series(noisy, shared=["zero"], common_fractions=True)
    a, b = pair.fits
    assert a.esd["zero"] == pytest.approx(b.esd["zero"]) and a.esd["zero"] > 0
    assert a.fraction_esd[0] > 0
    np.testing.assert_allclose(a.fraction_esd, b.fraction_esd[::-1], rtol=1e-5)
    np.testing.assert_allclose(a.covariance, a.covariance.T, atol=1e-12)
    seq = refine_series(scans, mode="sequential")
    assert seq.statistics["carried"] == [{}, {"zero": pytest.approx(.012, abs=1e-6)}]
    assert "initial" not in options


def test_series_phase_subsets_limits_and_cancellation(tmp_path):
    from xrd_workbench.services.powder_series import Pattern, refine_series
    a, b = [phase(tmp_path,k) for k in ("fluorite", "zincite")]
    y = BG+.002*pattern(b)
    one = Pattern(X, y, [b], LINES, (1,), dict(instrument=INST))
    both = Pattern(X, y+.003*pattern(a), [a,b], LINES, (0,1), dict(instrument=INST))
    assert refine_series([one, both]).statistics["rwp"] < 1e-6
    A = replace(one, options=dict(instrument=INST, vary=["p0.a"]))
    B = replace(both, options=dict(instrument=INST, vary=["p1.a"]))
    assert refine_series([A,B], shared=["p1.a"]).statistics["names"][0] == "*.p1.a"
    result = refine_series([A,B], mode="sequential")
    assert result.statistics["carried"][1]["p1.a"] == result.fits[0].parameters["p0.a"]
    with pytest.raises(ValueError, match="identical phase"):
        refine_series([one,both], common_fractions=True)
    with pytest.raises(ValueError, match="must be free"):
        refine_series([A,both], shared=["p1.a"])
    with pytest.raises(FitCancelled):
        refine_series([one,both], cancel=lambda: True)
    duplicate = replace(both, phases=[b,b], y=y)
    with pytest.raises(ValueError, match="Rank deficient"):
        refine_series([duplicate,duplicate])
    limited = replace(one, y=BG+.002*pattern(b,.02),
                      options=dict(instrument=INST, vary=["zero"], bounds={"zero": (-.01,.01)}))
    fit = refine_series([limited,limited], shared=["zero"])
    assert "*.zero" in fit.statistics["at_bounds"]
    assert fit.fits[0].fraction_esd is None and not fit.fits[0].esd
    with pytest.raises(ValueError, match="No common interval"):
        refine_series([limited,replace(limited, options=dict(limited.options, initial={"zero":.03},
                      bounds={"zero": (.02,.04)}))], shared=["zero"])


@pytest.mark.parametrize("factor,offset", [(1.012, -.3), (.988, .3), (1.05, -.3)])
def test_rietveld_edge_reflections_depend_only_on_current_cell(tmp_path, factor, offset):
    from xrd_workbench.services.whole_pattern import _factors
    p = phase(tmp_path, "fluorite")
    a = p.document.diffraction.cell[0]
    target = replace(p, cell=(a*factor,)*3+(90.,)*3)
    peak = 2*np.rad2deg(np.arcsin(LINES[0][1]*2/a))
    x = np.linspace(20., peak-8.+offset, 1900)

    def calc(src):
        model = PhaseModel(src, 0, "rietveld")
        model.footprint = None
        model.prepare(x, LINES, _factors(), None, 8.)
        vals = {k:v.value for k,v in model.params.items()}
        vals["a"] = a*factor
        y, ticks = model.columns(x, vals, Instrument(W=.02, X=.25, Y=.1))
        return y, [len(r[1]) for r in ticks]

    calculated, counts = calc(p)
    reread, expected = calc(target)
    assert counts == expected
    np.testing.assert_allclose(calculated, reread, rtol=1.e-12, atol=1.e-12)


def test_joint_bound_scope_and_parameter_export(tmp_path):
    import csv
    from xrd_workbench.services.powder_series import Pattern, refine_series
    from xrd_workbench.io.powder_result import record, write_parameters, profile_statistics
    p = phase(tmp_path, "fluorite")
    item = Pattern(X, BG+.002*pattern(p, .02), [p], LINES, (0,),
                   dict(instrument=INST, vary=["zero"], bounds={"zero": (-.01, .01)}))
    other = replace(item, options={**item.options, "bounds": {"zero": (-.02, .02)}})
    run = refine_series([item, other], shared=["zero"])
    g = run.statistics
    assert g["at_bounds"] == ["*.zero"]
    assert g["initial"]["*.zero"] == 0.
    for fit in run.fits:
        d = record(fit, item.x, item.y, measurement=("scan", "test"),
                   phases=[("p0", "test", p.document)], lines=LINES, config={})["data"]
        assert d["rank"] == len(g["names"]) == g["rank"] > len(d["names"])
        assert d["condition"] == g["condition"] and d["rexp"] == g["rexp"]
        assert "at_bound" in d["warnings"] and d["at_bounds"] == g["at_bounds"]
        assert not d["esd"] and "covariance" not in d
        path = tmp_path/"parameters.csv"
        write_parameters(path, d)
        with path.open(encoding="utf-8-sig") as file:
            rows = {r["parameter"]:r for r in csv.DictReader(file)}
        assert rows["zero"]["role"] == "refined" and rows["zero"]["initial"] == "0.0"
        assert rows["p0.scale"]["role"] == "linear"
        assert rows["zero"]["statistics_scope"] == "series"
        assert float(rows["zero"]["upper"]) == .01 and float(rows["zero"]["lower"]) == -.01
        assert rows["zero"]["at_bounds"] == "*.zero" and not rows["zero"]["standard_uncertainty"]
        legacy = {**d, "condition": 42., "rank": 7, "warnings": [], "at_bounds": []}
        for key in ("condition", "rexp", "strongest"):
            legacy["diagnostics"]["joint"].pop(key)
        assert profile_statistics(legacy)["condition"] is None
        restored = profile_statistics(legacy, g)
        assert restored["condition"] == g["condition"] and restored["rank"] == g["rank"]
        assert "at_bound" in restored["warnings"]


def test_stephens_basis_follows_expanding_reflection_grid(tmp_path):
    from xrd_workbench.services.whole_pattern import _factors
    p = replace(phase(tmp_path, "fluorite"), stephens=True)
    a = p.document.diffraction.cell[0]
    x = np.linspace(18., 110., 2200)
    model = PhaseModel(p, 0, "rietveld")
    model.prepare(x, LINES, _factors(), None, 8.)
    v = {k:z.value for k,z in model.params.items()}
    v.update(S400=.0017, S220=.0008)
    initial = model.columns(x, v, INST)[0]
    count = len(model.rep)
    enlarged = dict(v, a=a*1.05)
    expanded = model.columns(x, enlarged, INST)[0]
    assert len(model.rep) > count and len(model.strain_design) == len(model.rep)
    np.testing.assert_allclose(expanded, model.columns(x, enlarged, INST)[0])
    np.testing.assert_allclose(initial, model.columns(x, v, INST)[0])
