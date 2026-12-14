"""Quantitative phase analysis through the program's own steps, for tests.

Seeds Kα1 and Kα2 peaks at the calculated positions of the phases, refines
them with Do Fit (services.analysis.refit_analysis), keeps the hkl of each
seed as its assignment, and estimates scales and Hill–Howard fractions with
services.quantitative. Used by the synthetic test and by the optional check
on the IUCr CPD round-robin data.

The three structures are those distributed by the IUCr CPD round robin on
quantitative phase analysis (file strucs.txt):
corundum (Ishizawa et al., Acta Cryst. B36 (1980) 228), fluorite and
zincite (Wyckoff, Crystal Structures vol. 1, 2nd ed.).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.special import voigt_profile

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.io.reflections import read_scattering_factors, scattering_factor_path
from xrd_workbench.models.analysis import MeasurementAnalysis
from xrd_workbench.models.scan import Scan1D
from xrd_workbench.services.analysis import AnalysisFitError, refit_analysis
from xrd_workbench.services.diffraction import integrated_intensities
from xrd_workbench.services.joint_fit import widths_for_fwhm
from xrd_workbench.services.quantitative import (
    PhaseIntensities, crystal_cell_mass, estimate_scales,
)

KA1 = ("Cu Kα1", 1.54056, 1.0)
KA2 = ("Cu Kα2", 1.54443, 0.5)
LINES = (KA1, KA2)
# Curved graphite (002) diffracted-beam monochromator for Cu Kα:
# 2θ_M = 2 asin(1.5406 / (2 × 3.354 Å)).
GRAPHITE_MONOCHROMATOR = 2.0 * math.degrees(math.asin(1.5406 / (2 * 3.354)))

CIFS = {
    "corundum": """data_corundum
_chemical_formula_sum 'Al2 O3'
_cell_formula_units_Z 6
_cell_length_a 4.75920
_cell_length_b 4.75920
_cell_length_c 12.992
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_space_group_name_H-M_alt 'R -3 c'
_space_group_IT_coordinate_system_code H
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_B_iso_or_equiv
Al1 Al 0 0 0.35228 0.32
O1 O 0.30640 0 0.25 0.33
""",
    "fluorite": """data_fluorite
_chemical_formula_sum 'Ca F2'
_cell_formula_units_Z 4
_cell_length_a 5.4649
_cell_length_b 5.4649
_cell_length_c 5.4649
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_B_iso_or_equiv
Ca1 Ca 0 0 0 0.41
F1 F 0.25 0.25 0.25 0.62
""",
    "zincite": """data_zincite
_chemical_formula_sum 'O Zn'
_cell_formula_units_Z 2
_cell_length_a 3.2501
_cell_length_b 3.2501
_cell_length_c 5.2071
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_space_group_name_H-M_alt 'P 63 m c'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_B_iso_or_equiv
Zn1 Zn 1/3 2/3 0.5 0.454
O1 O 1/3 2/3 0.88015 0.732
""",
}


def load_phases(folder: Path, low: float, high: float, *,
                monochromator: float | None = GRAPHITE_MONOCHROMATOR) -> list[PhaseIntensities]:
    factors = read_scattering_factors(scattering_factor_path())
    phases = []
    for name, text in CIFS.items():
        path = Path(folder) / f"{name}.cif"
        path.write_text(text, encoding="utf-8")
        document = load_cif_document(path)
        structure = document.diffraction
        rows = integrated_intensities(structure, factors, LINES, low, high,
                                      monochromator_two_theta=monochromator)
        phases.append(PhaseIntensities(name, tuple(structure.cell), tuple(rows),
                                       crystal_cell_mass(document.crystal)))
    return phases


def default_fwhm(two_theta):
    """A typical laboratory width, °2θ (Caglioti-like growth with angle)."""
    t = np.tan(np.radians(np.asarray(two_theta) / 2.0))
    return np.sqrt(0.004 + 0.002 * t + 0.006 * t * t)


def synthetic_pattern(phases, fractions, x, *, counts=20000.0, background=60.0,
                      fwhm=default_fwhm, seed=7):
    """Poisson pattern of a mixture with given weight fractions.

    S_p ∝ W_p / (m_p V_p) (Hill & Howard); each row contributes S·I as area.
    """
    scales = np.array([w / (p.mass.mass * p.mass.volume) for w, p in zip(fractions, phases)])
    strongest = max(s * max(r.intensity for r in p.rows) for s, p in zip(scales, phases))
    scales *= counts * 0.05 / strongest  # strongest line: ~counts peak height
    y = np.full_like(x, background, dtype=float)
    for scale, phase in zip(scales, phases):
        for row in phase.rows:
            sigma, gamma = widths_for_fwhm(float(fwhm(row.two_theta)))
            y += scale * row.intensity * voigt_profile(x - row.two_theta, sigma, gamma)
    rng = np.random.default_rng(seed)
    return rng.poisson(y).astype(float), scales


def _representative(row):
    members = row.equivalents or ((0, 0, 0),)
    return min(members, key=lambda hkl: (sum(v < 0 for v in hkl), tuple(-v for v in hkl)))


def seed_peaks(analysis: MeasurementAnalysis, uid: str, x, y, phases, *,
               fwhm=default_fwhm, min_relative=0.003, merge=0.5, shift=0.0,
               min_signal=5.0, companions=True):
    """Primary peaks at calculated Kα1 positions, with Kα2 companions.

    Reflections of any phases closer than ``merge`` FWHM become one peak that
    carries all their hkl (estimate_scales then excludes it as an overlap).
    A position whose counts above the background are below ``min_signal``
    standard deviations of the background gets no peak, as a user would not
    draw one there.
    """
    rows = []
    for phase in phases:
        top = max(r.intensity for r in phase.rows if r.radiation == KA1[0])
        rows += [(r.two_theta + shift, phase.phase_id, r) for r in phase.rows
                 if r.radiation == KA1[0] and r.intensity >= min_relative * top
                 and x[0] + 0.3 < r.two_theta + shift < x[-1] - 0.3]
    rows.sort(key=lambda item: item[0])
    clusters: list[list] = []
    for item in rows:
        if clusters and item[0] - clusters[-1][-1][0] < merge * float(fwhm(item[0])):
            clusters[-1].append(item)
        else:
            clusters.append([item])
    background = float(np.percentile(y, 10))
    primaries = []
    for cluster in clusters:
        center = float(np.mean([c[0] for c in cluster]))
        width = float(fwhm(center))
        sigma, gamma = widths_for_fwhm(width)
        near = np.abs(x - center) < 0.5 * width
        if not near.any():
            continue
        height = float(np.max(y[near])) - background
        if height < min_signal * math.sqrt(max(background, 1.0)):
            continue
        assignments = tuple((pid, *map(int, _representative(r))) for _t, pid, r in cluster)
        peak = analysis.add_peak(uid, "2Theta", **_values(x, center, height, width, background),
                                 refined=False, filled=False, hkl_assignments=assignments,
                                 max_fwhm=4 * width)
        primaries.append(peak)
    if companions:
        add_companions(analysis, uid, x, primaries)
    return primaries


def add_companions(analysis, uid, x, primaries, *, scale=0.5):
    """Kα2 companion of each primary peak, unless it would sit on another peak.

    The primary keeps 1/(1 + scale) of its height, the companion the rest.
    """
    lam1, lam2 = KA1[1], KA2[1]
    background = float(np.min(primaries[0].source_background)) if primaries else 0.0
    centers = [p.source_center for p in primaries]
    for peak in primaries:
        theta = math.radians(peak.source_center / 2)
        argument = lam2 / lam1 * math.sin(theta)
        if argument >= 1:
            continue
        center = 2 * math.degrees(math.asin(argument))
        width = peak.source_fwhm
        if center > x[-1] - 0.3 or any(abs(center - c) < 0.5 * width for c in centers):
            continue
        height = peak.source_height / (1 + scale)
        analysis.update_peak(peak.number, source_height=height)
        analysis.add_peak(uid, "2Theta", **_values(x, center, scale * height, width, background),
                          kind="ka2", parent_number=peak.number, refined=False, filled=False,
                          max_fwhm=peak.max_fwhm or 4 * width)


def _values(x, center, height, fwhm, background):
    sigma, gamma = widths_for_fwhm(fwhm)
    window = x[np.abs(x - center) <= 5 * fwhm]
    if window.size < 2:
        window = np.array([center - fwhm, center + fwhm])
    profile = height * voigt_profile(window - center, sigma, gamma) / voigt_profile(0, sigma, gamma)
    area = height / voigt_profile(0, sigma, gamma)
    return dict(source_center=center, source_x=window,
                source_background=np.full_like(window, background), source_profile=profile,
                source_height=height, source_area=area, source_fwhm=fwhm,
                source_sigma=sigma, source_gamma=gamma)


def analyse(x, y, phases, *, uid="mixture", spacing=4.0, fits=2, segment=20.0,
            overlap=1.0, linked=False, **seed_options):
    """Seed, run Do Fit, estimate scales.

    Returns (scale analysis, peaks, skipped segments as (low, high, reason)).

    Long scans are fitted in segments of ``segment`` °2θ overlapping by
    ``overlap``°, as separate measurements; each peak is taken from the
    segment whose core holds it. One Do Fit over a hundred components can
    reach the optimiser's evaluation limit.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    companion = None
    if linked:
        from xrd_workbench.services.spectral_lines import Companion
        companion = Companion(KA2[1] / KA1[1], KA2[2] / KA1[2])
        seed_options["companions"] = False
    edges = list(np.arange(x[0], x[-1], segment)) + [x[-1]]
    if len(edges) > 2 and edges[-1] - edges[-2] < segment / 2:
        edges.pop(-2)
    kept = []
    skipped = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (x >= low - overlap) & (x <= high + overlap)
        part = f"{uid}-{index}"
        analysis = MeasurementAnalysis()
        seed_peaks(analysis, part, x[mask], y[mask], phases, **seed_options)
        if not analysis.peaks_for(part, "2Theta"):
            continue
        scan = Scan1D(part, x[mask], y[mask], Path(part + ".xy"))
        try:
            for _ in range(fits):
                refit_analysis(analysis, part, scan, spacing=spacing, companion=companion)
        except AnalysisFitError as first_error:
            if linked:
                skipped.append((float(low), float(high), str(first_error)))
                continue
            # Unresolved Kα1/Kα2 pairs make a cold start degenerate: refine the
            # primaries alone first, then add the companions from their result.
            analysis = MeasurementAnalysis()
            primaries = seed_peaks(analysis, part, x[mask], y[mask], phases,
                                   companions=False, **seed_options)
            try:
                refit_analysis(analysis, part, scan, spacing=spacing)
                refined = [analysis.peak(p.number) for p in primaries]
                add_companions(analysis, part, x[mask], refined)
                for _ in range(fits):
                    refit_analysis(analysis, part, scan, spacing=spacing)
            except AnalysisFitError as error:
                skipped.append((float(low), float(high), str(error)))
                continue
        peaks = analysis.peaks_for(part, "2Theta")
        by_number = {p.number: p for p in peaks}
        last = index == len(edges) - 2
        for peak in peaks:
            primary = peak if peak.kind == "primary" else by_number.get(peak.parent_number, peak)
            if low <= primary.source_center < high or (last and primary.source_center <= high):
                kept.append(peak)
    # Peak numbers repeat between segments; renumber, keeping companions linked.
    renumbered, mapping = [], {}
    from dataclasses import replace
    for new, peak in enumerate(kept, start=1):
        mapping[(peak.scan_uid, peak.number)] = new
    for peak in kept:
        parent = mapping.get((peak.scan_uid, peak.parent_number)) if peak.parent_number else None
        renumbered.append(replace(peak, number=mapping[(peak.scan_uid, peak.number)],
                                  parent_number=parent))
    return estimate_scales(renumbered, phases, line=KA1[0]), tuple(renumbered), tuple(skipped)
