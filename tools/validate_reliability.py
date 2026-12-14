"""Reproduce the external mass-balance and sensitivity checks in VALIDATION.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from tools.validate_mixtures import LINES, inputs
from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.models.atomic_masses import STANDARD_ATOMIC_WEIGHTS
from xrd_workbench.models.crystal import cif_number, formula_elements
from xrd_workbench.models.structure_factors import dispersion_for
from xrd_workbench.services.powder_corrections import brindley
from xrd_workbench.services.powder_diagnostics import check_stability
from xrd_workbench.services.whole_pattern import Instrument, Phase, automatic_refine, refine

OPTIONS = dict(instrument=Instrument(U=.023, W=.019, X=.06), background_degree=8, max_nfev=60)


def formula_cell(doc, cell):
    """Alternative to the symmetry-expanded atom sum and basis determinant."""
    z = cif_number(doc.data.get("_cell_formula_units_z"))
    count = {el: z*n for el, n in formula_elements(doc.data).items()}
    mass = sum(n*STANDARD_ATOMIC_WEIGHTS[el][0] for el, n in count.items())
    a, b, c, *angles = cell
    u, v, w = np.cos(np.radians(angles))
    volume = a*b*c*np.sqrt(1-u*u-v*v-w*w+2*u*v*w)
    wavelength = LINES[0][1]
    anomalous = dispersion_for(wavelength)
    mu = 2*2.8179403262e-5*wavelength*sum(n*anomalous[el][1] for el, n in count.items())*1e8/volume
    return mass, volume, mu


def balance(x, y, docs, fit):
    """Compare with unconstrained SVD at fixed cell and profile, for positive scales."""
    if np.min(fit.amplitudes) <= 0 or not fit.used.all():
        raise ValueError("This comparison requires positive coefficients and a complete scan")
    cells = [formula_cell(doc, cell) for doc, cell in zip(docs, fit.cells)]
    mass, volume, mu = np.array(cells).T
    # Change both the polynomial basis and the solver. Keep the calculated profiles.
    angle = 2*(x-x[0])/(x[-1]-x[0])-1.
    bg = np.polynomial.legendre.legvander(angle, len(fit.background_coefficients)-1)
    sigma = np.sqrt(np.maximum(y, 1.))
    design = np.column_stack((np.array(fit.phase_curves).T/fit.amplitudes, bg))/sigma[:, None]
    norm = np.linalg.norm(design, axis=0)
    coeff, _, rank, _ = np.linalg.lstsq(design/norm, y/sigma, rcond=None)
    if rank != len(norm):
        raise ValueError("Nonunique control scales")
    scale = (coeff/norm)[:len(docs)]
    product = scale*mass*volume
    w = product/product.sum()
    terms = fit.diagnostics["phases"]
    return dict(mass_error=float(np.max(abs(mass-[p["mass"] for p in terms]))),
                volume_error=float(np.max(abs(volume-[p["volume"] for p in terms]))),
                scale_relative=float(np.max(abs(scale/fit.amplitudes-1))),
                fraction_pp=float(100*np.max(abs(w-fit.fractions))),
                mu_cm=mu.tolist(), relative_density=(mass/volume).tolist())


def sensitivity(root, x, y, docs, fit, i, audit):
    """Hold the profile fixed. Refit all scales and the same background in each case."""
    rows = {}
    prefix = f"p{i}."
    phases = [Phase(doc) for doc in docs]

    def solve(label, changes, alternate=None):
        params = fit.parameters.copy()
        models = phases.copy()
        if alternate is not None:
            params = {k: v for k, v in params.items() if not k.startswith(prefix)}
            models[i] = Phase(alternate)
        params.update(changes)
        trial = refine(x, y, models, LINES, initial=params, **OPTIONS)
        if trial.fractions is None:
            raise ValueError("No composition for "+label)
        rows[label] = dict(fractions=trial.fractions, rwp=float(trial.rwp))

    for delta in (-.2, .2):
        key = prefix+"Ni.B"
        solve(f"B{delta:+}", {key: fit.parameters[key]+delta})
    solve("occ97", {prefix+"Ni.occ": .97})
    for r in (.9, 1.1):
        solve(f"march_NiO_{r}", {prefix+"march": r})
        solve(f"march_others_{r}", {f"p{j}.march": r for j in range(len(docs)) if j != i})
    a = fit.parameters[prefix+"a"]
    solve("4329325", {prefix+"a": a}, load_cif_document(root/"alt/4329325.cif"))
    alt = load_cif_document(root/"alt/1526380.cif")
    ah, _, ch = alt.diffraction.cell[:3]
    # Keep the volume per formula unit fixed (Z = 3 vs. 4).
    ratio = (3*a**3/(4*ah**2*ch*np.sqrt(.75)))**(1/3)
    trigonal = {prefix+"a": ah*ratio, prefix+"c": ch*ratio}
    solve("1526380", trigonal, alt)
    # This alternative lacks thermal factors. Separate the two changes.
    solve("1526380_original_B", {**trigonal, prefix+"Ni1.B": fit.parameters[prefix+"Ni.B"],
                                  prefix+"O1.B": fit.parameters[prefix+"O.B"]}, alt)
    solve("cubic_B0", {prefix+"Ni.B": 0., prefix+"O.B": 0.})
    for d in (.1, 1., 5.):
        key = f"diameter_{d}"
        try:
            corr = brindley(fit.fractions, audit["relative_density"], audit["mu_cm"], [d]*len(docs))
        except ValueError as exc:
            rows[key] = dict(invalid=str(exc))
        else:
            rows[key] = dict(fractions=corr.fractions, warnings=corr.warnings)
    return rows


def evaluate(root, name, x, y, docs, fit, repeat=False):
    audit = balance(x, y, docs, fit)
    row = dict(sample=name, fractions=fit.fractions, rwp=fit.rwp, at_bounds=fit.bound_names,
               residual=fit.diagnostics["residual"], audit=audit)
    if "NiO" in name:
        i = next(i for i, doc in enumerate(docs) if doc.source.stem == "4329323")
        row.update(nickel=i, variants=sensitivity(root, x, y, docs, fit, i, audit))
    if repeat and name.endswith("2min") and name.startswith(("V2O5_0p4005", "NiO_0p1031")):
        row["stability"] = check_stability(fit, x, y, [Phase(d) for d in docs], LINES, **OPTIONS)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("--repeat", action="store_true", help="Extra starts and control windows for two scans")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--nickel-only", action="store_true")
    group.add_argument("--iucr", action="store_true", help="Run the independent IUCr scale check")
    args = parser.parse_args()
    if args.iucr:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    series = "iucr" if args.iucr else "dara"
    with tempfile.TemporaryDirectory() as work:
        for final in ((False,) if args.iucr else (False, True)):
            for name, x, y, docs, target, mono in inputs(args.external, series, final, Path(work)):
                if args.nickel_only and "NiO" not in name:
                    continue
                opts = dict(OPTIONS)
                if args.iucr:
                    opts.update(instrument=Instrument(), monochromator=mono)
                fit = automatic_refine(x, y, [Phase(doc) for doc in docs], LINES, **opts)
                row = evaluate(args.external, name, x, y, docs, fit, args.repeat)
                row["reference_percent"] = target.tolist()
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
