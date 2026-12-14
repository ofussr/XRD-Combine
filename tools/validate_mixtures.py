"""Reproduce the external checks without distributing patterns or reference structures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from tools.validate_powder import dara_files
from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.io.xrdml import read_xrdml
from xrd_workbench.io.reflections import read_scattering_factors, scattering_factor_path
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.services.diffraction import integrated_intensities
from xrd_workbench.services.quantitative import PhaseIntensities, crystal_cell_mass

# COD accession IDs only. See VALIDATION.md for the hydrogen site in LaOH.cif.
CODES = {"NiO": "4329323", "V2O5": "2020756", "La(OH)3": "LaOH", "MnCO3": "2101387",
         "Bi2O3": "1526458", "Li2CO3": "9008283", "TiO2": "7206075", "ZnO": "2300450",
         "In2O3": "2310009", "ZrO2": "2300296"}
LINES = RadiationSettings("cu_ka12").lines()


def inputs(root, series, holdout, temp):
    if series == "iucr":
        import qpa_pipeline as qpa
        for key, cif in qpa.CIFS.items():
            (temp / (key+".cif")).write_text(cif, encoding="utf-8")
        docs = [load_cif_document(temp / (k+".cif")) for k in qpa.CIFS]
        # Independent table in external folder, in publication order.
        table = json.loads((root / "iucr/weighed.json").read_text())
        for name in sorted(table):
            x, y = np.loadtxt(root / "iucr" / ("cpd-"+name+".prn"), unpack=True)
            take = (x >= 20) & (x <= 140)
            yield name, x[take], y[take], docs, np.array(table[name]), qpa.GRAPHITE_MONOCHROMATOR
    elif series == "dara":
        for path in dara_files(root, holdout):
            items = [v.rsplit("_", 1) for v in path.stem.split("--")[0].split("-")]
            docs = [load_cif_document(root / "cif" / (CODES[k]+".cif")) for k, _ in items]
            weights = np.array([float(w.replace("p", ".")) for _, w in items])
            scan, = read_xrdml(path)
            yield path.stem, scan.x, scan.y, docs, 100*weights/weights.sum(), None


def areas(x, y, docs, mono):
    factors = read_scattering_factors(scattering_factor_path())
    phases = []
    for doc in docs:
        rows = integrated_intensities(doc.diffraction, factors, LINES, x[0]-1, x[-1]+1,
                                      monochromator_two_theta=mono)
        phases.append(PhaseIntensities(doc.source.stem, doc.diffraction.cell, tuple(rows),
                                       crystal_cell_mass(doc.crystal)))
    fit, peaks, skipped = qpa.analyse(x, y, phases, linked=True)
    return fit.fractions.fractions, dict(skipped=len(skipped), peaks=len(peaks))


def whole(x, y, docs, mono, automatic=False):
    from xrd_workbench.services.whole_pattern import Instrument, Phase, parameters, refine
    phases = [Phase(doc) for doc in docs]
    inst = Instrument() if mono else Instrument(U=.023, W=.019, X=.06)
    if automatic:
        from xrd_workbench.services.whole_pattern import automatic_refine
        fit = automatic_refine(x, y, phases, LINES, instrument=inst, background_degree=8,
                               monochromator=mono, max_nfev=60)
        return fit.fractions, dict(stages=[[h["converged"], h["rwp"]] for h in fit.history],
                                   accepted=[h["accepted"] for h in fit.history],
                                   stopped=fit.history[-1]["reason"], warnings=fit.warnings,
                                   at_bounds=fit.bound_names, gof=fit.gof, profile={
                                       k: v for k, v in fit.parameters.items() if "." not in k})
    cell = [k for k in parameters(phases, inst)
            if k.split(".")[-1] in ("a", "b", "c", "alpha", "beta", "gamma")]
    initial = {}
    stages = []
    for extra in [[], ["asymmetry", "Y"]]:
        fit = refine(x, y, phases, LINES, instrument=inst, vary=["zero", "W", "X", "U"]+cell+extra,
                     initial=initial, background_degree=8, monochromator=mono, max_nfev=60)
        initial = fit.parameters
        stages.append([fit.converged, fit.rwp])
    return fit.fractions, dict(stages=stages, warnings=fit.warnings, at_bounds=fit.bound_names, gof=fit.gof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("series", choices=("dara", "iucr"))
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--automatic", action="store_true", help="Run the automatic whole-pattern sequence")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        source = inputs(args.external, args.series, args.final, Path(work))
        for index, (name, x, y, docs, target, mono) in enumerate(source):
            if index % args.parts != args.part:
                continue
            try:
                if args.whole or args.automatic:
                    fractions, row = whole(x, y, docs, mono, args.automatic)
                else:
                    fractions, row = areas(x, y, docs, mono)
                if fractions is not None:
                    error = 100*np.array(fractions)-target
                    row.update(found=(100*np.array(fractions)).round(4).tolist(),
                               error=error.round(4).tolist(), mae=float(np.abs(error).mean()))
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                row = {"failure": str(exc)}
            print(json.dumps(dict(sample=name, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import qpa_pipeline as qpa
    main()
