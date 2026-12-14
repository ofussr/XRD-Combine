"""Blocked profile check using external Dara scans. See VALIDATION.md."""
from pathlib import Path
import argparse
import json
import tempfile

import numpy as np

from tools.validate_mixtures import inputs, LINES
from xrd_workbench.services.whole_pattern import Instrument, Phase, automatic_refine
from xrd_workbench.io.powder_result import record
from xrd_workbench.io.refined_cif import write_refined_cif


def check(name, x, y, docs, folder, keys):
    # Every fifth degree is withheld from both fits including the background.
    excluded = [(float(lo), float(lo+1)) for lo in np.arange(x[0]+4., x[-1], 5.)]
    phases = [Phase(doc) for doc in docs]
    opts = dict(instrument=Instrument(U=.023, W=.019, X=.06), background_degree=8,
                excluded=excluded, max_nfev=150)
    base = automatic_refine(x, y, phases, LINES, **opts)
    if not base.converged or "sequence_stopped" in base.warnings:
        raise ValueError(f"{name}: baseline failed")
    fit = automatic_refine(x, y, phases, LINES, **opts, initial=base.parameters,
                           profile_mode="fixed", vary=keys)

    def report(result):
        mask = ~result.used
        weights = 1/np.maximum(y[mask], 1.)
        ratio = np.sum(weights*result.residual[mask]**2)/np.sum(weights*y[mask]**2)
        return dict(train=float(result.rwp), held=float(np.sqrt(ratio)), warnings=result.warnings,
                    accepted=[s["accepted"] for s in result.history], at_bounds=result.bound_names,
                    parameters={k: result.parameters[k] for k in keys},
                    errors={k: result.esd.get(k) for k in keys}, fractions=result.fractions)
    saved = record(fit, x, y, measurement=("scan", name),
                   phases=[(str(i), d.source.stem, d) for i, d in enumerate(docs)],
                   lines=LINES, config={"excluded": excluded})
    for i, doc in enumerate(docs):
        write_refined_cif(folder/(name+f"_{i}.cif"), doc, saved["data"], i)
    return dict(sample=name, baseline=report(base), refined=report(fit),
                withheld=int((~fit.used).sum()), points=len(x), exported=len(docs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    args = parser.parse_args()
    selections = {("In2O3", "MnCO3"): ("p1.O.x", "p1.Mn.U11", "p1.Mn.U33"),
                  ("Li2CO3", "ZrO2"): ("p0.O1.y", "p0.O1.U22"),
                  ("TiO2", "ZnO"): ("p1.O.z", "p1.Zn.B")}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for final in (False, True):
            for name, x, y, docs, _, _ in inputs(args.external, "dara", final, folder):
                species = tuple(k.split("_")[0] for k in name.split("--")[0].split("-"))
                if not name.endswith("--2min") or species not in selections:
                    continue
                result = check(name, x, y, docs, folder, selections.pop(species))
                print(json.dumps(result, allow_nan=False), flush=True)
        if selections:
            raise ValueError("Missing validation samples")
