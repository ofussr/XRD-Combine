"""Recompute the profiles of the external powder checks after CIF export.

The measured grid, fitted amplitudes, instrumental terms and background stay
fixed. Cells, symmetry operations, atoms and ADPs come from the new CIFs.
No reference composition or refit is used in the replay.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.io.powder_result import record, stored_profile, write_profile
from xrd_workbench.io.refined_cif import write_refined_cif
from xrd_workbench.services.powder_model import Instrument, Phase, PhaseModel
from xrd_workbench.services.whole_pattern import _factors


def check_profile(item, fit):
    """External checks use ordinary CIF phases, with default texture and size."""
    x, y = item.x, item.y
    sources = [(f"p{i}", p.document.source.stem, p.document) for i,p in enumerate(item.phases)]
    saved = record(fit, x, y, measurement=("sample", "validation"), phases=sources,
                   lines=item.lines, config={"excluded": item.options.get("excluded", [])})
    profile = stored_profile(saved, x, len(sources))
    data = saved["data"]
    if not np.array_equal(profile.used, fit.used):
        raise ValueError("Mask changed")
    inst = Instrument(**{k: data["parameters"][k] for k in vars(Instrument())})
    with TemporaryDirectory() as work:
        folder = Path(work)
        path = folder / "profile.csv"
        write_profile(path, x, y, profile)
        csv = np.loadtxt(path, delimiter=",", skiprows=1)
        np.testing.assert_allclose(csv, np.column_stack(
            [x, y, fit.calculated, fit.residual, fit.background, fit.used, *fit.phase_curves]),
            rtol=1e-10, atol=1e-10)
        calc = profile.background.copy()
        for i, (_, key, doc) in enumerate(sources):
            dest = write_refined_cif(folder / (key+".cif"), doc, data, i)
            crystal = load_cif_document(dest)
            model = PhaseModel(Phase(crystal), i, "rietveld")
            model.footprint = item.options.get("footprint")
            model.prepare(x, item.lines, _factors(), item.options.get("monochromator"), 8.)
            values = {k: spec.value for k, spec in model.params.items()}
            for k in ("march", "strain"):
                values[k] = data["parameters"][f"p{i}."+k]
            columns, _ = model.columns(x, values, inst)
            calc += data["amplitudes"][i]*columns[:,0]
        delta = np.abs(calc-fit.calculated)
        return dict(cifs=len(sources), max_abs=float(delta.max()),
                    relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(fit.calculated)))
