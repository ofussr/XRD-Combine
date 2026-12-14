"""Read the NIST SRM 660c certification archive outside the application.

Only measured positions, intensities and their weights are used for fitting.
See VALIDATION.md for the primary source and the limits of this comparison.
"""
import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from xrd_workbench.cell_phase import create_cell_phase_document
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.services.whole_pattern import Instrument, Link, Phase, automatic_refine, refine
from xrd_workbench.space_groups import setting_from_user_text

DIGEST = "92034d06498161db365420831fe35d91ec18bad4ed17385329a1761658da2c42"


def measurements(path, a):
    """Use one externally supplied cell edge for calibration and transfer."""
    if not np.isfinite(a) or a <= 0:
        raise ValueError("Invalid reference cell edge")
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the NIST mds2-2315 certification archive")
    output = {}
    with ZipFile(path) as z:
        for name in z.namelist():
            match = re.fullmatch(r"660_cert_cif_mosaic_consensus_(\d+)([ab])\.cif", name)
            if not match:
                continue
            text = z.read(name).decode()
            n = int(re.search(r"_pd_proc_number_of_points\s+(\d+)", text)[1])
            rows = text.split("_pd_proc_ls_weight", 1)[1].strip().splitlines()[:n]
            x, y, w = np.loadtxt(StringIO("\n".join(rows)), unpack=True)
            if not (len(x) == n and np.all(w > 0) and np.all(np.diff(x) > 0)):
                raise ValueError("Invalid measured window")
            cell = create_cell_phase_document("Standard", setting_from_user_text("Pm-3m"),
                                              (a, a, a, 90., 90., 90.))
            output[int(match[1]), match[2]] = (x, y, [Phase(cell)], 1/np.sqrt(w))
    return output


def check(dataset, key, axial):
    lines = RadiationSettings("cu_ka12").lines()
    x, y, phases, sigma = dataset[key, "a"]
    options = dict(mode="pawley", background_degree=5, monochromator=26.6)
    extra = {}
    if axial:
        extra = dict(instrument=Instrument(fcj_s=.02, fcj_h=.02),
                     links=[Link("fcj_h", "fcj_s")],
                     vary=["zero", "W", "X", "fcj_s", "U", "V", "Y"])
    fit = automatic_refine(x, y, phases, lines, sigma=sigma, profile_mode="calibrate",
                           **options, **extra)
    report = dict(pair=key, model="FCJ" if axial else "split", train=fit.rwp,
                  stages=[s["stage"] for s in fit.history], warnings=fit.warnings,
                  reason=fit.history[-1]["reason"], bounds=fit.bound_names)
    if not fit.converged or "sequence_stopped" in fit.warnings:
        return report
    values = {k: fit.parameters[k] for k in vars(Instrument())}
    instrument = Instrument(**values)
    x, y, phases, sigma = dataset[key, "b"]
    # Allow for a change in specimen height. No instrument or cell parameter moves.
    test = refine(x, y, phases, lines, sigma=sigma, instrument=instrument,
                  profile_mode="fixed", vary=["displacement"], **options)
    assert all(test.parameters[k] == v for k, v in values.items() if k != "displacement")
    return dict(**report, profile=values, test=test.rwp, test_ok=test.converged,
                test_warnings=test.warnings, shift=test.parameters["displacement"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cell", type=float, required=True, help="Common cubic lattice constant in Å")
    parser.add_argument("--pair", type=int)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("Expected 0 <= part < parts")
    dataset = measurements(args.archive, args.cell)
    if args.pair is not None and (args.pair, "a") not in dataset:
        parser.error("Unknown pair")
    for i, key in enumerate(sorted({n for n, _ in dataset})):
        if i % args.parts != args.part or args.pair and args.pair != key:
            continue
        for axial in [False, True]:
            print(json.dumps(check(dataset, key, axial), allow_nan=False), flush=True)
