"""Paired two- and eight-minute external scans, described in VALIDATION.md."""
from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.validate_mixtures import inputs, LINES
from xrd_workbench.services.powder_series import Pattern, refine_series
from xrd_workbench.services.whole_pattern import Instrument, Phase


def summarize(run, reference):
    return dict(rwp=run.statistics["rwp"], gof=run.statistics["gof"],
                rank=run.statistics.get("rank"), dof=run.statistics["dof"],
                bounds=run.statistics.get("at_bounds", [fit.bound_names for fit in run.fits]),
                fractions=[f.fractions for f in run.fits],
                error_pp=float(np.mean([np.mean(abs(100*np.array(f.fractions)-reference))
                                        for f in run.fits])),
                range_pp=float(100*np.max(np.ptp([f.fractions for f in run.fits], axis=0))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("--roundtrip", action="store_true", help="Export CIFs and recalculate profiles")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    pairs = {}
    with tempfile.TemporaryDirectory() as work:
        for final in (False, True):
            for name, x, y, docs, ref, _ in inputs(args.external, "dara", final, Path(work)):
                case, time = name.split("--")
                item = Pattern(x, y, [Phase(d) for d in docs], LINES, tuple(range(len(docs))),
                               dict(instrument=Instrument(U=.023, W=.019, X=.06),
                                    background_degree=8, max_nfev=60))
                pairs.setdefault(case, {})[time] = item, ref
        for j, (name, pair) in enumerate(sorted(pairs.items())):
            if j % args.parts != args.part:
                continue
            items = [pair[t][0] for t in ("2min", "8min")]
            ref = pair["2min"][1]
            row = dict(sample=name)
            try:
                first = refine_series(items, mode="sequential", auto=True)
                row["sequential"] = summarize(first, ref)
                for item, fit in zip(items, first.fits):
                    item.options["initial"] = fit.parameters.copy()
                shared = [k for k in items[0].selections(True) if k != "zero"]
                second = refine_series(items, auto=True, common_fractions=True, shared=shared)
                row["joint"] = summarize(second, ref)
                row["joint"]["scales"] = [f.amplitudes.tolist() for f in second.fits]
                if args.roundtrip:
                    from tools.validate_roundtrip import check_profile
                    for run in (first, second):
                        row[run.mode]["replay"] = [check_profile(item, fit) for item, fit in zip(items,run.fits)]
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row["failure"] = str(exc)
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
