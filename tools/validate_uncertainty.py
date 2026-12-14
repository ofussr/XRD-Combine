"""Empirical precision of a fixed-profile binary refinement. Run from the source tree."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np
from scipy.signal import lfilter

from xrd_workbench.models.atomic_masses import STANDARD_ATOMIC_WEIGHTS
from xrd_workbench.services.whole_pattern import refine


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from test_whole_pattern import BG, INST, LINES, X, pattern, phase

    rng = np.random.default_rng(30511)
    with tempfile.TemporaryDirectory() as work:
        phases = [phase(Path(work), key) for key in ("fluorite", "zincite")]
        ca, f, zn, o = (STANDARD_ATOMIC_WEIGHTS[el][0] for el in ("Ca", "F", "Zn", "O"))
        products = (4*(ca+2*f)*5.4649**3, 2*(zn+o)*np.sqrt(.75)*3.2501**2*5.2071)
        signal = BG + sum(1000*w*pattern(p)/mv for w, p, mv in zip((.35, .65), phases, products))
        sigma = np.sqrt(signal)
        for kind in ("Poisson", "Gaussian", "AR(1)"):
            found, errors, alerts = [], [], []
            for _ in range(100):
                if kind == "Poisson":
                    y = rng.poisson(signal)
                else:
                    z = rng.normal(size=X.size)
                    if kind == "AR(1)":
                        z[1:] *= .6
                        z = lfilter([1.], [1., -.8], z)
                    y = signal+sigma*z
                fit = refine(X, y, phases, LINES, sigma=sigma, instrument=INST, background_degree=1)
                found.append(100*fit.fractions[0])
                errors.append(100*fit.fraction_esd[0])
                alerts.append(fit.diagnostics["residual"]["structured"])
            print(json.dumps(dict(noise=kind, mean=np.mean(found), sd=np.std(found, ddof=1),
                                  mean_esd=np.mean(errors), alerts=sum(alerts),
                                  covered=int(np.sum(abs(np.array(found)-35.) <= errors)))), flush=True)


if __name__ == "__main__":
    main()
