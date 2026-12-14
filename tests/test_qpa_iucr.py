"""Optional check on IUCr CPD round-robin mixtures 1g and 1b (no GUI).

Skipped unless XRD_QARR_DIR names a folder with cpd-1g.prn and cpd-1b.prn
(column format) from
https://www.iucr.org/what-we-do/digital-standards/data/datasets/qarr/data.
Weighed compositions: https://www.iucr.org/__data/iucr/powder/QARR/results.htm

Data collection stated by the CPD: Philips PW3020/PW3710, Cu long fine
focus, flat-plate Bragg–Brentano, 1° divergence slit, 0.3 mm receiving slit,
diffracted-beam curved graphite monochromator, unspun sample, 5–150° 2θ in
0.02° steps. The 1° fixed slit overfills a 20 mm sample below about 17° 2θ,
so the analysis starts at 20°.

Run with ``-s`` to see the table. The CPD page lists ZnO BEFORE CaF2.
Order here follows Table 1, Madsen et al. (2001).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from qpa_pipeline import analyse, load_phases  # noqa: E402

DATA = os.environ.get("XRD_QARR_DIR")
# Corundum, fluorite, zincite, wt% (CPD QARR results page).
WEIGHED = {"1g": (31.37, 34.42, 34.21), "1b": (94.31, 4.33, 1.36)}
LOW, HIGH = 20.0, 140.0

pytestmark = pytest.mark.skipif(not DATA, reason="XRD_QARR_DIR is not set")


@pytest.mark.parametrize("sample", sorted(WEIGHED))
def test_iucr_mixture(tmp_path, sample):
    data = np.loadtxt(Path(DATA) / f"cpd-{sample}.prn")
    keep = (data[:, 0] >= LOW) & (data[:, 0] <= HIGH)
    x, y = data[keep, 0], data[keep, 1]
    phases = load_phases(tmp_path, LOW - 1, HIGH + 1)
    result, _peaks, skipped = analyse(x, y, phases)
    print(f"\nIUCr {sample}, {LOW:g}–{HIGH:g}° 2θ, Kα1 areas, f0 + f′ + if″ (EPDL97)")
    for low, high, reason in skipped:
        print(f"  segment {low:g}–{high:g}° not fitted: {reason}")
    fractions = result.fractions.fractions or (math.nan,) * 3
    esd = result.fraction_esd or (math.nan,) * 3
    for scale, found, error, weighed in zip(result.phases, fractions, esd, WEIGHED[sample]):
        print(f"  {scale.phase_id:9s} reflections {len(scale.used):2d}  weighed {weighed:6.2f}"
              f"  found {100 * found:6.2f} ± {100 * error:4.2f}"
              f"  difference {100 * found - weighed:+6.2f}")
    codes = {}
    for excluded in result.excluded:
        codes[excluded.code] = codes.get(excluded.code, 0) + 1
    print(f"  excluded peaks: {codes}")
    assert result.fractions.fractions is not None, result.fractions.problems
    assert np.max(np.abs(100*np.array(fractions) - WEIGHED[sample])) < (1 if sample == "1b" else 4)
    assert all(len(scale.used) >= 2 for scale in result.phases)


def test_whole_pattern_1g(tmp_path):
    """Fixed three-phase list. Compare modes at the same first-stage geometry."""
    from qpa_pipeline import CIFS, LINES, GRAPHITE_MONOCHROMATOR
    from xrd_workbench.cif_document import load_cif_document
    from xrd_workbench.services.whole_pattern import Phase, parameters, refine

    phases = []
    for name, cif in CIFS.items():
        path = tmp_path / (name + ".cif")
        path.write_text(cif, encoding="utf-8")
        phases.append(Phase(load_cif_document(path)))
    x, y = np.loadtxt(Path(DATA) / "cpd-1g.prn", unpack=True)
    mask = (x >= LOW) & (x <= HIGH)
    args = (x[mask], y[mask], phases, LINES)
    opts = dict(background_degree=8, monochromator=GRAPHITE_MONOCHROMATOR)
    vary = ["p0.a", "p0.c", "p1.a", "p2.a", "p2.c", "zero", "W", "X", "U"]
    base = refine(*args, vary=vary, **opts)
    assert base.converged and base.rwp < .13
    print("1g initial", base.rwp)
    second = refine(*args, initial=base.parameters, vary=vary + ["asymmetry", "Y"], **opts)
    assert second.converged and second.rwp < .115
    assert max(abs(100*np.array(second.fractions)-WEIGHED["1g"])) < 2.
    print("1g whole", second.fractions, second.rwp, second.gof, second.bound_names)
    # Keep one origin-defining Zn z position fixed.
    coords = ["p0.Al1.z", "p0.O1.x", "p2.O1.z"]
    atoms = refine(*args, vary=vary+coords, initial=base.parameters, **opts)
    assert atoms.converged and atoms.rwp <= base.rwp+1e-7
    print("1g structural", atoms.rwp, [atoms.parameters[k] for k in coords], atoms.warnings)
    for mode in ("pawley", "le_bail"):
        initial = {k: base.parameters[k] for k in parameters(phases, mode=mode)}
        fit = refine(*args, mode=mode, initial=initial, **opts)
        print(mode, len(fit.amplitudes), fit.rwp, fit.warnings)
        assert fit.converged and fit.fractions is None and fit.rwp < .13
