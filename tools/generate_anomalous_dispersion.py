#!/usr/bin/env python3
"""Regenerate xrd_workbench/models/anomalous_dispersion.py.

Developer-only helper, not imported by XRD Combine. Usage:

    python tools/generate_anomalous_dispersion.py XRAYLIB_DATA_DIR \
        xrd_workbench/models/anomalous_dispersion.py

XRAYLIB_DATA_DIR holds data/fi.dat and data/fii.dat of xraylib 4.3.0
(https://github.com/tschoonj/xraylib, tag xraylib-4.3.0), saved unchanged.
They tabulate EPDL97 anomalous scattering factors for Z = 1–100 with the
second derivatives xraylib uses for its cubic spline; the values here are
evaluated with the same spline (Numerical Recipes ``splint``), so they equal
xraylib's Fi(Z, E) and −Fii(Z, E).

Only the lines of the radiation presets are tabulated: near an absorption
edge f′ cannot be interpolated reliably from a coarse grid, so arbitrary
wavelengths are left for a separate decision.
"""

import bisect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xrd_workbench.models.elements import SYMBOLS  # noqa: E402
from xrd_workbench.models.radiation import PRESETS  # noqa: E402

# hc in keV·Å (CODATA 2018 exact h, c and e).
HC = 12.398419843320026
FILE_SIZES = {"fi.dat": 1815213, "fii.dat": 1853079}  # xraylib-4.3.0


def read(path: Path) -> dict[int, list[tuple[float, float, float]]]:
    lines = path.read_text(encoding="ascii").split("\n")
    result, index = {}, 0
    for z in range(1, 101):
        count = int(lines[index])
        index += 1
        result[z] = [tuple(map(float, lines[index + k].split("\t"))) for k in range(count)]
        index += count
    return result


def splint(rows, x: float) -> float:
    xa = [r[0] for r in rows]
    ya = [r[1] for r in rows]
    y2 = [r[2] for r in rows]
    high = max(1, min(bisect.bisect_left(xa, x), len(xa) - 1))
    low = high - 1
    h = xa[high] - xa[low]
    a = (xa[high] - x) / h
    b = (x - xa[low]) / h
    return a * ya[low] + b * ya[high] + ((a ** 3 - a) * y2[low] + (b ** 3 - b) * y2[high]) * h * h / 6


def main(folder: Path, out: Path) -> None:
    for name, size in FILE_SIZES.items():
        if (folder / name).stat().st_size != size:
            raise SystemExit(f"{name} is not the xraylib-4.3.0 file")
    fi, fii = read(folder / "fi.dat"), read(folder / "fii.dat")
    lines = {}
    for preset in PRESETS:
        for name, wavelength, _weight in preset.lines:
            lines.setdefault(round(wavelength, 6), name)
    blocks = []
    for wavelength, name in sorted(lines.items()):
        energy = HC / wavelength
        rows = []
        for z in range(1, 101):
            real = splint(fi[z], energy)
            imaginary = -splint(fii[z], energy)  # EPDL97 stores −f″
            rows.append(f"        {SYMBOLS[z - 1]!r}: ({real:.4f}, {imaginary:.4f}),")
        blocks.append(f"    # {name}, {energy:.5f} keV\n    {wavelength!r}: {{\n"
                      + "\n".join(rows) + "\n    },")
    text = f'''"""Anomalous scattering factors f′ and f″ at the preset spectral lines.

Generated file: do not edit by hand (tools/generate_anomalous_dispersion.py).

Values: EPDL97 anomalous scattering factors as distributed in xraylib 4.3.0
(data/fi.dat, data/fii.dat; https://github.com/tschoonj/xraylib, BSD-3-Clause
licence reproduced in THIRD_PARTY_NOTICES.txt), evaluated with xraylib's
cubic spline at E = hc/λ, hc = {HC} keV·Å. f″ is positive: f = f₀ + f′ + i f″.

EPDL97: D. E. Cullen, J. H. Hubbell and L. Kissel, "EPDL97: the Evaluated
Photon Data Library, '97 Version", UCRL-50400 Vol. 6 Rev. 5 (1997),
doi:10.2172/295438.

Keys are wavelengths in Å, rounded to 1e-6; Z = 1–100.
"""

from __future__ import annotations

SOURCE = "EPDL97 (doi:10.2172/295438) via xraylib 4.3.0"

DISPERSION: dict[float, dict[str, tuple[float, float]]] = {{
{chr(10).join(blocks)}
}}

__all__ = ["DISPERSION", "SOURCE"]
'''
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(lines)} lines, 100 elements")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
