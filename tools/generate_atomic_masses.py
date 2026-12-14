#!/usr/bin/env python3
"""Regenerate xrd_workbench/models/atomic_masses.py.

Developer-only helper, not imported by XRD Combine. Usage:

    python tools/generate_atomic_masses.py TABLES_DIR xrd_workbench/models/atomic_masses.py

TABLES_DIR must contain the two upstream files, saved unchanged:
  ciaaw.htm       https://www.ciaaw.org/abridged-atomic-weights.htm
  mass.mas26.txt  https://www-nds.iaea.org/amdc/ame2026/mass.mas26.txt
Edition checks fail loudly if either table changes.
"""

import html
import re
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
tables, out = Path(sys.argv[1]), Path(sys.argv[2])
page = (tables / "ciaaw.htm").read_text(encoding="utf-8", errors="replace")
assert "Abridged Standard Atomic Weights 2024" in page
standard = {}
for z, sym, value in re.findall(r"<tr><td>(\d+)</td><td>([A-Z][a-z]?)</td><td>.*?</td><td>(.*?)</td>", page):
    text = html.unescape(re.sub(r"<[^>]+>", "", value)).replace("\xa0", " ").strip()
    if text.startswith("\u2014"):
        standard[sym] = (int(z), None, None)
        continue
    m = re.fullmatch(r"([\d.]+)\s*\u00b1\s*([\d.]+)", text)
    assert m, (sym, text)
    standard[sym] = (int(z), m.group(1), m.group(2))
assert len(standard) == 118, len(standard)
nuclides = {}
estimated = set()
lines = (tables / "mass.mas26.txt").read_text(encoding="ascii").splitlines()
assert any("Ame2026" in l for l in lines[:20])
for line in lines:
    if not re.match(r"^[ 0]\s*-?\d+\s+\d+\s+\d+\s+\d+ ", line):
        continue
    z, a = int(line[9:14]), int(line[14:19])
    el = line[20:23].strip()
    if z == 0:
        continue  # the neutron
    whole, frac = line.split()[-3:-1]  # atomic mass: integer u, then micro-u
    assert whole.isdigit() and re.fullmatch(r"\d+[.#]\d*", frac), line
    est = "#" in frac
    assert standard[el][0] == z, (el, z)
    mass = int(whole) + float(frac.replace("#", ".")) / 1e6
    nuclides.setdefault(el, {})[a] = mass
    if est:
        estimated.add((el, a))
assert abs(nuclides["Tc"][99] - 98.906248114) < 1e-9 and abs(nuclides["H"][2] - 2.01410177784) < 1e-11
count = sum(map(len, nuclides.values()))
rows = []
for el, (z, value, unc) in sorted(standard.items(), key=lambda i: i[1][0]):
    isotopes = ", ".join(f"{a}: {m!r}" for a, m in sorted(nuclides.get(el, {}).items()))
    rows.append(f"    {el!r}: {{{isotopes}}},")
std_rows = [f"    {el!r}: ({value}, {unc})," for el, (z, value, unc) in
            sorted(standard.items(), key=lambda i: i[1][0]) if value]
est_rows = ", ".join(f"({el!r}, {a})" for el, a in sorted(estimated, key=lambda i: (standard[i[0]][0], i[1])))
out.write_text(f'''"""Atomic masses (no GUI). Generated file: do not edit by hand.

Standard atomic weights: CIAAW, "Abridged Standard Atomic Weights 2024",
https://www.ciaaw.org/abridged-atomic-weights.htm. The table rests on
T. Prohaska et al., "Standard atomic weights of the elements 2021 (IUPAC
Technical Report)", Pure Appl. Chem. 94 (2022) 573, doi:10.1515/pac-2019-0603,
with the 2024 revisions published by CIAAW. Values are abridged weights with
their uncertainties; elements without a standard atomic weight are absent.

Nuclide masses: AME2026, file mass.mas26 dated 24 Oct 2026,
https://www-nds.iaea.org/amdc/ame2026/mass.mas26.txt;
W. J. Huang, R. Chakma, M. Wang, F. G. Kondev and S. Naimi,
"The Ame2026 atomic mass evaluation", Chinese Physics C 50 (2026) 120002 and
120003, doi:10.1088/1674-1137/aebceb. Atomic (not nuclear) masses of ground
states in unified atomic mass units; {count} nuclides. ESTIMATED lists values
marked '#' in the table (extrapolated, not measured).
"""

from __future__ import annotations

STANDARD_SOURCE = "CIAAW Abridged Standard Atomic Weights 2024, doi:10.1515/pac-2019-0603"
NUCLIDE_SOURCE = "AME2026 (mass.mas26, 24 Oct 2026), doi:10.1088/1674-1137/aebceb"

# Element: (abridged standard atomic weight, uncertainty).
STANDARD_ATOMIC_WEIGHTS: dict[str, tuple[float, float]] = {{
{chr(10).join(std_rows)}
}}

# Element: {{mass number: atomic mass in u}}.
NUCLIDE_MASSES: dict[str, dict[int, float]] = {{
{chr(10).join(rows)}
}}

ESTIMATED: frozenset[tuple[str, int]] = frozenset({{{est_rows}}})

__all__ = ["ESTIMATED", "NUCLIDE_MASSES", "NUCLIDE_SOURCE", "STANDARD_ATOMIC_WEIGHTS",
           "STANDARD_SOURCE"]
''', encoding="utf-8", newline="\n")
print("standard", len(std_rows), "elements with nuclides", len(nuclides), "nuclides", count, "estimated", len(estimated))
