"""Independent analytic metrics and a published NIST line-position table.

No XRD Combine reflection calculator or indexing conversion is used here.
"""

import itertools
import math
import numpy as np

CELLS = {
    "cubic": (4, 4, 4, 90, 90, 90),
    "tetragonal": (4, 4, 6, 90, 90, 90),
    "hexagonal": (4, 4, 6, 90, 90, 120),
    "orthorhombic": (4, 5, 6, 90, 90, 90),
    "monoclinic": (4, 5, 6, 90, 110, 90),
    "triclinic": (4, 4.3, 4.7, 80, 95, 105),
}


def reciprocal(cell):
    a, b, c, alpha, beta, gamma = cell
    direct = np.diag([a*a, b*b, c*c]).astype(float)
    for i, j, left, right, angle in ((0, 1, a, b, gamma), (0, 2, a, c, beta), (1, 2, b, c, alpha)):
        direct[i, j] = direct[j, i] = left * right * math.cos(math.radians(angle))
    return np.linalg.inv(direct)


def q_lines(cell, count=25):
    metric = reciprocal(cell)
    values = {round(float(np.array(hkl) @ metric @ np.array(hkl)), 10)
              for hkl in itertools.product(range(-4, 5), repeat=3) if any(hkl)}
    return sorted(values)[:count]


# NIST SRM 640f certificate, 26 February 2019, Table 1, page 3.
# Published informational positions, not raw measured diffraction data.
# https://tsapps.nist.gov/srmext/certificates/archives/640f.pdf
NIST_SI_ANGLES = (28.441, 47.301, 56.120, 69.127, 76.373, 88.026,
                  94.947, 106.702, 114.085, 127.535, 136.882)
NIST_SI_WAVELENGTH = 1.5405929  # Certificate uses 0.15405929 nm.
NIST_SI_LATTICE = 5.431144  # 0.5431144 nm, certified at 22.5 °C.


# Cells for the exhaustive dichotomy tests (2θ data, Cu Kα1).
SEARCH_CELLS = {
    "cubic": (7, 7, 7, 90, 90, 90),
    "tetragonal": (9, 9, 14, 90, 90, 90),
    "hexagonal": (6, 6, 9.7, 90, 90, 120),
    "orthorhombic": (15, 8, 6, 90, 90, 90),
    "monoclinic": (12, 7, 5, 90, 105, 90),
    "triclinic": (5.2, 7.3, 9.1, 95, 103, 88),
}
CU_KA1 = 1.5405929


def two_theta_lines(cell, count=20, wavelength=CU_KA1, offset=0.0, decimals=3):
    """First distinct powder lines (degrees 2θ), plus an instrumental offset,
    rounded like measured positions. Index ranges follow from the cell."""
    metric = reciprocal(cell)
    direct = np.linalg.inv(metric)
    q_max = (2 / wavelength) ** 2
    limits = [int(math.sqrt(q_max * direct[i, i])) + 1 for i in range(3)]
    values = []
    for hkl in itertools.product(*(range(-n, n + 1) for n in limits)):
        if any(hkl):
            q = float(np.array(hkl) @ metric @ np.array(hkl))
            if q < q_max:
                values.append(q)
    values.sort()
    distinct = [values[0]]
    for q in values[1:]:
        if q - distinct[-1] > 1e-9 * q:
            distinct.append(q)
    angles = [math.degrees(2 * math.asin(wavelength * math.sqrt(q) / 2)) for q in distinct[:count]]
    return [round(a + offset, decimals) for a in angles]
