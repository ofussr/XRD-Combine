"""Cross-check integrated intensities of local CIFs by a direct, signed hkl sum.

Run from the root with python -m tools.check_powder_intensities paths... .
No profile fitting, line list, symmetry filter or relative normalization is
used for the reference. The reader and atomic coefficient tables are shared.
"""
import argparse
import cmath
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

import numpy as np

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.io.reflections import read_scattering_factors, scattering_factor_path
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.models.structure_factors import dispersion_for
from xrd_workbench.services.powder_model import Phase, PhaseModel


def signed_sum(doc, factors, line, low, high):
    _, wavelength, weight = line
    a, b, c, alpha, beta, gamma = doc.diffraction.cell
    ca, cb, cg = map(lambda t: math.cos(math.radians(t)), (alpha, beta, gamma))
    sg = math.sin(math.radians(gamma))
    cy = (ca - cb*cg)/sg
    u, v, w = np.array([[a, 0, 0], [b*cg, b*sg, 0],
                        [c*cb, c*cy, c*math.sqrt(1-cb*cb-cy*cy)]])
    reciprocal = np.array([np.cross(v, w), np.cross(w, u), np.cross(u, v)]) / np.dot(u, np.cross(v, w))
    dispersion = dispersion_for(wavelength)
    result = defaultdict(float)
    q_max = 2*math.sin(math.radians(high/2))/wavelength
    limits = [math.ceil(t*q_max) for t in (a, b, c)]
    if math.prod(2*n+1 for n in limits) > 3_000_000:
        raise ValueError("Reference reflection box too large")
    atoms = []
    direct = np.array([u, v, w]).T
    for atom in doc.crystal.atoms:
        cart = None
        if atom.u_star is not None:
            xx, yy, zz, xy, xz, yz = atom.u_star
            cov = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            cart = direct @ cov @ direct.T
        atoms.append((atom.element, tuple(atom.fractional), atom.occupancy, atom.b_iso, cart))
    for h, k, l in product(*(range(-n, n+1) for n in limits)):
        direction = (h, k, l) @ reciprocal
        q = math.hypot(*direction)
        if q == 0 or q > q_max:
            continue
        theta = math.asin(q*wavelength/2)
        angle = math.degrees(2*theta)
        if not low <= angle <= high:
            continue
        s2 = (q/2)**2
        amplitudes = {}
        total = 0j
        for element, (x, y, z), occ, b_iso, cart in atoms:
            if element not in amplitudes:
                aa, cc, bb = factors[element]
                normal = cc + sum(ai*math.exp(-bi*s2) for ai, bi in zip(aa, bb))
                amplitudes[element] = normal + complex(*dispersion[element])
            atten = b_iso*s2 if cart is None else 2*math.pi**2*(direction @ cart @ direction)
            total += occ * amplitudes[element] * cmath.exp(-atten + 2j*math.pi*(h*x+k*y+l*z))
        lp = (1 + math.cos(2*theta)**2) / (math.sin(theta)**2 * math.cos(theta))
        result[round(angle, 7)] += weight*lp*abs(total)**2
    return result


def compare(doc, low=20., high=96.):
    factors = read_scattering_factors(scattering_factor_path())
    lines = RadiationSettings("cu_ka12").lines()
    model = PhaseModel(Phase(doc), 0, "rietveld")
    model.prepare(np.array([low, high]), lines, factors, None, 2.)
    results = model.reflections({k: p.value for k, p in model.params.items()})
    count, maximum = 0, 0.
    for line, (angles, areas, _) in zip(lines, results):
        reference = signed_sum(doc, factors, line, low, high)
        actual = defaultdict(float)
        for t, value in zip(angles, areas):
            if low <= t <= high:
                actual[round(float(t), 7)] += float(value)
        # A rounded special position can leave a tiny nonzero residue at a
        # forbidden reflection. Compare such residues to a floor relative to the strongest line.
        floor = max(reference.values(), default=0.)*1e-12
        for key in actual.keys() | reference.keys():
            ref, measured = reference[key], actual[key]
            if not math.isclose(ref, measured, rel_tol=1e-8, abs_tol=floor):
                raise ValueError(f"{line[0]} at {key}°: {ref} vs {measured}")
            if ref > floor:
                count += 1
                maximum = max(maximum, abs(measured-ref)/ref)
    return count, maximum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cifs", nargs="+", type=Path)
    for path in parser.parse_args().cifs:
        print(path.name, *compare(load_cif_document(path)), flush=True)
