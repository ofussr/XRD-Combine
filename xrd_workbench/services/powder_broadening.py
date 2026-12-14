"""Axial divergence and metric variance. See POWDER_REFINEMENT.md for conventions."""
from functools import lru_cache
import math

import numpy as np
from scipy.special import roots_legendre, voigt_profile


@lru_cache(maxsize=12)
def _rule(n):
    return roots_legendre(n)


def axial_kernel(two_theta, s, h, resolution):
    """Normalized Finger–Cox–Jephcoat shifts in degrees. s = S/L, h = H/L.

    Integrate over axial separation t = |z|/L. Substitution t = |tan(2θ)| sin b
    removes the endpoint singularities at the cone and at the equator.
    """
    if not (0 < two_theta < 180 and 0 <= s <= .2 and 0 <= h <= .2 and resolution > 0):
        raise ValueError("Invalid FCJ geometry")
    if s+h == 0 or abs(two_theta-90.) < 1e-10:
        return np.zeros(1), np.ones(1)
    a = math.radians(two_theta)
    limit = abs(math.tan(a))
    end = math.asin(min((s+h)/limit, 1.))
    bend = math.asin(min(abs(s-h)/limit, 1.))
    cosine = math.cos(a)
    shifts, weights = [], []
    for lo, hi in ((0., bend), (bend, end)):
        if hi <= lo:
            continue
        def phi(b):
            z = limit * math.sin(b)
            return math.acos(max(-1., min(1., cosine*math.sqrt(1+z*z))))
        # Split long spans so that even a narrow Voigt core is sampled.
        extent = abs(math.degrees(phi(hi)-phi(lo)))
        pieces = max(1, math.ceil(extent/(3*resolution)))
        if pieces > 512:
            raise ValueError("FCJ span too large for this peak width")
        nodes, w = _rule(12)
        scale = (hi-lo)/(2*pieces)
        grid = lo + scale*(2*np.arange(pieces)[:, None]+1+nodes)
        z = limit*np.sin(grid.ravel())
        overlap = 1. if lo == 0 and bend > 0 else (s+h-z)/(2*min(s, h))
        angles = np.arccos(np.clip(cosine*np.sqrt(1+z*z), -1., 1.))
        shifts.append(np.rad2deg(angles-a))
        weights.append(scale*np.tile(w, pieces)*overlap/(1+z*z))
    mass = np.concatenate(weights)
    return np.concatenate(shifts), mass/mass.sum()


def axial_profile(dx, sigma, gamma, kernel):
    """Convolve the symmetric unit-area core without normalizing a cropped grid."""
    shifts, weights = kernel
    out = np.zeros_like(dx, dtype=float)
    block = max(1, 200000//max(1, len(dx)))
    for i in range(0, len(shifts), block):
        x = dx[None, :] - shifts[i:i+block, None]
        out += weights[i:i+block] @ voigt_profile(x, sigma, gamma)
    return out


# Coefficients multiply raw monomials, without multinomial prefactors.
_POWERS = ((4,0,0), (0,4,0), (0,0,4), (2,2,0), (2,0,2), (0,2,2),
           (3,1,0), (3,0,1), (1,3,0), (0,3,1), (1,0,3), (0,1,3),
           (2,1,1), (1,2,1), (1,1,2))


def _monomials(hkl):
    h, k, l = np.asarray(hkl, float).T
    return np.column_stack([h**i * k**j * l**m for i, j, m in _POWERS])


@lru_cache(maxsize=64)
def _invariants(rotations):
    # Project homogeneous polynomials onto the actual reciprocal point group.
    # An unisolvent triangular grid (h+k+l=4) fixes all 15 coefficients.
    grid = np.array(_POWERS, float)
    sums = sum(_monomials(grid @ np.reshape(r, (3, 3))) for r in rotations)
    rows = np.rint(np.linalg.solve(_monomials(grid), sums)).T
    pivots = []
    for i in range(15):
        j = len(pivots)
        index = j + np.argmax(abs(rows[j:, i]))
        if abs(rows[index, i]) < 1e-9:
            continue
        rows[[j, index]] = rows[[index, j]]
        rows[j] /= rows[j, i]
        for k in range(15):
            if k != j:
                rows[k] -= rows[k, i]*rows[j]
        pivots.append(i)
    return tuple(pivots), rows[:len(pivots)].T.copy()


class Stephens:
    """Variance of M = 1/d^2, in 10^-6 Å^-4 per raw quartic monomial."""

    def __init__(self, symmetry, metric):
        rotations = tuple(sorted({tuple(np.rint(r).astype(int).ravel()) for r, _ in symmetry}))
        pivots, self.matrix = _invariants(rotations)
        self.names = tuple("S%d%d%d" % _POWERS[i] for i in pivots)
        grid = np.array(_POWERS, float)
        q = np.einsum("ni,ij,nj->n", grid, metric, grid)
        # Interior point corresponding to rms delta-d/d of 0.0005.
        initial = np.linalg.solve(_monomials(grid), q*q)[list(pivots)]
        self.initial = dict(zip(self.names, map(float, initial)))
        test = np.indices((9, 9, 9)).reshape(3, -1).T-4
        self.check = self.design(test)

    def design(self, hkl):
        return _monomials(hkl) @ self.matrix

    def variance(self, design, values):
        coeff = np.array([values[k] for k in self.names])
        v = design @ coeff
        if np.any(v < -1e-12) or np.any(self.check @ coeff < -1e-12):
            raise ValueError("Negative Stephens variance")
        return np.maximum(v, 0.)*1e-6
