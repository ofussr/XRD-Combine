"""Optional physical corrections. Units, approximations and sources in POWDER_REFINEMENT.md."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import sph_harm_y
from scipy.optimize import brentq

from ..models.crystal import direct_basis


@dataclass(frozen=True)
class Footprint:
    """Fixed divergence slit, centered flat plate, uniform angular flux."""
    radius_mm: float
    divergence_deg: float
    length_mm: float

    def __post_init__(self):
        if not (np.isfinite(list(vars(self).values())).all() and
                0 < self.length_mm < 2*self.radius_mm and 0 < self.divergence_deg < 90):
            raise ValueError("Check radius, full divergence angle and specimen length")

    def illuminated(self, two_theta):
        theta = np.deg2rad(two_theta)/2
        a, slit = self.length_mm/2, np.deg2rad(self.divergence_deg)/2
        spans = [np.arctan2(a*np.sin(theta), self.radius_mm + side*a*np.cos(theta))
                 for side in (-1, 1)]
        return sum(np.minimum(slit, span) for span in spans)/(2*slit)


def displacement_coefficient(height_mm, radius_mm):
    if not np.isfinite([height_mm, radius_mm]).all() or radius_mm <= 0:
        raise ValueError("Invalid specimen height or radius")
    return float(np.rad2deg(-2*height_mm/radius_mm))


def _basis(points, order):
    """Real tesseral basis in the orthonormal Cartesian crystal frame. Mean square 1."""
    u = points / np.linalg.norm(points, axis=1)[:, None]
    polar = np.arccos(np.clip(u[:, 2], -1, 1))
    azimuth = np.arctan2(u[:, 1], u[:, 0])
    cols = {}
    for degree in range(2, order+1, 2):
        for m in range(degree+1):
            y = sph_harm_y(degree, m, polar, azimuth)*np.sqrt((8 if m else 4)*np.pi)
            cols[f"H{degree}{m}c"] = y.real
            if m:
                cols[f"H{degree}{m}s"] = y.imag
    return tuple(cols), np.column_stack(tuple(cols.values()))


def _sphere(n):
    k = np.arange(n) + .5
    z = 2*k/n - 1
    r = np.sqrt(1-z*z)
    phi = np.pi*(3-np.sqrt(5))*k
    return np.column_stack((r*np.cos(phi), r*np.sin(phi), z))


class TextureBasis:
    """Project onto the crystal point group, one sample axis (surface normal)."""
    def __init__(self, symmetry, cell, order):
        if order not in (2, 4):
            raise ValueError("Choose spherical harmonic order 2 or 4")
        b = np.linalg.inv(direct_basis(*cell)).T
        rotations = np.unique([r for r, _ in symmetry], axis=0)
        frame = b @ np.linalg.inv(rotations).transpose(0, 2, 1) @ np.linalg.inv(b)
        grid = _sphere(96)
        names, base = _basis(grid, order)
        projected = np.mean([_basis(grid @ matrix.T, order)[1] for matrix in frame], axis=0)
        # Rotation preserves degree. Solve once for the exact representation on
        # this finite basis. Skip extinction and linear dependence by symmetry.
        transform = np.linalg.lstsq(base, projected, rcond=None)[0]
        keep = []
        for j in range(len(names)):
            if np.linalg.matrix_rank(transform[:, keep+[j]], tol=1e-7) > len(keep):
                keep.append(j)
        self.names = tuple(names[j] for j in keep)
        if not self.names:
            raise ValueError("No invariant harmonic at this order. Try order 4.")
        self.map = transform[:, keep]
        self.map[np.abs(self.map) < 1e-12] = 0.
        self.order = order
        self.check = self.design(_sphere(1024))

    def design(self, points):
        return _basis(points, self.order)[1] @ self.map

    def factors(self, design, values):
        coeff = np.array([values[k] for k in self.names])
        t = 1 + design @ coeff
        if np.any(t <= 0) or np.any(self.check @ coeff <= -1):
            raise ValueError("Non-positive texture density")
        return t


@lru_cache(maxsize=1)
def _paths():
    """Dimensionless incoming + outgoing lengths in a sphere, representative 2theta=30°."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    r = (nodes[:, None, None]+1)/2
    z = nodes[None, :, None]
    phi = (np.arange(32)+.5)*(2*np.pi/32)
    incoming = r*z
    outgoing = r*(z*np.sqrt(.75) + .5*np.sqrt(1-z*z)*np.cos(phi))
    path = (np.sqrt(1-r*r+incoming**2) + incoming
            + np.sqrt(1-r*r+outgoing**2) - outgoing)
    volume = 3*r*r*weights[:, None, None]*weights[None, :, None]/(4*len(phi))
    return path.ravel(), np.broadcast_to(volume, path.shape).ravel().copy()


@dataclass(frozen=True)
class Absorption:
    fractions: tuple
    tau: tuple
    mu_d: tuple
    mixture_mu: float
    warnings: tuple


def absorption_inputs(phases, mode):
    if all(p.mu_cm is None and p.diameter_um is None for p in phases):
        return None
    if mode != 'rietveld':
        raise ValueError("Microabsorption requires structural phases")
    data = np.asarray([(p.mu_cm, p.diameter_um) for p in phases], dtype=float)
    if not np.isfinite(data).all() or np.any(data <= 0):
        raise ValueError("Enter positive linear absorption and particle diameter for every phase")
    mu, diameter = data.T
    if np.any(mu*diameter*1e-4 >= 1):
        raise ValueError("Brindley model inapplicable at μD ≥ 1")
    return mu, diameter


def brindley(raw, density, mu_cm, diameter_um):
    """Implicit volume-weighted mixture absorption. Particle diameter in µm, μ in 1/cm."""
    raw, rho, mu, d = (np.asarray(a, float) for a in (raw, density, mu_cm, diameter_um))
    if (raw.ndim != 1 or not len(raw) or any(a.shape != raw.shape for a in (rho, mu, d))
            or not np.isfinite([raw, rho, mu, d]).all() or np.any(raw < 0)
            or not np.isclose(sum(raw), 1.) or np.any(rho <= 0) or np.any(mu <= 0)
            or np.any(d <= 0) or np.any(mu*d*1e-4 >= 1)):
        raise ValueError("Invalid Brindley inputs or μD ≥ 1")
    path, volume = _paths()
    diameter = d*1.e-4
    def weights(mean):
        contrast = (mu-mean)*diameter
        # Avoid overflow when a weak absorber in a highly absorbing matrix
        # violates the small-contrast assumption, even at a bracket endpoint.
        tau = np.exp(-.5*np.maximum(contrast[:, None], -300)*path) @ volume
        w = raw/tau
        return w/w.sum(), tau

    def balance(mean):
        v = weights(mean)[0]/rho
        return v @ (mu-mean)/v.sum()

    mean = float(brentq(balance, mu.min(), mu.max()))
    w, tau = weights(mean)
    if np.any(np.abs(mu-mean)*diameter >= 1):
        raise ValueError("Brindley contrast |μ−μ_mix|D ≥ 1")
    warnings = []
    if np.max(mu*diameter) < .01:
        warnings.append("negligible_microabsorption")
    if np.any(np.maximum(mu, np.abs(mu-mean))*diameter >= .1):
        warnings.append("approximate_microabsorption")
    return Absorption(tuple(map(float, w)), tuple(map(float, tau)),
                      tuple(map(float, mu*diameter)), mean, tuple(warnings))
