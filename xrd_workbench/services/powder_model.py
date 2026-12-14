"""Bragg–Brentano profile model. Angles and both instrumental FWHMs are in degrees.

The input objects belong to the caller. A refinement never changes a measurement,
an indexed solution, a CIF or its display settings. See POWDER_REFINEMENT.md.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math

import numpy as np
from scipy.special import voigt_profile

from ..models.crystal import direct_basis, expanded_atoms, SITE_TOLERANCE
from ..models.diffraction import DiffractionAtom
from ..models.displacement import EIGHT_PI2, SiteTensor, factors as adp_factors, components, equivalent_b
from ..models.structure_factors import dispersion_for, structure_factors_squared
from .cell_refinement import constraint_rules, setting_for_operations
from .diffraction import _present_cell_reflections
from .quantitative import cell_mass
from .powder_corrections import TextureBasis
from .powder_broadening import Stephens, axial_kernel, axial_profile


@dataclass(frozen=True)
class Instrument:
    zero: float = 0.
    displacement: float = 0.  # coefficient of cos(theta) in degrees, -2h/R in radians
    U: float = .006
    V: float = 0.
    W: float = .006
    X: float = .035
    Y: float = .01
    asymmetry: float = 1.     # low/high half-width ratio
    fcj_s: float = 0.         # sample half-length / diffractometer radius
    fcj_h: float = 0.         # receiving slit half-length / radius


@dataclass(frozen=True)
class Phase:
    document: object         # CifDocument or CellPhaseDocument
    cell: tuple | None = None
    size_nm: float | None = None
    strain: float = 0.       # fractional, Cauchy convention
    march: float = 1.
    axis: tuple[int, int, int] = (0, 0, 1)
    harmonic_order: int = 0
    mu_cm: float | None = None
    diameter_um: float | None = None
    stephens: bool = False
    adp: str = "cif"  # cif, B, U, tensor


@dataclass(frozen=True)
class Parameter:
    value: float
    low: float
    high: float


def instrument_parameters(inst):
    limits = dict(zero=(-2., 2.), displacement=(-2., 2.), U=(0., 2.),
                  V=(-1., 1.), W=(1e-8, 2.), X=(0., 2.), Y=(0., 2.),
                  asymmetry=(.2, 5.), fcj_s=(0., .2), fcj_h=(0., .2))
    return {f.name: Parameter(getattr(inst, f.name), *limits[f.name]) for f in fields(inst)}


def widths(angle, wavelength, inst, size_nm=None, strain=0.):
    """Caglioti Gaussian plus additive Cauchy widths, size K=0.9 and 4ε tan θ."""
    theta = np.deg2rad(angle / 2)
    t = np.tan(theta)
    g2 = (inst.U*t + inst.V)*t + inst.W
    if np.any(g2 <= 0):
        raise ValueError("Non-positive Gaussian width")
    size = 0. if size_nm is None else np.rad2deg(.9*wavelength / (10*size_nm))
    lorentz = (inst.X + size) / np.cos(theta) + (inst.Y + np.rad2deg(4*strain))*t
    if np.any(lorentz < 0):
        raise ValueError("Negative Lorentzian width")
    return np.sqrt(g2 / (8*math.log(2))), lorentz / 2


def unit_profile(dx, sigma, gamma, ratio):
    """Split Voigt with unit area on the *infinite* axis, even near scan edges."""
    if ratio == 1:
        return voigt_profile(dx, sigma, gamma)
    return (2 / (1 + ratio)) * voigt_profile(np.where(dx < 0, dx / ratio, dx), sigma, gamma)


def _orbits(document):
    """Recover the independent site coordinates and their allowed displacements.

    For each distinct image use one generating operation. The site stabilizer
    projects displacements onto the invariant subspace (special positions).
    """
    crystal = document.crystal
    identity = [(np.eye(3), np.zeros(3))]
    sites = expanded_atoms(document.data, identity, crystal.direct)
    if len(set(s.label for s in sites)) != len(sites):
        raise ValueError("Site labels must be unique for structural refinement")
    result = []
    for site in sites:
        images = [i for i, atom in enumerate(crystal.atoms) if atom.label == site.label]
        matrices, generators = [], []
        for i in images:
            matches = []
            for rotation, translation in crystal.symmetry:
                d = rotation @ site.fractional + translation - crystal.atoms[i].fractional
                if np.linalg.norm(crystal.direct @ (d-np.rint(d))) < SITE_TOLERANCE:
                    matches.append(rotation)
            if not matches:
                raise ValueError(f"Unmatched symmetry image for {site.label}")
            matrices.append(np.mean(matches, axis=0))
            generators.append(matches[0])
        # Select independent rows of the displacement map at the source site.
        origin = next((i for i in images if np.allclose(crystal.atoms[i].fractional,
                                                        site.fractional, atol=1e-8, rtol=0.)), None)
        if origin is None:
            raise ValueError("Missing identity operation")
        projection = matrices[images.index(origin)]
        free = []
        for j in range(3):
            if np.linalg.matrix_rank(projection[free+[j]], tol=1e-8) > len(free):
                free.append(j)
        transform = np.linalg.pinv(projection[free], rcond=1e-8)
        result.append((site, images, free, np.array(matrices) @ transform, generators, origin))
    return result


def _reciprocal(cell):
    b = np.linalg.inv(direct_basis(*cell))
    return b @ b.T


def _q2(hkl, metric):
    return np.einsum("ni,ij,nj->n", hkl, metric, hkl)


CELL_NAMES = ("a", "b", "c", "alpha", "beta", "gamma")


def shared_sites(crystal):
    """Match periodic images even for different asymmetric representatives."""
    groups = {}
    for atom in crystal.atoms:
        key = tuple(np.round(atom.fractional, 7) % 1.)
        groups.setdefault(key, {}).setdefault(atom.label+".occ", None)
    return list(dict.fromkeys(tuple(g) for g in groups.values() if len(g) > 1))


class PhaseModel:
    """Fixed reflection identities and symmetry constraints across trial steps."""

    def __init__(self, phase, index, mode):
        self.phase = phase
        self.prefix = f"p{index}."
        self.doc = doc = phase.document
        self.structural = mode == "rietveld"
        self.orig = orig = tuple(phase.cell if phase.cell is not None else doc.diffraction.cell)
        direct_basis(*orig)
        crystal = doc.crystal
        if self.structural and not crystal.atoms:
            raise ValueError("Rietveld needs an atomic model for each phase")
        setting = setting_for_operations(crystal.symmetry)
        self.rules, _ = constraint_rules(setting, doc.diffraction.cell)
        self.params = {}
        for j, k in enumerate(self.rules):
            value = orig[j]
            required = orig[k] if isinstance(k, int) else k
            if abs(required-value) > 1e-4:
                raise ValueError("Cell inconsistent with symmetry or setting")
            if j == k and isinstance(k, int):
                span = .025*value if j < 3 else 1.5
                self.params[CELL_NAMES[j]] = Parameter(value, value-span, value+span)
        self.params["strain"] = Parameter(phase.strain, 0., .02)
        if phase.size_nm is not None:
            self.params["size_nm"] = Parameter(phase.size_nm, 1., 1e6)
        if phase.stephens and not self.structural:
            raise ValueError("Stephens broadening requires a structural model")
        self.stephens = Stephens(crystal.symmetry, _reciprocal(orig)) if phase.stephens else None
        if self.stephens:
            for name, value in self.stephens.initial.items():
                self.params[name] = Parameter(value, 0. if "4" in name else -100., 100.)
        self.orbits, self.tensors, self.shared = [], {}, []
        if phase.adp not in ("cif", "B", "U", "tensor"):
            raise ValueError("Unknown displacement model")
        self.footprint = self.harmonics = self._texture_cache = None
        if phase.harmonic_order and (not self.structural or phase.march != 1.):
            raise ValueError("Harmonics require Rietveld without March correction")
        if self.structural:
            if phase.harmonic_order:
                self.harmonics = TextureBasis(crystal.symmetry, orig, phase.harmonic_order)
                for name in self.harmonics.names:
                    self.params[name] = Parameter(0., -3., 3.)
            else:
                self.params["march"] = Parameter(phase.march, .1, 10.)
            if np.shape(phase.axis) != (3,) or not np.any(phase.axis) or not np.isfinite(phase.axis).all():
                raise ValueError("Invalid March axis")
            self.orbits = _orbits(doc)
            for atom, images, free, _, _, _ in self.orbits:
                for k in free:
                    value = atom.fractional[k]
                    self.params[f"{atom.label}.{'xyz'[k]}"] = Parameter(value, value-.1, value+.1)
                self.params[f"{atom.label}.occ"] = Parameter(atom.occupancy, 0., 1.)
                if phase.adp == "tensor" or (phase.adp == "cif" and atom.u_star is not None):
                    tensor = SiteTensor(atom, crystal.symmetry, crystal.direct, SITE_TOLERANCE)
                    self.tensors[atom.label] = tensor
                    for key, value in tensor.initial.items():
                        self.params[key] = Parameter(value, 0. if key[-1] == key[-2] else -1., 1.)
                elif phase.adp == "U":
                    self.params[f"{atom.label}.Uiso"] = Parameter(max(atom.b_iso, 0.)/EIGHT_PI2, 0., 30./EIGHT_PI2)
                else:
                    self.params[f"{atom.label}.B"] = Parameter(max(atom.b_iso, 0.), 0., 30.)
            self.shared = shared_sites(crystal)
        self._cache = None

    def cell(self, values):
        return tuple(float(values[CELL_NAMES[r]]) if isinstance(r, int) else r for r in self.rules)

    def atoms(self, values):
        atoms = list(self.doc.crystal.atoms)
        for group in self.shared:
            if sum(values[k] for k in group) > 1.+1e-8:
                raise ValueError("Excess site occupancy: "+", ".join(group))
        if self.tensors:
            direct = direct_basis(*self.cell(values))
            scales = adp_factors(direct)
        for site, images, free, maps, rotations, _ in self.orbits:
            label = site.label
            delta = [values[f"{label}.{'xyz'[j]}"] - site.fractional[j] for j in free]
            star = None
            if label in self.tensors:
                star = self.tensors[label].tensor(values, scales)
                b = equivalent_b(star, direct)
            elif self.phase.adp == "U":
                b = EIGHT_PI2*values[label+".Uiso"]
            else:
                b = values[label+".B"]
            for i, shift, r in zip(images, maps @ np.asarray(delta), rotations):
                atom = atoms[i]
                atoms[i] = replace(atom, fractional=atom.fractional + shift,
                                   occupancy=values[label+".occ"], b_iso=b,
                                   u_star=None if star is None else components(r @ star @ r.T))
            if any(delta) and len(images) > 1:
                xyz = np.array([atoms[i].fractional for i in images])
                delta_xyz = xyz[1:]-xyz[0]
                cart = (delta_xyz-np.rint(delta_xyz)) @ direct_basis(*self.cell(values)).T
                if np.any(np.linalg.norm(cart, axis=1) < SITE_TOLERANCE):
                    raise ValueError("Orbit collapse at "+label)
        return atoms

    def mass(self, values):
        return cell_mass(self.atoms(values), direct_basis(*self.cell(values)),
                         model_issues=self.doc.crystal.issues)

    def local(self, params):
        return {key: params[self.prefix+key] for key in self.params}

    def prepare(self, x, lines, factors, mono, margin):
        self._texture_cache = None
        self.lines, self.factors = lines, factors
        self.polarization = 1. if mono is None else math.cos(math.radians(mono))**2
        # Pawley and Le Bail keep their independent intensity columns.
        # Structural fits need an outer pool, then an angular window based
        # on the CURRENT cell. A change of lattice can move a peak's tails
        # across the boundary even when its centre stays outside the scan.
        self._window = (float(x[0]-margin), min(179.99, float(x[-1]+margin)))
        self._inverse_original = np.linalg.inv(direct_basis(*self.orig))
        self._grid_range, self._margin = (x[0], x[-1]), margin
        self._grid(x, margin, 1.03 if self.structural else 1.)

    def _grid(self, x, margin, stretch):
        lines = self.lines
        self._texture_cache = None
        d_min = min(w for _, w, _ in lines)/(2*math.sin(math.radians(self._window[1]/2))*stretch)
        limits = [math.ceil(a/d_min)+1 for a in self.orig[:3]]
        if math.prod(2*k+1 for k in limits) > 3_000_000:
            raise ValueError("Reflection box too large")
        grid = _present_cell_reflections(limits, _reciprocal(self.orig), d_min,
                                         self.doc.crystal.symmetry)
        hkl = np.asarray(grid, dtype=int).reshape(-1, 3)
        # A generic second metric separates accidental d coincidences which
        # can split as independent lattice parameters change.
        probe = tuple(self.orig[j]*(1 + .0007*(j+1)**2) if isinstance(j, int) else j
                      for j in self.rules)
        q = _q2(hkl, _reciprocal(self.orig))
        signature = np.stack((q, _q2(hkl, _reciprocal(probe))), axis=1)
        if self.stephens:
            # E.g. cubic 411 and 330 have the same d but distinct variances.
            signature = np.column_stack((signature, self.stephens.design(hkl)))
        _, rep, group = np.unique(signature.round(10), axis=0, return_index=True,
                                   return_inverse=True)
        self.hkl, self.group, self.rep = hkl, group.ravel(), hkl[rep]
        if self.stephens:
            self.strain_design = self.stephens.design(self.rep)
        self.indices = []
        for _, wave, _ in lines:
            sine = np.sqrt(q[rep]) * wave/2
            initial = np.rad2deg(2*np.arcsin(np.minimum(sine, 1)))
            pad = margin if self.structural else 0
            self.indices.append(np.flatnonzero((initial >= x[0]-pad) & (initial <= x[-1]+pad)))
        self.active = np.unique(np.concatenate(self.indices))
        self._stretch = stretch
        self._cache = None

    def _family_intensities(self, values, metric, d):
        atoms = [DiffractionAtom(a.element, *a.fractional, a.occupancy, a.b_iso, a.u_star)
                 for a in self.atoms(values)]
        march = values.get("march", 1.)
        texture = 1.
        if self.harmonics:
            cell = self.cell(values)
            if self._texture_cache is None or self._texture_cache[0] != cell:
                points = self.hkl @ np.linalg.inv(direct_basis(*cell))
                self._texture_cache = cell, self.harmonics.design(points)
            texture = self.harmonics.factors(self._texture_cache[1], values)
        elif march != 1.:
            axis = np.asarray(self.phase.axis)
            cos2 = (self.hkl @ metric @ axis)**2 * d[self.group]**2 / (axis @ metric @ axis)
            texture = (march**2*cos2 + (1.-np.clip(cos2, 0., 1.))/march)**(-1.5)
        result = []
        for _, wavelength, _ in self.lines:
            f2 = structure_factors_squared(self.hkl, d[self.group], atoms, self.factors,
                                           dispersion_for(wavelength))
            result.append(np.bincount(self.group, weights=f2*texture, minlength=len(d)))
        return result

    def reflections(self, values):
        key = tuple(v for k, v in values.items() if k not in ("strain", "size_nm")
                    and not (self.stephens and k in self.stephens.names))
        if self._cache is not None and key == self._cache[0]:
            return self._cache[1]
        cell = self.cell(values)
        if self.structural and cell != self.orig:
            # ||A A0^-1|| bounds d(hkl)/d0(hkl) for every Miller index,
            # including cells with a change in angles. Grow only as needed.
            stretch = np.linalg.norm(direct_basis(*cell) @ self._inverse_original, ord=2)
            if stretch > self._stretch:
                self._grid(self._grid_range, self._margin, stretch*1.01)
        metric = _reciprocal(cell)
        d = 1/np.sqrt(_q2(self.rep, metric))
        intensities = self._family_intensities(values, metric, d) if self.structural else None
        result = []
        for i, ((_, wave, wt), idx) in enumerate(zip(self.lines, self.indices)):
            if self.structural:
                lower, upper = self._window
                sine = wave/(2*d)
                idx = np.flatnonzero((sine >= math.sin(math.radians(lower/2))) &
                                     (sine <= math.sin(math.radians(upper/2))))
                sine = sine[idx]
            else:
                sine = wave / (2*d[idx])
            good = sine < 1.
            idx, sine = idx[good], sine[good]
            angle = 2*np.rad2deg(np.arcsin(sine))
            lp = (1 + self.polarization*(1-2*sine**2)**2)/(sine**2*np.sqrt(1-sine**2))
            area = wt * lp
            if self.footprint:
                area *= self.footprint.illuminated(angle)
            if self.structural:
                area *= intensities[i][idx]
                use = area > 1e-14
                angle, area, idx = angle[use], area[use], idx[use]
            result.append((angle, area, idx))
        self._cache = key, result
        return result

    def columns(self, x, values, inst):
        """One unit-scale pattern or one column per independent powder line."""
        count = 1 if self.structural else len(self.active)
        out = np.zeros((count, len(x)))
        ticks = []
        # A lattice change may enlarge the reflection grid and its Stephens basis.
        reflections = self.reflections(values)
        variance = self.stephens.variance(self.strain_design, values) if self.stephens else None
        axial = inst.fcj_s + inst.fcj_h > 0
        if axial and inst.asymmetry != 1.:
            raise ValueError("Choose FCJ or split asymmetry")
        for line, (angle, area, idx) in zip(self.lines, reflections):
            center = angle + inst.zero + inst.displacement*np.cos(np.deg2rad(angle/2))
            sigma, gamma = widths(angle, line[1], inst, values.get("size_nm"), values["strain"])
            if variance is not None:
                theta = np.deg2rad(angle/2)
                m = (2*np.sin(theta)/line[1])**2
                sigma = np.sqrt(sigma**2 + variance[idx]*(np.rad2deg(np.tan(theta))/m)**2)
            # Fade remote contributions at the outer guard as well as
            # tapering the individual tails. This keeps cell derivatives
            # continuous when a very broad reflection crosses the window.
            if self.structural:
                distance = np.maximum(x[0]-angle, angle-x[-1])
                edge = np.clip(10*(1-distance/self._margin), 0., 1.)
                area = area * (edge*edge*(3-2*edge))
            # Never renormalize cropped peaks.
            radii = np.maximum(2., 40*(2.355*sigma + 2*gamma))*max(1., inst.asymmetry)
            if axial:
                kernels = [axial_kernel(t, inst.fcj_s, inst.fcj_h, 2.355*sig+2*gam)
                           for t, sig, gam in zip(angle, sigma, gamma)]
                radii += [max(abs(k[0]))*1.12 for k in kernels]
            lo = np.searchsorted(x, center-radii)
            hi = np.searchsorted(x, center+radii, side="right")
            cols = np.zeros(len(idx), int) if self.structural else np.searchsorted(self.active, idx)
            for j, (a, b) in enumerate(zip(lo, hi)):
                if a >= b:
                    continue
                dx = x[a:b] - center[j]
                profile = (axial_profile(dx, sigma[j], gamma[j], kernels[j]) if axial else
                           unit_profile(dx, sigma[j], gamma[j], inst.asymmetry))
                u = np.clip(10*(1-np.abs(dx)/radii[j]), 0, 1)
                out[cols[j], a:b] += area[j] * profile * (u*u*(3-2*u))
            ticks.append((line[0], center, area, idx))
        return out.T, ticks
