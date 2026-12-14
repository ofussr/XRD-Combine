"""Atomic displacement tensors in CIF and fractional coordinates.

U* is a covariance of fractional coordinates. The CIF convention is
U* = D U D where D contains the reciprocal axis lengths (no 2 pi).
"""
from __future__ import annotations

import numpy as np

EIGHT_PI2 = 8*np.pi**2
IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
NAMES = tuple(f"U{i+1}{j+1}" for i, j in IJ)


def components(tensor):
    return tuple(float(tensor[i, j]) for i, j in IJ)


def matrix(row):
    x, y, z, xy, xz, yz = row
    return np.array([[x, xy, xz], [xy, y, yz], [xz, yz, z]], float)


def factors(direct):
    lengths = np.linalg.norm(np.linalg.inv(direct), axis=1)
    return np.asarray(components(np.outer(lengths, lengths)))


def equivalent_b(star, direct):
    return float(EIGHT_PI2*np.trace(direct @ star @ direct.T)/3)


def stabilize(star, rotations):
    return sum(r @ star @ r.T for r in rotations)/len(rotations)


def check_tensor(star):
    if not np.all(np.isfinite(star)) or np.linalg.eigvalsh(star)[0] < -1e-12:
        raise ValueError("Nonphysical displacement tensor")


class SiteTensor:
    """Independent CIF entries from the stabilizer acting on symmetric U*."""

    def __init__(self, atom, symmetry, direct, tolerance):
        self.label = atom.label
        stabilizer = []
        self.rotations = []
        for r, t in symmetry:
            delta = r @ atom.fractional + t - atom.fractional
            if np.linalg.norm(direct @ (delta-np.rint(delta))) < tolerance:
                stabilizer.append(r)
        if not stabilizer:
            raise ValueError("Missing identity at atomic site")
        project = np.array([components(stabilize(matrix(v), stabilizer)) for v in np.eye(6)]).T
        independent = []
        for i in range(6):
            if np.linalg.matrix_rank(project[independent+[i]], tol=1e-9) > len(independent):
                independent.append(i)
        self.indices = independent
        self.names = tuple(f"{atom.label}.{NAMES[i]}" for i in independent)
        self.basis = project @ np.linalg.pinv(project[independent], rcond=1e-9)
        self.basis[abs(self.basis) < 1e-12] = 0.
        if atom.u_star is None:
            inv = np.linalg.inv(direct)
            start = inv @ inv.T * (atom.b_iso/EIGHT_PI2 if atom.b_iso > 0 else .005)
        else:
            start = matrix(atom.u_star)
        check_tensor(start)
        entries = project @ components(start) / factors(direct)
        self.initial = {k: float(entries[i]) for k, i in zip(self.names, independent)}

    def tensor(self, values, scales):
        free = np.asarray([values[k] for k in self.names])
        star = matrix(self.basis @ (free*scales[self.indices]))
        check_tensor(star)
        return star
