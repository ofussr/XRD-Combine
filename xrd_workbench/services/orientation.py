"""Signed view normals and pole manipulation in the crystal Cartesian frame."""
from functools import lru_cache
from itertools import count
import math

import numpy as np

from .pole_figure import pole_plot_coordinates, projection_code, rotation_axis_angle


def unit(vector):
    return vector / np.linalg.norm(vector)


@lru_cache(maxsize=32)
def _shell(level):
    """Integer triples on the six faces of a cube, without shared edges."""
    faces = []
    for axis in range(3):
        a, b = [j for j in range(3) if j != axis]
        u, v = np.mgrid[-level + (a < axis):level + 1 - (a < axis),
                        -level + (b < axis):level + 1 - (b < axis)]
        face = np.empty((u.size, 3), dtype=float)
        face[:, axis], face[:, a], face[:, b] = level, u.ravel(), v.ravel()
        faces.extend((face, -face))
    return np.concatenate(faces)


def _large_shell(level, lower, upper):
    # Cone bounds in index space restrict enumeration for anisotropic cells.
    # Stream long faces in rows instead of allocating a cubic search grid.
    lo = np.ceil(level * lower).astype(int)
    hi = np.floor(level * upper).astype(int)
    for axis in range(3):
        a, b = [j for j in range(3) if j != axis]
        for side in (-level, level):
            if not lo[axis] <= side <= hi[axis]:
                continue
            for i in range(lo[a], hi[a]+1):
                for start in range(lo[b], hi[b]+1, 4096):
                    values = np.arange(start, min(start + 4096, hi[b]+1))
                    face = np.empty((len(values), 3))
                    face[:, axis], face[:, a], face[:, b] = side, i, values
                    yield face


def view_normal(crystal, orientation):
    """First nonempty max-index shell in a 2° cone, then least angular error."""
    direction = unit(np.asarray(orientation, dtype=float)[2])
    basis = np.asarray(crystal.reciprocal)
    inverse = np.linalg.inv(basis)
    q = inverse @ direction
    if not np.all(np.isfinite(q)):
        raise ValueError('Invalid viewing direction')
    radius = math.radians(2.)
    # For any unit normal in the cone, each reciprocal coordinate falls
    # within this interval. Bound its ratio to the largest absolute index.
    error = 2 * math.sin(radius / 2) * np.linalg.norm(inverse, axis=1)
    small = max(float(np.max(abs(q) - error)), np.finfo(float).eps)
    large = float(np.max(abs(q) + error))
    low, high = q - error, q + error
    lower = np.maximum(-1., np.minimum(low / small, low / large))
    upper = np.minimum(1., np.maximum(high / small, high / large))
    for level in count(1):
        faces = (_shell(level),) if level <= 32 else _large_shell(level, lower, upper)
        best = None
        for indices in faces:
            normals = indices @ basis.T
            cosine = (normals @ direction) / np.linalg.norm(normals, axis=1)
            i = int(cosine.argmax())
            if cosine[i] < math.cos(radius) - 1e-14:
                continue
            normal = normals[i]
            angle = math.atan2(np.linalg.norm(np.cross(direction, normal)), direction @ normal)
            if angle <= radius + 1e-14:
                candidate = (angle, tuple(map(int, indices[i])))
                if best is None or candidate < best:
                    best = candidate
        if best is not None:
            return best[1], math.degrees(best[0])


def axis_drag(axis, previous, current):
    a = unit(axis)
    u = previous - a * (a @ previous)
    v = current - a * (a @ current)
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-12:
        return None
    return rotation_axis_angle(a, math.atan2(a @ np.cross(u, v), u @ v))


def axis_twist(axis, delta):
    """Closest rotation around axis (quaternion twist in matrix form)."""
    a = unit(axis)
    skew = delta - delta.T
    sine = a @ [skew[2, 1], skew[0, 2], skew[1, 0]]
    cosine = np.trace(delta) - a @ delta @ a
    if math.hypot(sine, cosine) < 1e-12:
        return None
    return rotation_axis_angle(a, math.atan2(sine, cosine))


def zone_indices(first, second):
    indices = tuple(map(int, np.cross(first, second)))
    factor = math.gcd(*indices)
    if not factor:
        raise ValueError('Parallel poles')
    return tuple(value // factor for value in indices)


def zone_trace(crystal, orientation, first, second, projection):
    """Sample the upper semicircle between the two equator crossings."""
    zone_indices(first, second)
    axis = unit(orientation @ np.cross(crystal.reciprocal_vector(first),
                                       crystal.reciprocal_vector(second)))
    edge = np.cross([0., 0., 1.], axis)
    if np.linalg.norm(edge) < 1e-12:
        return np.array([pole_plot_coordinates(1., t) for t in np.linspace(0, 2*math.pi, 721)])
    edge = unit(edge)
    top = np.cross(axis, edge)
    angles = np.linspace(0., math.pi, 361)[:, None]
    points = np.cos(angles) * edge + np.sin(angles) * top
    z = np.clip(points[:, 2], 0., 1.)
    radii = np.sqrt(1.-z) if projection_code(projection) == 'equal_area' else np.sqrt((1.-z)/(1.+z))
    return np.array([pole_plot_coordinates(r, phi) for r, phi in
                     zip(radii, np.arctan2(points[:, 1], points[:, 0]))])
