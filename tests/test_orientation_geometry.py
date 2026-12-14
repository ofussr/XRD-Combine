import numpy as np
import pytest

from pole_fixtures import phase
from xrd_workbench.services.orientation import axis_drag, axis_twist, view_normal, zone_indices, zone_trace
from xrd_workbench.services.pole_figure import base_orientation, pole_plot_to_sphere, rotation_y


@pytest.mark.parametrize('projection', ['equal_area', 'stereographic'])
def test_zone_geometry(projection):
    crystal = phase('cubic', (4, 4, 4, 90, 90, 90)).crystal
    pair = (2, 0, 0), (0, 3, 0)
    assert zone_indices(*pair) == (0, 0, 1)
    circle = zone_trace(crystal, np.eye(3), *pair, projection)
    np.testing.assert_allclose(np.linalg.norm(circle, axis=1), 1., atol=1e-12)
    np.testing.assert_allclose(circle[90], [-2**-.5, 2**-.5], atol=1e-12)
    diameter = zone_trace(crystal, rotation_y(90), *pair, projection)
    np.testing.assert_allclose(diameter[:, 1], 0., atol=1e-12)
    assert np.min(np.linalg.norm(diameter, axis=1)) < 1e-7
    orientation = rotation_y(36)
    tilted = zone_trace(crystal, orientation, *pair, projection)
    vectors = np.array([pole_plot_to_sphere(x, y, projection) for x, y in tilted[5:-5]])
    np.testing.assert_allclose(vectors @ orientation[:, 2], 0., atol=1e-10)


def test_signed_normal_and_smallest_level():
    crystal = phase('test', (3, 5, 7, 77, 91, 109)).crystal
    for target in [(1, -2, 1), (-1, 0, 0), (0, 0, -1)]:
        hkl, error = view_normal(crystal, base_orientation(crystal, target))
        assert hkl == target and error < 1e-10
    cubic = phase('test', (4, 4, 4, 90, 90, 90)).crystal
    assert view_normal(cubic, rotation_y(2))[0] == (0, 0, 1)
    assert view_normal(cubic, rotation_y(2.01))[0] == (-1, 0, 15)


def test_axis_singularities():
    axis = np.array([0., 0., 1.])
    assert axis_drag(axis, axis, np.array([1., 0., 0.])) is None
    assert axis_twist(axis, rotation_y(180.)) is None
