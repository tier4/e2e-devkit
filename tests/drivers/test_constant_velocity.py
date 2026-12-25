"""The constant-velocity baseline plans along the ego velocity at the anchor, or refuses."""

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence

from e2e_devkit.drivers.constant_velocity import constant_velocity_driver


def _scene(velocities, available=None):
    """A Scene at the origin with planar ego `velocities` `(T, 2)`, anchored at its last row."""
    count = len(velocities)
    return T4Scene(
        SceneMetadata("sample"),
        np.arange(count, dtype=np.int64) * 100_000_000,
        count - 1,
        ego=EgoSequence.from_planar(
            poses=np.zeros((count, 3)), velocities=velocities, available=available
        ),
    )


def test_the_plan_extrapolates_the_velocity_at_the_anchor():
    (plan,) = constant_velocity_driver(3).drive_batch([_scene(np.array([[9.0, 0.0], [5.0, 1.0]]))])
    np.testing.assert_allclose(plan.poses[0], [[0.5, 0.1, 0], [1.0, 0.2, 0], [1.5, 0.3, 0]])


@pytest.mark.parametrize("component", [slice(None), 0, 1])
def test_a_velocity_that_is_unknown_at_the_anchor_is_refused(component):
    velocities = np.ma.array([[5.0, 0.0], [0.0, 0.0]], mask=False)
    velocities[1, component] = np.ma.masked
    with pytest.raises(ValueError, match="needs the ego velocity at the anchor"):
        constant_velocity_driver(3).drive_batch([_scene(velocities)])
