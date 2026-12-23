"""Scene time grids, and the timestamp precision of trajectory resampling."""

from types import SimpleNamespace

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence

from e2e_devkit.data.scene_times import scene_step_ns
from tests.fixtures.plans import recorded_future

_MIN = -(2**63)
_MAX = 2**63 - 1


@pytest.mark.parametrize(
    ("timestamps", "step"), [([-2, 0, 2], 2), ([0, 5], 5), ([_MIN, -1, _MAX - 1], _MAX)]
)
def test_scene_step_accepts_a_uniform_grid_across_zero(timestamps, step):
    assert scene_step_ns(SimpleNamespace(timestamps_ns=np.array(timestamps))) == step


@pytest.mark.parametrize(
    ("timestamps", "message"),
    [
        (np.ma.array([0, 1], mask=[True, False]), "known integers"),
        (np.array([0.0, 1.0]), "known integers"),
        (np.array([1, 0]), "increase strictly"),
        (np.array([0, 1, 3]), "equally spaced"),
        (np.array([_MIN, -1, _MAX]), "equally spaced"),
        (np.array([_MIN, 0]), "exceeds int64"),
        (np.array([0]), "at least two"),
    ],
)
def test_scene_step_rejects_invalid_grids(timestamps, message):
    with pytest.raises(ValueError, match=message):
        scene_step_ns(SimpleNamespace(timestamps_ns=timestamps))


def test_trajectory_resampling_subtracts_epoch_before_converting_to_seconds():
    scene = T4Scene(
        SceneMetadata("precision"),
        np.array([1_700_000_000_000_000_007, 1_700_000_000_100_000_007]),
        0,
        ego=EgoSequence.from_planar(poses=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
    )
    trajectory = recorded_future(scene, 1, 0.1)
    np.testing.assert_allclose(trajectory, [[1.0, 0.0, 0.0]])
