"""Fixed-time signals on a map's junctions, and Scenes that carry them."""

import numpy as np
import pytest
from t4scene.data.traffic_light import SignalState

from e2e_devkit.maps.queries import MapQueries
from e2e_devkit.maps.signal_approaches import SignalApproaches, signal_approaches
from e2e_devkit.sim.traffic_lights import STEP_NS, SignalCycles, TrafficLightSpec, lit
from tests.fixtures.maps import road, scene_with_native_map

CROSSING = SignalApproaches(
    np.array([1, 2, 3, 9]),
    np.array([[0.0, -10.0], [0.0, 10.0], [10.0, 0.0], [500.0, 0.0]]),
    np.array([np.pi / 2, -np.pi / 2, np.pi, 0.0]),
)
"""One junction with two lights along y and one along x, and a light far away."""


def test_the_axes_of_a_junction_are_never_open_together():
    cycles = SignalCycles(CROSSING, 5, np.random.default_rng(0))
    states = cycles.states(np.arange(3000) * STEP_NS)
    assert states.shape == (5, 3000, 4)
    np.testing.assert_array_equal(states[..., 0], states[..., 1])
    is_open = states != SignalState.RED
    assert not (is_open[..., 0] & is_open[..., 2]).any()
    assert is_open.any(1).all() and (~is_open).any(1).all()
    follows_green = (states[:, :-1] == SignalState.GREEN) & (states[:, 1:] != SignalState.GREEN)
    assert (states[:, 1:][follows_green] == SignalState.YELLOW).all()


def test_a_light_is_where_its_lane_meets_the_stop_line():
    data, _, light = road()
    found = signal_approaches(data)
    assert found.group_ids.tolist() == [light.id]
    np.testing.assert_allclose(found.stop_middle, [[0.0, 0.0]])
    np.testing.assert_allclose(found.heading, [0.0], atol=1e-9)


def test_a_scene_carries_the_lights_its_judge_reads():
    scene = scene_with_native_map()
    assert lit(scene, TrafficLightSpec().on_map(scene.map)) is scene
    seen = lit(scene, TrafficLightSpec("cycles", {"seed": 3}).on_map(scene.map))
    seen.validate()
    queries = MapQueries(scene.map)
    states = SignalCycles(signal_approaches(scene.map), 1, np.random.default_rng(3)).states(
        np.asarray(scene.timestamps_ns)
    )[0, :, 0]
    assert len(set(states.tolist())) > 1
    for row, state in enumerate(states):
        crossed = queries.red_light_crossing([-1.0, 0.0], [1.0, 0.0], seen.traffic_lights.at(row))
        assert crossed is bool(state == SignalState.RED)


@pytest.mark.parametrize(
    ("name", "params"),
    [("blinking", {}), ("cycles", {}), ("cycles", {"sead": 1}), ("cycles", {"seed": -1})],
)
def test_unknown_lights_and_wrong_params_are_refused_when_named(name, params):
    with pytest.raises(ValueError, match="traffic lights|seed"):
        TrafficLightSpec(name, params)
