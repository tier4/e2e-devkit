"""The shared join gives each run the recording's route and refuses a run that carries another."""

from dataclasses import replace

import numpy as np
import pytest

from e2e_devkit.evaluation.closed_loop.margin import RecordedMarginEpisode
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import LaneGoalEvaluator
from tests.fixtures.margin import ROUTE_ROAD, TICKS, ego_poses, route, scene


def recording(*preferred):
    return scene(ego_poses(), map_data=ROUTE_ROAD, routes=route(*preferred))


def test_a_run_without_a_route_is_joined_with_the_recordings_route():
    recorded = recording(11, 22)
    episode = RecordedMarginEpisode(recorded, kind="lane_change", lane_goal=True)
    # A simulator run records no route and may end early.
    run = replace(recorded, routes=None).slice_time(0, 40)
    joined = episode.join(run).inputs
    routes, expected = joined.executed_scene.routes, recorded.routes.slice_time(0, 40)
    assert routes.rows == expected.rows and np.array_equal(routes.indices, expected.indices)
    # The lane goal reads that route: the run changes lanes into its target lane.
    goal = LaneGoalEvaluator().evaluate_episode(joined)
    assert goal.diagnostics["lane_goal"]["target_lane"] == [22]


def test_a_run_with_another_route_is_refused():
    episode = RecordedMarginEpisode(recording(11, 22), kind="lane_change", lane_goal=True)
    run = replace(episode.recorded_scene, routes=recording(11, 12).routes)
    with pytest.raises(ValueError, match="route must be the recorded Scene's route"):
        episode.join(run)


def test_rows_where_a_run_carries_no_route_are_not_compared():
    # The recording changes route on row 30 (11 then 22, then 11 then 12): a run whose
    # route arrives on its sixth row is accepted. Its first rows hold no route (-1), which
    # must not be read as the run's last route (the second one).
    first, second = route(11, 22), route(11, 12)
    recorded = scene(
        ego_poses(), map_data=ROUTE_ROAD, routes=[first] * 30 + [second] * (TICKS - 30)
    )
    episode = RecordedMarginEpisode(recorded, kind="lane_change")
    indices = np.asarray(recorded.routes.indices).copy()
    indices[:5] = -1
    run = replace(recorded, routes=replace(recorded.routes, indices=indices))
    joined = episode.join(run).inputs.executed_scene
    assert np.array_equal(joined.routes.indices, recorded.routes.indices)


def test_a_run_with_a_route_on_a_row_where_its_recording_has_none_is_refused():
    # The recording's route arrives on its sixth row; the run carries it from the first.
    recorded = scene(
        ego_poses(), map_data=ROUTE_ROAD, routes=[None] * 5 + [route(11, 22)] * (TICKS - 5)
    )
    episode = RecordedMarginEpisode(recorded, kind="lane_change")
    run = replace(episode.recorded_scene, routes=recording(11, 22).routes)
    with pytest.raises(ValueError, match="route must be the recorded Scene's route"):
        episode.join(run)


def test_a_run_with_a_route_its_recording_lacks_is_refused():
    episode = RecordedMarginEpisode(scene(ego_poses(), map_data=ROUTE_ROAD), kind="lane_change")
    run = replace(episode.recorded_scene, routes=recording(11, 22).routes)
    with pytest.raises(ValueError, match="route must be the recorded Scene's route"):
        episode.join(run)
