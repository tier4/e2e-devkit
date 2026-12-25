"""LaneGoalEvaluator on avoidance: past the vehicle standing in the start lane, then 70 % of the box back in it on a row after."""

import json
from dataclasses import asdict

import numpy as np
import pytest
from t4scene.taxonomy import PerceptionLabelV1

from tests.fixtures.margin import (
    DT,
    LEFT,
    RIGHT,
    ROUTE_ROAD,
    TICKS,
    ego_poses,
    goal,
    goal_diag,
    road_user,
    route,
    scene,
    swerve,
)

T = np.arange(TICKS) * DT
CAR = int(PerceptionLabelV1.CAR)
# route_road() with a route that keeps the right lane (11 then 12): the start lane. A car
# parked on its edge, x 26-30.5 m, y -3.5 to -1.7 m, blocks it; the swerve (out at 3-5 s to
# y = -0.25 m, back at 6.5-8.5 s) gets past it and back.
KEEP_RIGHT = route(11, 12)
PARKED = road_user("parked", CAR, 28.25, -2.6)


def judged(poses, objects=(PARKED,), **kwargs):
    executed = scene(poses, objects=objects, map_data=ROUTE_ROAD, routes=KEEP_RIGHT)
    return goal(executed, kind="avoidance", **kwargs)


def driven(speeds, lateral):
    """Poses driving speeds[k] m/s on row k along +x, at lateral(t)."""
    x = np.concatenate([[0.0], np.cumsum(speeds[1:] * DT)])
    y = lateral(T)
    return np.column_stack([x, y, np.arctan2(np.gradient(y), np.maximum(np.gradient(x), 1e-6))])


def test_an_avoidance_past_the_parked_car_and_back_in_its_lane_passes():
    result = judged(ego_poses(lateral=swerve))
    d = goal_diag(result)
    assert result.passed is True
    assert (d["goal_lane"], d["start_lane"], d["target_lane"]) == ("start_lane", [11, 12], [])
    # The car's far end, x = 30.5 m, is 31.5 m ahead of the first rear bumper (1 m behind the
    # pose at x = 0); the rear bumper is past it from 6.3 s, and the box is back in the lane after.
    assert d["blocking"] == {"track_id": "parked", "far_m": pytest.approx(31.5), "candidates": 1}
    assert d["progress_tick"] == pytest.approx(63, abs=1)
    assert d["goal_tick"] >= d["progress_tick"] and d["end_share"] == pytest.approx(1.0)
    json.dumps(asdict(result), allow_nan=False)


def test_an_easy_avoidance_has_no_time_limit():
    normal = judged(ego_poses(lateral=swerve))
    easy = judged(
        ego_poses(lateral=swerve),
        every_road_user=True,
        complete_within_s=0.1,
        complete_within_easy_s=0.1,
    )
    assert easy.passed is True and goal_diag(easy)["goal_tick"] == goal_diag(normal)["goal_tick"]


def test_a_run_that_waits_behind_the_car_fails_though_in_its_lane():
    # It slows to a stop at x = 20 m, behind the car, and never leaves the lane.
    speeds = np.clip(5.0 - np.maximum(T - 2.0, 0.0) * 1.25, 0.0, None)
    result = judged(driven(speeds, lambda t: np.full_like(t, RIGHT)))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_past_vehicle"
    assert (
        d["end_share"] == 1.0
        and "never got past the blocking vehicle parked" in d["fail_reasons"][0]
    )


def test_a_vehicle_beside_the_ego_on_the_first_row_is_not_the_blocking_vehicle():
    # A car parked beside the ego's start (x -0.75 to 3.75 m, y -4.7 to -2.9 m) has 39 % of its
    # box in the widened start lane and its near end ahead of the ego's rear bumper (x = -1 m),
    # but not ahead of its front one: the car parked ahead still blocks the run that waits
    # behind it.
    beside = road_user("beside", CAR, 1.5, -3.8)
    speeds = np.clip(5.0 - np.maximum(T - 2.0, 0.0) * 1.25, 0.0, None)
    result = judged(driven(speeds, lambda t: np.full_like(t, RIGHT)), objects=(beside, PARKED))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_past_vehicle"
    assert d["blocking"]["track_id"] == "parked"


def test_a_vehicle_past_the_end_of_the_start_lane_is_not_the_blocking_vehicle():
    # On a route that shifts left at the seam the start lane is lanelet 11 alone, ending at
    # x = 30 m. A car straddling its end (x 28.5-33 m) has its far end past the lane, where
    # its place along the lane is unknown: it is not judged, and nothing else blocks.
    straddling = road_user("straddling", CAR, 30.75, -2.6)
    executed = scene(
        ego_poses(lateral=lambda t: np.full_like(t, RIGHT)),
        objects=(straddling,),
        map_data=ROUTE_ROAD,
        routes=route(11, 22),
    )
    result = goal(executed, kind="avoidance")
    assert result.passed is None and goal_diag(result)["undecided"] == "no_blocking_vehicle"


def test_a_run_past_the_car_but_left_in_the_other_lane_fails():
    result = judged(ego_poses(lateral=lambda t: swerve(t, back_s=20.0, depth=LEFT - RIGHT)))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_in_start_lane"
    assert d["progress_tick"] is not None and d["end_share"] == 0.0


def test_without_a_standing_vehicle_in_the_start_lane_there_is_no_verdict():
    moving = road_user("moving", CAR, 28.25 + 5.0 * T, -2.6)
    in_the_other_lane = road_user("other", CAR, 28.25, LEFT)
    for objects in ((), (moving,), (in_the_other_lane,)):
        result = judged(ego_poses(lateral=swerve), objects=objects)
        assert result.passed is None and goal_diag(result)["undecided"] == "no_blocking_vehicle"


def test_a_run_that_ended_before_it_could_see_the_vehicle_has_no_verdict_for_its_run():
    # Eight rows: the parked car is seen for less than min_track_s, so nothing blocks yet. The
    # scene has a vehicle (the full run finds it); only the run is too short to say.
    full = scene(
        ego_poses(lateral=swerve), objects=(PARKED,), map_data=ROUTE_ROAD, routes=KEEP_RIGHT
    )
    result = goal(
        full.slice_time(0, 8), recorded=full.ego.poses, kind="avoidance", window_rows=TICKS
    )
    assert result.passed is None and goal_diag(result)["undecided"] == "run_ended"
    assert goal_diag(judged(ego_poses(lateral=swerve)))["blocking"]["track_id"] == "parked"


def test_an_ignored_vehicle_never_blocks():
    result = judged(ego_poses(lateral=swerve), ignored=("parked",))
    assert goal_diag(result)["undecided"] == "no_blocking_vehicle"


def test_the_nearest_standing_vehicle_ahead_blocks():
    farther = road_user("farther", CAR, 60.0, -2.6)
    behind = road_user("behind", CAR, -20.0, -2.6)
    d = goal_diag(judged(ego_poses(lateral=swerve), objects=(farther, PARKED, behind)))
    assert d["blocking"]["track_id"] == "parked" and d["blocking"]["candidates"] == 2


def test_a_car_parked_tight_against_the_lanes_edge_blocks():
    # 15 % of its box in the start lane (widened by 0.1 m): at least blocking_share, 10 %.
    edge = road_user("edge", CAR, 28.25, -4.23)
    assert (
        goal_diag(judged(ego_poses(lateral=swerve), objects=(edge,)))["blocking"]["track_id"]
        == "edge"
    )
    # About 5 % in the lane: below blocking_share, not in its way.
    grazing = road_user("grazing", CAR, 28.25, -4.41)
    assert (
        goal_diag(judged(ego_poses(lateral=swerve), objects=(grazing,)))["undecided"]
        == "no_blocking_vehicle"
    )
    # Wholly beside the lane: not in its way.
    beside = road_user("beside", CAR, 28.25, -4.6)
    result = judged(ego_poses(lateral=swerve), objects=(beside,))
    assert goal_diag(result)["undecided"] == "no_blocking_vehicle"


def test_a_vehicle_crawling_at_half_a_metre_a_second_or_more_does_not_block():
    # Slow traffic queued in the lane is not the vehicle an avoidance goes around.
    crawling = road_user("crawling", CAR, 28.25 + 0.7 * T, -2.6)
    result = judged(ego_poses(lateral=swerve), objects=(crawling,))
    assert goal_diag(result)["undecided"] == "no_blocking_vehicle"
    nearly = road_user("nearly", CAR, 28.25 + 0.3 * T, -2.6)
    d = goal_diag(judged(ego_poses(lateral=swerve), objects=(nearly,)))
    assert d["blocking"]["track_id"] == "nearly"


def test_an_avoidance_starting_off_the_preferred_lane_has_no_verdict():
    # Only a lane change takes its segment's lane when it starts off the preferred one.
    executed = scene(
        ego_poses(lateral=swerve), objects=(PARKED,), map_data=ROUTE_ROAD, routes=route(21, 22)
    )
    result = goal(executed, kind="avoidance")
    assert result.passed is None and goal_diag(result)["undecided"] == "starts_off_preferred"


def test_an_avoidance_needs_lane_share_of_its_box_back():
    # Comes back only to y = -0.5 m: 81 % of the box is in the start lane.
    part_back = lambda t: np.where(t < 6.0, swerve(t), np.maximum(swerve(t), -0.5))  # noqa: E731
    result = judged(ego_poses(lateral=part_back))
    d = goal_diag(result)
    assert result.passed is True and 0.7 < d["end_share"] < 0.95
    assert d["lane_runs"][-1][1] == TICKS
    assert judged(ego_poses(lateral=part_back), lane_share=0.9).passed is False


def test_the_median_speed_of_an_even_number_of_rows_is_between_the_middle_two():
    # 40 rows standing and 40 at 1.2 m/s, with a gap between them so that no speed is fitted
    # across it: the median is 0.6 m/s, not under standing_mps (0.5 m/s), so the car is moving.
    rows = np.r_[0:40, 50:90]
    x = np.where(rows < 45, 28.25, 28.25 + 1.2 * (T[rows] - 4.5))
    car = road_user("car", CAR, x, -2.6, ticks=rows)
    result = judged(ego_poses(lateral=swerve), objects=(car,))
    assert goal_diag(result)["undecided"] == "no_blocking_vehicle"
