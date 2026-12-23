"""LaneGoalEvaluator on pull-outs: off the stop, then 70 % of the box in the route's lane beside it on the last row."""

import json
from dataclasses import asdict

from tests.fixtures.margin import (
    RIGHT,
    ROUTE_ROAD,
    SHOULDER,
    TICKS,
    goal,
    goal_diag,
    pull_out_poses,
    route,
    scene,
)

# route_road() with a route that keeps the right lane (11 then 12, y in [-3.5, 0]); the
# ego's poses come from pull_out_poses (tests.fixtures.margin).
KEEP_RIGHT = route(11, 12)


def judged(ego, **kwargs):
    return goal(scene(ego, map_data=ROUTE_ROAD, routes=KEEP_RIGHT), kind="pull_out", **kwargs)


def test_a_pull_out_from_the_shoulder_into_the_routes_lane_passes():
    result = judged(pull_out_poses(SHOULDER))
    d = goal_diag(result)
    assert result.passed is True and result.metrics["success_rate_percent"] == 100.0
    # On no lanelet of the route, the ego takes the lane of the nearest route lanelet, 11.
    assert (d["kind"], d["goal_lane"], d["start_lane"], d["target_lane"]) == (
        "pull_out",
        "target_lane",
        [],
        [11, 12],
    )
    # Its front bumper was 3 m ahead of the pose; its rear bumper is past that once it has
    # moved 4 m (its length), at 2.8 s.
    assert d["progress_tick"] == 28 and d["end_share"] == 1.0
    json.dumps(asdict(result), allow_nan=False)


def test_a_pull_out_that_never_leaves_its_stop_fails_even_inside_the_lane():
    # A stop area in the lane holds the whole box in it: the share alone does not pass.
    result = judged(pull_out_poses(RIGHT, RIGHT, speed=0.0))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_left_stop"
    assert d["end_share"] == 1.0 and "never got past" in d["fail_reasons"][0]


def test_a_stop_area_overlapping_the_lane_passes_once_the_run_leaves_it():
    # About 80 % of the box is in the lane at the stop already.
    result = judged(pull_out_poses(-3.0))
    assert result.passed is True and goal_diag(result)["target_lane"] == [11, 12]


def test_a_pull_out_that_drives_on_along_the_shoulder_fails():
    result = judged(pull_out_poses(SHOULDER, SHOULDER))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_in_target_lane"


def test_a_pull_out_far_from_the_route_has_no_verdict():
    result = judged(pull_out_poses(-12.0, -12.0))
    assert result.passed is None and goal_diag(result)["undecided"] == "starts_off_route"


def test_a_pull_out_takes_a_route_lanelet_within_reach_only():
    # The box centre 4.5 m right of the lane's edge: lanelet 11 is within the 5 m reach.
    assert goal_diag(judged(pull_out_poses(-8.0, -8.0)))["target_lane"] == [11, 12]
    # 6.1 m: none within reach, unless the reach is set wider; the reason names the reach.
    d = goal_diag(judged(pull_out_poses(-9.6, -9.6)))
    assert d["undecided"] == "starts_off_route" and "none is within 5 m" in d["undecided_reason"]
    narrower = goal_diag(judged(pull_out_poses(-9.6, -9.6), off_route_reach_m=2.5))
    assert "none is within 2.5 m" in narrower["undecided_reason"]
    assert goal_diag(judged(pull_out_poses(-9.6, -9.6), off_route_reach_m=7.0))["target_lane"] == [
        11,
        12,
    ]


def test_a_route_segment_that_prefers_no_lane_gives_no_target():
    # The ego stands on lanelet 11, whose segment prefers none; segment 2 is beyond reach.
    executed = scene(pull_out_poses(RIGHT, RIGHT), map_data=ROUTE_ROAD, routes=route(None, 12))
    d = goal_diag(goal(executed, kind="pull_out"))
    assert d["undecided"] == "starts_off_route"
    assert "no lanelet of a route segment that prefers a lane" in d["undecided_reason"]


def test_a_start_on_a_segment_preferring_no_lane_takes_the_next_preferred_lanelet_within_reach():
    # Box centre at x = 28 m on lanelet 11 (its segment prefers none); lanelet 12 starts 2 m ahead.
    ego = pull_out_poses(RIGHT, RIGHT, speed=0.0)
    ego[:, 0] += 27.0
    executed = scene(ego, map_data=ROUTE_ROAD, routes=route(None, 12))
    assert goal_diag(goal(executed, kind="pull_out"))["target_lane"] == [12]


def test_a_pull_out_needs_lane_share_of_its_box_in():
    # Ends at y = -3.0 m: 81 % of the box is in the lane.
    result = judged(pull_out_poses(SHOULDER, -3.0))
    d = goal_diag(result)
    assert result.passed is True and 0.7 < d["end_share"] < 0.95
    assert d["lane_runs"][-1][1] == TICKS
    assert judged(pull_out_poses(SHOULDER, -3.0), lane_share=0.9).passed is False
