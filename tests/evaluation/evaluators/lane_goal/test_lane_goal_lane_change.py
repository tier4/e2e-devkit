"""LaneGoalEvaluator on lane changes: the target lane comes from the route; 95 % of the box in it in time after the switch passes."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from t4scene.data.ego import EgoSequence

from e2e_devkit.evaluation.evaluators.builders import build_evaluators
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import (
    LaneGoalConfig,
    LaneGoalEvaluator,
)
from e2e_devkit.evaluation.evaluators.margin import evaluator as margin_evaluator
from tests.fixtures.margin import (
    RIGHT,
    ROUTE_ROAD,
    TICKS,
    add_lanelet,
    ego_poses,
    goal,
    goal_diag,
    lane_change,
    route,
    route_road,
    scene,
)

# route_road(): the right lane 11 then 12, the left one 21 then 22, meeting at x = 30 m. The
# route prefers 11 then 22: its preferred lane shifts left at the seam. The ego starts at
# x = 0 in the right lane and drives +x at 5 m/s for 9 s.
TO_THE_LEFT = route(11, 22)


def run(lateral=None, routes=TO_THE_LEFT):
    poses = ego_poses() if lateral is None else ego_poses(lateral=lateral)
    return scene(poses, map_data=ROUTE_ROAD, routes=routes)


def judged(lateral=None, routes=TO_THE_LEFT, **kwargs):
    return goal(run(lateral, routes), **kwargs)


def test_a_lane_change_into_the_routes_target_lane_passes():
    result = judged()
    d = goal_diag(result)
    assert result.passed is True and result.events == {}
    assert (d["schema_version"], d["kind"], d["goal_lane"]) == (2, "lane_change", "target_lane")
    # The start lane runs to the shift; the target lane starts at it (x = 30 m): the change
    # at 2-4 s (x 10-20 m) is in the left lane early, and in the target from about 6 s on.
    assert (d["start_lane"], d["target_lane"], d["route_changed"]) == ([11], [22], False)
    assert d["end_share"] == pytest.approx(1.0)
    assert 5.5 < result.metrics["goal_time_s"] < 6.5 and d["lane_runs"][-1][1] == TICKS
    assert result.metrics["success_rate_percent"] == 100.0
    assert d["fail_reasons"] == [] and d["undecided_reason"] is None
    json.dumps(asdict(result), allow_nan=False)  # plain Python values only


def test_a_run_that_keeps_its_lane_fails():
    result = judged(lambda t: np.full_like(t, RIGHT))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_in_target_lane"
    assert (
        d["end_share"] == 0.0 and "0.0% of its box was in the target lane" in d["fail_reasons"][0]
    )


def test_a_completed_change_keeps_its_goal_when_the_run_goes_back_later():
    # Left at 4-6 s (into the target at x = 30 m), back right at 7-9 s.
    there_and_back = lambda t: lane_change(t, 4.0, 6.0) - lane_change(t, 7.0, 9.0) + RIGHT  # noqa: E731
    result = judged(there_and_back)
    d = goal_diag(result)
    assert result.passed is True and d["goal_tick"] == d["complete_tick"] == d["lane_runs"][0][0]
    assert d["end_share"] < 0.1


def test_a_run_still_moving_in_when_the_window_ends_fails():
    # When the window ends (9 s), before the 12 s are up, a change at 8-10 s is halfway: about
    # three quarters of the box is in the left lane. One at 7-9 s is complete.
    result = judged(lambda t: lane_change(t, 8.0, 10.0))
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_in_target_lane"
    assert 0.7 < d["end_share"] < 0.8 and "it needs at least 95%" in d["fail_reasons"][0]
    assert judged(lambda t: lane_change(t, 7.0, 9.0)).passed is True


def test_the_change_must_be_complete_in_time_after_the_switch():
    # The box centre reaches the shift (x = 30 m) before 6 s. A change at 6-8 s has the whole
    # box in the target lane well within 3 s of it, but not within 1 s.
    late = lambda t: lane_change(t, 6.0, 8.0)  # noqa: E731
    in_time = judged(late, complete_within_s=3.0)
    d = goal_diag(in_time)
    assert in_time.passed is True
    # The box centre, 1 m ahead of the pose, is on the shift on row 58 and past it from row 59.
    assert d["switch_tick"] == 59
    assert d["switch_tick"] < d["goal_tick"] == d["complete_tick"]
    result = judged(late, complete_within_s=1.0)
    d = goal_diag(result)
    assert result.passed is False and d["failure"] == "not_complete_in_time"
    assert result.metrics["goal_time_s"] is None and d["end_share"] == pytest.approx(1.0)
    reason = d["fail_reasons"][0]
    assert "95% of its box" in reason and "within 1.0 s" in reason
    assert "reached at 5.9 s" in reason and "7.3 s" in reason  # seconds, not rows


def test_a_run_that_never_reaches_the_switch_has_no_clock():
    # At 1 m/s the box centre is still 20 m before the shift when the window ends.
    poses = ego_poses(speed=1.0, lateral=lambda t: np.full_like(t, RIGHT))
    result = goal(scene(poses, map_data=ROUTE_ROAD, routes=TO_THE_LEFT), complete_within_s=1.0)
    d = goal_diag(result)
    assert (d["switch_tick"], d["failure"]) == (None, "not_in_target_lane")


@pytest.mark.parametrize(
    ("easy", "in_time_s", "late_s", "limit"),
    [(True, 9.0, 10.0, "10.0 s"), (False, 11.0, 12.0, "12.0 s")],
)
def test_the_default_deadline_is_10_s_after_the_switch_when_easy_else_12(
    easy, in_time_s, late_s, limit
):
    # From x = 27 m at 2 m/s, the box centre passes the shift (x = 30 m) on row 11; the
    # deadline is row 111 (easy) or 131. A change is complete 1.3 s after it starts.
    t = np.arange(160) * 0.1
    for start_s, passed in ((in_time_s, True), (late_s, False)):
        y = lane_change(t, start_s, start_s + 2.0)
        poses = np.column_stack([27.0 + 2.0 * t, y, np.arctan2(np.gradient(y), 0.2)])
        result = goal(scene(poses, map_data=ROUTE_ROAD, routes=TO_THE_LEFT), every_road_user=easy)
        d = goal_diag(result)
        assert d["switch_tick"] == 11 and result.passed is passed
        assert d["failure"] == (None if passed else "not_complete_in_time")
        assert passed or f"within {limit}" in d["fail_reasons"][0]
        assert d["every_road_user"] is easy  # tells which limit a passed run had


def test_each_level_reads_its_own_time_setting():
    # Complete about 1.4 s after the switch.
    late = run(lambda t: lane_change(t, 6.0, 8.0))
    limits = {"complete_within_s": 3.0, "complete_within_easy_s": 1.0}
    assert goal(late, every_road_user=True, **limits).passed is False
    assert goal(late, every_road_user=False, **limits).passed is True


def test_the_deadline_is_in_seconds_at_any_scene_step():
    # The same rows 0.2 s apart: complete 14 rows, 2.8 s, after the switch.
    slower = replace(
        run(lambda t: lane_change(t, 6.0, 8.0)), timestamps_ns=np.arange(TICKS) * 200_000_000
    )
    assert goal(slower, complete_within_s=2.6).passed is False
    assert goal(slower, complete_within_s=2.8).passed is True


def test_the_complete_share_is_a_setting():
    # 1.1 m short of the left lane's centre: 88 % of the box is in the lane.
    straddles = lambda t: np.minimum(lane_change(t), 1.75 - 1.1)  # noqa: E731
    d = goal_diag(judged(straddles, complete_within_s=1.0))
    assert (d["failure"], d["complete_tick"]) == ("not_complete_in_time", None)
    assert "never inside the window" in d["fail_reasons"][0]
    assert judged(straddles, complete_within_s=1.0, complete_share=0.85).passed is True


def test_a_slower_run_gets_its_full_time_from_its_own_switch():
    # The same change at the same time: at 4 m/s the shift comes more than 1 s later than at
    # 5 m/s, so the change is within 1 s of it only for the slower run.
    slow = ego_poses(speed=4.0, lateral=lambda t: lane_change(t, 6.0, 8.0))
    result = goal(scene(slow, map_data=ROUTE_ROAD, routes=TO_THE_LEFT), complete_within_s=1.0)
    assert result.passed is True and goal_diag(result)["switch_tick"] > 59 + 10
    assert judged(lambda t: lane_change(t, 6.0, 8.0), complete_within_s=1.0).passed is False


def test_a_lane_change_that_starts_off_the_preferred_lane_counts_from_its_first_row():
    # The route already prefers the left lane where the run starts: the switch is behind it.
    result = judged(routes=route(21, 22), complete_within_s=1.0)
    d = goal_diag(result)
    assert (d["switch_tick"], d["failure"]) == (0, "not_complete_in_time")


def test_the_clock_starts_at_the_switch_when_the_target_lane_comes_back_beside_the_start():
    # After x = 300 m the target lane makes a U-turn and comes back along y = -8.75 m, nearer
    # to the ego before the switch than the switch itself.
    road = route_road()
    end = road.lanelet_map.laneletLayer[22]
    add_lanelet(
        road.lanelet_map,
        iter(range(5000, 6000)),
        [end.leftBound[-1], (312.0, 3.5), (312.0, -10.5), (-100.0, -10.5)],
        [end.rightBound[-1], (305.0, 0.0), (305.0, -7.0), (-100.0, -7.0)],
    )
    back = max(lane.id for lane in road.lanelet_map.laneletLayer)
    returning = route(11, 22, back, lanes=((11, 21), (12, 22), (back,)))
    result = goal(scene(ego_poses(), map_data=road, routes=returning))
    d = goal_diag(result)
    assert d["target_lane"] == [22, back] and d["switch_tick"] == 59


def test_a_route_that_keeps_its_lane_gives_no_verdict():
    result = judged(routes=route(11, 12))
    d = goal_diag(result)
    assert result.passed is None and d["undecided"] == "no_lane_change"
    assert d["start_lane"] == [11, 12] and d["target_lane"] == []
    assert result.metrics == {"success_rate_percent": None, "goal_time_s": None}
    assert "asks for no lane change" in d["undecided_reason"]


def test_a_lane_change_into_the_lane_the_route_already_prefers_takes_its_segments_lane():
    # The route prefers the left lane from the start; the ego starts in the right one, off
    # it, and changes into it: the target is the segment's preferred lane, 21 then 22.
    result = judged(routes=route(21, 22))
    d = goal_diag(result)
    assert result.passed is True and (d["start_lane"], d["target_lane"]) == ([], [21, 22])
    stays = judged(lambda t: np.full_like(t, RIGHT), routes=route(21, 22))
    assert stays.passed is False and goal_diag(stays)["failure"] == "not_in_target_lane"


def test_a_lane_change_on_the_preferred_lane_keeps_the_routes_shift():
    # Starting on the preferred lanelet, the target is the shifted lane as before, never
    # the segment's: 22 from the shift on, not 21 beside the start.
    assert goal_diag(judged())["target_lane"] == [22]


def test_a_lane_change_starting_on_no_lanelet_of_the_route_gives_no_verdict():
    # 8.5 m right of the road's right edge: off the route. A lane change looks under its box
    # centre only, so no reach, however wide, gives it a target.
    for reach in (5.0, 9.0):
        result = judged(
            lambda t: np.full_like(t, -12.0), routes=route(21, 22), off_route_reach_m=reach
        )
        d = goal_diag(result)
        assert result.passed is None and d["undecided"] == "starts_off_route"
        assert "within" not in d["undecided_reason"]


def test_a_lane_change_does_not_borrow_the_lane_its_own_lane_runs_into():
    # The route starts at lanelet 12, 4 m ahead of the box centre on lanelet 11, and prefers
    # 12: the right lane's own continuation. A run that keeps its lane changes no lane.
    ego = ego_poses(lateral=lambda t: np.full_like(t, RIGHT))
    ego[:, 0] += 24.0
    executed = scene(ego, map_data=ROUTE_ROAD, routes=route(12, lanes=((12, 22),)))
    result = goal(executed)
    assert result.passed is None and goal_diag(result)["undecided"] == "starts_off_route"


def test_a_short_run_passes_once_complete_and_else_has_no_verdict():
    full = run()
    recorded = full.ego.poses
    results = {}
    for rows in (70, 25):
        short = replace(
            full,
            timestamps_ns=full.timestamps_ns[:rows],
            ego=EgoSequence.from_planar(poses=recorded[:rows], shape=full.ego.shape),
            annotations=None,
            routes=type(full.routes)(full.routes.rows, full.routes.indices[:rows]),
        )
        results[rows] = goal(short, recorded=recorded)
    # By 7 s the change is complete; at 2.5 s it is not, and it might still make it.
    assert results[70].passed is True
    assert results[25].passed is None and goal_diag(results[25])["undecided"] == "run_ended"


def test_the_window_rows_end_the_judging():
    # Over the first 2.5 s the change has hardly begun: the box is still in the right lane.
    result = judged(window_rows=25)
    assert result.passed is False and goal_diag(result)["failure"] == "not_in_target_lane"


def test_a_route_changing_inside_the_window_is_flagged():
    routes = [TO_THE_LEFT] * 50 + [route(11, 12)] * (TICKS - 50)
    assert goal_diag(judged(routes=routes))["route_changed"] is True


def test_the_lane_goal_needs_the_route():
    with pytest.raises(ValueError, match="needs the route on the first row"):
        goal(scene(ego_poses(), map_data=ROUTE_ROAD))


def test_the_settings_are_checked_and_carry_no_vehicle_tread():
    assert LaneGoalConfig().lane_share == 0.7
    assert LaneGoalConfig().complete_share == 0.95
    assert (LaneGoalConfig().complete_within_s, LaneGoalConfig().complete_within_easy_s) == (
        12.0,
        10.0,
    )
    assert LaneGoalConfig(complete_share=0.6).complete_share == 0.6  # below lane_share is fine
    with pytest.raises(ValueError, match="complete_share must be at most 1"):
        LaneGoalConfig(complete_share=1.2)
    with pytest.raises(ValueError, match="complete_within_s"):
        LaneGoalConfig(complete_within_s=0.0)
    with pytest.raises(ValueError, match="complete_within_easy_s"):
        LaneGoalConfig(complete_within_easy_s=0.0)
    with pytest.raises(ValueError, match="lane_share must be at most 1"):
        LaneGoalConfig(lane_share=1.2)
    with pytest.raises(TypeError):
        LaneGoalConfig(wheel_tread_m=1.6)
    with pytest.raises(ValueError, match="off_route_reach_m"):
        LaneGoalConfig(off_route_reach_m=0.0)
    (built,) = build_evaluators({"goal": {"type": "lane_goal"}}).values()
    assert isinstance(built, LaneGoalEvaluator)


def test_a_kind_without_a_lane_goal_rule_is_refused(monkeypatch):
    # A margin manoeuvre added later is refused, not judged as an avoidance.
    rules = dict(margin_evaluator.MANOEUVRES, u_turn=margin_evaluator.MANOEUVRES["lane_change"])
    monkeypatch.setattr(margin_evaluator, "MANOEUVRES", rules)
    executed = scene(ego_poses(), map_data=ROUTE_ROAD, routes=TO_THE_LEFT)
    with pytest.raises(ValueError, match="lane_goal has no rule for kind 'u_turn'"):
        goal(executed, kind="u_turn")
