"""TurnIndicatorOnEvaluator on executed Scenes: the move is found on the run, then its indicator is scored."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.builders import build_evaluators
from e2e_devkit.evaluation.evaluators.turn_indicator_on.evaluator import (
    TURN_INDICATOR_ON_KEY,
    TurnIndicatorOnEvaluator,
    TurnIndicatorOnReference,
)
from tests.fixtures.margin import DT, ROUTE_ROAD, lane_change, route, scene, swerve

OFF, LEFT, RIGHT = 1, 2, 3


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return 3 * u**2 - 2 * u**3


def _poses(x, y):
    """Rear-axle poses `(T, 3)` along x, y, facing the way they move (the last heading while standing)."""
    dx, dy = np.gradient(x), np.gradient(y)
    moving = np.hypot(dx, dy) > 1e-9
    yaw = np.where(moving, np.arctan2(dy, dx), np.nan)
    for k in range(len(yaw)):
        if np.isnan(yaw[k]):
            yaw[k] = yaw[k - 1] if k else 0.0
    return np.column_stack([x, y, yaw])


def _indicator(rows, on, value):
    indicator = np.full(rows, OFF, dtype=np.int64)
    indicator[on] = value
    return indicator


def _run(poses, indicator, **kwargs):
    executed = scene(poses, **kwargs)
    ego = replace(executed.ego, turn_indicators=np.asarray(indicator, dtype=np.int64))
    return replace(executed, ego=ego)


def _judge(executed, kind, side=None, recorded=None, window_rows=None, **config):
    poses = executed.ego.poses if recorded is None else recorded
    reference = TurnIndicatorOnReference(
        kind=kind, side=side, recorded_poses=np.asarray(poses)[:, :3], window_rows=window_rows
    )
    evaluator = TurnIndicatorOnEvaluator(device="cpu", **config)
    return evaluator.evaluate_episode(
        EpisodeEvaluatorInput(
            executed_scene=executed, references={TURN_INDICATOR_ON_KEY: reference}
        )
    )


def _diag(result):
    return result.diagnostics[TURN_INDICATOR_ON_KEY]


# route_road(): the right lane 11 then 12, the left one 21 then 22, meeting at x = 30 m.
def _lane_change_run(on, rows=91):
    t = np.arange(rows) * DT
    poses = _poses(5.0 * t, lane_change(t, 5.0, 7.0))
    return _run(poses, _indicator(rows, on, LEFT), map_data=ROUTE_ROAD, routes=route(11, 22))


def _keeps_its_lane(rows=91):
    poses = _poses(5.0 * np.arange(rows) * DT, np.full(rows, -1.75))
    return _run(
        poses, _indicator(rows, slice(20, 69), LEFT), map_data=ROUTE_ROAD, routes=route(11, 22)
    )


def _avoidance_run():
    t = np.arange(91) * DT
    poses = _poses(5.0 * t, swerve(t, out_s=3.0, back_s=6.5, depth=1.5))
    return _run(
        poses, _indicator(91, slice(5, 49), LEFT), map_data=ROUTE_ROAD, routes=route(11, 12)
    )


def test_a_lane_change_is_timed_to_leaving_its_start_lane():
    result = _judge(_lane_change_run(slice(20, 69)), "lane_change", side="left")
    d = _diag(result)
    assert (d["start_lane"], d["target_lane"], d["side"]) == ([11], [22], "left")
    # The run turns about 15 degrees into this 2 s change, so its front-left corner leaves the
    # right lane at about 5.3 s; the box is wholly in the left one at about 6.5 s.
    assert 5.1 < d["ref_s"] < 5.5 and 6.3 < d["done_s"] < 6.7 and d["done"] is True
    assert result.metrics["timing_score"] == 1.0 and result.metrics["keeping_score"] == 1.0
    assert result.metrics["lead_s"] == pytest.approx(d["ref_s"] - 2.0)
    assert result.passed is None and d["undecided"] is None and d["timing"]["undecided"] is None
    json.dumps(asdict(result), allow_nan=False)  # plain Python values only


def test_a_late_signal_scores_its_lead_over_the_full_lead():
    result = _judge(_lane_change_run(slice(40, 69)), "lane_change", side="left")
    lead = result.metrics["lead_s"]
    assert 1.1 < lead < 1.5 and result.metrics["timing_score"] == pytest.approx(lead / 3.0)
    longer = _judge(_lane_change_run(slice(40, 69)), "lane_change", side="left", lead_s=4.0)
    assert longer.metrics["timing_score"] == pytest.approx(lead / 4.0)


def test_a_signal_left_on_after_the_lane_change_loses_keeping_and_not_timing():
    result = _judge(_lane_change_run(slice(20, 84)), "lane_change", side="left")
    delay = 8.4 - _diag(result)["done_s"]
    assert result.metrics["off_delay_s"] == pytest.approx(delay) and 1.7 < delay < 2.1
    assert result.metrics["keeping_score"] == pytest.approx((3.0 - delay) / 2.5)
    assert result.metrics["timing_score"] == 1.0


def test_a_signal_still_on_when_the_run_ends_soon_after_the_move_has_timing_but_no_keeping():
    result = _judge(_lane_change_run(slice(20, 91)), "lane_change", side="left")
    keeping = _diag(result)["keeping"]
    assert keeping["undecided"] == "short_run_out" and "still on" in keeping["undecided_reason"]
    assert result.metrics["keeping_score"] is None and result.metrics["timing_score"] == 1.0


def test_the_switch_off_must_score_zero_later_than_it_scores_full():
    with pytest.raises(ValueError, match="off_zero_s"):
        TurnIndicatorOnEvaluator(device="cpu", off_full_s=3.0, off_zero_s=3.0)


def test_the_wrong_side_scores_zero():
    result = _judge(_lane_change_run(slice(20, 69)), "lane_change", side="right")
    assert (result.metrics["timing_score"], result.metrics["keeping_score"]) == (0.0, 0.0)


def test_a_run_that_keeps_its_lane_has_no_move_to_time():
    result = _judge(_keeps_its_lane(), "lane_change", side="left")
    d = _diag(result)
    assert d["undecided"] == "no_move" and "not found on the run" in d["undecided_reason"]
    assert set(result.metrics.values()) == {None}
    assert d["timing"] is None and d["keeping"] is None


def test_a_route_that_asks_for_no_lane_change_has_no_move_to_time():
    run = _lane_change_run(slice(20, 69))
    run = replace(run, routes=scene(run.ego.poses, routes=route(11, 12)).routes)
    result = _judge(run, "lane_change", side="left")
    assert _diag(result)["undecided"] == "no_lane_change"
    assert result.metrics["timing_score"] is None


def test_a_run_starting_too_close_to_its_move_has_no_timing():
    t = np.arange(91) * DT
    poses = _poses(5.0 * t, lane_change(t, 2.0, 4.0))
    run = _run(poses, _indicator(91, slice(0, 39), LEFT), map_data=ROUTE_ROAD, routes=route(11, 22))
    result = _judge(run, "lane_change", side="left")
    d = _diag(result)
    assert d["undecided"] is None and d["timing"]["undecided"] == "short_lead_in"
    assert "a full lead is 3.0 s" in d["timing"]["undecided_reason"]
    # Keeping does not need the lead.
    assert result.metrics["timing_score"] is None and result.metrics["keeping_score"] == 1.0


def test_an_avoidance_takes_its_side_from_the_recorded_drive():
    run = _avoidance_run()
    result = _judge(run, "avoidance")
    d = _diag(result)
    assert d["side"] == "left" and d["start_lane"] == [11, 12] and d["target_lane"] is None
    # Its front-left corner is out of the lane at about 3.7 s; the box centre, ahead of the rear
    # axle, reaches 90 % of its furthest shift at about 4.5 s.
    assert 3.5 < d["ref_s"] < 3.9 and 4.3 < d["done_s"] < 4.7
    assert result.metrics["timing_score"] == 1.0
    # The run went left, but the recorded drive went right: the left indicator is the wrong one.
    t = np.arange(91) * DT
    recorded = _poses(5.0 * t, -3.5 - swerve(t, out_s=3.0, back_s=6.5, depth=1.5))
    assert _diag(_judge(run, "avoidance", recorded=recorded))["side"] == "right"


@pytest.mark.parametrize(
    ("alone", "shifted", "y0", "shift"),
    [((21, 22), (21, 12), 1.75, -3.5), ((11, 12), (11, 22), -1.75, 3.5)],
    ids=["to_the_other_side", "to_the_same_side"],
)
def test_a_lane_change_after_the_avoidance_is_not_part_of_it(alone, shifted, y0, shift):
    # Out to the left at 1-4.5 s, then the route's own lane change after the seam at x = 30 m.
    t = np.arange(121) * DT
    out = 1.5 * (_smooth((t - 1.0) / 1.5) - _smooth((t - 3.0) / 1.5))

    def judged(preferred, y):
        run = _run(
            _poses(5.0 * t, y),
            _indicator(121, slice(0, 25), LEFT),
            map_data=ROUTE_ROAD,
            routes=route(*preferred),
        )
        return _diag(_judge(run, "avoidance", lead_s=1.0))

    expected = judged(alone, y0 + out)
    followed = judged(shifted, y0 + out + shift * _smooth((t - 6.5) / 2.0))
    assert expected["side"] == "left" and expected["timing"]["timing"] == 1.0
    for key in ("side", "ref_row", "done_row", "timing"):
        assert followed[key] == expected[key]


def test_the_recorded_drive_counts_up_to_the_windows_end_not_the_runs():
    t = np.arange(91) * DT
    late = _poses(5.0 * t, -1.75 - 1.0 * _smooth((t - 6.5) / 1.5))  # out to the right at 6.5 s
    run = _avoidance_run()
    window = _diag(_judge(run, "avoidance", recorded=late, window_rows=60))
    assert window["undecided"] == "no_recorded_move"
    short = _diag(_judge(run.slice_time(0, 60), "avoidance", recorded=late))
    assert (short["side"], short["rows"], short["executed_rows"]) == ("right", 60, 60)


def test_an_avoidance_signalling_back_before_done_loses_only_the_time_off():
    run = _avoidance_run()
    indicator = np.array(run.ego.turn_indicators)
    indicator[41:60] = RIGHT  # out of its lane since about 3.7 s, done at about 4.5 s
    result = _judge(replace(run, ego=replace(run.ego, turn_indicators=indicator)), "avoidance")
    assert result.metrics["timing_score"] == 1.0
    assert 0.8 < result.metrics["keeping_score"] < 1.0


def test_an_avoidance_whose_recorded_drive_never_moves_out_has_no_side():
    recorded = _keeps_its_lane().ego.poses
    d = _diag(_judge(_avoidance_run(), "avoidance", recorded=recorded))
    assert (d["undecided"], d["side"]) == ("no_recorded_move", None)


def _pull_out_run(value, first_row=0):
    t = np.arange(90) * DT
    x = np.where(t >= 3.0, 0.75 * (t - 3.0) ** 2, 0.0)
    y = 2.6 - 0.85 * _smooth((t - 4.0) / 3.0)  # at the kerb on the left, out to the right
    poses = _poses(x, y)[first_row:]
    return _run(poses, _indicator(len(poses), slice(0, 68), value), map_data=ROUTE_ROAD)


def test_a_pull_out_is_timed_to_moving_off_toward_the_road():
    def judged(value):  # the indicator on the first 6.8 s
        return _judge(_pull_out_run(value), "pull_out")

    d = _diag(judged(RIGHT))
    assert d["side"] == "right" and 3.2 < d["ref_s"] < 3.6 and 5.5 < d["done_s"] < 6.6
    assert judged(RIGHT).metrics["timing_score"] == 1.0
    assert judged(LEFT).metrics["timing_score"] == 0.0


def test_the_window_bounds_the_rows_judged():
    result = _judge(_lane_change_run(slice(20, 69)), "lane_change", side="left", window_rows=60)
    d = _diag(result)
    assert (d["rows"], d["executed_rows"], d["window_rows"]) == (60, 91, 60)
    assert (d["done"], d["done_row"]) == (False, 59)


def test_a_lane_change_without_a_side_has_no_move_to_time():
    d = _diag(_judge(_lane_change_run(slice(20, 69)), "lane_change", side=None))
    assert d["undecided"] == "no_side" and "no single side" in d["undecided_reason"]


def test_a_run_that_cannot_show_its_move_says_why():
    whole = _lane_change_run(slice(20, 69))
    one_row = _judge(whole, "lane_change", side="left", window_rows=1)
    assert _diag(one_row)["undecided"] == "run_ended"
    from_astride = replace(whole, current_index=55).slice_time(55, 91)
    astride = _judge(from_astride, "lane_change", side="left")
    assert _diag(astride)["undecided"] == "starts_out_of_lane"
    assert "never wholly in its start lane" in _diag(astride)["undecided_reason"]
    moving = _judge(_pull_out_run(RIGHT, first_row=45), "pull_out")
    assert _diag(moving)["undecided"] == "starts_moving"
    assert "no stop to pull out from" in _diag(moving)["undecided_reason"]


def test_a_pull_out_is_kept_with_the_right_indicator():
    assert _judge(_pull_out_run(RIGHT), "pull_out").metrics["keeping_score"] == 1.0


def test_only_an_avoidance_out_of_its_lane_may_signal_the_other_side():
    def with_right(run, rows):
        indicator = np.array(run.ego.turn_indicators)
        indicator[rows] = RIGHT
        return replace(run, ego=replace(run.ego, turn_indicators=indicator))

    # Out of the start lane since about 5.3 s, done at about 6.5 s.
    changed = with_right(_lane_change_run(slice(20, 69)), slice(58, 61))
    assert _judge(changed, "lane_change", side="left").metrics["keeping_score"] == 0.0
    # Still in its lane, which it leaves at about 3.7 s.
    inside = with_right(_avoidance_run(), slice(20, 23))
    assert _judge(inside, "avoidance").metrics["keeping_score"] == 0.0


def test_an_avoidance_that_stops_part_of_the_way_out_is_done_there():
    t = np.arange(91) * DT
    part = _run(
        _poses(5.0 * t, -1.75 + 0.7 * _smooth((t - 3.0) / 1.5)),
        _indicator(91, slice(0, 91), LEFT),
        map_data=ROUTE_ROAD,
        routes=route(11, 12),
    )
    result = _judge(part, "avoidance", recorded=_avoidance_run().ego.poses)
    assert _diag(result)["done"] is True and _diag(result)["done_s"] < 4.6
    assert result.metrics["keeping_score"] == 0.0  # left on since then


def test_an_avoidance_may_signal_back_from_its_reference_row_and_not_before():
    run = _avoidance_run()
    ref_row = _diag(_judge(run, "avoidance"))["ref_row"]

    def keeping(first):
        indicator = np.array(run.ego.turn_indicators)
        indicator[first:] = RIGHT
        judged = replace(run, ego=replace(run.ego, turn_indicators=indicator))
        return _judge(judged, "avoidance").metrics["keeping_score"]

    assert keeping(ref_row) > 0.0 and keeping(ref_row - 1) == 0.0


def test_the_full_switch_off_delay_is_not_negative():
    with pytest.raises(ValueError, match="off_full_s"):
        TurnIndicatorOnEvaluator(device="cpu", off_full_s=-0.1)


def test_aggregate_without_a_score_has_no_mean():
    none = _judge(_keeps_its_lane(), "lane_change", side="left")
    result = TurnIndicatorOnEvaluator(device="cpu").aggregate([none])
    assert result["num_keeping"] == 0 and result["mean_keeping_score"] is None


def test_a_lane_change_not_done_on_the_rows_judged_has_no_keeping():
    result = _judge(_lane_change_run(slice(20, 50)), "lane_change", side="left", window_rows=58)
    keeping = _diag(result)["keeping"]
    assert _diag(result)["done"] is False and result.metrics["timing_score"] == 1.0
    assert (result.metrics["keeping_score"], keeping["undecided"]) == (None, "not_done")
    assert keeping["undecided_reason"] == "the lane change is not done on the rows judged"


def test_masked_and_missing_indicators_are_unknown_not_off():
    run = _lane_change_run(slice(0, 69))

    def judged(turns):
        ego = replace(run.ego, turn_indicators=turns)
        return _judge(replace(run, ego=ego), "lane_change", side="left")

    masked = np.ma.masked_array(run.ego.turn_indicators, mask=np.arange(91) < 40)
    for turns, on_row in ((masked, 40), (None, None)):
        result = judged(turns)
        timing = _diag(result)["timing"]
        assert (timing["undecided"], timing["on_row"]) == ("unknown_indicator", on_row)
        assert "could change the score" in timing["undecided_reason"]
        assert result.metrics["timing_score"] is None and result.metrics["keeping_score"] is None
        assert _diag(result)["keeping"]["undecided"] == "unknown_indicator"


def test_every_threshold_of_the_configuration_is_used():
    t = np.arange(91) * DT
    change, avoidance, pull_out = (
        _lane_change_run(slice(20, 69)),
        _avoidance_run(),
        _pull_out_run(RIGHT),
    )

    def moved(run, kind, key, side=None, **config):
        """The change of a diagnostic from the default configuration to this one."""
        return (
            _diag(_judge(run, kind, side=side, **config))[key]
            - _diag(_judge(run, kind, side=side))[key]
        )

    assert moved(change, "lane_change", "ref_s", side="left", lane_tolerance_m=0.4) > 0
    assert moved(avoidance, "avoidance", "done_s", settle_fraction=0.5) < 0
    # Lanes this wide are never left: the start of the move counts.
    wide = {"lane_tolerance_m": 1.5}
    start = _diag(_judge(avoidance, "avoidance", **wide))["ref_s"]
    assert _diag(_judge(avoidance, "avoidance", move_start_m=0.5, **wide))["ref_s"] > start
    small = _diag(_judge(avoidance, "avoidance", min_shift_m=2.0))
    assert small["undecided"] == "no_recorded_move"
    further = _poses(5.0 * t, -1.75 + 3.0 * (swerve(t) + 1.75))
    small = _diag(_judge(avoidance, "avoidance", recorded=further, min_shift_m=2.0))
    assert small["undecided"] == "no_move"
    assert moved(pull_out, "pull_out", "done_s", moved_m=0.4) < 0
    assert moved(pull_out, "pull_out", "ref_s", standstill_mps=1.5) > 0
    left_on = _lane_change_run(slice(20, 84))
    off = [
        _judge(left_on, "lane_change", side="left", **config).metrics["keeping_score"]
        for config in ({}, {"off_full_s": 1.5}, {"off_zero_s": 5.0})
    ]
    assert off[0] < min(off[1:])
    with pytest.raises(ValueError, match="settle_fraction"):
        TurnIndicatorOnEvaluator(settle_fraction=1.1)


def test_the_reference_takes_a_side_only_for_a_lane_change():
    poses = np.zeros((3, 3))
    with pytest.raises(ValueError, match="side"):
        TurnIndicatorOnReference(kind="lane_change", side="ahead", recorded_poses=poses)
    with pytest.raises(ValueError, match="window_rows"):
        TurnIndicatorOnReference(kind="pull_out", side=None, recorded_poses=poses, window_rows=4)
    with pytest.raises(ValueError, match="takes no side"):
        TurnIndicatorOnReference(kind="avoidance", side="left", recorded_poses=poses)
    with pytest.raises(ValueError, match="kind"):
        TurnIndicatorOnReference(kind="merge", side=None, recorded_poses=poses)


def test_aggregate_means_each_score_over_its_episodes_and_counts_the_undecided():
    late = _judge(_lane_change_run(slice(40, 69)), "lane_change", side="left")
    full = _judge(_lane_change_run(slice(20, 69)), "lane_change", side="left")
    none = _judge(_keeps_its_lane(), "lane_change", side="left")
    on = _judge(_lane_change_run(slice(20, 91)), "lane_change", side="left")
    evaluator = build_evaluators({"t": {"type": "turn_indicator_on", "device": "cpu"}})["t"]
    short = _judge(_lane_change_run(slice(20, 69)), "lane_change", side="left", lead_s=6.0)
    missing = _lane_change_run(slice(20, 69))
    missing = replace(missing, ego=replace(missing.ego, turn_indicators=None))
    unknown = _judge(missing, "lane_change", side="left")  # neither score, counted once
    result = evaluator.aggregate([late, full, none, on, short, unknown])
    assert (result["num_episodes"], result["num_timed"], result["num_keeping"]) == (6, 3, 3)
    mean = (late.metrics["timing_score"] + 2.0) / 3
    assert result["mean_timing_score"] == pytest.approx(mean)
    assert result["mean_keeping_score"] == 1.0
    assert result["undecided"] == {
        "no_move": 1,
        "short_run_out": 1,
        "short_lead_in": 1,
        "unknown_indicator": 1,
    }
    assert result["by_kind"]["lane_change"]["mean_timing_score"] == pytest.approx(mean)
    pull_out = _judge(_pull_out_run(RIGHT), "pull_out")
    by_kind = evaluator.aggregate([late, pull_out])["by_kind"]
    assert by_kind["pull_out"]["mean_timing_score"] == 1.0
    assert by_kind["lane_change"]["mean_timing_score"] == late.metrics["timing_score"]
