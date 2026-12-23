"""The lane goal's rules on per-row shares: a lane change is complete in time; an avoidance gets past its vehicle, then back in its lane."""

import numpy as np
import pytest

from e2e_devkit.evaluation.evaluators.lane_goal.rules import (
    GoalVerdict,
    avoidance_goal,
    lane_change_goal,
    lane_runs,
    pull_out_goal,
)


def change(share, *, window, switch_tick=0, deadline_rows=100):
    """The verdict of a run whose change is complete from 0.95 of its box in the target lane."""
    return lane_change_goal(
        share,
        window=window,
        switch_tick=switch_tick,
        complete_share=0.95,
        deadline_rows=deadline_rows,
    )


def test_a_lane_change_reaches_its_goal_on_its_first_complete_row():
    verdict = change([0.0, 0.3, 0.7, 0.9, 1.0, 1.0], window=6)
    assert verdict == GoalVerdict(goal_tick=4, end_share=1.0, switch_tick=0, complete_tick=4)
    assert verdict.passed is True


def test_a_completed_lane_change_keeps_its_goal_when_it_drifts_out_later():
    verdict = change([0.0, 0.5, 0.96, 0.85, 0.2], window=5, deadline_rows=2)
    assert (verdict.passed, verdict.goal_tick, verdict.end_share) == (True, 2, 0.2)


def test_only_the_window_counts():
    # Rows past the window's end are not judged, for the change and for the switch.
    verdict = change([0.0, 0.1, 0.2, 1.0, 1.0], window=3)
    assert verdict.failure == "not_in_target_lane" and verdict.end_share == 0.2
    assert verdict.complete_tick is None
    assert change([0.0, 0.0, 0.0, 0.0, 1.0], window=3, switch_tick=3).switch_tick is None


def test_a_lane_change_starting_in_its_target_lane_has_no_verdict():
    verdict = change([0.95, 1.0, 1.0], window=3)
    assert verdict.undecided == "starts_in_target" and verdict.passed is None
    # With less of the box in, there is still a change to finish.
    assert change([0.94, 1.0, 1.0], window=3).passed is True
    assert change([0.85] * 5, window=5, deadline_rows=2).failure == "not_complete_in_time"
    left = change([0.96, 0.2, 0.2, 0.2], window=4, switch_tick=1, deadline_rows=1)
    assert left.undecided == "starts_in_target"


def test_a_lane_change_complete_on_its_deadline_passes_and_one_row_later_fails():
    # The route switches lanes at row 1; three rows are allowed, so row 4 is the last in time.
    in_time = change([0.0, 0.0, 0.3, 0.8, 0.95, 1.0], window=6, switch_tick=1, deadline_rows=3)
    assert (in_time.passed, in_time.complete_tick) == (True, 4)
    late = change([0.0, 0.0, 0.3, 0.8, 0.94, 1.0], window=6, switch_tick=1, deadline_rows=3)
    assert (late.failure, late.goal_tick, late.complete_tick) == ("not_complete_in_time", None, 5)


def test_the_deadline_counts_from_the_runs_own_switch():
    # The same move, two rows later: a run that reaches the switch two rows later is still in time.
    share = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0]
    assert change(share, window=6, switch_tick=3, deadline_rows=2).passed is True
    assert change(share, window=6, switch_tick=1, deadline_rows=2).failure == "not_complete_in_time"


def test_a_run_that_settles_short_of_complete_fails_at_its_deadline():
    verdict = change([0.0, 0.5, 0.85, 0.85, 0.85], window=5, deadline_rows=2)
    assert (verdict.failure, verdict.goal_tick) == ("not_complete_in_time", None)
    assert verdict.complete_tick is None


def test_only_rows_from_the_switch_on_complete_the_change():
    verdict = change([0.0, 0.96, 0.2, 0.2, 0.2], window=5, switch_tick=2, deadline_rows=1)
    assert (verdict.failure, verdict.complete_tick) == ("not_complete_in_time", None)


def test_a_window_ending_before_the_deadline_ends_the_time_too():
    # Row 4 is the last in time, but the window ends on row 3.
    share = [0.0, 0.4, 0.8, 0.94]
    assert change(share, window=4, deadline_rows=4).failure == "not_in_target_lane"
    assert change([*share[:3], 0.95], window=4, deadline_rows=4).goal_tick == 3
    # With the deadline on the window's last row, it is the deadline that is missed.
    assert change(share, window=4, deadline_rows=3).failure == "not_complete_in_time"


def test_a_run_that_never_reaches_the_switch_fails_at_the_windows_end():
    verdict = change([0.0, 0.0, 0.0], window=3, switch_tick=None, deadline_rows=1)
    assert (verdict.failure, verdict.switch_tick) == ("not_in_target_lane", None)
    assert change([0.0, 0.0], window=3, switch_tick=None, deadline_rows=1).undecided == "run_ended"


def test_a_short_run_fails_only_once_its_deadline_has_passed():
    # The window has 9 rows, the run 3: with time left it could still have completed.
    assert change([0.0, 0.0, 0.9], window=9, deadline_rows=2).failure == "not_complete_in_time"
    short = change([0.0, 0.0, 0.9], window=9, deadline_rows=3)
    assert short.undecided == "run_ended" and short.passed is None
    assert change([0.0, 0.0, 0.9], window=9, deadline_rows=20).undecided == "run_ended"
    assert change([0.0, 0.0, 0.95], window=9, deadline_rows=3).passed is True
    # Completed too late; completed in time and out of the lane again.
    late = change([0.0, 0.0, 0.0, 0.96], window=9, deadline_rows=1)
    assert late.failure == "not_complete_in_time"
    assert change([0.0, 0.96, 0.2], window=9, deadline_rows=5).goal_tick == 1


def test_an_avoidance_back_in_its_lane_after_the_vehicle_passes():
    share = [1.0, 0.6, 0.2, 0.2, 0.7, 1.0]
    progress = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    verdict = avoidance_goal(share, progress, past_m=10.0, window=6, lane_share=0.8)
    assert verdict.passed is True
    assert (verdict.goal_tick, verdict.progress_tick, verdict.max_progress_m) == (5, 3, 20.0)


def test_an_avoidance_back_in_its_lane_after_the_vehicle_keeps_its_goal_when_it_drifts_out_later():
    # Back in the start lane on row 3, out again from row 4 (towards a turn ahead).
    share = [1.0, 0.3, 0.6, 0.9, 0.5, 0.4]
    progress = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0]
    verdict = avoidance_goal(share, progress, past_m=10.0, window=6, lane_share=0.8)
    assert (verdict.passed, verdict.goal_tick, verdict.end_share) == (True, 3, 0.4)


def test_an_avoidance_that_never_left_its_lane_reaches_it_once_past():
    verdict = avoidance_goal(
        [1.0] * 4, [0.0, 5.0, 11.0, 15.0], past_m=10.0, window=4, lane_share=0.8
    )
    assert (verdict.passed, verdict.goal_tick) == (True, 2)


def test_an_avoidance_that_stays_behind_the_vehicle_fails_though_in_its_lane():
    verdict = avoidance_goal([1.0] * 4, [0.0, 3.0, 6.0, 6.0], past_m=10.0, window=4, lane_share=0.8)
    assert verdict.failure == "not_past_vehicle" and verdict.end_share == 1.0


def test_an_avoidance_past_the_vehicle_but_out_of_its_lane_fails():
    verdict = avoidance_goal(
        [1.0, 0.3, 0.0, 0.0], [0.0, 6.0, 12.0, 18.0], past_m=10.0, window=4, lane_share=0.8
    )
    assert (verdict.failure, verdict.progress_tick) == ("not_in_start_lane", 2)


def test_lane_runs_are_first_end_pairs():
    assert lane_runs(np.array([0, 1, 1, 0, 1], dtype=bool)) == [[1, 3], [4, 5]]


def test_a_verdict_holds_one_code():
    with pytest.raises(ValueError, match="one of failure and undecided"):
        GoalVerdict(failure="not_in_target_lane", undecided="run_ended")
    with pytest.raises(ValueError, match="failure must be one of"):
        GoalVerdict(failure="wrong")
    with pytest.raises(ValueError, match="takes no failure"):
        GoalVerdict(goal_tick=1, failure="not_in_target_lane")


def test_a_pull_out_passes_once_it_has_left_its_stop_and_is_in_its_lane():
    # Its front bumper was 5 m along the lane; its rear bumper gets past that at row 3.
    share = [0.4, 0.4, 0.6, 0.9, 1.0, 1.0]
    progress = [0.0, 0.0, 2.0, 5.5, 9.0, 13.0]
    verdict = pull_out_goal(share, progress, stop_front_m=5.0, window=6, lane_share=0.7)
    assert (verdict.goal_tick, verdict.progress_tick, verdict.passed) == (3, 3, True)
    assert (verdict.past_m, verdict.max_progress_m, verdict.end_share) == (5.0, 13.0, 1.0)


def test_a_pull_out_already_in_its_lane_at_the_stop_must_still_leave_it():
    # A stop area inside the lane: the share passes from the start, the run never moves.
    verdict = pull_out_goal([0.9] * 5, [0.0] * 5, stop_front_m=5.0, window=5, lane_share=0.7)
    assert (verdict.failure, verdict.progress_tick, verdict.passed) == (
        "not_left_stop",
        None,
        False,
    )


def test_a_pull_out_that_leaves_but_ends_outside_its_lane_fails():
    verdict = pull_out_goal(
        [0.2, 0.2, 0.3, 0.3], [0.0, 3.0, 6.0, 9.0], stop_front_m=5.0, window=4, lane_share=0.7
    )
    assert (verdict.failure, verdict.progress_tick) == ("not_in_target_lane", 2)


def test_a_short_pull_out_run_without_its_goal_has_no_verdict():
    verdict = pull_out_goal([0.2, 0.2], [0.0, 1.0], stop_front_m=5.0, window=6, lane_share=0.7)
    assert verdict.undecided == "run_ended" and verdict.passed is None


def test_a_pull_out_in_its_lane_and_out_of_it_again_on_the_last_row_fails():
    verdict = pull_out_goal(
        [0.2, 0.9, 0.9, 0.3], [0.0, 6.0, 8.0, 10.0], stop_front_m=5.0, window=4, lane_share=0.7
    )
    assert (verdict.passed, verdict.failure) == (False, "not_in_target_lane")


def test_a_pull_out_is_judged_on_its_window_only():
    # The rows after the window (here in the lane, past the stop) do not count.
    verdict = pull_out_goal(
        [0.2, 0.2, 0.9, 0.9], [0.0, 1.0, 6.0, 8.0], stop_front_m=5.0, window=2, lane_share=0.7
    )
    assert (verdict.failure, verdict.max_progress_m) == ("not_left_stop", 1.0)


def test_a_short_pull_out_run_that_reached_its_goal_passes():
    verdict = pull_out_goal([0.2, 0.9], [0.0, 6.0], stop_front_m=5.0, window=6, lane_share=0.7)
    assert (verdict.passed, verdict.goal_tick) == (True, 1)
