"""Where a move is on a run: its reference row (timing is measured to it) and its done row."""

import math

import numpy as np

from e2e_devkit.evaluation.evaluators.turn_indicator_on.moments import (
    Moments,
    avoidance_rows,
    lane_change_rows,
    pull_out_rows,
)

LEFT, RIGHT = 1, -1


def test_a_lane_change_runs_from_leaving_the_start_lane_to_being_wholly_in_the_target_lane():
    start = [1, 1, 1, 0.9, 0.5, 0.1, 0, 0]
    target = [0, 0, 0, 0.1, 0.5, 0.9, 1, 1]
    assert lane_change_rows(start, target) == Moments(ref_row=3, done_row=6)


def test_a_lane_change_is_timed_to_its_last_exit_before_the_target():
    # A wobble over the line at row 2, back in at row 3, then the lane change from row 5.
    start = [1, 1, 0.98, 1, 1, 0.8, 0.2, 0, 0]
    target = [0, 0, 0, 0, 0, 0.2, 0.8, 1, 1]
    assert lane_change_rows(start, target) == Moments(ref_row=5, done_row=7)


def test_a_lane_change_not_finished_by_the_last_row_has_no_done_row():
    assert lane_change_rows([1, 1, 0.6, 0.3], [0, 0, 0.4, 0.7]) == Moments(ref_row=2)
    # Back in at row 3: without an end, the first exit counts.
    start, target = [1, 1, 0.9, 1, 0.8, 0.5], [0, 0, 0.1, 0, 0.2, 0.5]
    assert lane_change_rows(start, target) == Moments(ref_row=2)


def test_no_lane_change_on_the_run_gives_no_reference_row():
    assert lane_change_rows([1, 1, 1], [0, 0, 0]).undecided == "no_move"
    assert lane_change_rows([0.9, 0.5, 0.1], [0.1, 0.5, 1]).undecided == "starts_out_of_lane"


def test_an_avoidance_runs_from_leaving_its_lane_to_most_of_the_way_to_its_furthest_point_out():
    across = [0.0, 0.0, -0.2, -0.6, -1.0, -1.4, -1.5, -1.5, -1.2, -0.4, 0.0]
    share = [1, 1, 1, 1, 0.7, 0.5, 0.4, 0.4, 0.6, 1, 1]
    # Furthest out 1.5 m; 90 % of it (1.35 m) on row 5.
    assert avoidance_rows(share, across, RIGHT) == Moments(ref_row=4, done_row=5)


def test_an_avoidance_is_done_before_the_far_end_of_its_plateau():
    # Out on rows 2-4, then along the parked car with the centre wandering by centimetres.
    across = [0.0, 0.0, 0.6, 1.2, 1.40, 1.45, 1.42, 1.50, 1.44, 1.0, 0.2]
    share = [1, 1, 0.6, 0.2, 0, 0, 0, 0, 0, 0.5, 1]
    assert avoidance_rows(share, across, LEFT) == Moments(ref_row=2, done_row=4)


def test_an_avoidance_is_timed_to_its_last_exit_before_done():
    share = [1, 0.9, 1, 1, 0.8, 0.5, 0.4]
    across = [0.0, 0.1, 0.05, 0.1, 0.6, 1.4, 1.5]
    assert avoidance_rows(share, across, LEFT) == Moments(ref_row=4, done_row=5)


def test_an_avoidance_that_never_leaves_its_lane_or_never_was_in_it_is_timed_to_its_start():
    across = [0.0, 0.05, 0.08, 0.3, 0.5, 0.6, 0.4, 0.1]
    assert avoidance_rows([1] * 8, across, LEFT) == Moments(ref_row=2, done_row=5)
    assert avoidance_rows([0.8] * 8, across, LEFT) == Moments(ref_row=2, done_row=5)


def test_a_shift_under_the_least_shift_is_no_avoidance():
    assert avoidance_rows([1] * 4, [0.0, 0.1, 0.2, 0.1], LEFT).undecided == "no_move"
    # A move to the other side is not this one.
    assert avoidance_rows([1] * 4, [0.0, -0.5, -1.0, -0.5], LEFT).undecided == "no_move"


def test_a_pull_out_runs_from_moving_off_to_eight_tenths_of_a_metre_toward_the_road():
    speed = [0, 0, 0, 0.8, 1.5, 2.5, 3.5, 4.5]
    x = np.cumsum([0, 0, 0, 0.1, 0.2, 0.3, 0.4, 0.5])
    y = [0, 0, 0, -0.05, -0.2, -0.5, -0.85, -1.2]  # facing +x: right is -y
    centre = np.stack([x, y], axis=1)
    assert pull_out_rows(speed, centre, np.zeros(8)) == Moments(ref_row=3, done_row=6)


def test_a_pull_out_measures_toward_the_road_across_the_heading_it_stood_at():
    speed = [0, 0, 1, 2, 3]
    heading = math.pi / 2  # facing +y: right is +x
    centre = np.array([[0, 0], [0, 0], [0.3, 0.5], [0.9, 1.2], [1.2, 2.0]])
    assert pull_out_rows(speed, centre, np.full(5, heading)) == Moments(ref_row=2, done_row=3)


def test_a_pull_out_that_stops_again_is_timed_to_its_first_moving_off():
    centre = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0.2, -0.4], [0.5, -0.9]], dtype=float)
    assert pull_out_rows([0, 1, 0, 0, 1, 2], centre, np.zeros(6)) == Moments(ref_row=1, done_row=5)


def test_a_pull_out_needs_to_move_off_from_a_stop():
    assert pull_out_rows([1, 2, 3], np.zeros((3, 2)), np.zeros(3)).undecided == "starts_moving"
    assert pull_out_rows([0, 0, 0], np.zeros((3, 2)), np.zeros(3)).undecided == "no_move"
