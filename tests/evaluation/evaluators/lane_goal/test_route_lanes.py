"""route_lanes: the start lane and a lane change's target lane, from the route's segments and the map's topology."""

import pytest

from e2e_devkit.evaluation.evaluators.lane_goal.route_lanes import (
    DOUBLE_LANE_CHANGE,
    NO_LANE_CHANGE,
    NOT_A_LANE_CHANGE,
    STARTS_OFF_PREFERRED,
    STARTS_OFF_ROUTE,
    RouteLanes,
    located_lanelet,
    route_lanes,
    segment_lane,
    segment_lane_change,
)

# Two lanes side by side, four lanelets each: the right lane 11-14, the left one 21-24.
SUCCESSORS = {11: [12], 12: [13], 13: [14], 14: [], 21: [22], 22: [23], 23: [24], 24: []}
NEIGHBORS = {11: {21}, 12: {22}, 13: {23}, 14: {24}, 21: {11}, 22: {12}, 23: {13}, 24: {14}}


def segments(*preferred):
    """The two-lane road's four segments, each preferring the given lanelet."""
    return [([10 + k, 20 + k], lane) for k, lane in enumerate(preferred, start=1)]


def test_a_shift_to_the_lane_beside_is_the_target_from_the_shift_on():
    lanes = route_lanes(segments(11, 12, 23, 24), {11}, SUCCESSORS, NEIGHBORS, lane_change=True)
    # The start lane runs to the shift; the target lane starts at it: 12 and 23 are not
    # side by side (23 is beside 13, which continues 12).
    assert lanes == RouteLanes(start=(11, 12), target=(23, 24))


def test_an_avoidance_keeps_the_start_lane_to_the_shift():
    assert route_lanes(
        segments(11, 12, 13, 14), {11}, SUCCESSORS, NEIGHBORS, lane_change=False
    ) == (RouteLanes(start=(11, 12, 13, 14)))
    assert route_lanes(
        segments(11, 12, 23, 24), {12}, SUCCESSORS, NEIGHBORS, lane_change=False
    ) == (RouteLanes(start=(12,)))


def test_a_route_that_keeps_its_lane_asks_for_no_lane_change():
    lanes = route_lanes(segments(11, 12, 13, 14), {11}, SUCCESSORS, NEIGHBORS, lane_change=True)
    assert lanes == RouteLanes(start=(11, 12, 13, 14), undecided=NO_LANE_CHANGE)


def test_an_ego_off_the_preferred_lane_has_no_start():
    lanes = route_lanes(segments(11, 12, 23, 24), {21}, SUCCESSORS, NEIGHBORS, lane_change=True)
    assert lanes == RouteLanes(undecided=STARTS_OFF_PREFERRED)


def test_the_start_is_the_first_preferred_lanelet_under_the_ego_in_route_order():
    # Overlapping lanelets (a turn) can both lie under the ego's centre.
    lanes = route_lanes(segments(11, 12, 23, 24), {12, 11}, SUCCESSORS, NEIGHBORS, lane_change=True)
    assert lanes.start == (11, 12)


def test_two_lanes_over_is_a_double_lane_change():
    # Three lanes: right 11-14, middle 21-24, left 31-34.
    successors = {**SUCCESSORS, 31: [32], 32: [33], 33: [34], 34: []}
    neighbors = {
        **{10 + k: {20 + k} for k in range(1, 5)},
        **{20 + k: {10 + k, 30 + k} for k in range(1, 5)},
        **{30 + k: {20 + k} for k in range(1, 5)},
    }
    route = [([10 + k, 20 + k, 30 + k], lane) for k, lane in enumerate((11, 12, 33, 34), start=1)]
    lanes = route_lanes(route, {11}, successors, neighbors, lane_change=True)
    assert lanes == RouteLanes(start=(11, 12), undecided=DOUBLE_LANE_CHANGE)


def test_a_jump_to_a_lanelet_not_beside_the_lane_is_not_a_lane_change():
    # 41 starts the third segment but is no lateral neighbour of 13 (a side road).
    route = [([11, 21], 11), ([12, 22], 12), ([13, 23, 41], 41)]
    lanes = route_lanes(route, {11}, {**SUCCESSORS, 41: []}, NEIGHBORS, lane_change=True)
    assert lanes == RouteLanes(start=(11, 12), undecided=NOT_A_LANE_CHANGE)


def test_a_lane_that_ends_merges_into_the_lane_beside_it():
    # The right lane ends after 12; the route goes on in the left lane from 23.
    successors = {**SUCCESSORS, 12: []}
    route = [([11, 21], 11), ([12, 22], 12), ([23], 23), ([24], 24)]
    lanes = route_lanes(route, {11}, successors, NEIGHBORS, lane_change=True)
    assert lanes == RouteLanes(start=(11, 12), target=(23, 24))


def test_the_target_ends_at_the_next_shift():
    # A second shift back to the right lane at 14 ends the target at 23.
    lanes = route_lanes(segments(11, 12, 23, 14), {11}, SUCCESSORS, NEIGHBORS, lane_change=True)
    assert lanes == RouteLanes(start=(11, 12), target=(23,))


def test_the_segment_lane_is_the_segments_preferred_lane_up_to_the_next_shift():
    # The first segment while the route prefers the left lane from the start: its target.
    assert segment_lane(segments(21, 22, 23, 24), 0, SUCCESSORS) == (21, 22, 23, 24)
    # The second segment prefers 22, and the preferred lane shifts back right after 23.
    assert segment_lane(segments(21, 22, 23, 14), 1, SUCCESSORS) == (22, 23)
    assert segment_lane(segments(11, 12, 23, 24), 0, SUCCESSORS) == (11, 12)
    # A segment that prefers no lane has none.
    with pytest.raises(ValueError, match="route segment 0 prefers no lane"):
        segment_lane([([11, 21], None), ([12, 22], 12)], 0, SUCCESSORS)


def test_a_lanelet_is_located_in_the_first_segment_that_prefers_a_lane_and_holds_it():
    assert located_lanelet(segments(11, 12, 13, 14), {99}) is None
    no_preference = [([11, 21], None), ([12, 22], 12)]
    assert located_lanelet(no_preference, {21}) is None
    assert located_lanelet(no_preference, {22}) == (1, 22)
    # A route may hold a lanelet twice: here first in a segment that prefers none.
    repeated = (((5, 6), None), ((7,), 7), ((5, 8), 5))
    assert located_lanelet(repeated, {5}) == (2, 5)
    # Preferred in two segments (a looped route): the first, with the lanelets that continue it.
    looped = (((5, 6), None), ((5, 7), 5), ((8,), 8), ((5, 9), 5))
    assert located_lanelet(looped, {5}) == (1, 5)
    assert segment_lane(looped, 1, {5: [8]}) == (5, 8)


def test_a_lane_change_off_the_preferred_lane_takes_the_segments_lane_one_lane_over_only():
    # Three lanes side by side, two lanelets each: 11-12 (right), 21-22, 31-32 (left); 41
    # lies in the first segment but beside none of them.
    successors = {11: [12], 21: [22], 31: [32], 41: [], 12: [], 22: [], 32: []}
    neighbors = {11: {21}, 21: {11, 31}, 31: {21}, 12: {22}, 22: {12, 32}, 32: {22}}

    def road(first, second):
        return [([11, 21, 31, 41], first), ([12, 22, 32], second)]

    # From 11 the route prefers the lane beside it: its lane is the target.
    assert segment_lane_change(road(21, 22), {11}, successors, neighbors) == RouteLanes(
        target=(21, 22)
    )
    # Two lanes over, or a lanelet not beside the start: no target, as from the preferred lane.
    assert segment_lane_change(road(31, 32), {11}, successors, neighbors) == RouteLanes(
        undecided=DOUBLE_LANE_CHANGE
    )
    assert segment_lane_change(road(41, 12), {11}, successors, neighbors) == RouteLanes(
        undecided=NOT_A_LANE_CHANGE
    )
    # On no lanelet of a segment that prefers a lane.
    assert segment_lane_change(road(21, 22), {99}, successors, neighbors) == RouteLanes(
        undecided=STARTS_OFF_ROUTE
    )
