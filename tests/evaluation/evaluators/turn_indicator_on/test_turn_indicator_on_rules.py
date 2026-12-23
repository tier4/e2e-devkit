"""The turn indicator's timing and keeping on per-row indicators."""

import numpy as np
import pytest

from e2e_devkit.evaluation.evaluators.turn_indicator_on.rules import (
    signal_keeping,
    signal_timing,
)

OFF, LEFT, RIGHT, HAZARD, UNKNOWN = 1, 2, 3, 4, 0


def _indicator(on_rows, value=LEFT, rows=80):
    indicator = np.full(rows, OFF)
    indicator[list(on_rows)] = value
    return indicator


def _timing(indicator, *, side=LEFT, ref_row=40, done_row=60):
    return signal_timing(
        indicator, side=side, ref_row=ref_row, done_row=done_row, interval_s=0.1, full_s=3.0
    )


@pytest.mark.parametrize(
    ("first_on", "lead_s", "timing"),
    [(0, 4.0, 1.0), (10, 3.0, 1.0), (25, 1.5, 0.5), (40, 0.0, 0.0), (45, -0.5, 0.0)],
)
def test_timing_grows_with_the_lead_up_to_the_full_lead_and_is_zero_once_late(
    first_on, lead_s, timing
):
    result = _timing(_indicator(range(first_on, 61)))
    assert result.on_row == first_on and result.undecided is None
    assert result.lead_s == pytest.approx(lead_s) and result.timing == pytest.approx(timing)


def test_never_on_before_the_move_is_done_scores_zero():
    result = _timing(_indicator(range(61, 80)))
    assert (result.on_row, result.lead_s, result.timing) == (None, None, 0.0)


@pytest.mark.parametrize("other", [RIGHT, HAZARD, UNKNOWN])
def test_only_the_moves_own_side_is_its_signal(other):
    indicator = _indicator(range(5, 25), value=other)
    assert _timing(indicator).on_row is None
    indicator[25:61] = LEFT
    assert _timing(indicator).on_row == 25


def test_a_right_move_is_timed_on_the_right_indicator():
    assert _timing(_indicator(range(10, 61), value=RIGHT), side=RIGHT).timing == 1.0


@pytest.mark.parametrize(("ref_row", "undecided"), [(29, "short_lead_in"), (30, None)])
def test_a_run_starting_less_than_the_full_lead_before_the_move_has_no_timing(ref_row, undecided):
    result = _timing(_indicator(range(61)), ref_row=ref_row)
    assert result.undecided == undecided and (result.timing is None) == (undecided is not None)
    assert result.room_s == pytest.approx(ref_row * 0.1)
    assert result.lead_s == pytest.approx(ref_row * 0.1)
    never_on = _timing(_indicator([]), ref_row=ref_row)
    assert (never_on.undecided, never_on.timing) == (undecided, None if undecided else 0.0)


def test_a_room_of_the_full_lead_that_rounds_below_it_is_enough():
    assert 3 * 0.7 < 2.1  # floats
    result = signal_timing(
        _indicator(range(8)), side=LEFT, ref_row=3, done_row=5, interval_s=0.7, full_s=2.1
    )
    assert result.undecided is None and result.timing == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("unknown", "on", "undecided", "timing"),
    [
        (range(25), range(25, 61), "unknown_indicator", None),  # could have been on before
        (range(80), [], "unknown_indicator", None),  # no indicator at all
        (range(5), range(5, 61), None, 1.0),  # already a full lead
        (range(30, 35), range(25, 61), None, 0.5),  # after the switch-on
        (range(41, 80), [], None, 0.0),  # too late to earn anything
    ],
)
def test_unknown_rows_leave_no_timing_only_where_they_could_change_it(
    unknown, on, undecided, timing
):
    indicator = _indicator(on)
    indicator[list(unknown)] = UNKNOWN
    result = _timing(indicator)
    assert result.undecided == undecided
    assert result.timing == (None if timing is None else pytest.approx(timing))


def test_a_signal_that_goes_off_again_is_timed_to_its_first_row():
    indicator = _indicator([5, 6])
    assert _timing(indicator).lead_s == pytest.approx(3.5)


def test_rows_out_of_order_and_a_side_that_is_none_are_refused():
    with pytest.raises(ValueError, match="ref_row"):
        _timing(_indicator([]), ref_row=61, done_row=60)
    with pytest.raises(ValueError, match="side"):
        _timing(_indicator([]), side=HAZARD)


def _keeping(indicator, *, side=LEFT, done_row=60, return_row=None):
    return signal_keeping(
        indicator,
        side=side,
        done_row=done_row,
        interval_s=0.1,
        off_full_s=0.5,
        off_zero_s=1.5,
        return_row=return_row,
    )


def test_on_until_the_move_is_done_and_then_off_scores_one():
    result = _keeping(_indicator(range(10, 61)))
    assert (result.on_share, result.gaps, result.wrong_rows, result.off) == (1.0, 0, 0, 1.0)
    assert result.keeping == 1.0 and result.off_delay_s == pytest.approx(0.1)


def test_keeping_does_not_depend_on_when_the_indicator_came_on():
    assert _keeping(_indicator(range(50, 61))).keeping == 1.0


def test_a_move_to_the_right_is_kept_with_the_right_indicator():
    indicator = _indicator(range(10, 61), RIGHT)
    assert _keeping(indicator, side=RIGHT).keeping == 1.0
    indicator[30] = LEFT
    assert _keeping(indicator, side=RIGHT).keeping == 0.0


def test_a_gap_and_off_too_late_multiply():
    indicator = _indicator([*range(10, 30), *range(40, 70)])
    assert _keeping(indicator).keeping == pytest.approx(41 / 51 * 0.5)


def test_off_too_soon_and_a_gap_cost_the_time_off():
    early = _keeping(_indicator(range(10, 50)))
    assert early.keeping == pytest.approx(40 / 51) and (early.gaps, early.off) == (0, 1.0)
    gaps = _keeping(_indicator([*range(10, 30), *range(32, 40), *range(42, 61)]))
    assert gaps.gaps == 2 and gaps.keeping == pytest.approx(47 / 51)


@pytest.mark.parametrize(("last_on", "off"), [(64, 1.0), (69, 0.5), (74, 0.0), (78, 0.0)])
def test_off_too_late_loses_keeping_by_its_delay(last_on, off):
    result = _keeping(_indicator(range(10, last_on + 1)))
    assert result.off == pytest.approx(off) and result.keeping == pytest.approx(off)


def test_the_wrong_direction_scores_zero():
    for wrong in (RIGHT, HAZARD):
        indicator = _indicator(range(10, 61))
        indicator[30:32] = wrong
        result = _keeping(indicator)
        assert result.keeping == 0.0 and result.wrong_rows == 2


def test_the_signal_back_from_the_return_row_is_off_not_the_wrong_side():
    indicator = _indicator(range(10, 50))
    indicator[52:] = RIGHT
    assert _keeping(indicator).keeping == 0.0
    assert _keeping(indicator, return_row=40).keeping == pytest.approx(40 / 51)
    # Before the return row it misleads, and the hazard lights always do.
    assert _keeping(indicator, return_row=55).keeping == 0.0
    indicator[55] = HAZARD
    assert _keeping(indicator, return_row=40).keeping == 0.0


def test_the_signal_back_counts_from_the_return_row_itself_even_before_the_switch_on():
    indicator = _indicator(range(10, 50))
    indicator[50:] = RIGHT
    assert _keeping(indicator, return_row=50).keeping == pytest.approx(40 / 51)
    assert _keeping(indicator, return_row=51).keeping == 0.0
    late = _indicator(range(45, 50))  # on only after the return row
    late[50:] = RIGHT
    assert _keeping(late, return_row=40).keeping == pytest.approx(5 / 16)


@pytest.mark.parametrize("after", [RIGHT, HAZARD])
def test_the_other_side_after_the_move_is_a_switch_off(after):
    indicator = _indicator(range(10, 63))
    indicator[63:] = after
    assert _keeping(indicator).keeping == 1.0


@pytest.mark.parametrize(
    ("unknown", "last_on", "wrong", "keeping"),
    [
        (30, 60, [], None),  # within the move: on, or a gap
        (5, 60, [], None),  # it could have come on there
        (62, 60, [], 1.0),  # after the move, off in time either way
        (66, 70, [], None),  # left on: it could have gone off there
        (30, 60, [40], 0.0),  # the wrong side scores 0 either way
    ],
)
def test_unknown_rows_leave_no_keeping_only_where_they_could_change_it(
    unknown, last_on, wrong, keeping
):
    indicator = _indicator(range(10, last_on + 1))
    indicator[wrong] = RIGHT
    indicator[unknown] = UNKNOWN
    result = _keeping(indicator)
    assert result.keeping == keeping
    assert result.undecided == ("unknown_indicator" if keeping is None else None)


def test_an_indicator_without_a_known_row_has_no_keeping_however_long_the_run():
    # All off and all on both score 0 here; on until the move is done would score 1.
    for unknown in (slice(None), slice(55, 80)):
        indicator = _indicator([])
        indicator[unknown] = UNKNOWN
        result = _keeping(indicator)
        assert (result.keeping, result.undecided) == (None, "unknown_indicator")


def test_an_unknown_done_row_alone_leaves_keeping_undecided():
    indicator = _indicator(range(61, 80))
    indicator[60] = UNKNOWN
    result = _keeping(indicator)
    assert (result.keeping, result.undecided) == (None, "unknown_indicator")


def test_keeping_refuses_a_done_row_outside_the_run_and_a_side_that_is_none():
    for done_row in (-1, 80):
        with pytest.raises(ValueError, match="done_row"):
            _keeping(_indicator([]), done_row=done_row)
    with pytest.raises(ValueError, match="side"):
        _keeping(_indicator([]), side=HAZARD)


def test_a_move_not_done_has_no_keeping_unless_the_wrong_side_makes_it_zero():
    indicator = _indicator(range(10, 50))
    for unknown in ([], [30]):
        indicator[unknown] = UNKNOWN
        result = _keeping(indicator, done_row=None)
        assert (result.keeping, result.undecided) == (None, "not_done")
        assert (result.off, result.off_delay_s) == (None, None)
    never = _keeping(_indicator([]), done_row=None)
    assert (never.keeping, never.undecided) == (None, "not_done")
    indicator[40] = RIGHT
    assert _keeping(indicator, done_row=None).keeping == 0.0


def test_never_on_before_the_move_is_done_has_no_keeping_points():
    result = _keeping(_indicator(range(61, 80)))
    assert (result.keeping, result.on_share, result.off) == (0.0, None, None)
    assert _keeping(_indicator([60])).keeping == 1.0  # on just as it is done


def test_a_run_ending_soon_after_the_move_with_the_indicator_on_has_no_keeping():
    still_on = _indicator(range(10, 70), rows=70)
    result = _keeping(still_on)
    assert (result.keeping, result.off, result.undecided) == (None, None, "short_run_out")
    still_on[20] = RIGHT  # the wrong side scores 0 whenever it goes off
    assert (_keeping(still_on).keeping, _keeping(still_on).undecided) == (0.0, None)
    # Still on once the delay scores 0: a verdict.
    assert _keeping(_indicator(range(10, 75), rows=75)).undecided == "short_run_out"
    assert _keeping(_indicator(range(10, 76), rows=76)).keeping == 0.0
