"""The turn indicator's timing on per-row indicators: how long before the move it came on."""

import numpy as np
import pytest

from e2e_devkit.evaluation.evaluators.turn_indicator_on.rules import signal_timing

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
