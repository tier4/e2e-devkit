"""The closed-loop turn-indicator evaluation per recorded interval."""

from __future__ import annotations

import random

import numpy as np

from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.evaluation.evaluators.batched_replay.turn_interval import (
    episode_rows,
    interval_stats,
    min_interval_frames,
    smooth_runs,
)

MIN_RUN = 3
DT = 0.1


def _served(truth: list[int], frames: np.ndarray, predicted: list[int] | np.ndarray) -> list[list]:
    """The interval rows of the ticks that served `frames` of the recorded frames `truth`, without a
    teleport, with the raw indicators `predicted`, one per tick.
    """
    return episode_rows(
        np.asarray(frames),
        np.asarray(predicted),
        np.zeros(len(frames), dtype=bool),
        np.asarray(truth),
        MIN_RUN,
        DT,
    )


def _rows(truth: list[int], predicted: list[int], every: int = 1) -> list[list]:
    """The interval rows of recorded frames `truth` scored on every `every`-th frame with
    `predicted`.
    """
    frames = np.arange(0, len(truth), every)
    return _served(truth, frames, np.asarray(predicted)[frames])


def test_smooth_runs_absorbs_short_runs_into_the_previous_then_the_next() -> None:
    """A run shorter than three frames joins the run before it, the run after it at the very start,
    and absorbing can leave the neighbour short until none is.
    """
    assert smooth_runs([0, 0, 0, 2, 0, 0, 0], MIN_RUN) == [0] * 7
    assert smooth_runs([0, 0, 0, 2, 2, 0, 0, 0], MIN_RUN) == [0] * 8
    assert smooth_runs([2, 0, 0, 0, 0], MIN_RUN) == [0] * 5
    assert smooth_runs([0, 0, 0, 2, 2, 2, 0, 0, 0], MIN_RUN) == [0] * 3 + [2] * 3 + [0] * 3
    assert smooth_runs([0, 0, 0, 2, 3, 3, 0, 0, 0], MIN_RUN) == [0] * 9


def test_min_interval_frames_rounds_up_to_cover_the_minimum_duration() -> None:
    """0.3 s is three frames at 0.1 s, two at 0.15 s and at 0.2 s, and one frame, no smoothing, at
    0.5 s; floating-point error does not add a frame.
    """
    assert [min_interval_frames(s_to_ns(i)) for i in (0.1, 0.15, 0.2, 0.3, 0.5)] == [3, 2, 2, 1, 1]


def test_a_run_shorter_than_the_minimum_duration_is_absorbed_at_a_rate_that_does_not_divide_it() -> (
    None
):
    """At 0.2 s a one-frame turn lasts 0.2 s, under 0.3 s, so it is absorbed; a two-frame one lasts
    0.4 s and stays.
    """
    min_run = min_interval_frames(200_000_000)
    assert smooth_runs([0, 0, 1, 0, 0], min_run) == [0] * 5
    assert smooth_runs([0, 0, 1, 1, 0, 0], min_run) == [0, 0, 1, 1, 0, 0]


def test_short_recorded_runs_are_absorbed_into_the_previous_state() -> None:
    """The two-frame RIGHT run is absorbed into the NONE before it, which then joins the NONE after
    it.
    """
    truth = [0] * 4 + [2] * 6 + [0] * 5 + [3] * 2 + [0] * 3
    predicted = [0] * 4 + [0, 0, 2, 2, 2, 2] + [2, 2, 0, 0, 0] + [3, 3] + [0, 0, 0]
    assert _rows(truth, predicted) == [[0, 4, 4, 0.0, 0], [1, 6, 4, 0.2, 4], [0, 10, 6, 0.2, 10]]


def test_an_episode_ending_just_inside_a_long_interval_keeps_that_interval() -> None:
    """With NONE for five frames and LEFT for ten, an episode that visits frames 0 to 5 and predicts
    each right scores the first LEFT tick in a LEFT interval, not absorbed into the NONE, as one
    that goes on to frame 7 does.
    """
    truth = [0] * 5 + [2] * 10
    assert _served(truth, np.arange(6), truth[:6]) == [[0, 5, 5, 0.0, 0], [1, 1, 1, 0.0, 5]]
    assert _served(truth, np.arange(8), truth[:8]) == [[0, 5, 5, 0.0, 0], [1, 3, 3, 0.0, 5]]


def test_a_recorded_flicker_inside_a_constant_stretch_is_ignored() -> None:
    """One LEFT frame in NONE, and a two-frame LEFT, leave one NONE interval."""
    assert _rows([0, 0, 0, 2, 0, 0, 0, 0], [0] * 8) == [[0, 8, 8, 0.0, 0]]
    truth = [0] * 5 + [2] * 2 + [0] * 5
    assert _rows(truth, truth) == [[0, 12, 10, 0.0, 0]]


def test_time_to_correct_counts_ticks_not_frames() -> None:
    """Correct from the fourth tick of the LEFT interval is 0.3 s; when the replay skipped frames 8
    to 11 mid-interval, two wrong ticks count, not six wrong frames.
    """
    truth = [0] * 5 + [2] * 10
    assert _rows(truth, [0] * 8 + [2] * 7) == [[0, 5, 5, 0.0, 0], [1, 10, 7, 0.3, 5]]
    served = np.array([5, 6, 7, 12, 13, 14])
    assert _served(truth, served, [0, 0, 2, 2, 2, 2]) == [[1, 6, 4, 0.2, 5]]


def test_intervals_do_not_depend_on_the_inference_cadence() -> None:
    """A three-frame LEFT blink between two scored ticks is left out as nothing is scored in it; a
    scored tick that lands in one scores it.
    """
    truth = [0] * 20 + [2] * 3 + [0] * 20
    assert _rows(truth, [0] * len(truth), every=8) == [[0, 3, 3, 0.0, 0], [0, 3, 3, 0.0, 24]]
    truth = [0] * 7 + [2] * 3 + [0] * 10
    assert _rows(truth, [0] * len(truth), every=8)[1] == [1, 1, 0, None, 8]


def test_disable_folds_into_none_and_a_never_correct_interval_has_no_time() -> None:
    """NONE and DISABLE are one interval, so LEFT starts at frame 7; the LEFT interval never
    predicted has accuracy 0, no time to correct and a zero rate of 1.
    """
    truth = [0] * 3 + [1, 0, 1, 0] + [2] * 4 + [0] * 3
    predicted = [0] * 3 + [0, 1, 0, 1] + [0, 0, 3, 0] + [0] * 3
    rows = _rows(truth, predicted)
    assert rows == [[0, 7, 7, 0.0, 0], [1, 4, 0, None, 7], [0, 3, 3, 0.0, 11]]
    left = interval_stats(rows)["left"]
    assert left["zero_rate"] == 1.0
    assert left["ttc_mean_s"] is None


def test_a_teleport_cuts_the_intervals() -> None:
    """Ticks 0 to 3 and 4 to 7 either side of a teleport on tick 3 are two LEFT intervals though the
    recording stays LEFT.
    """
    frames = np.array([0, 1, 2, 3, 10, 11, 12, 13])
    teleported = np.zeros(8, dtype=bool)
    teleported[3] = True
    rows = episode_rows(frames, np.full(8, 2), teleported, np.full(14, 2), MIN_RUN, DT)
    assert rows == [[1, 4, 4, 0.0, 0], [1, 4, 4, 0.0, 10]]


def test_time_to_correct_exists_exactly_when_the_accuracy_is_not_zero() -> None:
    """Over random recordings and predictions, the intervals with a time to correct and the zero-
    accuracy ones are all of them.
    """
    rng = random.Random(0)
    for _ in range(50):
        truth = [rng.choice([0, 2, 3]) for _ in range(5)] * 8
        predicted = [rng.choice([0, 2, 3]) for _ in truth]
        for stats in interval_stats(_rows(truth, predicted)).values():
            assert stats["ttc_count"] + stats["zero_count"] == stats["count"]


def test_stats_are_means_over_intervals() -> None:
    """Three LEFT intervals, one fully right and two never, average to an accuracy of a third and a
    zero rate of two thirds.
    """
    stats = interval_stats([[1, 4, 4, 0.0, 0], [1, 4, 0, None, 0], [1, 4, 0, None, 9]])["left"]
    assert stats["count"] == 3
    assert abs(stats["accuracy_mean"] - 1 / 3) < 1e-9
    assert abs(stats["zero_rate"] - 2 / 3) < 1e-9


def test_an_unmeasured_tick_is_not_scored_but_its_time_passes() -> None:
    """Ticks 0.1 s apart serve frames [0, -1, 0]: the middle tick has no frame."""
    rows = _served([2] * 6, np.array([0, -1, 0]), [1, 1, 2])  # DISABLE, DISABLE, LEFT
    assert rows == [[1, 2, 1, 0.2, 0]]  # left, 2 scored, 1 correct, correct 0.2 s after the first
