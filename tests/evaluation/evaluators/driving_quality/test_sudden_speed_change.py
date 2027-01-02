"""Sudden acceleration and braking over a drive: windows past the threshold, as events."""

import numpy as np
import pytest

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.driving_quality.sudden_speed_change import (
    SuddenAccelerationEvaluator,
    SuddenBrakingEvaluator,
)
from tests.fixtures.margin import DT, RIGHT, scene


def evaluate(evaluator, acceleration):
    """Score a straight drive from 10 m/s whose acceleration on each step is `acceleration`."""
    speeds = 10.0 + np.concatenate([[0.0], np.cumsum(acceleration) * DT])
    # Central differences of these positions give the speeds back on every inner row.
    x = np.concatenate([[0.0], np.cumsum((speeds[1:] + speeds[:-1]) / 2 * DT)])
    poses = np.column_stack([x, np.full(len(x), RIGHT), np.zeros(len(x))])
    return evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=scene(poses, [])))


def test_a_steady_drive_has_no_event():
    for evaluator in (SuddenAccelerationEvaluator(), SuddenBrakingEvaluator()):
        result = evaluate(evaluator, np.zeros(30))

        assert result.metrics["score"] == 1.0
        assert result.passed
        assert result.metrics["events"] == 0.0
        assert result.diagnostics[evaluator.kind]["score_so_far"] == [1.0] * 31


@pytest.mark.parametrize(
    "evaluator_type, sign",
    [(SuddenAccelerationEvaluator, 1.0), (SuddenBrakingEvaluator, -1.0)],
)
def test_each_one_watches_its_own_direction(evaluator_type, sign):
    acceleration = np.zeros(40)
    acceleration[10:20] = sign * 3.0
    evaluator = evaluator_type()

    result = evaluate(evaluator, acceleration)
    opposite = evaluate(evaluator, -acceleration)

    assert result.metrics["score"] == 0.0
    assert result.metrics["events"] == 1.0
    assert result.metrics[evaluator.peak_name] == pytest.approx(3.0)
    assert opposite.metrics["score"] == 1.0
    assert opposite.metrics[evaluator.peak_name] == pytest.approx(0.0, abs=1e-9)


def test_events_apart_are_counted_apart_and_on_the_row_their_window_ends():
    acceleration = np.zeros(60)
    acceleration[10:20] = 3.0
    acceleration[40:50] = 3.0

    result = evaluate(SuddenAccelerationEvaluator(), acceleration)

    trace = result.diagnostics["sudden_acceleration"]
    assert result.metrics["events"] == 2.0
    first = next(row for row, count in enumerate(trace["events_so_far"]) if count)
    flagged = next(row for row, v in enumerate(trace["acceleration_mps2"]) if v >= 2.5 - 1e-9)
    assert first == flagged + 5
    assert trace["acceleration_mps2"][-5:] == [None] * 5


def test_a_change_shorter_than_the_window_is_averaged_away():
    acceleration = np.zeros(30)
    acceleration[10:12] = 4.0

    result = evaluate(SuddenAccelerationEvaluator(), acceleration)

    assert result.metrics["score"] == 1.0
    assert result.metrics["max_acceleration_mps2"] < 2.5


def test_a_drive_shorter_than_the_window_is_rejected():
    with pytest.raises(ValueError, match="longer than"):
        evaluate(SuddenAccelerationEvaluator(), np.zeros(3))
