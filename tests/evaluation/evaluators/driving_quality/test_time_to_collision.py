"""Time-to-collision exposure of a drive: TET, TIT, the smallest TTC and its score."""

import numpy as np
import pytest
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.driving_quality.time_to_collision import (
    TimeToCollisionEvaluator,
)
from tests.fixtures.margin import DT, RIGHT, road_user, scene


def evaluate(executed, **config):
    return TimeToCollisionEvaluator(device="cpu", **config).evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=executed)
    )


def straight(xs):
    xs = np.asarray(xs, float)
    return np.column_stack([xs, np.full_like(xs, RIGHT), np.zeros_like(xs)])


def test_driving_into_a_stopped_car_counts_every_tick_below_the_threshold():
    # 10 m/s: the TTC is 2.1 s on row 0, 0.1 s less on each row, and 0 when they touch on row 21.
    poses = straight(np.arange(22) * 1.0)
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(22))
    result = evaluate(scene(poses, [car]))
    # Below 1.5 s: rows 7 to 20 at 1.4 s down to 0.1 s, then row 21 at 0.
    assert result.metrics == pytest.approx(
        {"min_ttc_s": 0.0, "exposed_s": 15 * DT, "integrated_s2": 12.0 * DT, "score": 0.0}
    )
    assert result.passed is None
    trace = result.diagnostics["time_to_collision"]
    assert (trace["tick"], trace["track_id"]) == (21, "car")
    assert trace["time_s"] == pytest.approx(list(np.arange(22) * DT))
    assert trace["ttc_s"][:7] == [None] * 7
    assert trace["ttc_s"][7:] == pytest.approx(list(np.arange(14, -1, -1) * DT), abs=1e-6)
    assert trace["score_so_far"][6] == 1.0
    assert trace["score_so_far"][-1] == result.metrics["score"]


def test_following_at_the_same_speed_never_closes_in():
    poses = straight(np.arange(31) * 1.0)
    lead = road_user(
        "lead", PerceptionLabelV1.CAR, 12.0 + np.arange(31) * 1.0, RIGHT, ticks=range(31)
    )
    result = evaluate(scene(poses, [lead]))
    assert result.metrics == {
        "min_ttc_s": None,
        "exposed_s": 0.0,
        "integrated_s2": 0.0,
        "score": 1.0,
    }
    trace = result.diagnostics["time_to_collision"]
    assert (trace["tick"], trace["track_id"]) == (None, None)
    assert trace["ttc_s"] == [None] * 31
    assert trace["score_so_far"] == [1.0] * 31


def test_braking_short_of_a_stopped_car_scores_between_zero_and_one():
    t = np.arange(41) * DT
    xs = np.where(t < 2.0, 10.0 * t, 20.0 + 10.0 * (t - 2.0) - 5.0 * (t - 2.0) ** 2)
    xs = np.where(t >= 3.0, 25.0, xs)
    car = road_user("car", PerceptionLabelV1.CAR, 32.3, RIGHT, ticks=range(41))
    result = evaluate(scene(straight(xs), [car]))
    assert 0.0 < result.metrics["score"] < 1.0
    assert result.metrics["min_ttc_s"] == pytest.approx(1.5 * result.metrics["score"])
    assert result.diagnostics["time_to_collision"]["track_id"] == "car"


def test_a_higher_threshold_counts_more_exposure():
    poses = straight(np.arange(22) * 1.0)
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(22))
    executed = scene(poses, [car])
    assert evaluate(executed, threshold_s=3.0).metrics["exposed_s"] == pytest.approx(22 * DT)


@pytest.mark.parametrize("threshold_s", [0.0, -1.0])
def test_the_threshold_must_be_positive(threshold_s):
    with pytest.raises(ValueError, match="threshold_s"):
        TimeToCollisionEvaluator(threshold_s=threshold_s, device="cpu")
