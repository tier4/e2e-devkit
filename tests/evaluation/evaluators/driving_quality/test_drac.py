"""Deceleration rate to avoid a crash of a drive: the largest DRAC, its time and its score."""

import numpy as np
import pytest
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.driving_quality.drac import DracEvaluator
from tests.fixtures.margin import DT, RIGHT, road_user, scene


def evaluate(executed, **config):
    return DracEvaluator(device="cpu", **config).evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=executed)
    )


def straight(xs):
    xs = np.asarray(xs, float)
    return np.column_stack([xs, np.full_like(xs, RIGHT), np.zeros_like(xs)])


def test_driving_into_a_stopped_car_needs_the_closing_speed_over_twice_the_contact_time():
    # 10 m/s towards a stopped car touched on row 21: one tick before, DRAC is 10 / (2 * 0.1).
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(22))
    result = evaluate(scene(straight(np.arange(22) * 1.0), [car]))
    assert result.metrics["max_drac_mps2"] == pytest.approx(10.0 / (2.0 * DT), rel=1e-5)
    assert result.metrics["score"] == 0.0
    assert result.passed is None
    trace = result.diagnostics["drac"]
    assert (trace["tick"], trace["track_id"]) == (20, "car")
    # A contact on the row itself is not ahead any more.
    assert trace["drac_mps2"][21] is None and trace["track_ids"][21] is None
    assert trace["contact_s"][20] == pytest.approx(DT)
    assert trace["closing_mps"][20] == pytest.approx(10.0, rel=1e-5)
    assert trace["score_so_far"][0] == 1.0
    assert trace["score_so_far"][-1] == result.metrics["score"]


def test_following_at_the_same_speed_needs_no_braking():
    lead = road_user(
        "lead", PerceptionLabelV1.CAR, 12.0 + np.arange(31) * 1.0, RIGHT, ticks=range(31)
    )
    result = evaluate(scene(straight(np.arange(31) * 1.0), [lead]))
    assert result.metrics == {"max_drac_mps2": None, "exceeded_s": 0.0, "score": 1.0}
    trace = result.diagnostics["drac"]
    assert (trace["tick"], trace["track_id"]) == (None, None)
    assert trace["drac_mps2"] == [None] * 31
    assert trace["score_so_far"] == [1.0] * 31


def test_a_drive_without_road_users_scores_one():
    result = evaluate(scene(straight(np.arange(22) * 1.0), []))
    assert result.metrics == {"max_drac_mps2": None, "exceeded_s": 0.0, "score": 1.0}


def test_the_score_falls_linearly_between_the_thresholds():
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(22))
    executed = scene(straight(np.arange(22) * 1.0), [car])
    result = evaluate(executed, low_mps2=40.0, high_mps2=60.0)
    assert result.metrics["score"] == pytest.approx((60.0 - 10.0 / (2.0 * DT)) / 20.0, rel=1e-5)
    assert result.metrics["exceeded_s"] == pytest.approx(DT)


def test_the_thresholds_must_be_ordered():
    with pytest.raises(ValueError, match="high_mps2"):
        DracEvaluator(low_mps2=3.0, high_mps2=3.0, device="cpu")
