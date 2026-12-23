"""TurnIndicatorEvaluator: the predicted turn indicator against the expected one, alone and in the Scene open loop."""

from dataclasses import replace

import pytest
from t4scene.data.ego import TurnIndicator

from e2e_devkit.drivers.contract import SessionDriver
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput
from e2e_devkit.evaluation.evaluators.turn_indicator.evaluator import TurnIndicatorEvaluator
from e2e_devkit.evaluation.open_loop.runner import (
    OpenLoopCase,
    SceneBatchOpenLoopRunner,
)
from e2e_devkit.evaluation.runner import EvaluationRunner
from tests.fixtures.open_loop import prediction, scene


def judged(indicator, expected="DISABLED"):
    output = replace(prediction(), turn_indicator=indicator)
    return TurnIndicatorEvaluator(expected=expected).evaluate(EvaluatorInput(planner_output=output))


DECISIONS = [i for i in TurnIndicator if i is not TurnIndicator.UNKNOWN]


@pytest.mark.parametrize("indicator", DECISIONS, ids=lambda i: i.name)
def test_only_the_expected_indicator_passes(indicator):
    result = judged(indicator)
    passed = indicator is TurnIndicator.DISABLED
    assert result.passed is passed
    assert result.metrics == {"success_rate_percent": 100 if passed else 0}
    assert result.diagnostics["turn_indicator"] == {
        "schema_version": 1,
        "predicted": indicator.name,
        "expected": "DISABLED",
    }


def test_the_expected_indicator_is_configured():
    assert judged(TurnIndicator.LEFT, expected="LEFT").passed is True
    assert judged(TurnIndicator.DISABLED, expected="LEFT").passed is False


@pytest.mark.parametrize("expected", ["UNKNOWN", "OFF", "disabled", 1, None])
def test_an_expected_value_outside_the_public_decisions_is_refused(expected):
    with pytest.raises(ValueError, match="expected must be one of"):
        TurnIndicatorEvaluator(expected=expected)


@pytest.mark.parametrize("indicator", [None, TurnIndicator.UNKNOWN], ids=["None", "UNKNOWN"])
def test_a_sample_without_a_predicted_decision_is_an_error_not_a_verdict(indicator):
    with pytest.raises(ValueError, match="missing predicted turn indicator"):
        judged(indicator)


def test_the_aggregate_mean_is_the_pass_rate_in_percent():
    evaluator = TurnIndicatorEvaluator(expected="DISABLED")
    results = [
        judged(i)
        for i in (
            TurnIndicator.DISABLED,
            TurnIndicator.LEFT,
            TurnIndicator.DISABLED,
            TurnIndicator.RIGHT,
        )
    ]
    assert evaluator.aggregate(results)["success_rate_percent"] == {
        "sum": 200.0,
        "count": 4,
        "mean": 50.0,
    }


class SignallingPlanner(SessionDriver):
    def __init__(self, indicator):
        super().__init__()
        self.indicator = indicator

    def plan_batch(self, scenes, sessions, *, model_batch=None):
        return [replace(prediction(scene=scene), turn_indicator=self.indicator) for scene in scenes]


@pytest.mark.parametrize(
    ("indicator", "passed"), [(TurnIndicator.DISABLED, True), (TurnIndicator.RIGHT, False)]
)
def test_the_open_loop_scores_the_predicted_indicator(tmp_path, indicator, passed):
    evaluation = EvaluationRunner(
        {"turn_indicator_off": {"type": "turn_indicator", "expected": "DISABLED"}}
    )
    case = OpenLoopCase(case_id="case", scene=scene(), evaluators=("turn_indicator_off",))
    (result,) = SceneBatchOpenLoopRunner(
        driver=SignallingPlanner(indicator), evaluation=evaluation
    ).run_batch([case])
    assert not result.errors
    assert result.evaluators["turn_indicator_off"].passed is passed


def test_the_open_loop_reports_a_planner_without_an_indicator_as_an_error(tmp_path):
    evaluation = EvaluationRunner(
        {"turn_indicator_off": {"type": "turn_indicator", "expected": "DISABLED"}}
    )
    case = OpenLoopCase(case_id="case", scene=scene(), evaluators=("turn_indicator_off",))
    (result,) = SceneBatchOpenLoopRunner(
        driver=SignallingPlanner(None), evaluation=evaluation
    ).run_batch([case])
    assert "missing predicted turn indicator" in result.errors["evaluator.turn_indicator_off"]
    assert "turn_indicator_off" not in result.evaluators
    assert result.passed is None


def test_the_open_loop_reports_a_predicted_unknown_as_an_error(tmp_path):
    evaluation = EvaluationRunner(
        {"turn_indicator_off": {"type": "turn_indicator", "expected": "DISABLED"}}
    )
    case = OpenLoopCase(case_id="case", scene=scene(), evaluators=("turn_indicator_off",))
    (result,) = SceneBatchOpenLoopRunner(
        driver=SignallingPlanner(TurnIndicator.UNKNOWN), evaluation=evaluation
    ).run_batch([case])
    assert "UNKNOWN is no decision" in result.errors["evaluator.turn_indicator_off"]
    assert "turn_indicator_off" not in result.evaluators
    assert result.passed is None
