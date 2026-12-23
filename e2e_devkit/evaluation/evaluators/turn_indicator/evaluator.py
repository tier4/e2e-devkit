"""TurnIndicatorEvaluator: pass when the planner's predicted turn indicator is the expected one."""

from numbers import Integral

from t4scene import PlanningOutput
from t4scene.data.ego import TurnIndicator

from e2e_devkit.evaluation.base.evaluator import (
    Evaluator,
    EvaluatorInput,
    EvaluatorRequirements,
    EvaluatorResult,
    PlannerOutputRequirements,
)

from ..aggregation import macro_average

#: The names a sample can be expected to show: every TurnIndicator but UNKNOWN, which is no decision.
EXPECTED = tuple(i.name for i in TurnIndicator if i is not TurnIndicator.UNKNOWN)


class TurnIndicatorEvaluator(Evaluator):
    """Compare a sample's predicted turn indicator with the configured one.

    Input: ``PlanningOutput.turn_indicator``, the planner's one turn decision for the sample; a
    sample without it, or with UNKNOWN (no decision, as elsewhere in the devkit), raises, so it
    is an evaluator error rather than a failed verdict. No Scene evidence is read, so the case
    span does not apply. ``expected`` is one of ``EXPECTED``, the public ``TurnIndicator`` names
    but UNKNOWN: DISABLED (off), LEFT, RIGHT or HAZARD.
    Metric: ``success_rate_percent``, 100 when the prediction equals ``expected`` and 0
    otherwise, with the matching verdict. No events. Diagnostics: ``turn_indicator``
    (schema_version 1) with the ``predicted`` and ``expected`` names.
    Aggregation: per-metric sum/count/mean over cases, so the mean is the pass rate in percent.
    """

    aggregate = staticmethod(macro_average)
    #: Compares with the configured indicator, never with the recorded drive.
    reference = False
    #: Scores on the CPU: one integer comparison per sample, no kernel to batch.
    device = "cpu"

    def __init__(self, *, expected: str) -> None:
        if expected not in EXPECTED:
            raise ValueError(f"expected must be one of {EXPECTED}, got {expected!r}")
        self.expected = TurnIndicator[expected]

    @property
    def requirements(self) -> EvaluatorRequirements:
        return EvaluatorRequirements(planner_output=PlannerOutputRequirements(turn_indicator=True))

    def evaluate(self, inputs: EvaluatorInput) -> EvaluatorResult:
        output = inputs.planner_output
        if not isinstance(output, PlanningOutput):
            raise ValueError("turn indicator evaluation requires a PlanningOutput")
        predicted: object = output.turn_indicator
        if predicted is None:
            raise ValueError("missing predicted turn indicator")
        if isinstance(predicted, bool) or not isinstance(predicted, Integral):
            raise TypeError("turn_indicator must be a TurnIndicator")
        predicted = TurnIndicator(predicted)  # type: ignore[arg-type]
        if predicted is TurnIndicator.UNKNOWN:
            raise ValueError("missing predicted turn indicator: UNKNOWN is no decision")
        passed = predicted == self.expected
        return EvaluatorResult(
            metrics={"success_rate_percent": 100 if passed else 0},
            passed=passed,
            diagnostics={
                "turn_indicator": {
                    "schema_version": 1,
                    "predicted": predicted.name,
                    "expected": self.expected.name,
                }
            },
        )
