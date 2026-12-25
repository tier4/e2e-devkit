"""ObjectAvoidanceEvaluator: devkit evaluate_object_avoidance semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation. A case with no neighbour
observed in its judged time (`status_code` 2) has no verdict: `passed` and
`success_rate_percent` are None.
"""

from dataclasses import replace

from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.evaluators.behavior.metrics import evaluate_object_avoidance

from .base import BehaviorEvaluator


class ObjectAvoidanceEvaluator(BehaviorEvaluator):
    name = "object_avoidance"
    function = staticmethod(evaluate_object_avoidance)
    # Compare ego and object at the same measured timestamp, not the Scene row.
    defaults: dict[str, float] = {"timestamp_tolerance_s": 0.2}
    objects = True
    shape = True

    def _result(self, scores: dict, details: dict, row: int) -> EvaluatorResult:
        """The result of one `row`, without a verdict when no neighbour was observed."""
        result = super()._result(scores, details, row)
        if details["object_avoidance"]["status_code"][row] != 2:
            return result
        return replace(result, metrics={"success_rate_percent": None}, passed=None)
