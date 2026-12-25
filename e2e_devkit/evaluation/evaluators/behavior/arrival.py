"""ArrivalEvaluator: devkit evaluate_arrival semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from e2e_devkit.evaluation.evaluators.behavior.metrics import evaluate_arrival

from .base import BehaviorEvaluator


class ArrivalEvaluator(BehaviorEvaluator):
    name = "arrival"
    function = staticmethod(evaluate_arrival)
    defaults = {"position_tolerance_m": 2.0, "heading_tolerance_deg": 10.0}
    reference = True
    scenes_batch = True
