"""DepartureEvaluator: devkit evaluate_departure semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from e2e_devkit.evaluation.evaluators.behavior.metrics import evaluate_departure

from .base import BehaviorEvaluator


class DepartureEvaluator(BehaviorEvaluator):
    name = "departure"
    function = staticmethod(evaluate_departure)
    defaults = {"horizon_s": 5.0, "minimum_displacement_m": 1.0}
    torch_kernel = True
    scene_evidence_broadcasts = True
    scenes_batch = True
