"""ObjectAvoidanceEvaluator: devkit evaluate_object_avoidance semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from e2e_devkit.evaluation.evaluators.behavior.metrics import evaluate_object_avoidance

from .base import BehaviorEvaluator


class ObjectAvoidanceEvaluator(BehaviorEvaluator):
    name = "object_avoidance"
    function = staticmethod(evaluate_object_avoidance)
    # Compare ego and object at the same measured timestamp, not the Scene row.
    defaults: dict[str, float] = {"timestamp_tolerance_s": 0.2}
    objects = True
    shape = True
    torch_kernel = True
    scenes_batch = True
