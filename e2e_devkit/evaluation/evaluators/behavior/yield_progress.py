"""YieldProgressEvaluator: devkit evaluate_yield_progress semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from e2e_devkit.evaluation.evaluators.behavior.metrics import evaluate_yield_progress

from .base import BehaviorEvaluator


class YieldProgressEvaluator(BehaviorEvaluator):
    name = "yield_progress"
    function = staticmethod(evaluate_yield_progress)
    defaults = {"horizon_s": 5.0, "maximum_forward_progress_m": 0.5}
    torch_kernel = True
    scene_evidence_broadcasts = True
    scenes_batch = True
