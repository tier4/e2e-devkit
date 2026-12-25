"""StopOvershootEvaluator: devkit evaluate_stop_overshoot semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from functools import partial

from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot_rules import (
    evaluate_stop_overshoot,
)

from .base import BehaviorEvaluator


class StopOvershootEvaluator(BehaviorEvaluator):
    name = "stop_overshoot"
    function = staticmethod(partial(evaluate_stop_overshoot, zero_is_padding=False))
    defaults = {"tolerance_m": 0.5, "standstill_mps": STANDSTILL_MPS}
    reference = True
    geometry = True
    geometry_keys = ("route_lanes",)
    zero_rows_absent = True
    torch_kernel = True
    scene_evidence_broadcasts = True
    # One call per Scene is bound by kernel launches, and a Scene's route lanes are few, so the
    # padded batch stays small.
    scenes_batch = True
