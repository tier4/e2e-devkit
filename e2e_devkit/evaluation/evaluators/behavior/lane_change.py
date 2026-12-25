"""LaneChangeEvaluator: devkit evaluate_lane_change semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from e2e_devkit.evaluation.defaults import DEFAULT_HORIZON_S
from e2e_devkit.evaluation.evaluators.behavior.lane_change_rules import evaluate_lane_change

from .base import BehaviorEvaluator


class LaneChangeEvaluator(BehaviorEvaluator):
    name = "lane_change"
    function = staticmethod(evaluate_lane_change)
    defaults = {
        "horizon_s": DEFAULT_HORIZON_S,
        "minimum_lateral_shift_m": 1.0,
        "chain_tolerance_m": 1.0,
    }
    reference = True
    geometry = True
    geometry_keys = ("lanes",)
    zero_rows_absent = True
    torch_kernel = True
    scenes_batch = True
