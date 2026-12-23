"""StopLineEvaluator: devkit evaluate_stop_line semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from functools import partial

from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.defaults import DEFAULT_HORIZON_S
from e2e_devkit.evaluation.evaluators.behavior.stop_line_rules import evaluate_stop_line

from .base import BehaviorEvaluator


class StopLineEvaluator(BehaviorEvaluator):
    name = "stop_line"
    function = staticmethod(partial(evaluate_stop_line, zero_is_padding=False))
    defaults = {
        "horizon_s": DEFAULT_HORIZON_S,
        "stopping_deceleration_mps2": 1.0,
        "stop_line_tolerance_m": 0.5,
        "standstill_mps": STANDSTILL_MPS,
    }
    geometry = True
    geometry_keys = ("route_lanes", "stop_lines")
    zero_rows_absent = True
    shape = True
    torch_kernel = True
    scene_evidence_broadcasts = True
    # An exception to keeping per-Scene inputs per Scene: one call per Scene is bound by kernel
    # launches, and a Scene's stop lines and route lanes are few, so the padded batch stays small.
    scenes_batch = True
