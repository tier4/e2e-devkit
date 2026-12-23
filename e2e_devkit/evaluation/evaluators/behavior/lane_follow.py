"""LaneFollowEvaluator: devkit evaluate_lane_follow semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
The route-lane bound types come from the native map's line-string `type`.
"""

from e2e_devkit.evaluation.evaluators.behavior.lane_follow_rules import (
    DEFAULT_PARAMETERS,
    evaluate_lane_follow,
)

from .base import BehaviorEvaluator


class LaneFollowEvaluator(BehaviorEvaluator):
    name = "lane_follow"
    function = staticmethod(evaluate_lane_follow)
    defaults = dict(DEFAULT_PARAMETERS)
    geometry = True
    geometry_keys = ("route_lanes", "route_lane_types")
    shape = True
    torch_kernel = True
    scene_evidence_broadcasts = True
    scenes_batch = True
