"""SimpleTurnEvaluator: devkit evaluate_road_border_contact semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
The road borders are the native map's line strings of a `maps.native.BORDER_TYPES` type
(`road_border` and `curbstone`), as EPDMS and the simulator read them.
"""

from e2e_devkit.evaluation.evaluators.behavior.road_border import (
    DEFAULT_PARAMETERS,
    evaluate_road_border_contact,
)

from .base import BehaviorEvaluator


class SimpleTurnEvaluator(BehaviorEvaluator):
    name = "simple_turn"
    function = staticmethod(evaluate_road_border_contact)
    defaults = dict(DEFAULT_PARAMETERS)
    geometry = True
    geometry_keys = ("road_borders",)
    zero_rows_absent = True
    shape = True
    torch_kernel = True
