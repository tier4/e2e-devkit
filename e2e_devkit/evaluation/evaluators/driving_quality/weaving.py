"""How the ego weaved from side to side across its lanes over a complete execution."""

import math

import numpy as np
import torch
from t4scene.data.map import MapData

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.validation import require_float, require_int
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.road_users import scene_ego
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import matrix_points
from e2e_devkit.maps.frames import map_to_frame, require_planar
from e2e_devkit.maps.lane_queries import lane_edges, lane_tangents, lanes_containing, lanes_near
from e2e_devkit.maps.lanes import junction_lanes

from ..aggregation import macro_average


class WeavingEvaluator(EpisodeEvaluator):
    """Judge weaving over one drive with autoware_carla_scenario's weaving metrics.

    The drift is how far the ego's box centre has moved across its lanes since the first row,
    in metres to the left: each step's displacement along the left normal of the lane that
    contains the step's midpoint, at the lane's direction there
    (``maps.lane_queries.lane_tangents``), turned to the ego's way on a lane the other way.
    Following a bend is no drift, and a lane change is one drift of a lane's width. Where lanes
    overlap the one heading closest to the ego is read; off every lane and on a junction lane
    (``maps.lanes.junction_lanes``) the drift holds.

    - ``lateral_reversals``: how often the drift turned back by ``reversal_gap_m`` or more, the
      reversal count of Markkula and Engstrom (2006). A lane change adds none, a weave two a
      cycle; ``reversals_per_min`` is the count over the drive's duration.
    - ``max_lateral_wobble_m``: the largest RMS of the drift about its least-squares line over
      the rows of the last ``window_s`` (from the third row on).
    - ``score``: 1 when passed, 0 when not, so its mean is the pass rate.

    Passed with at most ``max_reversals`` reversals and a wobble of at most ``max_wobble_m``.
    Diagnostics ``weaving``: ``wobble_tick`` of the largest wobble, ``reversal_ticks``, the two
    limits, and one list per row of the drive: ``time_s`` from the first row, ``drift_m``,
    ``reversals`` so far, ``wobble_m`` (None before the third row) and ``score_so_far``, the
    score of the drive had it ended on that row. Aggregate as sum/count/mean over drives
    (``macro_average``).
    """

    # Lane containment runs on the map's packed lanes, which live on the CPU once per map
    # (``lane_queries.lane_edges``); what remains is a cumulative sum and one window fit per tick.
    takes_device = False
    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "map"}))
    )

    def __init__(
        self,
        *,
        reversal_gap_m: float = 0.1,
        window_s: float = 4.0,
        max_reversals: int = 6,
        max_wobble_m: float = 0.5,
    ) -> None:
        """Set the turn-back (m) that counts as a reversal, the wobble's look-back (s), and the fail limits on the reversal count and the wobble (m)."""
        self.reversal_gap_m = require_float(
            reversal_gap_m, "reversal_gap_m", minimum=0.0, inclusive=False
        )
        self.window_s = require_float(window_s, "window_s", minimum=0.0, inclusive=False)
        self.max_reversals = require_int(max_reversals, "max_reversals", minimum=0)
        self.max_wobble_m = require_float(max_wobble_m, "max_wobble_m", minimum=0.0)

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Build the drift across the lanes, then count its reversals and fit its wobble."""
        scene = inputs.executed_scene
        if scene is None or scene.ego is None or not isinstance(scene.map, MapData):
            raise ValueError("weaving needs an executed Scene with ego and a resolved map")
        if len(scene.timestamps_ns) < 3:
            raise ValueError("weaving needs an execution of at least three rows")
        require_grid_times(scene, scene.ego.odometry_timestamps_ns, name="executed ego poses")
        interval_s = scene_step_s(scene)
        ego = scene_ego(scene, torch.device("cpu"))
        to_map = np.linalg.inv(map_to_frame(scene))
        require_planar(to_map, scene.map.has_elevation)
        # (T, 2) box centres and unit headings in map axes
        centres = matrix_points(ego.corners.mean(-2), float64(to_map))
        heading = yaw_to_cos_sin(ego.poses[:, 2]).to(torch.float64) @ float64(to_map[:2, :2]).T
        # Each step is read at its midpoint, where a step along a circular arc heads.
        middles = (centres[1:] + centres[:-1]) / 2
        normal = _lane_normals(scene.map, middles, heading[1:] + heading[:-1])
        steps = (centres.diff(dim=0) * normal).sum(-1)
        drift = torch.cat((steps.new_zeros(1), steps.cumsum(0)))
        reversals = _reversal_ticks(drift, self.reversal_gap_m)
        wobble = _wobble(drift, math.floor(self.window_s / interval_s + 1e-9) + 1)
        fitted = torch.nan_to_num(wobble, nan=0.0)
        worst = int(fitted.argmax())
        largest = float(fitted[worst])
        passed = len(reversals) <= self.max_reversals and largest <= self.max_wobble_m
        count = torch.zeros(len(drift), dtype=torch.long)
        count[reversals] = 1
        count = count.cumsum(0)
        so_far = (count <= self.max_reversals) & (fitted.cummax(0).values <= self.max_wobble_m)
        minutes = (len(drift) - 1) * interval_s / 60.0
        times_ns = np.asarray(scene.timestamps_ns, dtype=np.int64)
        return EvaluatorResult(
            metrics={
                "lateral_reversals": float(len(reversals)),
                "reversals_per_min": len(reversals) / minutes,
                "max_lateral_wobble_m": largest,
                "score": 1.0 if passed else 0.0,
            },
            passed=passed,
            diagnostics={
                "weaving": {
                    "wobble_tick": worst,
                    "reversal_ticks": reversals,
                    "max_reversals": self.max_reversals,
                    "max_wobble_m": self.max_wobble_m,
                    "time_s": ns_to_s(times_ns - times_ns[0]).tolist(),
                    "drift_m": drift.tolist(),
                    "reversals": count.tolist(),
                    "wobble_m": [v if math.isfinite(v) else None for v in wobble.tolist()],
                    "score_so_far": so_far.to(torch.float64).tolist(),
                }
            },
        )


def _lane_normals(data: MapData, points: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """The unit left normal `(N, 2)` of the lane each point `(N, 2)` (map metres) is read against.

    It is turned to the ego's way by its heading `(N, 2)` (a lane the other way, overtaking on
    it, is crossed the ego's way); zero off every lane and on a junction lane.
    """
    normal = np.zeros((len(points), 2))
    lanes = lane_edges(data)
    query, way = points.numpy(), heading.numpy()
    (low_x, low_y), (high_x, high_y) = query.min(0), query.max(0)
    box = np.array([[low_x, low_y], [high_x, low_y], [high_x, high_y], [low_x, high_y]])
    candidates = lanes_near(lanes, box, 0.0)
    if not len(candidates):
        return torch.from_numpy(normal)
    hits = lanes_containing(lanes, query, lane_ids=candidates)
    along = (hits.headings * way[hits.point_index]).sum(-1)
    # The first hit of each point once sorted by how close its lane heads to the ego's way.
    order = np.lexsort((-np.abs(along), hits.point_index))
    read, first = np.unique(hits.point_index[order], return_index=True)
    chosen = order[first]
    held = np.isin(hits.lane_ids[chosen], junction_lanes(data))
    read, chosen = read[~held], chosen[~held]
    tangent = lane_tangents(lanes, hits.lane_ids[chosen], query[read])
    tangent = tangent * np.where(along[chosen] < 0.0, -1.0, 1.0)[:, None]
    normal[read] = np.stack((-tangent[:, 1], tangent[:, 0]), axis=-1)
    return torch.from_numpy(normal)


def _reversal_ticks(values: torch.Tensor, gap: float) -> list[int]:
    """The ticks at which `values` `(T,)` turned back by `gap` or more from its furthest point since the last turn.

    Each loop step finds the next reversal with one running extreme over the rest.
    """
    rises = values - values.cummin(0).values >= gap
    falls = values.cummax(0).values - values >= gap
    moved = torch.nonzero(rises | falls).flatten()
    if not len(moved):
        return []
    at = int(moved[0])
    way = 1.0 if bool(rises[at]) else -1.0
    ticks: list[int] = []
    while True:
        ahead = way * values[at:]
        back = torch.nonzero(ahead.cummax(0).values - ahead >= gap).flatten()
        if not len(back):
            return ticks
        at += int(back[0])
        way = -way
        ticks.append(at)


def _wobble(values: torch.Tensor, window: int) -> torch.Tensor:
    """The RMS `(T,)` of `values` `(T,)` about its least-squares line over the last `window` rows up to each row (the rows there are at the start); NaN before the third row."""
    rows = torch.arange(len(values))[:, None] - (window - 1) + torch.arange(window)  # (T, W)
    inside = rows >= 0
    count = inside.sum(1)
    times = torch.where(inside, rows, 0).to(values.dtype)
    taken = torch.where(inside, values[rows.clamp_min(0)], 0.0)
    dt = torch.where(inside, times - times.sum(1, keepdim=True) / count[:, None], 0.0)
    dy = torch.where(inside, taken - taken.sum(1, keepdim=True) / count[:, None], 0.0)
    spread = (dt * dt).sum(1)
    slope = torch.where(spread > 0.0, (dt * dy).sum(1) / spread, 0.0)
    residual = ((dy - slope[:, None] * dt) ** 2).sum(1)
    return torch.where(count >= 3, torch.sqrt(residual / count), torch.nan)
