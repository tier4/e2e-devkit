"""How far and how long the ego drove above the posted speed limit over a complete execution."""

import numpy as np
import torch
from t4scene.data.map import MapData

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.road_users import scene_ego
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import matrix_points
from e2e_devkit.maps.frames import map_to_frame, require_planar
from e2e_devkit.maps.lane_queries import lane_edges, lanes_containing, lanes_near
from e2e_devkit.maps.lanes import lane_speed_limits

from ..aggregation import macro_average


class SpeedLimitEvaluator(EpisodeEvaluator):
    """Score speeding over one drive as nuPlan's speed-limit compliance does.

    On every tick the limit is the highest ``speed_limit`` of the lanes containing the
    ego's box centre (overlapping lanes in a junction give the most lenient one); a tick
    off every lane has no limit and no overspeed. The overspeed is the ego's speed above
    the limit, zero below it.

    - ``max_overspeed_mps``: the largest overspeed of the drive.
    - ``overspeed_s``: the seconds above the limit.
    - ``score``: ``max(0, 1 - sum(overspeed * dt) / (overspeed_mps * duration))``, the
      drive's duration from its first to its last row; 1 without overspeed. With the
      default 2.23 m/s (5 mph) a whole drive 2.23 m/s too fast scores 0.

    A lane the ego is on without a ``speed_limit`` tag raises ValueError. No verdict.
    Diagnostics ``speed_limit``: ``tick`` and ``limit_mps`` of the largest overspeed (None
    for both without overspeed), and one list per row of the drive: ``time_s`` from the
    first row, ``speed_mps``, ``lane_limit_mps`` (None off every lane), ``overspeed_mps``
    and ``score_so_far``, the score of the drive had it ended on that row (the first row
    counts as one step long). Aggregate as sum/count/mean over drives (``macro_average``).
    """

    # Lane containment runs on the map's packed lanes, which live on the CPU once per map
    # (``lane_queries.lane_edges``); what remains is one subtraction per tick.
    takes_device = False
    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "map"}))
    )

    def __init__(self, *, overspeed_mps: float = 2.23) -> None:
        """Set the overspeed (m/s) that, held for the whole drive, scores 0 (nuPlan's ``max_overspeed_value_threshold``)."""
        self.overspeed_mps = require_float(
            overspeed_mps, "overspeed_mps", minimum=0.0, inclusive=False
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Read the limit under the ego's box centre on every tick and integrate the overspeed."""
        scene = inputs.executed_scene
        if scene is None or scene.ego is None or not isinstance(scene.map, MapData):
            raise ValueError("speed_limit needs an executed Scene with ego and a resolved map")
        if len(scene.timestamps_ns) < 2:
            raise ValueError("speed_limit needs an execution of at least two rows")
        require_grid_times(scene, scene.ego.odometry_timestamps_ns, name="executed ego poses")
        interval_s = scene_step_s(scene)
        ego = scene_ego(scene, torch.device("cpu"))
        to_map = np.linalg.inv(map_to_frame(scene))
        require_planar(to_map, scene.map.has_elevation)
        # (T, 2) box centres in map metres
        centres = matrix_points(ego.corners.mean(-2), float64(to_map)).numpy()
        lanes = lane_edges(scene.map)
        (low_x, low_y), (high_x, high_y) = centres.min(0), centres.max(0)
        box = np.array([[low_x, low_y], [high_x, low_y], [high_x, high_y], [low_x, high_y]])
        candidates = lanes_near(lanes, box, 0.0)
        ticks = len(centres)
        limit = np.full(ticks, -np.inf)
        if len(candidates):
            hits = lanes_containing(lanes, centres, lane_ids=candidates)
            ids, limits = lane_speed_limits(scene.map)
            found = limits[np.searchsorted(ids, hits.lane_ids)]
            unknown = np.isnan(found)
            if unknown.any():
                missing = sorted(set(hits.lane_ids[unknown].tolist()))
                raise ValueError(f"lanes the ego drove on have no speed_limit: {missing[:5]}")
            np.maximum.at(limit, hits.point_index, found)
        speeds = ego.speeds.numpy()
        overspeed = np.where(np.isfinite(limit), np.maximum(speeds - limit, 0.0), 0.0)
        duration = (ticks - 1) * interval_s
        loss = float(overspeed.sum()) * interval_s / (self.overspeed_mps * duration)
        elapsed = np.maximum(np.arange(ticks), 1) * interval_s
        so_far = 1.0 - np.cumsum(overspeed) * interval_s / (self.overspeed_mps * elapsed)
        lane_limits = limit.astype(object)
        lane_limits[~np.isfinite(limit)] = None
        times_ns = np.asarray(scene.timestamps_ns, dtype=np.int64)
        worst = int(overspeed.argmax())
        over = bool(overspeed[worst] > 0.0)
        return EvaluatorResult(
            metrics={
                "max_overspeed_mps": float(overspeed[worst]),
                "overspeed_s": float((overspeed > 0.0).sum()) * interval_s,
                "score": max(0.0, 1.0 - loss),
            },
            diagnostics={
                "speed_limit": {
                    "tick": worst if over else None,
                    "limit_mps": float(limit[worst]) if over else None,
                    "time_s": ns_to_s(times_ns - times_ns[0]).tolist(),
                    "speed_mps": speeds.tolist(),
                    "lane_limit_mps": lane_limits.tolist(),
                    "overspeed_mps": overspeed.tolist(),
                    "score_so_far": np.clip(so_far, 0.0, 1.0).tolist(),
                }
            },
        )
