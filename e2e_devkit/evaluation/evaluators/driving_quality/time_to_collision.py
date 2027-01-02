"""How close in time the ego came to touching a road user over a complete execution."""

import math
from dataclasses import replace

import numpy as np
import torch

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.road_users import scene_ego, scene_road_users
from e2e_devkit.evaluation.contacts.time_to_contact import path_contact_seconds
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M

from ..aggregation import macro_average


class TimeToCollisionEvaluator(EpisodeEvaluator):
    """Score the time-to-collision exposure of one drive (Minderhoud and Bovy, 2001).

    On every tick, the time to collision (TTC) is the time until the ego would touch a
    road user if it kept its speed on its own path (``contacts.time_to_contact``); the
    tick's TTC is the smallest over the road users. Against the threshold TTC* of
    `threshold_s`:

    - ``min_ttc_s``: the smallest TTC of the drive, None when it never fell below TTC*.
    - ``exposed_s`` (TET): the seconds with TTC < TTC*.
    - ``integrated_s2`` (TIT): the sum over those ticks of (TTC* - TTC) times the tick.
    - ``score``: ``min_ttc_s / TTC*``, 1 when it never fell below TTC*.

    No verdict. Diagnostics ``time_to_collision``: ``tick`` and ``track_id`` of the worst tick
    and its road user (None for both when TTC never fell below TTC*), and one list per row of
    the drive: ``time_s`` from the first row, ``ttc_s`` (None where it is not below TTC*), ``track_ids`` (its road user, None likewise) and
    ``score_so_far``, the score of the drive had it ended on that row. A row's TTC reads the
    ego's path and the road users as observed later in the drive. Aggregate as sum/count/mean
    over drives (``macro_average``).
    """

    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "annotations"}))
    )

    def __init__(
        self,
        *,
        threshold_s: float = 1.5,
        standstill_mps: float = STANDSTILL_MPS,
        device: str = "auto",
    ) -> None:
        """Set the TTC threshold TTC* in seconds, the speed up to which the ego stands still and has no TTC, and the device of the contact kernel."""
        self.threshold_s = require_float(threshold_s, "threshold_s", minimum=0.0, inclusive=False)
        self.standstill_mps = require_float(standstill_mps, "standstill_mps", minimum=0.0)
        self.device = resolve_device(device)

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Find each tick's smallest TTC, refusing gaps in observation coverage."""
        scene = inputs.executed_scene
        if scene is None or scene.ego is None or scene.annotations is None:
            raise ValueError("time_to_collision needs an executed Scene with ego and annotations")
        if len(scene.timestamps_ns) < 2:
            raise ValueError("time_to_collision needs an execution of at least two rows")
        require_grid_times(scene, scene.ego.odometry_timestamps_ns, name="executed ego poses")
        require_grid_times(scene, scene.annotations.timestamps_ns, name="executed annotations")
        available = scene.annotations.available
        if isinstance(available, torch.Tensor) and not available.is_cpu:
            # The packed box reader also needs the flags on the host.
            available = available.cpu()
            scene = replace(scene, annotations=replace(scene.annotations, available=available))
        if available.shape != (len(scene.timestamps_ns),) or not available.all():
            raise ValueError("incomplete annotation coverage")
        interval_s = scene_step_s(scene)
        ego = scene_ego(scene, self.device)
        road = scene_road_users(scene, min_side_m=MIN_BOX_SIDE_M, device=self.device)
        # The longest horizon whose TTC can fall below the threshold.
        horizon_steps = math.ceil(self.threshold_s / interval_s - 1e-9) - 1
        seconds = path_contact_seconds(
            ego,
            road,
            interval_s=interval_s,
            horizon_steps=horizon_steps,
            standstill_mps=self.standstill_mps,
        )
        if road.track_ids:
            nearest, column = seconds.min(dim=1)
        else:
            nearest = torch.full_like(ego.speeds, math.inf)
            column = torch.zeros_like(nearest, dtype=torch.long)
        short = (self.threshold_s - nearest).clamp_min(0.0)
        worst = nearest.argmin()
        low, exposed, integrated, tick, track = torch.stack(
            (
                nearest[worst],
                (short > 0).sum().to(short.dtype) * interval_s,
                short.sum() * interval_s,
                worst.to(nearest.dtype),
                column[worst].to(nearest.dtype),
            )
        ).tolist()
        found = low < self.threshold_s
        times_ns = np.asarray(scene.timestamps_ns, dtype=np.int64)
        below = torch.where(nearest < self.threshold_s, nearest, math.inf)
        series = torch.stack(
            (below, (below.cummin(0).values / self.threshold_s).clamp_max(1.0))
        ).tolist()
        columns = seconds.argmin(1).tolist() if road.track_ids else [0] * len(series[0])
        return EvaluatorResult(
            metrics={
                "min_ttc_s": low if found else None,
                "exposed_s": exposed,
                "integrated_s2": integrated,
                "score": low / self.threshold_s if found else 1.0,
            },
            diagnostics={
                "time_to_collision": {
                    "tick": int(tick) if found else None,
                    "track_id": road.track_ids[int(track)] if found else None,
                    "time_s": ns_to_s(times_ns - times_ns[0]).tolist(),
                    "ttc_s": [value if math.isfinite(value) else None for value in series[0]],
                    "score_so_far": series[1],
                    "threshold_s": self.threshold_s,
                    "track_ids": [
                        road.track_ids[column] if math.isfinite(value) else None
                        for column, value in zip(columns, series[0], strict=True)
                    ],
                }
            },
        )
