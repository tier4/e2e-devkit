"""How long the ego stood still without a reason to over a complete execution."""

import math

import numpy as np
import torch
from t4scene import T4Scene
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.contact import (
    REAR_HEADING_DEG,
    SPEED_HALF_WINDOW_S,
    from_behind,
)
from e2e_devkit.evaluation.contacts.road_users import EgoTensors, RoadUsers
from e2e_devkit.evaluation.contacts.time_to_contact import observed_drive
from e2e_devkit.geometry.angles import unwrap_yaws, wrap_angle, yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import boxes_intersect
from e2e_devkit.geometry.polygons import polygon_edges, polygons_distance, segments_intersect_rings
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_arc
from e2e_devkit.geometry.segments import segments_intersect
from e2e_devkit.geometry.transforms import matrix_points, to_local, to_world
from e2e_devkit.maps.frames import map_to_frame, require_planar
from e2e_devkit.maps.lines import crosswalk_rings, unsignalled_stop_lines
from e2e_devkit.maps.queries import map_queries
from e2e_devkit.sim.kinematics import fitted_velocities
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from ..aggregation import macro_average

# Spacing (m) of the ego boxes laid along the path ahead: well under a car's length.
_PATH_STEP_M = 1.0
# The reasons a standing row can have, strongest first; a row's code is its first one's.
REASONS = ("road_user", "red_light", "stop_line", "crosswalk")


class UnnecessaryStopEvaluator(EpisodeEvaluator):
    """Score the time the ego stood still without a reason over one drive.

    The question is CommonRoad's interstate rule R_I1 (no unnecessary stop, Maierhofer et al.,
    2020), with a few reasons for urban roads and a graded score. A stop is a run of rows not
    faster than ``standstill_mps`` lasting ``min_stop_s`` or more. A row of it has a reason by:

    - ``road_user``: one in the way. Its box, within the next ``clear_s``, touches the ego box
      laid up to ``ahead_m`` on along the ego's own driven path (straight on past its end). A
      road user that never moves ``moved_m`` from where it was first seen is parked and is no
      reason; neither is one driving away along the path, or one from behind that drives into
      the standing ego (a replayed road user does not wait).
    - ``red_light``: a stop line within ``ahead_m`` straight ahead of the front whose light is
      red or cannot be read.
    - ``stop_line``: a stop line without a light within ``ahead_m`` straight ahead, for the
      first ``stop_line_s`` of the stop.
    - ``crosswalk``: a pedestrian or bicycle within ``crosswalk_margin_m`` of a crosswalk that
      the way straight ahead, ``ahead_m`` long, meets.

    Nothing else is a reason, and no recorded drive is read.

    - ``unnecessary_stops``: the stops with ``min_stop_s`` or more of rows without a reason.
    - ``unnecessary_stop_s``: those rows' time; ``stopped_s``: every stop's.
    - ``score``: ``1 - unnecessary_stop_s / (duration - the other stopped time)``, the share
      of the time the ego should have been moving that it was.

    No verdict. Diagnostics ``unnecessary_stop``: ``stops`` (one entry each),
    ``standstill_mps``, and one list per row of the drive: ``time_s`` from the first row,
    ``speed_mps``, ``reason`` (None while moving, else the first of ``REASONS`` or "none"),
    ``track_ids`` (a road user in the way, else None), ``unnecessary_s`` so far and
    ``score_so_far``. Aggregate as sum/count/mean over drives (``macro_average``).
    """

    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "annotations", "map"}))
    )

    def __init__(
        self,
        *,
        standstill_mps: float = STANDSTILL_MPS,
        min_stop_s: float = 0.5,
        ahead_m: float = 20.0,
        clear_s: float = 3.0,
        moved_m: float = 2.0,
        stop_line_s: float = 3.0,
        crosswalk_margin_m: float = 2.0,
        device: str | torch.device = "auto",
    ) -> None:
        """Set what stands still, the shortest stop, how far ahead and how soon a road user is in the way, how far one must move not to be parked, how long a stop line without a light is a reason, how near a crosswalk a person counts, and the device of the box tests."""
        self.standstill_mps = require_float(standstill_mps, "standstill_mps", minimum=0.0)
        self.min_stop_s = require_float(min_stop_s, "min_stop_s", minimum=0.0, inclusive=False)
        self.ahead_m = require_float(ahead_m, "ahead_m", minimum=0.0, inclusive=False)
        self.clear_s = require_float(clear_s, "clear_s", minimum=0.0)
        self.moved_m = require_float(moved_m, "moved_m", minimum=0.0, inclusive=False)
        self.stop_line_s = require_float(stop_line_s, "stop_line_s", minimum=0.0)
        self.crosswalk_margin_m = require_float(
            crosswalk_margin_m, "crosswalk_margin_m", minimum=0.0
        )
        self.device = resolve_device(device)

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Find the stops, give their rows a reason and add up the rest."""
        scene = inputs.executed_scene
        if scene is None or not isinstance(scene.map, MapData):
            raise ValueError("unnecessary_stop needs an executed Scene with a resolved map")
        interval_s, time_s, ego, road = observed_drive(scene, "unnecessary_stop", self.device)
        rows = len(time_s)
        shortest = max(1, math.ceil(self.min_stop_s / interval_s - 1e-9))
        standing = (ego.speeds <= self.standstill_mps).cpu().numpy()
        edges = np.flatnonzero(np.diff(np.r_[False, standing, False]))
        runs = [(a, b) for a, b in edges.reshape(-1, 2).tolist() if b - a >= shortest]
        reason: list[str | None] = [None] * rows
        marked: list[str | None] = [None] * rows
        counted, excused = np.zeros(rows), np.zeros(rows)
        stops = []
        if runs:
            ways = _Ways(self, scene, scene.map, ego, road, interval_s, runs)
        for start, stop in runs:
            flags, tracks = ways.reasons(start, stop)  # (R, len(REASONS))
            free = ~flags.any(1)
            left = int(free.sum())
            unnecessary = left >= shortest
            # The rows without a reason so far, once there are enough of them to count.
            so_far = np.cumsum(free)
            so_far = np.where(so_far >= shortest, so_far, 0)
            before = counted[start - 1] if start else 0.0
            counted[start:] = before + so_far[-1]
            counted[start:stop] = before + so_far
            waited = (
                (excused[start - 1] if start else 0.0) + np.arange(1, stop - start + 1) - so_far
            )
            excused[start:stop] = waited
            excused[stop:] = waited[-1]
            for row, found in enumerate(flags, start):
                reason[row] = REASONS[int(found.argmax())] if found.any() else "none"
            marked[start:stop] = tracks
            stops.append(
                {
                    "start_tick": start,
                    "end_tick": stop,
                    "stopped_s": (stop - start) * interval_s,
                    "unexcused_s": left * interval_s,
                    **{
                        f"{name}_s": int(flags[:, i].sum()) * interval_s
                        for i, name in enumerate(REASONS)
                    },
                    "unnecessary": unnecessary,
                }
            )
        score_so_far = 1.0 - counted / np.maximum(np.arange(1, rows + 1) - excused, 1.0)
        return EvaluatorResult(
            metrics={
                "unnecessary_stops": float(sum(item["unnecessary"] for item in stops)),
                "unnecessary_stop_s": float(counted[-1]) * interval_s,
                "stopped_s": float(sum(b - a for a, b in runs)) * interval_s,
                "score": float(score_so_far[-1]),
            },
            diagnostics={
                "unnecessary_stop": {
                    "stops": stops,
                    "standstill_mps": self.standstill_mps,
                    "time_s": time_s,
                    "speed_mps": ego.speeds.tolist(),
                    "reason": reason,
                    "track_ids": marked,
                    "unnecessary_s": (counted * interval_s).tolist(),
                    "score_so_far": score_so_far.tolist(),
                }
            },
        )


class _Ways:
    """What gives the rows of a drive's stops a reason."""

    def __init__(
        self,
        config: UnnecessaryStopEvaluator,
        scene: T4Scene,
        data: MapData,
        ego: EgoTensors,
        road: RoadUsers,
        interval_s: float,
        runs: list[tuple[int, int]],
    ) -> None:
        self.config, self.ego, self.road, self.interval_s = config, ego, road, interval_s
        self.ahead_rows = round(config.clear_s / interval_s)
        device, dtype = ego.poses.device, ego.poses.dtype
        self.offsets = torch.arange(
            0.0, config.ahead_m + _PATH_STEP_M / 2, _PATH_STEP_M, device=device, dtype=dtype
        )
        self.box = to_local(ego.corners[0], ego.poses[0, :2], yaw_to_cos_sin(ego.poses[0, 2]))
        self.behind = from_behind(ego, road, rear_heading_deg=REAR_HEADING_DEG)
        columns = torch.arange(len(road.track_ids), device=device)
        if len(road.track_ids):
            first = road.valid.to(torch.int8).argmax(0)
            away = torch.linalg.vector_norm(road.xy - road.xy[first, columns], dim=-1)
            self.moves = (road.valid & (away >= config.moved_m)).any(0)
        else:
            self.moves = road.valid.any(0)
        half = max(1, round(SPEED_HALF_WINDOW_S / interval_s))
        self.velocity, _ = fitted_velocities(
            road.xy, road.valid, half_window_rows=half, interval_s=interval_s
        )
        self.walkers = (road.types == int(TrackedObjectType.PEDESTRIAN)) | (
            road.types == int(TrackedObjectType.BICYCLE)
        )
        # The map's lines, and every stop row's way straight ahead, in map axes.
        to_map = np.linalg.inv(map_to_frame(scene))
        require_planar(to_map, data.has_elevation)
        self.to_map = float64(to_map)
        self.rows = [row for run in runs for row in range(*run)]
        self.at = {row: i for i, row in enumerate(self.rows)}
        corners = ego.corners[self.rows]
        front = corners[:, [0, 3]].mean(-2)
        end = front + config.ahead_m * yaw_to_cos_sin(ego.poses[self.rows, 2])
        self.front = matrix_points(front.cpu(), self.to_map)
        self.centre = matrix_points(corners.mean(-2).cpu(), self.to_map)
        self.end = matrix_points(end.cpu(), self.to_map)
        self.red = self._red_lights(scene, data)
        lines = unsignalled_stop_lines(data)
        parts = [float64(line[:, :2]) for line in lines]
        self.line_starts = torch.cat([float64(np.zeros((0, 2))), *[p[:-1] for p in parts]])
        self.line_ends = torch.cat([float64(np.zeros((0, 2))), *[p[1:] for p in parts]])
        rings = [float64(ring[:, :2]) for ring in crosswalk_rings(data)]
        width = max((len(ring) for ring in rings), default=1)
        # (C, V, 2), the shorter rings padded with their last vertex.
        self.rings = (
            torch.stack([torch.cat((r, r[-1:].expand(width - len(r), 2))) for r in rings])
            if rings
            else float64(np.zeros((0, width, 2)))
        )

    def _red_lights(self, scene: T4Scene, data: MapData) -> np.ndarray:
        """Whether, on each stop row, a signalled stop line straight ahead is red or unreadable."""
        lights = scene.traffic_lights
        crossed = map_queries(data).red_light_crossings(
            self.front.numpy(),
            self.end.numpy(),
            self.rows,
            (lambda _: None) if lights is None else lights.at,
        )
        return np.array([value is not False for value in crossed])

    def reasons(self, start: int, stop: int) -> tuple[np.ndarray, list[str | None]]:
        """`(stop - start, len(REASONS))` which reasons each row has, and a road user in the way on it."""
        count = stop - start
        index = self.at[start]
        flags = np.zeros((count, len(REASONS)), dtype=bool)
        flags[:, 1] = self.red[index : index + count]
        # The ego stands, so the lines and crosswalks ahead of the first row serve the stop.
        here, end = self.centre[index], self.end[index]
        if segments_intersect(here, end, self.line_starts, self.line_ends).any():
            held = min(count, math.ceil(self.config.stop_line_s / self.interval_s - 1e-9))
            flags[:held, 2] = True
        tracks: list[str | None] = [None] * count
        if not self.road.track_ids:
            return flags, tracks
        near = self._in_way(start, stop)  # (count, A)
        flags[:, 0] = near.any(1).cpu().numpy()
        first = near.to(torch.int8).argmax(1).tolist()
        tracks = [
            self.road.track_ids[column] if hit else None
            for column, hit in zip(first, flags[:, 0].tolist(), strict=True)
        ]
        ahead = segments_intersect_rings(here[None, None], end[None, None], self.rings)[0]
        if ahead.any() and self.walkers.any():
            rings = self.rings[ahead]
            vertices = torch.full((len(rings),), rings.shape[1], dtype=torch.long)
            starts, ends, valid = polygon_edges(rings, vertices)
            people = matrix_points(self.road.xy[start:stop][:, self.walkers].cpu(), self.to_map)
            distance = polygons_distance(people.reshape(-1, 2), starts, ends, valid)
            by = distance.reshape(people.shape[:-1]) <= self.config.crosswalk_margin_m
            seen = self.road.valid[start:stop][:, self.walkers].cpu()
            flags[:, 3] = (by & seen).any(1).numpy()
        return flags, tracks

    def _in_way(self, start: int, stop: int) -> torch.Tensor:
        """`(stop - start, A)` whether each road user is in the way on each row of the stop."""
        ego, road = self.ego, self.road
        # The ego stands, so one row of boxes along the way ahead serves the whole stop.
        arc = arc_lengths(ego.poses[:, :2])
        knots = torch.cat((ego.poses[:, :2], unwrap_yaws(ego.poses[:, 2])[:, None]), dim=-1)
        reach = arc[start] + self.offsets
        along = interpolate_at_arc(arc[None], knots[None], reach[None])[0]
        past = (reach - arc[-1]).clamp_min(0.0)[:, None]
        last_heading = yaw_to_cos_sin(knots[-1, 2])
        heading = torch.where(past > 0, last_heading, yaw_to_cos_sin(along[:, 2]))
        path = to_world(
            self.box, (along[:, :2] + past * last_heading)[:, None], heading[:, None]
        )  # (P, 4, 2)
        last = min(stop + self.ahead_rows, len(road.valid))
        touch = boxes_intersect(path[None, :, None], road.corners[start:last, None])
        touch &= road.valid[start:last, None]  # (U, P, A)
        # Driving on along the path, at the place it is touched: a leader that leaves.
        velocity = self.velocity[start:last]
        turn = wrap_angle(
            torch.atan2(velocity[..., 1], velocity[..., 0])[:, None]
            - torch.atan2(heading[:, 1], heading[:, 0])[None, :, None]
        ).abs()
        moving = torch.linalg.vector_norm(velocity, dim=-1) > self.config.standstill_mps
        rear = self.behind[start:stop].any(0)
        leaving = moving[:, None] & (turn < math.radians(REAR_HEADING_DEG)) & ~rear
        run_into = rear & touch[:, 0].any(0)
        hit = (touch & ~leaving).any(1) & self.moves & ~run_into  # (U, A)
        # A row is blocked when a hit comes within the rows after it.
        total = torch.nn.functional.pad(hit.to(torch.int64).cumsum(0), (0, 0, 1, 0))
        now = torch.arange(stop - start, device=hit.device)
        later = (now + self.ahead_rows + 1).clamp(max=last - start)
        return total[later] > total[now]
