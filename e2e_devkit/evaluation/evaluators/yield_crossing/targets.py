"""Pick a scene's yielding targets from the recorded (human) drive.

The picker reads a recorded Scene whose broken tracks are already joined in the
evaluation layer (``evaluation.contacts.track_pieces.find_track_aliases``, then ``merge_scene_tracks``;
``evaluation.closed_loop.yielding.RecordedYieldEpisode`` does both). It needs no
per-scene list: the scene's kind and window and the recording decide, and the
same targets apply to every model run on the scene.

Every road user is measured against the recorded ego, rows where the boxes
overlap left out (perception ghosts; only the closeness of rules 4 and 5 counts
them), and is a candidate when it was observed on at least ``min_kept_ticks`` of
them and either shares the ego's path (``contacts.conflict.measure_crossings``:
"before" = road user first, "after" = ego first, "along" = shared cells without
a crossing) or came within ``near_m`` ("near"). Its pass tick is when it left
the zone (before), when it entered it (after), or its closest tick.

A road user is a target when any rule picks it (see ``pick_targets`` for the window):

1. final: of the scene's kind (``SCENE_KINDS``: vehicles for vehicle_yield,
   pedestrians and bicycles for pedestrian_yield) and seen inside the window,
   the last to leave the shared spot before the human (also in the tail);
   without one, the one the human passed first by the smallest PET;
2. ov: oncoming vehicles and oncoming bicycles that crossed before the human
   inside the window. Oncoming: the heading differs from the ego's by more than
   ``oncoming_heading_deg`` on the first row the road user is within
   ``oncoming_range_m`` and moves at least ``oncoming_min_mps``;
3. vru: pedestrians and bicycles that crossed before the human inside the
   window and came within ``crosswalk_tolerance_m`` of a crosswalk the human's
   centre line crosses (inside the window), or within ``vru_near_m`` of the
   human (on any row where the boxes do not overlap, the tail included);
4. near_car: vehicles that crossed before the human inside the window whose
   boxes came within ``near_car_m`` of the human's car inside the window, at
   their closest at least ``approach_s`` into it (a car already beside the human
   when the scene starts is not one);
5. near_pedestrian: pedestrians that came within ``near_pedestrian_m`` of it
   inside the window;
6. right_after: pedestrians and bicycles the human passed first that reached
   its path at most ``after_pet_s`` after it left (the PET), and came within
   ``crosswalk_tolerance_m`` of such a crosswalk inside the window: a model a
   little slower than the human meets them;
7. side_car: vehicles that crossed before the human and drove within
   ``side_car_m`` of a vehicle target inside the window (on a row both were
   seen);
8. same_direction: pedestrians on such a crosswalk inside the window within
   ``same_direction_window_s`` of a pedestrian or bicycle target's pass tick,
   walking at least ``same_direction_min_mps`` within ``same_direction_deg`` of
   that target's direction of travel (the target moving at least
   ``same_direction_lead_min_mps``).

Rules 4 to 8 only add road users that no earlier rule picked, and rules 5, 6
and 8 only road users observed for at least ``min_track_s``. Then each picked
road user's pieces that the short gaps left apart are joined
(``evaluation.contacts.track_pieces.find_kept_track_joins``, ``TargetRules.join``), and road
users observed for less than ``min_track_s`` are dropped, with their joins.
Every rule needs a road user inside the window, so a target is always seen
there. Ignored road users (known tracking errors) are left out of every rule.

Distances to the human are box to box on the same row (the oncoming range is
from the road user's centre to the human's pose, and the crosswalk test uses its
centre). A crosswalk is a crosswalk lanelet of the Scene's map with an area
(``map_crosswalks``) or a ring the caller gives, in the map's coordinates; the
human crosses it when a segment of its centre line crosses the ring or lies
inside it. A velocity is the straight-line fit of the positions within
+-``velocity_half_window_s`` (``sim.kinematics.fitted_velocities``, the fit
the evaluator's speeds use).

The recorded ego and road users are read once into tensors on the ``device``
(``contacts.road_users``), and everything about a road user is a tensor over
the layout's columns from then on: its box distance to the ego on every row, its
crossing, its velocities, its rows on a crosswalk. A rule is a mask over the
columns. What leaves the device, once per scene: the length of the human's path
(its points every metre), the points of the crosswalk test (moved into the map's
coordinates, which may need its elevation) and the picked IDs. The crosswalk test
itself is batched ``geometry.polygons`` calls for every row of every pedestrian and
bicycle, on the crosswalks whose box overlaps the human's path.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import torch
from t4scene import T4Scene
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.timestamps import ns_to_s, s_to_ns
from e2e_devkit.common.validation import (
    require_choice,
    require_float,
    require_int,
    require_string_tuple,
)
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.evaluation.contacts.conflict import (
    CrossingGrid,
    CrossingOrder,
    measure_crossings,
)
from e2e_devkit.evaluation.contacts.contact import SPEED_HALF_WINDOW_S
from e2e_devkit.evaluation.contacts.road_users import (
    EgoTensors,
    RoadUsers,
    scene_ego,
    scene_road_users,
    scene_window_rows,
)
from e2e_devkit.evaluation.contacts.track_pieces import (
    JoinRules,
    StitchRules,
    find_kept_track_joins,
    merge_scene_tracks,
)
from e2e_devkit.evaluation.defaults import (
    MIN_TRACK_S,
    ONCOMING_HEADING_DEG,
    ONCOMING_MIN_MPS,
    ONCOMING_RANGE_M,
)
from e2e_devkit.geometry.angles import wrap_angle
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M, box_clearance
from e2e_devkit.geometry.polygons import (
    polygon_edges,
    polygons_distance,
    segments_intersect_rings,
    self_intersects,
    signed_area,
)
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_arc
from e2e_devkit.maps.frame_lines import pack
from e2e_devkit.maps.frames import map_to_frame, project_points
from e2e_devkit.maps.lines import crosswalk_rings
from e2e_devkit.maps.native import per_map
from e2e_devkit.sim.kinematics import fitted_velocities
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from .evaluator import YieldCrossingReference

# The road-user types whose crossing a scene of each kind is about (rule 1).
SCENE_KINDS: Mapping[str, frozenset[TrackedObjectType]] = {
    "vehicle_yield": frozenset({TrackedObjectType.VEHICLE}),
    "pedestrian_yield": frozenset({TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE}),
}
# Spacing (m) of the points along the human's path that "near the path" is measured to.
_PATH_STEP_M = 1.0
# Box centres measured to those points, and box pairs of the side-car rule, in one step: both
# would otherwise grow with rows x road users x (path points or vehicle targets).
_PATH_CHUNK = 1 << 14
_SIDE_CAR_CHUNK = 1 << 18


def _rings(rings: Sequence[npt.ArrayLike]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Rings `(V, 2)` as one array `(M, max V, 2)` padded with each ring's last point (``pack``), and their point counts `(M,)`."""
    arrays = [np.asarray(ring, dtype=np.float64) for ring in rings]
    if any(ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 for ring in arrays):
        raise ValueError("crosswalks must be rings of at least three (x, y) points")
    return pack(arrays, 2), np.array([len(ring) for ring in arrays], dtype=np.int64)


@per_map
def map_crosswalks(data: MapData) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """The crosswalk lanelets of a map that cover ground, as rings `(M, V, 2)` in its coordinates padded with their last point, and their point counts `(M,)`; once per shared native map (`per_map`)."""
    vertices, counts = _rings([ring[:, :2] for ring in crosswalk_rings(data) if len(ring) >= 3])
    if len(counts):
        points, number = torch.from_numpy(vertices), torch.from_numpy(counts)
        # A ring drawn across itself covers ground though its lobes' signed areas cancel.
        covers = (signed_area(points, number) != 0) | self_intersects(
            points, number, closed=True, touching=False
        )
        vertices, counts = vertices[covers.numpy()], counts[covers.numpy()]
    vertices.setflags(write=False)
    counts.setflags(write=False)
    return vertices, counts


@dataclass(frozen=True, kw_only=True)
class TargetRules:
    """Thresholds of the target rules (see the module notes), tuned on recorded yielding scenes.

    Distances are metres, speeds m/s, angles degrees and times seconds. stitch
    holds the same-road-user tests and join the longer gaps of the joins of the
    picked road users' pieces (``evaluation.contacts.track_pieces.find_kept_track_joins``).
    Find the recording's short-gap aliases with the same stitch rules
    (``closed_loop.yielding.RecordedYieldEpisode`` does), so that one set of
    tests decides both joins.
    """

    near_m: float = 3.0
    min_kept_ticks: int = 3
    oncoming_range_m: float = ONCOMING_RANGE_M
    oncoming_heading_deg: float = ONCOMING_HEADING_DEG
    oncoming_min_mps: float = ONCOMING_MIN_MPS
    crosswalk_tolerance_m: float = 0.5
    vru_near_m: float = 3.0
    near_car_m: float = 5.3
    approach_s: float = 1.0
    near_pedestrian_m: float = 0.5
    after_pet_s: float = 3.0
    side_car_m: float = 3.0
    same_direction_window_s: float = 1.0
    same_direction_min_mps: float = 1.0
    same_direction_lead_min_mps: float = 0.3
    same_direction_deg: float = 45.0
    velocity_half_window_s: float = SPEED_HALF_WINDOW_S
    min_track_s: float = MIN_TRACK_S
    min_box_side_m: float = MIN_BOX_SIDE_M
    grid: CrossingGrid = field(default_factory=CrossingGrid)
    stitch: StitchRules = field(default_factory=StitchRules)
    join: JoinRules = field(default_factory=JoinRules)

    def __post_init__(self) -> None:
        kinds = {"grid": CrossingGrid, "stitch": StitchRules, "join": JoinRules}
        for name, value in vars(self).items():
            if name in kinds:
                if not isinstance(value, kinds[name]):
                    raise ValueError(f"{name} must be a {kinds[name].__name__}")
            elif name == "min_kept_ticks":
                require_int(value, name, minimum=1)
            else:
                require_float(value, name, minimum=0.0)
        for name in ("velocity_half_window_s", "min_box_side_m"):
            require_float(getattr(self, name), name, minimum=0.0, inclusive=False)


@dataclass(frozen=True, kw_only=True)
class TargetPick:
    """The picked targets, why each was picked, and the pieces joined to them.

    target_track_ids are in the order the road users first appear. track_aliases
    maps every piece joined to a target to its ID (``find_kept_track_joins``);
    apply them after the recording's short-gap aliases, to the recorded Scene and
    to every executed one. final_track_id is rule 1's pick, None when rule 1
    picks nobody or its pick is dropped (too short).
    """

    target_track_ids: tuple[str, ...]
    reasons: Mapping[str, tuple[str, ...]]
    track_aliases: Mapping[str, str]
    final_track_id: str | None

    def reference(
        self, recorded_path_xy: npt.ArrayLike, ignored_track_ids: Sequence[str] = ()
    ) -> YieldCrossingReference:
        """The evaluator's reference for this scene, with the recorded path inside the window."""
        return YieldCrossingReference(
            target_track_ids=self.target_track_ids,
            recorded_path_xy=np.asarray(recorded_path_xy, dtype=np.float64),
            ignored_track_ids=tuple(ignored_track_ids),
        )


def _without(users: RoadUsers, ignored: frozenset[str]) -> RoadUsers:
    """The road users other than the ignored ones."""
    if not ignored.intersection(users.track_ids):
        return users
    return users.columns(
        [column for column, track_id in enumerate(users.track_ids) if track_id not in ignored]
    )


class _Recording:
    """The recorded drive, measured once: what the rules read, as tensors `(A,)` over the road users.

    candidate: shares the human's path or came near it (see the module notes).
    before / after: it crossed before / after the human. pass_tick: its pass
    tick, -1 for no candidate. min_gap: its closest distance on the rows where
    the boxes do not overlap. pet_ticks: the PET, -1 unless before or after.
    window_gap, window_tick: its closest distance inside the window, overlaps
    included, and that row. rows: how many rows it was observed on. oncoming: rule
    2's test. on_crosswalk `(W, A)`: the window's rows on which a pedestrian or
    bicycle is on a crosswalk the human's centre line crosses. velocity
    `(T, A, 2)`, speed and fitted `(T, A)`: ``fitted_velocities``.
    """

    def __init__(
        self,
        scene: T4Scene,
        kind: str,
        window_rows: int | None,
        crosswalks: Sequence[npt.ArrayLike] | None,
        ignored: frozenset[str],
        rules: TargetRules,
        device: torch.device,
    ) -> None:
        self.rules = rules
        self.interval_ns = scene_step_ns(scene)
        self.interval = ns_to_s(self.interval_ns)
        ego = scene_ego(scene, device)
        self.ego_xy = ego.poses[:, :2]
        self.ticks = len(ego.poses)
        self.window = scene_window_rows(window_rows, self.ticks)
        half_window = round(rules.velocity_half_window_s / self.interval)
        if half_window < 1:
            raise ValueError("velocity_half_window_s must cover at least one Scene row either side")
        self.min_track_ticks = round(rules.min_track_s / self.interval)
        users = self.users = _without(
            scene_road_users(scene, min_side_m=rules.min_box_side_m, device=device), ignored
        )
        self.vehicle = users.types == int(TrackedObjectType.VEHICLE)
        self.pedestrian = users.types == int(TrackedObjectType.PEDESTRIAN)
        self.bicycle = users.types == int(TrackedObjectType.BICYCLE)
        own = sorted(int(object_type) for object_type in SCENE_KINDS[kind])
        self.own = torch.isin(users.types, torch.tensor(own, device=device))
        self.rows = users.valid.sum(dim=0)
        # Box-to-box distance to the ego of every road user on every row; +inf where it is not seen.
        rows, columns = torch.nonzero(users.valid, as_tuple=True)
        self.gaps = torch.full(users.valid.shape, math.inf, dtype=ego.corners.dtype, device=device)
        self.gaps[rows, columns] = box_clearance(ego.corners[rows], users.corners[rows, columns])
        self.window_gap, self.window_tick = self.gaps[: self.window].min(dim=0)
        self.velocity, self.fitted = fitted_velocities(
            users.xy, users.valid, half_window_rows=half_window, interval_s=self.interval
        )
        self.speed = torch.linalg.vector_norm(self.velocity, dim=-1)
        self.oncoming = self._oncoming(ego)
        self.on_crosswalk = self._on_crosswalk(scene, crosswalks)
        self._measure(ego)

    def _oncoming(self, ego: EgoTensors) -> torch.Tensor:
        """`(A,)` heading against the ego's on the first row it moves within range (rule 2)."""
        users, rules = self.users, self.rules
        distance = torch.linalg.vector_norm(users.xy - self.ego_xy[:, None], dim=-1)
        moving = (
            users.valid
            & self.fitted
            & (distance <= rules.oncoming_range_m)
            & (self.speed >= rules.oncoming_min_mps)
        )
        first = moving.to(torch.int8).argmax(dim=0)
        turn = users.yaw.gather(0, first[None])[0] - ego.poses[first, 2]
        turn = torch.rad2deg(wrap_angle(turn).abs())
        return moving.any(dim=0) & (turn > rules.oncoming_heading_deg)

    def _on_crosswalk(
        self, scene: T4Scene, crosswalks: Sequence[npt.ArrayLike] | None
    ) -> torch.Tensor:
        """`(W, A)` the window's rows on which a pedestrian or bicycle is on a crosswalk the human crosses.

        The test runs in the map's coordinates, like ``contacts.lane_layout.LaneLayout``:
        the rings stay as the map has them and the points move, then shift to the
        human's first point there. A registration with a tilt needs the map's
        elevation (``project_points`` refuses it otherwise), given rings or not. A
        point's distance to the crosswalks is the smallest to any of them, zero
        inside one (``polygons_distance``).
        """
        users = self.users
        valid = users.valid[: self.window]
        on = torch.zeros_like(valid)
        if crosswalks is None:
            if not isinstance(scene.map, MapData):
                raise ValueError("crosswalks need the Scene's map")
            vertices, counts = map_crosswalks(scene.map)
        else:
            vertices, counts = _rings(crosswalks)
        if not len(counts):
            return on
        if not isinstance(scene.map, MapData):
            raise ValueError("crosswalks are in the map's coordinates: the Scene needs its map")
        rows, columns = torch.nonzero(valid & ~self.vehicle, as_tuple=True)
        if not len(rows):  # no pedestrian or bicycle inside the window
            return on
        to_map = np.linalg.inv(map_to_frame(scene))
        # The path and the points go to the map in one projection.
        xy = torch.cat([self.ego_xy, users.xy[rows, columns]]).cpu().numpy()
        xyz = np.column_stack([xy, np.zeros(len(xy))])
        in_map = np.asarray(project_points(xyz, to_map, has_elevation=scene.map.has_elevation))[
            :, :2
        ]
        path_box = in_map[: self.ticks].min(axis=0), in_map[: self.ticks].max(axis=0)
        # Only a crosswalk whose box overlaps the path's can be crossed.
        near = ((vertices.min(axis=1) <= path_box[1]) & (vertices.max(axis=1) >= path_box[0])).all(
            1
        )
        if not near.any():
            return on
        # From the path's first point on, single precision holds the map's centimetres.
        origin = in_map[0]
        local = torch.as_tensor(in_map - origin, dtype=torch.float32, device=valid.device)
        path, points = local[: self.ticks], local[self.ticks :]
        rings = torch.as_tensor(vertices[near] - origin, dtype=torch.float32, device=valid.device)
        crossed = segments_intersect_rings(path[:-1, None], path[1:, None], rings).any(dim=0)
        starts, ends, exists = polygon_edges(rings, torch.tensor(counts[near], device=valid.device))
        distance = polygons_distance(points, starts, ends, exists & crossed[:, None])
        on[rows, columns] = distance <= self.rules.crosswalk_tolerance_m
        return on

    def _near_path(self, ego: EgoTensors) -> torch.Tensor:
        """`(A,)` a road user whose box can reach the human's path or come within ``near_m`` of its car."""
        users = self.users
        xy = ego.poses[:, :2]
        along = arc_lengths(xy)
        # A point every _PATH_STEP_M from start to end: the path's length is read once per scene.
        samples = torch.arange(
            0.0, float(along[-1]) + _PATH_STEP_M, _PATH_STEP_M, dtype=along.dtype, device=xy.device
        )
        points = interpolate_at_arc(along.expand(2, -1), xy.T, samples.expand(2, -1)).T
        to_path = torch.cat(
            [
                torch.cdist(part, points).amin(dim=-1)
                for part in users.xy.reshape(-1, 2).split(_PATH_CHUNK)
            ]
        )
        nearest = torch.where(users.valid, to_path.reshape(users.valid.shape), math.inf).amin(dim=0)
        half_diagonal = 0.5 * torch.linalg.vector_norm(
            users.corners[:, :, 0] - users.corners[:, :, 2], dim=-1
        )
        size = torch.where(users.valid, half_diagonal, 0.0).amax(dim=0)
        # The farthest the ego's box reaches from its pose (the path points are poses).
        reach = torch.linalg.vector_norm(ego.corners - ego.poses[:, None, :2], dim=-1).amax()
        return nearest <= reach + self.rules.near_m + _PATH_STEP_M + size

    def _measure(self, ego: EgoTensors) -> None:
        """Every road user near the path against the recorded ego, in one call.

        A road user is measured on the rows where its box does not overlap the
        ego's (an overlap in a recording is a perception ghost), when it has at
        least ``min_kept_ticks`` of them.
        """
        users, rules = self.users, self.rules
        count = len(users.track_ids)
        device = users.valid.device
        self.candidate = torch.zeros(count, dtype=torch.bool, device=device)
        self.before = torch.zeros(count, dtype=torch.bool, device=device)
        self.after = torch.zeros(count, dtype=torch.bool, device=device)
        self.pass_tick = torch.full((count,), -1, dtype=torch.long, device=device)
        self.pet_ticks = torch.full((count,), -1, dtype=torch.long, device=device)
        self.min_gap = torch.full((count,), math.inf, dtype=self.gaps.dtype, device=device)
        if not count:
            return
        kept = users.valid & (self.gaps > 0)
        measured = self._near_path(ego) & (kept.sum(dim=0) >= rules.min_kept_ticks)
        columns = torch.nonzero(measured).flatten()
        if not len(columns):
            return
        seen = kept[:, columns]
        min_gap, closest_tick = torch.where(seen, self.gaps[:, columns], math.inf).min(dim=0)
        crossings = measure_crossings(
            ego.corners[None],
            ego.poses[None, :, 2],
            torch.where(seen[..., None, None], users.corners[:, columns], 0.0)[None],
            seen[None],
            torch.where(seen, users.yaw[:, columns], 0.0)[None],
            origin=ego.poses[None, 0, :2],
            grid=rules.grid,
        )
        order = crossings.order[0]
        zone = crossings.road_user_zone_ticks[0]
        before = order == CrossingOrder.ROAD_USER_FIRST
        after = order == CrossingOrder.EGO_FIRST
        near = (order == CrossingOrder.NONE) & (min_gap <= rules.near_m)
        self.candidate[columns] = before | after | (order == CrossingOrder.NO_CROSSING) | near
        self.before[columns] = before
        self.after[columns] = after
        # It left the zone (before), it entered the zone (after), or it was closest.
        pass_tick = torch.where(before, zone[:, 1], torch.where(after, zone[:, 0], closest_tick))
        self.pass_tick[columns] = torch.where(self.candidate[columns], pass_tick, -1)
        self.pet_ticks[columns] = crossings.pet_ticks[0]
        self.min_gap[columns] = min_gap

    def pick(self) -> dict[str, torch.Tensor]:
        """``{rule: (A,) the road users it picks}``, the rules in the order of the module notes."""
        rules = self.rules
        crossed = self.before & (self.pass_tick < self.window)
        touched = self.on_crosswalk.any(dim=0)
        long_enough = self.rows >= self.min_track_ticks
        picked = {
            "final": self._final(),
            "ov": crossed & (self.vehicle | self.bicycle) & self.oncoming,
            "vru": crossed
            & (self.pedestrian | self.bicycle)
            & (touched | (self.min_gap <= rules.vru_near_m)),
        }
        have = picked["final"] | picked["ov"] | picked["vru"]

        def add(rule: str, fits: torch.Tensor) -> None:  # only road users no earlier rule picked
            nonlocal have
            picked[rule] = fits & ~have
            have = have | picked[rule]

        approach = round(rules.approach_s / self.interval)
        add(
            "near_car",
            crossed
            & self.vehicle
            & (self.window_gap <= rules.near_car_m)
            & (self.window_tick >= approach),
        )
        add(
            "near_pedestrian",
            self.pedestrian & long_enough & (self.window_gap <= rules.near_pedestrian_m),
        )
        pet_limit = s_to_ns(rules.after_pet_s) / self.interval_ns
        add(
            "right_after",
            self.after & ~self.vehicle & long_enough & (self.pet_ticks <= pet_limit) & touched,
        )
        add("side_car", self._beside(have))
        add("same_direction", self._walking_with(have, long_enough))
        return picked

    def _final(self) -> torch.Tensor:
        """`(A,)` rule 1's road user, if any: of the scene's kind and seen inside the window."""
        own = self.own & self.users.valid[: self.window].any(dim=0)
        count = len(own)
        if not count:
            return own
        columns = torch.arange(count, device=own.device)
        before, after = own & self.before, own & self.after
        # The last to leave; of two on the same tick, the one that appeared later.
        last_left = torch.where(before, self.pass_tick * count + columns, -1).argmax()
        # Else the smallest PET; then the earlier pass tick; then the one that appeared first.
        order = (self.pet_ticks * self.ticks + self.pass_tick) * count + columns
        first_passed = torch.where(after, order, torch.iinfo(torch.long).max).argmin()
        chosen = torch.where(before.any(), last_left, first_passed)
        return (columns == chosen) & (before | after).any()

    def _beside(self, have: torch.Tensor) -> torch.Tensor:
        """`(A,)` vehicles that crossed before the human within ``side_car_m`` of a vehicle target (rule 7)."""
        users = self.users
        picked = torch.zeros_like(have)
        cars = torch.nonzero(self.before & self.vehicle & ~have).flatten()
        targets = torch.nonzero(have & self.vehicle).flatten()
        if not len(cars) or not len(targets):
            return picked
        corners, valid = users.corners[: self.window], users.valid[: self.window]
        target_corners, target_valid = corners[:, None, targets], valid[:, None, targets]
        for part in cars.split(max(1, _SIDE_CAR_CHUNK // (self.window * len(targets)))):
            shape = (self.window, len(part), len(targets), 4, 2)
            gaps = box_clearance(corners[:, part, None].expand(shape), target_corners.expand(shape))
            both = valid[:, part, None] & target_valid
            closest = torch.where(both, gaps, math.inf).amin(dim=(0, 2))
            picked[part] = closest <= self.rules.side_car_m
        return picked

    def _walking_with(self, have: torch.Tensor, long_enough: torch.Tensor) -> torch.Tensor:
        """`(A,)` pedestrians walking with a pedestrian or bicycle target on the crosswalk (rule 8)."""
        rules = self.rules
        picked = torch.zeros_like(have)
        leads = torch.nonzero(have & ~self.vehicle & self.candidate).flatten()
        walkers = torch.nonzero(~have & self.pedestrian & long_enough).flatten()
        if not len(leads) or not len(walkers):
            return picked
        window = self.window
        ticks = torch.arange(window, device=have.device)
        pass_tick = self.pass_tick[leads]
        around = (ticks[:, None] - pass_tick).abs() <= round(
            rules.same_direction_window_s / self.interval
        )
        # A lead's velocity on a row; where it has none there, the one at its pass tick.
        lead_fitted = self.fitted[:window, leads] | self.fitted[pass_tick, leads]
        lead_velocity = torch.where(
            self.fitted[:window, leads, None],
            self.velocity[:window, leads],
            self.velocity[pass_tick, leads],
        )
        lead_speed = torch.linalg.vector_norm(lead_velocity, dim=-1)
        leading = (
            around
            & lead_fitted
            & (lead_speed >= rules.same_direction_lead_min_mps)
            & (lead_speed > 0)
        )
        velocity = self.velocity[:window, walkers]
        walking = (
            self.on_crosswalk[:, walkers]
            & self.fitted[:window, walkers]
            & (self.speed[:window, walkers] >= rules.same_direction_min_mps)
            & (self.speed[:window, walkers] > 0)
        )
        # The angle between the two velocities, for every row, walker and lead.
        ahead = (velocity[:, :, None] * lead_velocity[:, None]).sum(dim=-1)
        aside = (
            lead_velocity[:, None, :, 0] * velocity[:, :, None, 1]
            - lead_velocity[:, None, :, 1] * velocity[:, :, None, 0]
        )
        turn = torch.rad2deg(torch.atan2(aside, ahead).abs())
        together = walking[:, :, None] & leading[:, None] & (turn <= rules.same_direction_deg)
        picked[walkers] = together.any(dim=2).any(dim=0)
        return picked


def pick_targets(
    recorded_scene: T4Scene,
    *,
    kind: str,
    window_rows: int | None = None,
    crosswalks: Sequence[npt.ArrayLike] | None = None,
    ignored_track_ids: Sequence[str] = (),
    rules: TargetRules | None = None,
    device: str = "auto",
) -> TargetPick:
    """Pick the targets of one scene from its recorded drive; see the module notes.

    recorded_scene holds the human drive (ego poses and shape on every row) and
    the recorded road users, with its short-gap track aliases already applied
    (found with ``rules.stitch``, as ``RecordedYieldEpisode`` does).
    kind is one of ``SCENE_KINDS``. Rows from window_rows on (default: none) are
    the scene's tail (``scene_window_rows``: the window holds at least two rows);
    the module notes say which rule reads the window, and every target is seen
    inside it. crosswalks are rings `(V, 2)` in the map's coordinates (default:
    the map's crosswalk lanelets, ``map_crosswalks``).
    ignored_track_ids are left out of every rule. device is the torch device of
    the measurements ("auto" by default: this process's GPU when CUDA is available, else the CPU).
    """
    kind = require_choice(kind, "kind", SCENE_KINDS)
    rules = TargetRules() if rules is None else rules
    if not isinstance(rules, TargetRules):
        raise ValueError("rules must be TargetRules")
    ignored = require_string_tuple(tuple(ignored_track_ids), "ignored_track_ids")
    placement = resolve_device(device)
    recording = _Recording(
        recorded_scene, kind, window_rows, crosswalks, frozenset(ignored), rules, placement
    )
    users = recording.users
    picked = recording.pick()
    table = torch.stack(list(picked.values())).cpu().numpy()
    reasons = {
        users.track_ids[column]: tuple(
            rule for rule, picks in zip(picked, table[:, column], strict=True) if picks
        )
        for column in np.flatnonzero(table.any(axis=0))
    }
    joins = find_kept_track_joins(
        recorded_scene,
        tuple(reasons),
        rules=rules.stitch,
        join_rules=rules.join,
        ignored_track_ids=ignored,
    )
    # The road users as the evaluator will see them, with the joined pieces merged.
    merged = scene_road_users(
        merge_scene_tracks(recorded_scene, joins), min_side_m=rules.min_box_side_m, device=placement
    )
    long_enough = (merged.valid.sum(dim=0) >= recording.min_track_ticks).tolist()
    targets = tuple(
        track_id
        for track_id, stays in zip(merged.track_ids, long_enough, strict=True)
        if stays and track_id in reasons
    )
    kept = {track_id: reasons[track_id] for track_id in targets}
    return TargetPick(
        target_track_ids=targets,
        reasons=kept,
        # A dropped pick's pieces stay as the short gaps left them.
        track_aliases={piece: owner for piece, owner in joins.items() if owner in kept},
        final_track_id=next((who for who, why in kept.items() if "final" in why), None),
    )
