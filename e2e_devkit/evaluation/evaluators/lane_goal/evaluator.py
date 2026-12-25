"""LaneGoalEvaluator: does a lane change get into the route's target lane in time, a pull-out end its window in its target lane, or an avoidance get past its blocking vehicle and back into its start lane, in one executed closed-loop episode?

Inputs (``EpisodeEvaluatorInput``, offline sequence mode only):

- ``executed_scene``: the executed ``T4Scene``: rows on a uniform time grid, ego poses
  on every row with an ``EgoShape``, the map, the route on its first row, and the global
  origins that register Scene and map; for an avoidance, its road users too (to find
  the blocking vehicle). Collisions are the margin evaluator's (run it beside this one).
- ``references["margin"]``: the margin evaluator's ``MarginReference``, of which only
  ``kind`` (``lane_change``, ``avoidance`` or ``pull_out``: every margin manoeuvre),
  ``window_rows`` (with ``recorded_poses``' length when None), ``ignored_track_ids``
  (never the blocking vehicle, as margin never judges them) and ``every_road_user`` (an easy
  scene: a lane change has less time) are read. The recorded (human) drive decides nothing.

Rows are the Scene's from the first; the window is rows `[0, W)`.

Goal lanes come from the route on the first row (``route_lanes``). When the ego's box centre
there lies on a preferred lanelet, that lanelet starts the start lane. A lane change's goal is
then the target lane from the route's sideways shift up to the next one; an avoidance's is the
start lane, which it leaves to get past the blocking vehicle and comes back to. A lane change
that starts off the preferred lane (into the lane the route already prefers) and every pull-out
take the segment's lane instead: the preferred lane of the route segment (one that prefers a
lane) holding a lanelet under the box centre. A lane change takes it only when it lies one lane
beside its start (``route_lanes.segment_lane_change``; else ``double_lane_change`` or
``not_a_lane_change``, as from the preferred lane); a pull-out takes it wherever it lies. A
pull-out on no such lanelet (a stop bay, the shoulder) takes the route lanelet nearest it within
``off_route_reach_m`` (``pull_out_target``). A lane is the union of its Lanelet2 lanelets,
widened by ``lane_tolerance_m``.

The blocking vehicle: of the vehicles standing still or nearly in the window (median
fitted speed below ``standing_mps``; seen for at least ``min_track_s``; not one in
``ignored_track_ids``) with at least ``blocking_share`` of their box in the start lane
where first seen, the nearest that lies wholly ahead of the ego's front bumper on
the first row and ends before the start lane does, along the start lane's centreline (a
vehicle beside the ego is not in its way; past the lane's end, where a vehicle ends along
it is unknown). Distances along the start lane (``far_m``, a run's progress) are metres
ahead of the first rear bumper.

Verdict (``passed``; the rules are in ``rules``), from the share of the ego's box
(``EgoShape``'s; ``contacts.lane_layout.PathLaneLayout.share_inside``) in its goal lane. A
lane change reaches its goal when at least ``complete_share`` of the box is in the target
lane on a row inside the window, at most ``complete_within_s`` (``complete_within_easy_s`` in
an easy scene, ``MarginReference.every_road_user``) after the box centre reached
that lane's start along its centreline, the route's switch (the clock is the run's own, and
starts on the first row when the run starts past the switch). For the other two a run is in
a lane on a row when at least ``lane_share`` of the box is: an avoidance when the run, its
rear bumper past the blocking vehicle's far end, is back in its start lane on a row inside
the window; a pull-out when
on its last row inside the window it has left its stop (its rear bumper past where its
front bumper was on the first row) and is in its target lane. No verdict: the route gives
no lane to judge (an avoidance off the preferred lane, a start on no lanelet of a route
segment that prefers a lane and, for a pull-out, none within ``off_route_reach_m``, no
shift, a double lane change, a shift that is no lane change), a lane change that starts in
its target lane, an avoidance without a blocking vehicle, or a run that ended before its
window without reaching its goal (a lane change that missed its deadline fails instead).
Leaving the road is not checked.

Device: the ego and the road users are read once into tensors on the ``device``
(``contacts.road_users``) and measured there: the share of the box in the goal lane is
one torch call for every row. The lane itself is built on the CPU with shapely (a union
of Lanelet2 lanelets, widened: ``geometry`` has no polygon union), once per episode; the
lanelets under the ego's first box centre are one STR-tree query (a pull-out on no lanelet
of a route segment that prefers a lane: a second one for those within
``off_route_reach_m``). The rules read the per-row results on the host: a few copies per
episode, none per row.

Metrics: ``success_rate_percent`` (0/100, None without a verdict) and ``goal_time_s``
(the row the run reached its goal, in seconds; None when not reached).
No events. ``diagnostics["lane_goal"]`` schema 2 holds the configuration,
``interval_s``, the manoeuvre (``kind``), ``every_road_user`` (an easy scene), the rows (``window_rows`` as requested, None
for every row; ``executed_rows``), the lanes (``goal_lane``: ``target_lane`` or
``start_lane``; ``start_lane`` and ``target_lane``, their lanelet IDs, ``start_lane``
empty for a pull-out and for a lane change that starts off the preferred lane; ``route_changed``,
whether a later row inside the window holds another route), the `[first, end)` runs of
rows with ``complete_share`` (a lane change) or ``lane_share`` (the other two) of the box
in the goal lane (``lane_runs``), for an avoidance the blocking vehicle (``blocking``: its track ID, ``far_m`` along the start lane,
``candidates`` that qualified; None without one), the ``rules.GoalVerdict`` fields,
``fail_reasons`` (a list, empty unless it failed) and ``undecided_reason`` (None unless
there is no verdict), in words. Every value is a plain Python value.

``aggregate``: the episodes with a verdict, the passes, the pass rate (None without
episodes), and every code of ``rules.FAILURES`` and ``rules.UNDECIDED`` with its count.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import shapely
import torch
from shapely.geometry import Point, Polygon
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import from_settings
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
    judged,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.contact import SPEED_HALF_WINDOW_S
from e2e_devkit.evaluation.contacts.lane_layout import PathLaneLayout
from e2e_devkit.evaluation.contacts.road_users import scene_ego, scene_road_users
from e2e_devkit.evaluation.defaults import LANE_TOLERANCE_M, MIN_TRACK_S
from e2e_devkit.evaluation.evaluators.margin.evaluator import (
    MARGIN_REFERENCE_KEY,
    MarginReference,
)
from e2e_devkit.evaluation.route_progress import path_progress
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M
from e2e_devkit.geometry.polylines import arc_lengths
from e2e_devkit.maps.frames import map_to_frame, project_points
from e2e_devkit.maps.lanes import lane_neighbors, lane_successors
from e2e_devkit.maps.route import route_centerlines, route_segments
from e2e_devkit.sim.kinematics import fitted_speeds
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from .route_lanes import (
    STARTS_OFF_PREFERRED,
    STARTS_OFF_ROUTE,
    RouteLanes,
    located_lanelet,
    route_lanes,
    segment_lane,
    segment_lane_change,
)
from .rules import (
    FAILURES,
    RUN_ENDED,
    UNDECIDED,
    GoalVerdict,
    avoidance_goal,
    lane_change_goal,
    lane_runs,
    pull_out_goal,
)

LANE_GOAL_KEY = "lane_goal"
# Avoidance and pull-out: in a lane with at least this share of the box in it. A wide vehicle
# in a narrow lane, or a run still moving in when the window ends, rarely has all of it in.
DEFAULT_LANE_SHARE = 0.7
# A lane change is complete with this share of the box in its target lane: nearly all of it,
# so that one corner of a wide vehicle over the line does not hold it open.
DEFAULT_COMPLETE_SHARE = 0.95
# The time (s) a lane change has from the route's switch to the target lane until it is
# complete, the wait for a gap included. A time, not a distance, so that one limit serves
# slow and fast roads. In an easy scene no road user interacts with the ego: it has no gap to
# wait for, and less time.
DEFAULT_COMPLETE_WITHIN_S = 12.0
DEFAULT_COMPLETE_WITHIN_EASY_S = 10.0
# A standing vehicle blocks the start lane with at least this share of its box in it: a car
# parked tight against the lane's edge, which an avoidance goes around too, has little in it.
DEFAULT_BLOCKING_SHARE = 0.1
# The blocking vehicle stands still or nearly: below this median speed. Stricter than
# margin's avoided-object rule (``defaults.AVOIDED_OBJECT_STANDING_MPS``), so slow traffic
# queued at the lane's edge is not taken for the vehicle an avoidance goes around.
DEFAULT_STANDING_MPS = 0.5
# A pull-out that starts on no lanelet of a route segment that prefers a lane (a stop bay,
# the shoulder) is placed on the nearest such lanelet within this distance (m) of its box centre.
DEFAULT_OFF_ROUTE_REACH_M = 5.0

_TEXTS = {
    "not_in_target_lane": (
        "{share:.1%} of its box was in the target lane on its last row at {last:.1f} s"
        " (it needs at least {need:.0%})"
    ),
    "not_complete_in_time": (
        "it did not have {complete:.0%} of its box in the target lane within {within:.1f} s of the"
        " route's switch to it, reached at {switch:.1f} s ({completed})"
    ),
    "not_past_vehicle": (
        "it never got past the blocking vehicle {track} (its far end {point:.1f} m along the"
        " start lane; the rear bumper got to {furthest:.1f} m) before {last:.1f} s"
    ),
    "not_in_start_lane": (
        "past the blocking vehicle {track} at {reached:.1f} s, but never back in the start lane"
        " (at least {need:.0%} of its box) after it before {last:.1f} s"
    ),
    "not_left_stop": (
        "its rear bumper never got past where its front bumper was on the first row"
        " ({point:.1f} m along the target lane; it got to {furthest:.1f} m) before {last:.1f} s"
    ),
    "starts_off_preferred": "the ego's box centre is on no preferred lanelet of the route on the first row",
    "starts_off_route": (
        "the ego's box centre is on no lanelet of a route segment that prefers a lane{beyond}"
        " on the first row"
    ),
    "no_lane_change": "the route keeps its preferred lane: it asks for no lane change",
    "double_lane_change": "the lane the route asks for lies two lanes or more from the ego's lane",
    "not_a_lane_change": "the lane the route asks for is not beside the ego's lane",
    "starts_in_target": (
        "{share0:.0%} of the box is in the target lane on the first row: no lane change left"
    ),
    "no_blocking_vehicle": (
        "no standing vehicle in the start lane wholly ahead of the ego that ends before the lane does"
    ),
    "run_ended": (
        "the run ended at {executed:.1f} s, before the window's end at {window:.1f} s,"
        " without reaching its goal"
    ),
}


@dataclass(frozen=True, kw_only=True)
class LaneGoalConfig:
    """Settings of the lane goal (see the module notes).

    lane_share: avoidance and pull-out, in a lane with this share of the box in it, above 0
    and up to 1.
    Lane change: complete_share, the share of the box in the target lane that completes it,
    above 0 and up to 1; complete_within_s, the time it has for that from the
    route's switch to the target lane; complete_within_easy_s, the same in an easy scene
    (``MarginReference.every_road_user``).
    lane_tolerance_m: the lane is widened by this (margin's value, ``defaults``). Avoidance:
    blocking_share, a standing vehicle blocks the start lane with this share of its box in
    it, above 0 and up to 1; standing_mps, a vehicle whose median fitted speed over the
    window is below this stands (``DEFAULT_STANDING_MPS``); min_track_s, min_box_side_m,
    speed_half_window_s: as margin (road users seen for less are blips; box sides clamped;
    the speed fit's half window). off_route_reach_m: how far from the box centre a pull-out
    on no route lanelet looks for one (a lane change looks under its box centre only).
    device: a torch device name ("auto" by default: this process's GPU when CUDA is
    available, else the CPU), as margin's.
    """

    lane_share: float = DEFAULT_LANE_SHARE
    complete_share: float = DEFAULT_COMPLETE_SHARE
    complete_within_s: float = DEFAULT_COMPLETE_WITHIN_S
    complete_within_easy_s: float = DEFAULT_COMPLETE_WITHIN_EASY_S
    lane_tolerance_m: float = LANE_TOLERANCE_M
    blocking_share: float = DEFAULT_BLOCKING_SHARE
    standing_mps: float = DEFAULT_STANDING_MPS
    min_track_s: float = MIN_TRACK_S
    min_box_side_m: float = MIN_BOX_SIDE_M
    speed_half_window_s: float = SPEED_HALF_WINDOW_S
    off_route_reach_m: float = DEFAULT_OFF_ROUTE_REACH_M
    device: str = "auto"

    def __post_init__(self) -> None:
        for name in ("lane_tolerance_m", "min_track_s"):
            require_float(getattr(self, name), name, minimum=0.0)
        for name in (
            "lane_share",
            "complete_share",
            "complete_within_s",
            "complete_within_easy_s",
            "blocking_share",
            "standing_mps",
            "min_box_side_m",
            "speed_half_window_s",
            "off_route_reach_m",
        ):
            require_float(getattr(self, name), name, minimum=0.0, inclusive=False)
        for name in ("lane_share", "complete_share", "blocking_share"):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be at most 1")
        object.__setattr__(self, "device", str(resolve_device(self.device)))


@dataclass(frozen=True)
class BlockingVehicle:
    """The standing vehicle an avoidance gets past (``blocking_vehicle``)."""

    track_id: str
    far_m: float  # its far end, metres along the start lane ahead of the ego's first rear bumper
    candidates: int  # the standing vehicles in the start lane ahead (this is the nearest)


def _checked(inputs: EpisodeEvaluatorInput) -> tuple[Any, MarginReference]:
    """The executed Scene and its MarginReference, after the checks every episode needs."""
    scene = inputs.executed_scene
    if scene is None:
        raise ValueError("lane_goal needs the executed Scene")
    reference = inputs.references.get(MARGIN_REFERENCE_KEY)
    if not isinstance(reference, MarginReference):
        raise ValueError('lane_goal needs a MarginReference in references["margin"]')
    if not isinstance(scene.map, MapData):
        raise ValueError("lane_goal needs the map")
    if scene.routes is None or scene.routes[0] is None:
        raise ValueError("lane_goal needs the route on the first row")
    return scene, reference


def lanelets_under(layout: PathLaneLayout, centre: np.ndarray) -> tuple[Point, set[int]]:
    """The ego's box centre `(2,)` (Scene coordinates) as a point in the map's coordinates, and the lanelets under it."""
    point = Point(layout.native_points(centre[None])[0])
    return point, {layout.ids[int(k)] for k in layout.index.query(point, predicate="covered_by")}


def goal_lanes(scene: Any, under: set[int], *, lane_change: bool) -> RouteLanes:
    """The start lane and, for a lane change, the target lane of the route on the Scene's first row (``route_lanes``).

    under: the lanelets under the ego's box centre on the first row (``lanelets_under``).
    """
    return route_lanes(
        route_segments(scene.routes[0]),
        under,
        lane_successors(scene.map),
        lane_neighbors(scene.map),
        lane_change=lane_change,
    )


def pull_out_target(
    scene: Any, layout: PathLaneLayout, point: Point, under: set[int], reach_m: float
) -> RouteLanes:
    """A pull-out's target lane: the preferred lane of its route segment (``route_lanes.segment_lane``).

    The segment is the first that prefers a lane and holds a lanelet of `under` (the
    lanelets under the ego's box centre `point` on the first row, ``lanelets_under``); on
    none (a stop bay, the shoulder), the one holding the route lanelet nearest `point`
    within `reach_m`. No such lanelet: ``STARTS_OFF_ROUTE``. Unlike a lane change, the
    target may lie any number of lanes away, or not beside the start at all: a pull-out
    joins the route's lane, and its window comes from the recorded drive, which reached it.
    """
    segments = route_segments(scene.routes[0])
    found = located_lanelet(segments, under)
    if found is None:
        # One point against the few lanelets within reach, from PathLaneLayout's STR-tree
        # (built once per map), then the route's nearest. Shapely: a torch version would first
        # pack every lane of the map as edges (maps.lane_queries.lane_edges), for one point.
        on_route = {lane for lanes, lane_id in segments if lane_id is not None for lane in lanes}
        reach = layout.index.query(point, predicate="dwithin", distance=reach_m)
        near = {layout.ids[int(k)] for k in reach} & on_route
        nearest = min(
            near, key=lambda lane: (layout.polygons[lane].distance(point), lane), default=None
        )
        found = None if nearest is None else located_lanelet(segments, {nearest})
    if found is None:
        return RouteLanes(undecided=STARTS_OFF_ROUTE)
    return RouteLanes(target=segment_lane(segments, found[0], lane_successors(scene.map)))


def lane_polygon(layout: PathLaneLayout, lane_ids: Sequence[int], tolerance_m: float) -> Polygon:
    """The union of these lanelets, widened by tolerance_m, in the map's coordinates."""
    parts = [layout.polygons[lane] for lane in lane_ids if lane in layout.polygons]
    if not parts:
        raise ValueError(f"none of the route's lanelets {list(lane_ids)} is a lane of the map")
    return shapely.union_all(parts).buffer(tolerance_m)


def lane_path(scene: Any, lane_ids: Sequence[int], device: torch.device) -> torch.Tensor:
    """The centreline `(P, 2)` of the lane of these route lanelets, in Scene coordinates, float64 on `device`."""
    lines = [line for line in route_centerlines(scene.map, lane_ids) if len(line)]
    native = np.concatenate(lines)
    xy = project_points(native, map_to_frame(scene), has_elevation=scene.map.has_elevation)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0])
    return torch.as_tensor(xy[keep], dtype=torch.float64, device=device)


def rear_progress(poses: torch.Tensor, path: torch.Tensor, rear_bumper_m: float) -> torch.Tensor:
    """How far along `path` `(P, 2)` the rear bumper of an ego at poses `(T, 3)` is, per row (m).

    rear_bumper_m: the bumper's signed offset ahead of the pose (``EgoTensors.rear_bumper_m``).
    """
    return path_progress(poses[:, :2] + rear_bumper_m * yaw_to_cos_sin(poses[:, 2]), path)


def switch_row(centres: torch.Tensor, first_lanelet: torch.Tensor) -> int | None:
    """The run's first row past the start of the target lane, the route's switch; None when no row is.

    centres: the centre of the ego's box per row, `(T, 2)`. first_lanelet: the centreline
    `(P, 2)` of the lane's first lanelet only (``lane_path``): the rest of the lane may come
    back beside the start lane, nearer to the ego than the lane's start. Both in metres in
    Scene coordinates, on one device and of one dtype.
    """
    past = path_progress(centres, first_lanelet) > 0.0
    reached, first = torch.stack(
        (past.any().to(torch.int64), past.to(torch.int8).argmax())
    ).tolist()
    return first if reached else None


def blocking_vehicle(
    scene: Any,
    layout: PathLaneLayout,
    lane: Polygon,
    path: torch.Tensor,
    *,
    start_m: float,
    front_m: float,
    window: int,
    interval: float,
    config: LaneGoalConfig,
    ignored_track_ids: Sequence[str] = (),
) -> BlockingVehicle | None:
    """The vehicle standing in the start lane `lane` that an avoidance gets past (see the module notes), or None.

    path: the start lane's centreline `(P, 2)`, Scene coordinates; start_m and front_m: the
    ego's rear and front bumpers along it on the first row (far_m is measured from the
    rear one). Road users in ignored_track_ids are never it.
    """
    device = path.device
    road = scene_road_users(scene, min_side_m=config.min_box_side_m, device=device)
    rows = min(window, road.valid.shape[0])
    if not road.track_ids or rows < 1:
        return None
    valid = road.valid[:rows]
    half = max(1, round(config.speed_half_window_s / interval))
    speeds, fitted = fitted_speeds(road.xy, road.valid, half_window_rows=half, interval_s=interval)
    seen = valid & fitted[:rows]
    median = torch.where(seen, speeds[:rows], torch.full_like(speeds[:rows], float("nan")))
    median = median.nanmedian(dim=0).values
    long_enough = valid.sum(dim=0) >= round(config.min_track_s / interval)
    judged = torch.from_numpy(
        np.isin(np.asarray(road.track_ids, dtype=str), sorted(set(ignored_track_ids)), invert=True)
    ).to(device)
    standing = (road.types == int(TrackedObjectType.VEHICLE)) & (median < config.standing_mps)
    columns = torch.nonzero(standing & long_enough & judged & valid.any(dim=0)).flatten()
    if not len(columns):
        return None
    first = valid[:, columns].to(torch.int8).argmax(dim=0)  # each one's first row in the window
    corners = road.corners[first, columns]
    share = layout.share_inside(corners, lane)
    along = path_progress(corners.reshape(-1, 2), path).reshape(-1, 4)
    near, far = along.amin(dim=1), along.amax(dim=1)
    # path_progress holds a point past the path's end at its length: such a far end is unknown.
    chosen = (
        (share >= config.blocking_share) & (near > front_m) & (far < arc_lengths(path)[-1] - 1e-6)
    )
    nearest = torch.where(chosen, far, torch.full_like(far, float("inf"))).argmin()
    count, best, far_m = torch.stack(  # one copy to the host
        (chosen.sum().to(far.dtype), nearest.to(far.dtype), far[nearest])
    ).tolist()
    if not count:
        return None
    return BlockingVehicle(
        track_id=str(road.track_ids[int(columns[int(best)])]),
        far_m=far_m - start_m,
        candidates=int(count),
    )


def _route_changed(scene: Any, window: int) -> bool:
    """Whether a row inside the window holds a route other than the first row's."""
    first = route_segments(scene.routes[0])
    indices = np.asarray(scene.routes.indices)[:window]
    others = {int(index) for index in indices if index >= 0} - {int(indices[0])}
    return any(route_segments(scene.routes.rows[index]) != first for index in others)


def _kind_lanes(
    scene: Any, layout: PathLaneLayout, point: Point, under: set[int], kind: str, reach_m: float
) -> RouteLanes:
    """The start and target lanes of a `kind` run, from the lanelets `under` the ego's box centre `point`."""
    change = kind == "lane_change"
    if kind == "pull_out":
        return pull_out_target(scene, layout, point, under, reach_m)
    lanes = goal_lanes(scene, under, lane_change=change)
    if change and lanes.undecided == STARTS_OFF_PREFERRED:
        # the segment under the box centre only: a lane borrowed from beyond it may
        # be the start lane's own continuation, and a run that stays would pass
        lanes = segment_lane_change(
            route_segments(scene.routes[0]),
            under,
            lane_successors(scene.map),
            lane_neighbors(scene.map),
        )
    return lanes


class LaneGoalEvaluator(EpisodeEvaluator):
    """Offline lane-goal verdict of one executed closed-loop episode; see the module notes."""

    #: The manoeuvre and the window come from the margin reference.
    reference = True

    def __init__(self, config: LaneGoalConfig | None = None, **parameters: Any) -> None:
        if config is not None and parameters:
            raise ValueError("pass either a LaneGoalConfig or its parameters, not both")
        self.config = (
            from_settings(LaneGoalConfig, parameters, "lane_goal") if config is None else config
        )

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        return EpisodeEvaluatorRequirements(
            executed_scene=EpisodeSceneRequirements(
                fields=frozenset({"ego", "map", "annotations", "route"})
            ),
            reference_keys=frozenset({MARGIN_REFERENCE_KEY}),
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        config = self.config
        scene, reference = _checked(inputs)
        interval = scene_step_s(scene)
        device = torch.device(config.device)
        ego = scene_ego(scene, device)  # checks the poses and the box
        ticks = ego.poses.shape[0]
        recorded_rows = len(reference.recorded_poses)
        window = recorded_rows if reference.window_rows is None else reference.window_rows
        change = reference.kind == "lane_change"
        pull_out = reference.kind == "pull_out"
        needed_share = config.complete_share if change else config.lane_share
        within_s = (
            config.complete_within_easy_s if reference.every_road_user else config.complete_within_s
        )
        if not (change or pull_out or reference.kind == "avoidance"):
            raise ValueError(f"lane_goal has no rule for kind {reference.kind!r}")
        layout = PathLaneLayout(scene)
        point, under = lanelets_under(layout, ego.corners[0].mean(dim=0).cpu().numpy())
        lanes = _kind_lanes(scene, layout, point, under, reference.kind, config.off_route_reach_m)
        share = None
        blocking = None
        if lanes.undecided is not None:
            verdict = GoalVerdict(undecided=lanes.undecided)
        else:
            goal = lane_polygon(
                layout, lanes.target if change or pull_out else lanes.start, config.lane_tolerance_m
            )
            share = layout.share_inside(ego.corners, goal).cpu().numpy()
            if change:
                first_lanelet = lane_path(scene, lanes.target[:1], device)
                verdict = lane_change_goal(
                    share,
                    window=window,
                    switch_tick=switch_row(ego.corners.mean(dim=1), first_lanelet),
                    complete_share=config.complete_share,
                    deadline_rows=round(within_s / interval),
                )
            elif pull_out:
                path = lane_path(scene, lanes.target, device)
                along = rear_progress(ego.poses, path, ego.rear_bumper_m)
                stop_front_m = float(path_progress(ego.corners[0], path).amax())
                verdict = pull_out_goal(
                    share,
                    along.cpu().numpy(),
                    stop_front_m=stop_front_m,
                    window=window,
                    lane_share=config.lane_share,
                )
            else:
                path = lane_path(scene, lanes.start, device)
                along = rear_progress(ego.poses, path, ego.rear_bumper_m)
                start_m = float(along[0])
                front_m = float(path_progress(ego.corners[0], path).amax())
                progress = along - start_m
                blocking = blocking_vehicle(
                    scene,
                    layout,
                    goal,
                    path,
                    start_m=start_m,
                    front_m=front_m,
                    window=window,
                    interval=interval,
                    config=config,
                    ignored_track_ids=reference.ignored_track_ids,
                )
                if blocking is None:
                    # a run that ended before its window may just not have seen the vehicle yet
                    verdict = GoalVerdict(
                        undecided=RUN_ENDED if ticks < window else "no_blocking_vehicle",
                        end_share=float(share[:window][-1]),
                    )
                else:
                    verdict = avoidance_goal(
                        share,
                        progress.cpu().numpy(),
                        past_m=blocking.far_m,
                        window=window,
                        lane_share=config.lane_share,
                    )

        passed = verdict.passed
        code = verdict.failure or verdict.undecided
        last = min(window, ticks) - 1
        text = None
        if code is not None:
            switch, done = verdict.switch_tick, verdict.complete_tick
            text = _TEXTS[code].format(
                share=verdict.end_share,
                share0=None if share is None else float(share[0]),
                need=needed_share,
                complete=config.complete_share,
                within=within_s,
                switch=None if switch is None else switch * interval,
                completed="never inside the window"
                if done is None
                else f"only at {done * interval:.1f} s",
                last=last * interval,
                window=window * interval,
                executed=ticks * interval,
                point=verdict.past_m,
                furthest=verdict.max_progress_m,
                reached=None if verdict.progress_tick is None else verdict.progress_tick * interval,
                track=None if blocking is None else blocking.track_id,
                beyond=f", and none is within {config.off_route_reach_m:g} m," if pull_out else "",
            )
        metrics: dict[str, float | int | None] = {
            "success_rate_percent": None if passed is None else (100.0 if passed else 0.0),
            "goal_time_s": None if verdict.goal_tick is None else verdict.goal_tick * interval,
        }
        diagnostics = {
            "schema_version": 2,
            "config": asdict(config),
            "interval_s": interval,
            "kind": reference.kind,
            "every_road_user": reference.every_road_user,
            "window_rows": reference.window_rows,
            "executed_rows": ticks,
            "goal_lane": "target_lane" if change or pull_out else "start_lane",
            "start_lane": list(lanes.start),
            "target_lane": list(lanes.target),
            "route_changed": _route_changed(scene, window),
            "lane_runs": [] if share is None else lane_runs(share[:window] >= needed_share),
            "blocking": None if blocking is None else asdict(blocking),
            **asdict(verdict),
            "fail_reasons": [text] if verdict.failure else [],
            "undecided_reason": text if verdict.undecided else None,
        }
        return EvaluatorResult(
            metrics=metrics, events={}, passed=passed, diagnostics={LANE_GOAL_KEY: diagnostics}
        )

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Episodes with a verdict, passes, the pass rate (None without episodes), and every code counted."""
        _, summary = judged(results)
        failures = dict.fromkeys(FAILURES, 0)
        undecided = dict.fromkeys(UNDECIDED, 0)
        for result in results:
            diagnostics = result.diagnostics.get(LANE_GOAL_KEY, {})
            if diagnostics.get("failure") in failures:
                failures[diagnostics["failure"]] += 1
            if diagnostics.get("undecided") in undecided:
                undecided[diagnostics["undecided"]] += 1
        return {
            **summary,
            "failures": failures,
            "undecided": undecided,
        }
