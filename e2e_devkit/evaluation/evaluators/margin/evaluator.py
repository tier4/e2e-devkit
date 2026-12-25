"""MarginEvaluator: did the ego keep clear of the road users that count, in one executed closed-loop episode?

Inputs (``EpisodeEvaluatorInput``, offline sequence mode only):

- ``executed_scene``: the executed ``T4Scene``, as for ``yield_crossing``: rows on a
  uniform time grid, ego poses on every row with an ``EgoShape``, the replayed
  road users as box or cylinder annotations with track IDs, the map, and the
  global origins that register Scene and map.
- ``references["margin"]``: a ``MarginReference``: the manoeuvre,
  the recorded (human) drive's poses on the Scene's rows, the rows of the scene
  window, track IDs that are never judged, for avoidance only whether a
  trailing vehicle defines the scene, and whether the scene is easy (below).

The manoeuvre decides which road users count, and on which rows (its module:
``lane_change`` or ``avoidance``; a pull-out takes the lane change's, see
``MANOEUVRES``). In an easy scene (``MarginReference.every_road_user``: no road
user interacts with the ego) none is picked: every candidate road user counts as
a road user (``Role.ROAD_USER``) on every row, whatever the manoeuvre
(``every_road_user``). Every manoeuvre shares the rest:

- road users in ``ignored_track_ids``, and those seen on fewer than
  ``min_track_s`` worth of rows (a detection blip, as in ``yield_crossing``), are
  dropped first: no distance and no contact of theirs is judged, so not even a
  collision with one fails the episode;
- a road user is a candidate when its box comes within ``candidate_vehicle_m``
  (vehicles) or ``candidate_vru_m`` (pedestrians, bicycles) of the executed or
  the recorded ego inside the window;
- a distance counts on a row inside the window, while the ego moves at least
  ``standstill_mps``, while the road user's box touches a road lanelet
  (``lanes.MarginLaneLayout.on_road``; so one off the map never counts), and
  before the judging stops (below). A road user whose contact with the ego was
  not the ego's fault never counts;
- contacts are PDM scoring's NC rule for every road user kept, counted or not,
  until the run ends (``contacts.contact.episode_contacts``). Straddling lanes is
  not the ego's fault while it is within ``on_path_m`` of the recorded drive's
  path: the human drove there too;
- after a contact that is not the ego's fault, the judging stops at that contact's
  row when the road user then drives more than ``cut_depth_m`` into the ego within
  ``cut_window_s``: that many seconds of rows from the contact's row on, the
  contact's row included (the default 3.0 s: 30 rows at 0.1 s; at least one row,
  or the evaluator refuses the configuration). A replayed road user cannot react.
  Contacts are judged up to and including that row: a collision the ego causes at
  the same moment is still its own. Distances are judged only before it: from that
  row on, the ego is being hit.

Verdict (``passed``): no contact the ego is at fault for, up to and including the
row the judging stops at (the run's end without a cut), and the closest box-to-box
distance to every road user that counts, in each role it counts in (the smallest
``geometry.boxes.box_clearance`` to the executed ego on the rows where it counts
in that role, all before that row), is at least that role's line (``line_m``;
every line is 0 m for now, so only a collision fails).

Unlike ``behavior.lane_change`` and ``behavior.object_avoidance``, which score
one planned trajectory per frame (open loop), this judges a whole executed
episode. The ego and road users are read once into tensors on the ``device``
(``contacts.road_users``) and measured there; the map is read on the CPU
with shapely, once per episode. The default device is ``auto``: this process's GPU when
CUDA is available, else the CPU, with the same results.

Episode length: an executed Scene shorter than the scene window (a run that ended
early) is judged on the rows it has, not rejected: the window, the recorded boxes
that find the candidates and the recorded poses on which avoidance reads its roles
are cut to the executed rows; the on-path excuse and the start lane read the whole
recorded drive. The diagnostics record the requested ``window_rows`` (None: every
row), the ``executed_rows`` and the ``recorded_rows``: an episode is shortened
when ``executed_rows`` is below ``window_rows`` (below ``recorded_rows`` without a
window). Avoidance reads its roles on the window's rows only (the road users'
speeds and headings, and the recorded poses there), so what a road user does after
the window does not decide which line its distances inside it are held to, except
through the speed fit, which reads ``speed_half_window_s`` either side of a row.
An episode therefore has a complete run's roles once ``executed_rows`` reaches
``window_rows`` plus that half window (or ``recorded_rows``); a run that ended
before reads them on the rows it has, which can give a road user another role.
This departs on purpose from the evaluation foundation's "reject insufficient
coverage": a closed-loop run can end early, and a collision it caused before then
must still fail it; a consumer that needs complete episodes excludes the shortened
ones by these counts. An episode in which no road user counts passes unless a
collision the ego causes fails it.

Metrics: ``success_rate_percent`` (0/100), ``at_fault_collision_count``,
``margin_failure_count`` (the ``road_users`` records below their line),
``counted_road_user_count`` (the road users with a record) and ``min_distance_m``
(the smallest ``road_users`` distance; None when nothing counted). Events:
``at_fault_collision``. ``diagnostics["margin"]`` schema 2 holds the
configuration, ``interval_s``, the manoeuvre and the reference's
``trailing_vehicle`` and ``every_road_user``, the rows (``window_rows``,
``executed_rows``, ``recorded_rows``), whether the ego starts in a lane
(``start_lane``), the row the judging stops at, one record per counted road user
and role (``road_users``: the closest distance in that role, its row and the
role's line), every contact (its ``counted``: that road user has a ``road_users``
record) and the fail reasons, with rows of the Scene and Scene axes.

A road user can count in more than one role: in an avoidance, an oncoming vehicle
that stands on some of its rows is held to the avoided object's line there
(``avoidance``). It then has a record for each role it counts in, and each record
below its line is a margin failure (and a fail reason) of its own, while
``counted_road_user_count`` counts the road user once.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from t4scene import T4Scene
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import from_settings
from e2e_devkit.common.validation import (
    require_bool,
    require_choice,
    require_float,
    require_int,
    require_string_tuple,
)
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
    judged,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.contact import (
    REAR_HEADING_DEG,
    SPEED_HALF_WINDOW_S,
    EpisodeContacts,
    episode_contacts,
)
from e2e_devkit.evaluation.contacts.road_users import (
    EgoTensors,
    RoadUsers,
    scene_ego,
    scene_road_users,
)
from e2e_devkit.evaluation.defaults import (
    AVOIDED_OBJECT_STANDING_MPS,
    LANE_TOLERANCE_M,
    MIN_TRACK_S,
    ONCOMING_HEADING_DEG,
    ONCOMING_MIN_MPS,
    ONCOMING_RANGE_M,
    START_LANE_REACH_M,
)
from e2e_devkit.evaluation.route_progress import distance_to_path
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M, box_clearance, ego_shape_corners
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from .avoidance import avoidance
from .episode import Episode, Role, Rule
from .every_road_user import every_road_user
from .lane_change import lane_change
from .lanes import MarginLaneLayout

if TYPE_CHECKING:
    from shapely.geometry import Polygon

MARGIN_REFERENCE_KEY = "margin"
_TYPE_NAMES = {int(kind): kind.name.lower() for kind in TrackedObjectType}
_FAILURES = ("collision", "margin")


# 0 m for now: only collisions fail.
DEFAULT_LINES_M: dict[str, float] = {
    "road_user": 0.0,
    "avoided_object": 0.0,
    "oncoming": 0.0,
    "oncoming_vru": 0.0,
}


@dataclass(frozen=True, kw_only=True, eq=False)
class MarginConfig:
    """Thresholds of the margin verdict (see the module notes); the defaults define the metric.

    line_m: {role name: metres}, the smallest distance to a road user of that
    role (``Role``); every line is 0 m for now. standstill_mps: a distance counts only
    while the ego moves at least this fast (``data.standstill``). candidate_vehicle_m, candidate_vru_m: how
    close a vehicle, or a pedestrian or bicycle, comes to an ego to be a
    candidate. on_path_m: within this of the recorded path, straddling lanes is
    not the ego's fault. cut_depth_m, cut_window_s: the judging stops at a
    contact that is not the ego's fault when the road user drives more than this
    deep into the ego within this time (in rows from the contact's row on, at least
    one row of the Scene). start_lane_reach_m: the lane the ego starts in follows
    its lanelets as far as they lie within this of the recorded drive
    (``contacts.lane_layout.PathLaneLayout.start_lanes``); a corner up to lane_tolerance_m
    outside it still counts as inside (also for ``same_way``).
    standing_mps: a vehicle whose median speed on the window's rows is below it
    stands (an avoided object), and an oncoming vehicle is held to the avoided
    object's line on those of its oncoming rows on which its speed is below this.
    oncoming_heading_deg: avoidance; a moving road user heading more than this off the
    recorded ego, while within oncoming_range_m of it, is oncoming.
    oncoming_min_mps: avoidance; an oncoming pedestrian or bicycle moves at least
    this fast (90th percentile of its speed). min_track_s, rear_heading_deg,
    speed_half_window_s, min_box_side_m: as ``YieldCrossingConfig`` (defaults from
    ``contacts.contact`` and ``defaults``).
    device: a torch device name ("auto" by default: this process's GPU when CUDA is available, else the CPU).
    """

    line_m: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_LINES_M))
    standstill_mps: float = STANDSTILL_MPS
    standing_mps: float = AVOIDED_OBJECT_STANDING_MPS
    candidate_vehicle_m: float = 15.0
    candidate_vru_m: float = 5.0
    on_path_m: float = 0.5
    cut_depth_m: float = 0.5
    cut_window_s: float = 3.0
    start_lane_reach_m: float = START_LANE_REACH_M
    lane_tolerance_m: float = LANE_TOLERANCE_M
    oncoming_heading_deg: float = ONCOMING_HEADING_DEG
    oncoming_range_m: float = ONCOMING_RANGE_M
    oncoming_min_mps: float = ONCOMING_MIN_MPS
    min_track_s: float = MIN_TRACK_S
    rear_heading_deg: float = REAR_HEADING_DEG
    speed_half_window_s: float = SPEED_HALF_WINDOW_S
    min_box_side_m: float = MIN_BOX_SIDE_M
    device: str = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.line_m, Mapping):
            raise ValueError("line_m must map role names to metres")
        roles = {role.name.lower() for role in Role} - {"not_counted"}
        lines = {}
        for name, value in self.line_m.items():
            role = require_choice(name, "line_m role", roles)
            lines[role] = require_float(value, f"line_m[{role}]", minimum=0.0)
        object.__setattr__(self, "line_m", {**DEFAULT_LINES_M, **lines})
        for name in (
            "standstill_mps",
            "standing_mps",
            "candidate_vehicle_m",
            "candidate_vru_m",
            "on_path_m",
            "cut_depth_m",
            "start_lane_reach_m",
            "lane_tolerance_m",
            "oncoming_range_m",
            "oncoming_min_mps",
            "min_track_s",
        ):
            require_float(getattr(self, name), name, minimum=0.0)
        for name in ("cut_window_s", "speed_half_window_s", "min_box_side_m"):
            require_float(getattr(self, name), name, minimum=0.0, inclusive=False)
        for name in ("rear_heading_deg", "oncoming_heading_deg"):
            if require_float(getattr(self, name), name, minimum=0.0) > 180.0:
                raise ValueError(f"{name} must be at most 180")
        object.__setattr__(self, "device", str(resolve_device(self.device)))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MarginConfig) and asdict(self) == asdict(other)

    def __hash__(self) -> int:
        # line_m is a plain dict, which the generated hash cannot take.
        values = asdict(self)
        lines = values.pop("line_m")
        return hash((tuple(sorted(lines.items())), tuple(values.items())))


@dataclass(frozen=True, kw_only=True, eq=False)
class MarginReference:
    """Per-episode evidence a runner supplies as ``references["margin"]``.

    kind: the manoeuvre (``MANOEUVRES``). recorded_poses: `[R, 3]` x, y and yaw
    of the recorded (human) drive's pose reference on the executed Scene's rows
    from the first, in Scene axes, R >= 2. window_rows: the rows of the scene
    window from the first, at most R (default: every row); distances count only there,
    collisions until the run ends. ignored_track_ids: road users that are never
    judged, neither their distances nor their contacts, e.g. known tracking errors.
    trailing_vehicle: avoidance only (another manoeuvre refuses it): a scene with a
    trailing vehicle (the scene's type), in which every other road user counts as in a
    lane change. every_road_user: an easy scene, in which no road user interacts with
    the ego: every candidate road user counts as a road user on every row, instead of
    the manoeuvre's roles (``every_road_user``). It refuses trailing_vehicle: a trailing
    vehicle interacts with the ego. A runner sets it for the easy scenes
    (``evaluation.closed_loop.margin.RecordedMarginEpisode``'s ``every_road_user``).
    ``lane_goal`` reads it too: a lane change of an easy scene has less time.
    """

    kind: str
    recorded_poses: npt.NDArray[np.float64]
    window_rows: int | None = None
    ignored_track_ids: tuple[str, ...] = ()
    trailing_vehicle: bool = False
    every_road_user: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", require_choice(self.kind, "kind", MANOEUVRES))
        poses = np.array(self.recorded_poses, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 2 or not np.isfinite(poses).all():
            raise ValueError("recorded_poses must be finite [R,3] poses with R >= 2")
        poses.setflags(write=False)
        object.__setattr__(self, "recorded_poses", poses)
        if self.window_rows is not None and (
            require_int(self.window_rows, "window_rows", minimum=1) > len(poses)
        ):
            raise ValueError("window_rows exceeds the recorded poses")
        object.__setattr__(
            self,
            "ignored_track_ids",
            require_string_tuple(self.ignored_track_ids, "ignored_track_ids"),
        )
        if require_bool(self.trailing_vehicle, "trailing_vehicle") and self.kind != "avoidance":
            raise ValueError("trailing_vehicle applies to avoidance only")
        if require_bool(self.every_road_user, "every_road_user") and self.trailing_vehicle:
            raise ValueError(
                "every_road_user and trailing_vehicle exclude each other: "
                "a trailing vehicle interacts with the ego"
            )


# Each manoeuvre's rule: the role `(T, A)` (``Role`` codes) in which each road user's distance
# counts on each row; ``Role.NOT_COUNTED`` where it does not.
MANOEUVRES: Mapping[str, Rule] = {
    "lane_change": lane_change,
    "avoidance": avoidance,
    # A pull-out is judged by the lane change's rule, with the lane the ego starts in as its
    # stop lane; the kind labels the result. From a stop lane, distances count only while the
    # ego is not wholly inside it; from the kerb (no lane holds the ego), on every row.
    # Like every manoeuvre's, they count only while the ego moves (``standstill_mps``): not while
    # it waits at its stop, and a later stop (in traffic, or one slow row) drops only its own
    # rows, never the pull-out before it. A run that drives up to its stop before pulling out
    # counts that approach where it is out of its start lane: from the kerb, all of it.
    "pull_out": lane_change,
}
# The manoeuvres whose rule reads ``Episode.same_way``, a per-row map query: it is measured
# only for them (None for the others, and in an easy scene, whose rule does not read it).
MEASURES_SAME_WAY: frozenset[str] = frozenset({"avoidance"})


def _gaps(ego: torch.Tensor, road: RoadUsers) -> torch.Tensor:
    """`(T, A)` box-to-box distance to the ego's boxes `(T, 4, 2)` where a road user is seen, +inf elsewhere."""
    rows = ego.shape[0]
    valid = road.valid[:rows]
    gaps = torch.full(valid.shape, math.inf, dtype=ego.dtype, device=ego.device)
    ticks, columns = torch.nonzero(valid, as_tuple=True)
    gaps[ticks, columns] = box_clearance(ego[ticks], road.corners[ticks, columns])
    return gaps


def _closest(masks: torch.Tensor, gaps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The smallest gap `(L, A)` on the rows of masks `(L, T, A)`, and its first row (-1 without one).

    masks lie within the rows where gaps `(T, A)` holds a distance (``_gaps``).
    """
    closest, tick = torch.where(masks, gaps[None], math.inf).min(dim=1)
    return closest, torch.where(torch.isfinite(closest), tick, -1)


def _on_road(layout: MarginLaneLayout, road: RoadUsers) -> torch.Tensor:
    """`(T, A)`: the road user's box touches a road lanelet on that row."""
    on = torch.zeros_like(road.valid)
    rows, columns = torch.nonzero(road.valid, as_tuple=True)
    if len(rows):
        touching = layout.on_road(road.corners[rows, columns].cpu().numpy())
        on[rows, columns] = torch.from_numpy(touching).to(on.device)
    return on


def _cut(
    contacts: EpisodeContacts, gaps: torch.Tensor, depth_m: float, cut_rows: int
) -> int | None:
    """The first row of a not-at-fault contact after which the road user drives deeper than depth_m.

    The depth is read on the cut_rows rows from the contact's row on, that row included.
    """
    not_at_fault = contacts.contact & ~contacts.at_fault
    if not bool(not_at_fault.any()):
        return None
    rows = torch.arange(gaps.shape[0], device=gaps.device)[:, None]
    start = contacts.tick[None]
    after = (rows >= start) & (rows < start + cut_rows) & not_at_fault[None]
    depth = (-torch.where(after, gaps, math.inf)).amax(dim=0)
    deep = not_at_fault & (depth > depth_m)
    return int(contacts.tick[deep].min()) if bool(deep.any()) else None


def _on_path(
    ego: EgoTensors, recorded_poses: np.ndarray, on_path_m: float, device: torch.device
) -> torch.Tensor:
    """`(T,)`: the ego is within on_path_m of the recorded drive's path on that row."""
    recorded_xy = torch.tensor(recorded_poses[:, :2], dtype=torch.float64, device=device)
    if bool((recorded_xy == recorded_xy[0]).all()):  # the recorded drive stood still
        from_path = torch.linalg.vector_norm(ego.poses[:, :2] - recorded_xy[0], dim=-1)
    else:
        from_path = distance_to_path(ego.poses[:, :2], recorded_xy)
    return from_path <= on_path_m


def _candidates(
    road: RoadUsers,
    gaps: torch.Tensor,
    recorded: torch.Tensor,
    in_window: torch.Tensor,
    config: MarginConfig,
    device: torch.device,
) -> torch.Tensor:
    """`(A,)`: the road users within their candidate reach of the executed or recorded ego on a window row."""
    reach = torch.where(
        road.types == int(TrackedObjectType.VEHICLE),
        torch.tensor(config.candidate_vehicle_m, dtype=gaps.dtype, device=device),
        torch.tensor(config.candidate_vru_m, dtype=gaps.dtype, device=device),
    )
    recorded_gaps = _gaps(recorded, road)
    near_executed = torch.where(in_window[:, None], gaps, math.inf).amin(dim=0)
    near_recorded = torch.where(in_window[: len(recorded), None], recorded_gaps, math.inf).amin(
        dim=0
    )
    return torch.minimum(near_executed, near_recorded) <= reach


def _road_user_records(
    distance: torch.Tensor,
    tick: torch.Tensor,
    lined: list[Role],
    road: RoadUsers,
    kinds: list[str],
    config: MarginConfig,
) -> list[dict[str, Any]]:
    """One record per road user and role whose distance was judged, in tick order."""
    records: list[dict[str, Any]] = []
    for index, column in torch.nonzero(torch.isfinite(distance)).tolist():
        line = config.line_m[lined[index].name.lower()]
        value = float(distance[index, column])
        records.append(
            {
                "track_id": road.track_ids[column],
                "type": kinds[column],
                "role": lined[index].name.lower(),
                "distance_m": value,
                "tick": int(tick[index, column]),
                "line_m": line,
                "passed": value >= line,
            }
        )
    records.sort(key=lambda record: (record["tick"], record["track_id"], record["role"]))
    return records


def _contact_records(
    contacts: EpisodeContacts,
    road: RoadUsers,
    kinds: list[str],
    distance: torch.Tensor,
    judged_until: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The record of every contact in tick order, and those that are judged at-fault collisions."""
    # A road user counted when some distance of it was judged: it has a record above.
    judged_distance = torch.isfinite(distance).any(dim=0)
    contact_records = []
    collisions = []
    for column in torch.nonzero(contacts.contact).flatten().tolist():
        at_fault = bool(contacts.at_fault[column])
        row = int(contacts.tick[column])
        judged = row <= judged_until if at_fault else True
        contact_records.append(
            {
                "track_id": road.track_ids[column],
                "type": kinds[column],
                "counted": bool(judged_distance[column]),
                "tick": row,
                "kind": contacts.text(column),
                "at_fault": at_fault,
                "judged": judged,
            }
        )
        if at_fault and judged:
            collisions.append(contact_records[-1])
    contact_records.sort(key=lambda record: (record["tick"], record["track_id"]))
    return contact_records, collisions


def _fail_reasons(
    collisions: list[dict[str, Any]], records: list[dict[str, Any]], interval: float
) -> list[str]:
    """The collisions, then the distances below their line, as sentences."""
    reasons = [
        f"collision with {record['track_id']} ({record['type']}) at"
        f" {record['tick'] * interval:.1f} s: the ego's fault ({record['kind']})"
        for record in sorted(collisions, key=lambda r: (r["tick"], r["track_id"]))
    ]
    reasons += [
        f"distance {record['distance_m']:.2f} m < {record['line_m']:.2f} m to"
        f" {record['track_id']} ({record['type']}, {record['role']})"
        f" at {record['tick'] * interval:.1f} s"
        for record in records
        if not record["passed"]
    ]
    return reasons


def _checked(inputs: EpisodeEvaluatorInput) -> tuple[T4Scene, MarginReference]:
    """The executed Scene and the margin reference of the input, refusing a missing one or a Scene without a map."""
    scene = inputs.executed_scene
    if scene is None:
        raise ValueError("margin needs the executed Scene")
    reference = inputs.references.get(MARGIN_REFERENCE_KEY)
    if not isinstance(reference, MarginReference):
        raise ValueError('margin needs a MarginReference in references["margin"]')
    if not isinstance(scene.map, MapData):
        raise ValueError("margin needs the map")
    return scene, reference


def _out_of_lane(
    layout: MarginLaneLayout,
    ego: EgoTensors,
    recorded_poses: np.ndarray,
    config: MarginConfig,
    device: torch.device,
) -> tuple[Polygon | None, torch.Tensor]:
    """The start lane of the recorded path (None without one) and `(T,)`: the ego's box is not inside it on that row."""
    (lane,) = layout.start_lanes(
        ego.corners[:1].cpu().numpy(),
        recorded_poses[:, :2],
        reach_m=config.start_lane_reach_m,
        tolerance_m=config.lane_tolerance_m,
    )
    out_of_lane = torch.ones(ego.corners.shape[0], dtype=torch.bool, device=device)
    if lane is not None:
        out_of_lane = ~layout.inside(ego.corners, [lane])[0]
    return lane, out_of_lane


def _same_way(
    layout: MarginLaneLayout, ego: EgoTensors, tolerance_m: float, device: torch.device
) -> torch.Tensor:
    """The lane-direction test of the ego's boxes and headings on the map, on `device`."""
    return torch.from_numpy(
        layout.same_way(
            ego.corners.cpu().numpy(), ego.poses[:, 2].cpu().numpy(), tolerance_m=tolerance_m
        )
    ).to(device)


class MarginEvaluator(EpisodeEvaluator):
    """Offline margin verdict of one executed closed-loop episode; see the module notes."""

    #: Roles and lane straddling are read on the recorded drive's poses.
    reference = True

    def __init__(self, config: MarginConfig | None = None, **parameters: Any) -> None:
        if config is not None and parameters:
            raise ValueError("pass either a MarginConfig or its parameters, not both")
        self.config = (
            from_settings(MarginConfig, parameters, "margin") if config is None else config
        )

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        return EpisodeEvaluatorRequirements(
            executed_scene=EpisodeSceneRequirements(
                fields=frozenset({"ego", "annotations", "map"})
            ),
            reference_keys=frozenset({MARGIN_REFERENCE_KEY}),
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        config = self.config
        scene, reference = _checked(inputs)
        device = torch.device(config.device)
        interval = scene_step_s(scene)
        cut_rows = round(config.cut_window_s / interval)
        if cut_rows < 1:
            raise ValueError("cut_window_s must cover at least one Scene row")
        ego = scene_ego(scene, device)
        ticks = ego.corners.shape[0]
        window = ticks if reference.window_rows is None else min(reference.window_rows, ticks)
        everyone = scene_road_users(scene, min_side_m=config.min_box_side_m, device=device)
        road = everyone.counted(reference.ignored_track_ids, round(config.min_track_s / interval))
        kinds = [_TYPE_NAMES[value] for value in road.types.tolist()]

        # Contacts until the run ends; straddling lanes on the recorded path is the human's way too.
        on_path = _on_path(ego, reference.recorded_poses, config.on_path_m, device)
        layout = MarginLaneLayout(scene)
        contacts = episode_contacts(
            scene,
            ego,
            road,
            interval_s=interval,
            speed_half_window_s=config.speed_half_window_s,
            rear_heading_deg=config.rear_heading_deg,
            excused=on_path,
            layout=layout,
        )
        gaps = _gaps(ego.corners, road)
        cut = _cut(contacts, gaps, config.cut_depth_m, cut_rows)
        judged_until = ticks if cut is None else cut

        # Who can count, and when.
        compared_rows = min(len(reference.recorded_poses), ticks)
        recorded_poses = torch.tensor(
            reference.recorded_poses[:compared_rows], dtype=torch.float64, device=device
        )
        recorded = ego_shape_corners(recorded_poses, None if scene.ego is None else scene.ego.shape)
        lane, out_of_lane = _out_of_lane(layout, ego, reference.recorded_poses, config, device)
        rule = every_road_user if reference.every_road_user else MANOEUVRES[reference.kind]
        same_way = None
        if reference.kind in MEASURES_SAME_WAY and not reference.every_road_user:
            same_way = _same_way(layout, ego, config.lane_tolerance_m, device)
        on_road = _on_road(layout, road)
        in_window = torch.arange(ticks, device=device) < window
        candidate = _candidates(road, gaps, recorded, in_window, config, device)
        episode = Episode(
            candidate=candidate,
            out_of_lane=out_of_lane,
            in_window=in_window,
            road=road,
            speeds=torch.where(contacts.fitted, contacts.speeds, math.nan),
            recorded_poses=recorded_poses,
            same_way=same_way,
            trailing_vehicle=reference.trailing_vehicle,
            standing_mps=config.standing_mps,
            oncoming_heading_deg=config.oncoming_heading_deg,
            oncoming_range_m=config.oncoming_range_m,
            oncoming_min_mps=config.oncoming_min_mps,
        )
        roles = rule(episode)
        moving = ego.speeds >= config.standstill_mps
        before_cut = torch.arange(ticks, device=device) < judged_until
        not_at_fault = contacts.contact & ~contacts.at_fault
        counts = (
            road.valid & on_road & (in_window & moving & before_cut)[:, None] & ~not_at_fault[None]
        )
        # One batch row per role with a line: where each road user counts in that role.
        lined = [role for role in Role if role.name.lower() in config.line_m]
        masks = torch.stack([counts & (roles == role) for role in lined])
        # The closest distance is the smallest gap on the rows where it counts (within road.valid).
        closest, tick = _closest(masks, gaps)
        # An overlap reads 0 m: a collision is judged by the contact rule, not by the line.
        distance = closest.clamp(min=0.0)

        # Results.
        records = _road_user_records(distance, tick, lined, road, kinds, config)
        contact_records, collisions = _contact_records(
            contacts, road, kinds, distance, judged_until
        )
        reasons = _fail_reasons(collisions, records, interval)
        passed = not reasons
        metrics: dict[str, float | int | None] = {
            "success_rate_percent": 100.0 if passed else 0.0,
            "at_fault_collision_count": len(collisions),
            "margin_failure_count": sum(not record["passed"] for record in records),
            "counted_road_user_count": len({record["track_id"] for record in records}),
            "min_distance_m": min((r["distance_m"] for r in records), default=None),
        }
        diagnostics = {
            "schema_version": 2,
            "config": {**asdict(config), "line_m": dict(config.line_m)},
            "interval_s": interval,
            "kind": reference.kind,
            "trailing_vehicle": reference.trailing_vehicle,
            "every_road_user": reference.every_road_user,
            "window_rows": reference.window_rows,
            "executed_rows": ticks,
            "recorded_rows": len(reference.recorded_poses),
            "start_lane": lane is not None,
            "judged_until_tick": cut,
            "road_users": records,
            "contacts": contact_records,
            "fail_reasons": reasons,
        }
        return EvaluatorResult(
            metrics=metrics,
            events={"at_fault_collision": bool(collisions)},
            passed=passed,
            diagnostics={MARGIN_REFERENCE_KEY: diagnostics},
        )

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Episodes with a verdict, passes, the pass rate (None without episodes) and failures.

        failures counts episodes by reason; an episode can fail for several.
        """
        episodes, summary = judged(results)
        failures = dict.fromkeys(_FAILURES, 0)
        for result in episodes:
            failures["collision"] += bool(result.events.get("at_fault_collision"))
            failures["margin"] += bool(result.metrics.get("margin_failure_count"))
        return {
            **summary,
            "failures": failures,
        }
