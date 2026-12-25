"""YieldCrossingEvaluator: did the ego yield in one executed closed-loop episode?

Inputs (``EpisodeEvaluatorInput``, offline sequence mode only):

- ``executed_scene``: the executed ``T4Scene``. Its rows are ticks on a uniform
  time grid (``data.scene_times.scene_step_ns``). It needs ego poses on
  every row and an ``EgoShape`` (the pose is the reference that
  ``geometry.boxes.ego_shape_corners`` uses), the replayed road users as box or
  cylinder annotations with track IDs and categories, the map, and the global
  origins that register Scene and map.
- ``references["yield_crossing"]``: a ``YieldCrossingReference``:
  the episode's target track IDs, the recorded (human) ego path, track IDs
  that never count. Track IDs already name the preprocessed Scene objects.

Road users are the annotation categories of ``object_kinds.ROAD_USER_TYPES``
(pedestrians, bicycles, and vehicles: cars, trucks, buses, motorcycles,
trailers), identified by the public Scene track IDs; rows without
an ID and other categories are not road users. A road user observed on fewer than
``min_track_s`` worth of ticks is a detection blip: never judged, never a
collision.

The ego and road users are read once into tensors on the ``device``
(``contacts.road_users``) and measured there, as ``proposal_score.kernels`` does: every road
user's first contact and its fault in one ``contacts.collisions.first_contacts_torch``
call (PDM scoring's NC rule, with the inputs of ``contacts.contact``), every
target's crossing in one ``contacts.conflict.measure_crossings`` call and its
verdict in one ``verdict.judge_crossings`` call. The default device is ``auto``: this
process's GPU when CUDA is available, else the CPU, with the same verdicts.

Verdict (``passed``), all of:

- every target that crossed the ego's path: when it went first, its PET reaches
  the line of its type; when the ego went first, the entry gap reaches the
  entry-gap line (no verdict while the ego was nearly stopped). See
  ``verdict.judge_crossings``;
- no contact the ego is at fault for, with any road user, target or not (see
  ``contacts.contact``);
- the ego stays within ``route_deviation_m`` of the recorded path while that
  path still runs alongside it (up to ``route_end_margin_m`` before its end).

Being slower than the human, or stopping for good, does not fail.

Metrics: ``success_rate_percent`` (0/100), ``at_fault_collision_count``,
``pet_failure_count``, ``entry_gap_failure_count``, ``judged_target_count``,
``min_pet_s`` and ``min_entry_gap_s`` (None when nothing was judged) and
``max_route_deviation_m``. Events: ``at_fault_collision`` and ``left_route``.
``diagnostics["yield_crossing"]`` schema 1 holds the configuration,
``interval_s``, one record per target, every contact and the route check, with
ticks on the Scene's rows and coordinates in Scene axes. ``aggregate`` counts
episodes, passes and failures by reason; empty input gives zero episodes and a
None rate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from t4scene import T4Scene
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import from_settings
from e2e_devkit.common.validation import (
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
from e2e_devkit.evaluation.contacts.conflict import (
    CrossingGrid,
    CrossingOrder,
    Crossings,
    measure_crossings,
)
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
from e2e_devkit.evaluation.defaults import MIN_TRACK_S
from e2e_devkit.evaluation.route_progress import route_check
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from .verdict import (
    DEFAULT_PET_LINES_S,
    UNJUDGED_TEXT,
    CrossingVerdicts,
    Measure,
    Unjudged,
    YieldLines,
    judge_crossings,
    tracked_object_type,
)

YIELD_CROSSING_REFERENCE_KEY = "yield_crossing"
_FAILURES = ("pet", "entry_gap", "collision", "route")
_TYPE_NAMES = {int(kind): kind.name.lower() for kind in TrackedObjectType}


@dataclass(frozen=True, kw_only=True)
class YieldCrossingConfig:
    """Thresholds of the yielding verdict; the defaults define the metric.

    pet_line_s ({type name: seconds}), entry_gap_line_s, standstill_mps: see
    ``verdict.YieldLines``; like its ``pet_s``, pet_line_s is stored as a plain dict,
    to be read only. cell_m, sample_m, crossing_angle_deg, min_crossing_cells: see
    ``contacts.conflict.CrossingGrid``; their defaults are read from those classes.
    route_deviation_m: farthest the ego may be from the recorded path;
    route_end_margin_m: the check ends this far before the path's end.
    min_track_s: shortest observation of a road user that counts.
    rear_heading_deg: the from-behind exception (``contacts.contact.from_behind``).
    speed_half_window_s: half window of the road-user speed fit.
    min_box_side_m: smallest side of a road-user box. device: a torch
    device name ("auto" by default: this process's GPU when CUDA is available, else the CPU).
    """

    pet_line_s: Mapping[str, float] = field(
        default_factory=lambda: {
            kind.name.lower(): line for kind, line in DEFAULT_PET_LINES_S.items()
        }
    )
    entry_gap_line_s: float = YieldLines.entry_gap_s
    standstill_mps: float = STANDSTILL_MPS
    cell_m: float = CrossingGrid.cell_m
    sample_m: float = CrossingGrid.sample_m
    crossing_angle_deg: float = CrossingGrid.crossing_angle_deg
    min_crossing_cells: int = CrossingGrid.min_cells
    route_deviation_m: float = 5.0
    route_end_margin_m: float = 2.0
    min_track_s: float = MIN_TRACK_S
    rear_heading_deg: float = REAR_HEADING_DEG
    speed_half_window_s: float = SPEED_HALF_WINDOW_S
    min_box_side_m: float = MIN_BOX_SIDE_M
    device: str = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.pet_line_s, Mapping):
            raise ValueError("pet_line_s must map road-user type names to seconds")
        lines = self.lines.pet_s
        object.__setattr__(
            self, "pet_line_s", {kind.name.lower(): line for kind, line in lines.items()}
        )
        _ = self.grid  # Validates the crossing parameters.
        for name in ("route_deviation_m", "route_end_margin_m", "min_track_s"):
            require_float(getattr(self, name), name, minimum=0.0)
        for name in ("speed_half_window_s", "min_box_side_m"):
            require_float(getattr(self, name), name, minimum=0.0, inclusive=False)
        rear = require_float(self.rear_heading_deg, "rear_heading_deg", minimum=0.0)
        if rear > 180.0:
            raise ValueError("rear_heading_deg must be at most 180")
        object.__setattr__(self, "device", str(resolve_device(self.device)))

    def __hash__(self) -> int:
        # pet_line_s is a plain dict, which the generated hash cannot take.
        values = asdict(self)
        lines = values.pop("pet_line_s")
        return hash((tuple(sorted(lines.items())), tuple(values.items())))

    @property
    def lines(self) -> YieldLines:
        return YieldLines(
            pet_s={tracked_object_type(name): line for name, line in self.pet_line_s.items()},
            entry_gap_s=self.entry_gap_line_s,
            standstill_mps=self.standstill_mps,
        )

    @property
    def grid(self) -> CrossingGrid:
        return CrossingGrid(
            cell_m=self.cell_m,
            sample_m=self.sample_m,
            crossing_angle_deg=self.crossing_angle_deg,
            min_cells=self.min_crossing_cells,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class YieldCrossingReference:
    """Per-episode evidence a runner supplies as ``references["yield_crossing"]``.

    target_track_ids: the road users judged on PET or entry gap.
    recorded_path_xy: `[R, 2]` the recorded (human) ego positions in the
    executed Scene's coordinates, in driving order, R >= 2.
    ignored_track_ids: road users that never count, e.g. known tracking errors.
    Broken tracks are joined in the data layer before this reference is built.
    """

    target_track_ids: tuple[str, ...]
    recorded_path_xy: npt.NDArray[np.float64]
    ignored_track_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "target_track_ids",
            require_string_tuple(self.target_track_ids, "target_track_ids"),
        )
        object.__setattr__(
            self,
            "ignored_track_ids",
            require_string_tuple(self.ignored_track_ids, "ignored_track_ids"),
        )
        path = np.array(self.recorded_path_xy, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError("recorded_path_xy must be a finite [R,2] path with R >= 2")
        path.setflags(write=False)
        object.__setattr__(self, "recorded_path_xy", path)


def _target_record(crossings: Crossings, verdicts: CrossingVerdicts, column: int) -> dict[str, Any]:
    """One measured target's diagnostics: its crossing (ticks) and verdict (seconds)."""
    order = CrossingOrder(int(crossings.order[0, column]))
    ordered = order in (CrossingOrder.ROAD_USER_FIRST, CrossingOrder.EGO_FIRST)
    measure = Measure(int(verdicts.measure[0, column]))
    unjudged = Unjudged(int(verdicts.unjudged[0, column]))
    pet_ticks = int(crossings.pet_ticks[0, column])

    def ticks(values: torch.Tensor) -> tuple[int, int] | None:
        first, last = (int(value) for value in values[0, column].tolist())
        return (first, last) if ordered else None

    return {
        "order": order.name.lower(),
        "exit_tick": int(crossings.exit_tick[0, column]) if ordered else None,
        "entry_tick": int(crossings.entry_tick[0, column]) if ordered else None,
        "ego_zone_ticks": ticks(crossings.ego_zone_ticks),
        "road_user_zone_ticks": ticks(crossings.road_user_zone_ticks),
        "pet_ticks": pet_ticks if ordered else None,
        "pet_cell_xy": tuple(crossings.pet_cell_xy[0, column].tolist()) if ordered else None,
        "measure": None if measure == Measure.NONE else measure.name.lower(),
        "value_s": None if measure == Measure.NONE else float(verdicts.value_s[0, column]),
        "line_s": None if measure == Measure.NONE else float(verdicts.line_s[0, column]),
        "passed": bool(verdicts.passed[0, column]) if bool(verdicts.judged[0, column]) else None,
        "unjudged": None if unjudged == Unjudged.JUDGED else UNJUDGED_TEXT[unjudged],
    }


def _checked(inputs: EpisodeEvaluatorInput) -> tuple[T4Scene, YieldCrossingReference]:
    """The executed Scene and the yield-crossing reference of the input, refusing a missing one or a Scene without a map."""
    scene = inputs.executed_scene
    if scene is None:
        raise ValueError("yield_crossing needs the executed Scene")
    reference = inputs.references.get(YIELD_CROSSING_REFERENCE_KEY)
    if not isinstance(reference, YieldCrossingReference):
        raise ValueError(
            'yield_crossing needs a YieldCrossingReference in references["yield_crossing"]'
        )
    if not isinstance(scene.map, MapData):
        raise ValueError("yield_crossing needs the map for side contacts")
    return scene, reference


def _first_contacts(first: EpisodeContacts, road: RoadUsers) -> dict[str, tuple[int, str, bool]]:
    """Each road user's first contact: its tick, text and whether the ego is at fault."""
    return {
        track_id: (int(first.tick[column]), first.text(column), bool(first.at_fault[column]))
        for column, track_id in enumerate(road.track_ids)
        if bool(first.contact[column])
    }


def _measure_targets(
    targets: list[dict[str, Any]],
    measured: list[tuple[int, str]],
    everyone: RoadUsers,
    ego: EgoTensors,
    interval: float,
    config: YieldCrossingConfig,
) -> None:
    """Measure and judge the `measured` targets (record index, track ID) in one call each, updating their records."""
    if measured:
        columns = {track_id: column for column, track_id in enumerate(everyone.track_ids)}
        subset = everyone.columns([columns[track_id] for _, track_id in measured])
        crossings = measure_crossings(
            ego.corners[None],
            ego.poses[None, :, 2],
            subset.corners[None],
            subset.valid[None],
            subset.yaw[None],
            origin=ego.poses[None, 0, :2],
            grid=config.grid,
        )
        verdicts = judge_crossings(
            crossings,
            subset.types[None],
            ego.speeds[None],
            interval_s=interval,
            lines=config.lines,
        )
        for column, (index, _) in enumerate(measured):
            targets[index].update(_target_record(crossings, verdicts, column))


def _fail_reasons(
    collisions: list[tuple[str, int, str]],
    targets: list[dict[str, Any]],
    kinds: dict[str, str],
    interval: float,
    off_tick: int | None,
    deviation: float,
) -> list[str]:
    """The at-fault collisions, the failed targets and the route departure, as sentences."""
    reasons = []
    for track_id, tick, kind in sorted(collisions, key=lambda item: (item[1], item[0])):
        reasons.append(
            f"collision with {track_id} ({kinds[track_id]}) at"
            f" {tick * interval:.1f} s: the ego's fault ({kind})"
        )
    for target in targets:
        if target["passed"] is not False:
            continue
        if target["measure"] == "pet":
            reasons.append(
                f"PET {target['value_s']:.1f} s < {target['line_s']:.1f} s:"
                f" {target['track_id']} ({target['type']}) went first"
            )
        else:
            reasons.append(
                f"entry gap {target['value_s']:.1f} s < {target['line_s']:.1f} s: the ego"
                f" went first ahead of {target['track_id']} ({target['type']})"
            )
    if off_tick is not None:
        reasons.append(
            f"left the recorded route at {off_tick * interval:.1f} s"
            f" (up to {deviation:.1f} m from it)"
        )
    return reasons


def _metrics(
    targets: list[dict[str, Any]], collisions: int, passed: bool, deviation: float
) -> dict[str, float | int | None]:
    """The episode's metrics from its target records."""
    judged = [target for target in targets if target["passed"] is not None]
    pets = [t["value_s"] for t in judged if t["measure"] == "pet"]
    gaps = [t["value_s"] for t in judged if t["measure"] == "entry_gap"]
    return {
        "success_rate_percent": 100.0 if passed else 0.0,
        "at_fault_collision_count": collisions,
        "pet_failure_count": sum(t["passed"] is False and t["measure"] == "pet" for t in targets),
        "entry_gap_failure_count": sum(
            t["passed"] is False and t["measure"] == "entry_gap" for t in targets
        ),
        "judged_target_count": len(judged),
        "min_pet_s": min(pets) if pets else None,
        "min_entry_gap_s": min(gaps) if gaps else None,
        "max_route_deviation_m": deviation,
    }


class YieldCrossingEvaluator(EpisodeEvaluator):
    """Offline yielding verdict of one executed closed-loop episode; see the module notes."""

    #: The ego must stay near the recorded path.
    reference = True

    def __init__(self, config: YieldCrossingConfig | None = None, **parameters: Any) -> None:
        if config is not None and parameters:
            raise ValueError("pass either a YieldCrossingConfig or its parameters, not both")
        self.config = (
            from_settings(YieldCrossingConfig, parameters, "yield_crossing")
            if config is None
            else config
        )

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        return EpisodeEvaluatorRequirements(
            executed_scene=EpisodeSceneRequirements(
                fields=frozenset({"ego", "annotations", "map"})
            ),
            reference_keys=frozenset({YIELD_CROSSING_REFERENCE_KEY}),
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        config = self.config
        scene, reference = _checked(inputs)
        device = torch.device(config.device)
        interval = scene_step_s(scene)
        ego = scene_ego(scene, device)
        everyone = scene_road_users(scene, min_side_m=config.min_box_side_m, device=device)
        min_ticks = require_int(round(config.min_track_s / interval), "min_track_ticks", minimum=0)
        ignored = set(reference.ignored_track_ids)
        observed = dict(zip(everyone.track_ids, everyone.valid.sum(dim=0).tolist(), strict=True))
        kinds = {
            track_id: _TYPE_NAMES[value]
            for track_id, value in zip(everyone.track_ids, everyone.types.tolist(), strict=True)
        }
        columns = {track_id: column for column, track_id in enumerate(everyone.track_ids)}

        # Contacts: the first one of every road user that counts, classified in one call.
        road = everyone.counted(ignored, min_ticks)
        first = episode_contacts(
            scene,
            ego,
            road,
            interval_s=interval,
            speed_half_window_s=config.speed_half_window_s,
            rear_heading_deg=config.rear_heading_deg,
        )
        contacts = _first_contacts(first, road)

        # Targets: every one that can be judged, measured and judged in one call.
        targets: list[dict[str, Any]] = []
        measured: list[tuple[int, str]] = []
        for track_id in reference.target_track_ids:
            record: dict[str, Any] = {"track_id": track_id, "type": kinds.get(track_id)}
            reason: str | None = "not observed in the episode"
            if track_id in columns:
                contact = contacts.get(track_id)
                if track_id in ignored:
                    reason = "never counts (ignored)"
                elif observed[track_id] < min_ticks:
                    reason = f"observed for less than {config.min_track_s} s"
                elif contact is not None and contact[2]:
                    reason = "the ego hit it, at fault"
                else:
                    reason = None
                    measured.append((len(targets), track_id))
            if reason is not None:
                record.update(measure=None, value_s=None, line_s=None, passed=None, unjudged=reason)
            targets.append(record)
        _measure_targets(targets, measured, everyone, ego, interval, config)
        off_tick, deviation = route_check(
            ego.poses[:, :2],
            torch.tensor(reference.recorded_path_xy, dtype=torch.float64, device=device),
            deviation_m=config.route_deviation_m,
            end_margin_m=config.route_end_margin_m,
        )

        collisions = [
            (track_id, tick, kind)
            for track_id, (tick, kind, at_fault) in contacts.items()
            if at_fault
        ]
        reasons = _fail_reasons(collisions, targets, kinds, interval, off_tick, deviation)
        passed = not reasons
        metrics = _metrics(targets, len(collisions), passed, deviation)
        diagnostics = {
            "schema_version": 1,
            "config": {**asdict(config), "pet_line_s": dict(config.pet_line_s)},
            "interval_s": interval,
            "targets": targets,
            "contacts": [
                {
                    "track_id": track_id,
                    "type": kinds[track_id],
                    "tick": tick,
                    "kind": kind,
                    "at_fault": at_fault,
                    "target": track_id in reference.target_track_ids,
                }
                for track_id, (tick, kind, at_fault) in sorted(
                    contacts.items(), key=lambda item: item[1][0]
                )
            ],
            "route": {"left_tick": off_tick, "max_deviation_m": deviation},
            "fail_reasons": reasons,
        }
        return EvaluatorResult(
            metrics=metrics,
            events={"at_fault_collision": bool(collisions), "left_route": off_tick is not None},
            passed=passed,
            diagnostics={YIELD_CROSSING_REFERENCE_KEY: diagnostics},
        )

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Episodes with a verdict, passes, the pass rate (None without episodes) and failures.

        failures counts episodes by reason; an episode can fail for several.
        """
        episodes, summary = judged(results)
        failures = dict.fromkeys(_FAILURES, 0)
        for result in episodes:
            metrics = result.metrics
            failures["pet"] += bool(metrics.get("pet_failure_count"))
            failures["entry_gap"] += bool(metrics.get("entry_gap_failure_count"))
            failures["collision"] += bool(result.events.get("at_fault_collision"))
            failures["route"] += bool(result.events.get("left_route"))
        return {
            **summary,
            "failures": failures,
        }
