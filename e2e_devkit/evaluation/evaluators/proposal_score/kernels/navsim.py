"""Batched torch implementation of the T4 PDM metrics, on any device.

Simulation and tensor metrics run on the selected device. Native-map footprint
and stop-line checks run on the CPU; their scalar results return to that device.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Collection, Optional, Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F
from t4scene import PlanningOutput, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.timestamps import interval_to_ns, ns_to_s
from e2e_devkit.data.annotations import to_t4_boxes
from e2e_devkit.data.plans import (
    future_poses,
    history_poses,
    plan_horizon_ns,
    resample_poses,
    validate_scene_sampling,
)
from e2e_devkit.data.scene_times import require_grid_times
from e2e_devkit.evaluation.contacts.collisions import ttc_projection_steps
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    LANE_KEEPING_DEVIATION_M,
    LANE_KEEPING_HORIZON_S,
    LANE_KEEPING_LANE_CHANGE_POST_S,
    LANE_KEEPING_LANE_CHANGE_PRE_S,
    LANE_KEEPING_QUEUE_PROGRESS_M,
    LANE_KEEPING_QUEUE_RELEASE_S,
    LANE_KEEPING_QUEUE_SPEED_MPS,
    LANE_KEEPING_QUEUE_WINDOW_S,
    PROGRESS_DISTANCE_THRESHOLD,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.comfort import (
    ego_is_comfortable_torch,
    extended_comfort_torch,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.geometry import TorchPolyline
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.oracle import (
    VehicleTensors,
    WindowScene,
    contact_metrics,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.scene import (
    MapTensors,
    map_tensors_from_arrays,
    window_scene_from_arrays,
)
from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
    map_layers,
    map_scene_arrays,
    move_poses,
    registration,
    road_coverage_known,
    route_coverage_known,
    static_map_geometry,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scene_reference import (
    boxes_with_current,
    ego_footprint,
    ego_speed,
    ego_wheel_base,
    indicators_with_current,
    local_histories,
)
from e2e_devkit.evaluation.evaluators.proposal_score.types import MAP_METRICS, OBJECT_METRICS
from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
    lane_change_exempt,
    split_rows,
)
from e2e_devkit.evaluation.object_kinds import object_kinds
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.polygons import points_in_polygons, polygons_containing
from e2e_devkit.geometry.segments import segment_projection
from e2e_devkit.geometry.transforms import rotate
from e2e_devkit.maps.native import per_map
from e2e_devkit.maps.queries import drivable_compliance, traffic_light_compliance
from e2e_devkit.sim.proposals.enums import (
    StateIndex,
)
from e2e_devkit.sim.proposals.torch_simulate import (
    TorchSimulatorConfig,
    simulate_proposals_torch,
)

#: The smallest padded rollout batch: a replay costs about the same up to this size, a new capture several eager rollouts.
_MIN_ROLLOUT_ROWS = 256


class SimulatedPlans:
    """The simulated states of the last `capacity` scored plans, by their plan and Scene objects.

    So a plan that a later batch reads as a previous prediction is not simulated again.
    """

    def __init__(self, capacity: int = 256) -> None:
        self.capacity = capacity
        self._states: OrderedDict[int, tuple[PlanningOutput, T4Scene, torch.Tensor]] = OrderedDict()

    def put(self, plan: PlanningOutput, scene: T4Scene, states: torch.Tensor) -> None:
        """Keep a copy of the states `(T, 11)` of `plan` simulated in `scene`."""
        self._states[id(plan)] = (plan, scene, states.clone())
        self._states.move_to_end(id(plan))
        while len(self._states) > self.capacity:
            self._states.popitem(last=False)

    def get(self, plan: PlanningOutput, scene: T4Scene) -> torch.Tensor | None:
        """The kept states of this very `plan` in this very `scene`, else None."""
        entry = self._states.get(id(plan))
        if entry is None or entry[0] is not plan or entry[1] is not scene:
            return None
        return entry[2]


@dataclass
class _PreparedScene:
    source: T4Scene
    gpu_scene: Optional[WindowScene]
    # The segments of every route centerline, their starts and ends; None without a route.
    route_segments: Optional[tuple[torch.Tensor, torch.Tensor]]
    # Current-ego axes -> scoring axes (`Registration.to_scoring`), solved once; None without a map.
    to_scoring: Optional[torch.Tensor]
    intersection_starts: torch.Tensor
    intersection_ends: torch.Tensor
    lane_change: Optional[
        torch.Tensor
    ]  # [T] 1=exempt, 0=not exempt, NaN=unknown; None=absent channel.
    vehicle: VehicleTensors
    metadata: dict[str, float]


@dataclass(frozen=True)
class _BatchContext:
    """Validated batch options and optional reference inputs."""

    required_metrics: frozenset[str]
    needs_human_filter: bool
    needs_states: bool
    previous_plans: tuple[PlanningOutput | None, ...]
    previous_scenes: tuple[T4Scene | None, ...]
    human_plans: tuple[PlanningOutput | None, ...]


def score_navsim_batch(
    plans: Sequence[PlanningOutput],
    scenes: Sequence[T4Scene],
    config: Any,
    *,
    previous_plans: Optional[Sequence[PlanningOutput | None]] = None,
    previous_scenes: Optional[Sequence[T4Scene | None]] = None,
    human_plans: Optional[Sequence[PlanningOutput | None]] = None,
    simulated: Optional[SimulatedPlans] = None,
) -> list[dict[str, Any]]:
    """Score one batch on `config.device` and return host-side scalar dictionaries.

    With `simulated`, the batch's simulated plans are kept there, and previous predictions
    already kept are not simulated again.
    """

    context = _build_batch_context(
        plans,
        scenes,
        config,
        previous_plans=previous_plans,
        previous_scenes=previous_scenes,
        human_plans=human_plans,
    )
    device, dtype = _resolve_device_dtype(config)
    prepared = [
        _prepare_scene(scene, config, device, dtype, context.required_metrics) for scene in scenes
    ]
    plan = _plan_tensor(plans, config, device, dtype)
    human = (
        _human_tensor(context.human_plans, scenes, config, device, dtype)
        if "ego_progress" in context.required_metrics or context.needs_human_filter
        else None
    )
    speeds = _speed_tensor(scenes, device, dtype)
    model_states: Optional[torch.Tensor]
    human_states: Optional[torch.Tensor]
    if context.needs_states:
        model_input = plan if human is None else human
        model_states, human_states = _simulate_pair(
            plan,
            model_input,
            speeds,
            prepared,
            config,
            dtype,
        )
        if human is None:
            human_states = None
    else:
        model_states, human_states = None, None
    if simulated is not None and model_states is not None:
        for own_plan, scene, scored_states in zip(plans, scenes, model_states, strict=True):
            simulated.put(own_plan, scene, scored_states)

    previous_states = _previous_states(context, config, device, dtype, simulated)
    model_values, human_values, extended_values = _score_batch_values(
        plan,
        model_states,
        human,
        human_states,
        previous_states,
        prepared,
        context,
        config,
    )
    return _batch_outputs(
        model_values,
        human_values,
        extended_values,
        prepared,
        needs_human_filter=context.needs_human_filter,
    )


def _build_batch_context(
    plans: Sequence[PlanningOutput],
    scenes: Sequence[T4Scene],
    config: Any,
    *,
    previous_plans: Optional[Sequence[PlanningOutput | None]],
    previous_scenes: Optional[Sequence[T4Scene | None]],
    human_plans: Optional[Sequence[PlanningOutput | None]],
) -> _BatchContext:
    if len(plans) != len(scenes) or not scenes:
        raise ValueError("plans and scenes must have the same non-zero length")

    from e2e_devkit.evaluation.evaluators.proposal_score.scorer import (
        NAVSIM_COMPONENT_METRICS,
        required_navsim_metric_names,
        resolve_navsim_metric_names,
    )

    for plan, scene in zip(plans, scenes, strict=True):
        validate_scene_sampling(scene, int(plan.interval_ns))
        validate_scene_sampling(scene, _grid(config)[1])

    selected_metrics = resolve_navsim_metric_names(
        config.version,
        getattr(config, "metric_names", None),
    )
    required_metrics = required_navsim_metric_names(config.version, selected_metrics)
    needs_human_filter = bool(
        config.version == "v2"
        and config.use_human_filter
        and required_metrics.intersection(NAVSIM_COMPONENT_METRICS)
    )
    needs_states = bool(
        required_metrics.intersection(
            {
                "no_at_fault_collisions",
                "drivable_area_compliance",
                "time_to_collision_within_bound",
                "history_comfort",
            }
        )
        or (config.version == "v1" and "history_comfort" in required_metrics)
        or (
            "extended_comfort" in required_metrics
            and any(value is not None for value in previous_plans or ())
        )
    )
    batch_size = len(scenes)
    previous_values = _optional_batch(
        previous_plans,
        batch_size,
        "previous plan",
    )
    previous_scene_values = _optional_batch(previous_scenes, batch_size, "previous scene")
    human_values = _optional_batch(human_plans, batch_size, "human plan")
    if any(
        plan is not None and scene is None
        for plan, scene in zip(previous_values, previous_scene_values, strict=True)
    ):
        raise ValueError("each previous plan needs a previous scene")
    for plan, scene in zip(previous_values, previous_scene_values, strict=True):
        if plan is not None and scene is not None:
            validate_scene_sampling(scene, int(plan.interval_ns))
            validate_scene_sampling(scene, _grid(config)[1])
    for plan, scene in zip(human_values, scenes, strict=True):
        if plan is not None:
            validate_scene_sampling(scene, int(plan.interval_ns))
    return _BatchContext(
        required_metrics=required_metrics,
        needs_human_filter=needs_human_filter,
        needs_states=needs_states,
        previous_plans=previous_values,
        previous_scenes=previous_scene_values,
        human_plans=human_values,
    )


def _optional_batch(
    values: Optional[Sequence[Any]],
    batch_size: int,
    name: str,
) -> tuple[Any, ...]:
    if values is None:
        return (None,) * batch_size
    if len(values) != batch_size:
        raise ValueError(f"{name} batch must match scenes")
    return tuple(values)


def _resolve_device_dtype(config: Any) -> tuple[torch.device, torch.dtype]:
    return resolve_device(config.device), torch.float64


def _plan_tensor(
    plans: Sequence[PlanningOutput],
    config: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.as_tensor(_dense_poses(plans, config), device=device, dtype=dtype)


def _human_tensor(
    human_plans: Sequence[PlanningOutput | None],
    scenes: Sequence[T4Scene],
    config: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    recorded = [index for index, human in enumerate(human_plans) if human is None]
    values = np.empty((len(scenes), int(config.num_steps) + 1, 3), dtype=np.float64)
    values[:, 0] = 0.0
    if recorded:
        values[recorded, 1:] = future_poses(
            [scenes[index] for index in recorded], *_grid(config), current_ego_local=True
        )
    given = [(index, human) for index, human in enumerate(human_plans) if human is not None]
    if given:
        indices, humans = zip(*given, strict=True)
        values[list(indices)] = _dense_poses(humans, config)
    return torch.as_tensor(values, device=device, dtype=dtype)


def _speed_tensor(
    scenes: Sequence[T4Scene],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.as_tensor(
        [float(ego_speed(scene.current_frame.ego_status)) for scene in scenes],
        device=device,
        dtype=dtype,
    )


def _previous_states(
    context: _BatchContext,
    config: Any,
    device: torch.device,
    dtype: torch.dtype,
    simulated: Optional[SimulatedPlans] = None,
) -> list[torch.Tensor | None]:
    """The simulated states of each previous prediction, for extended comfort.

    A prediction is read from `simulated` when it already holds it, else simulated in one batch.
    """
    previous_states: list[torch.Tensor | None] = [None] * len(context.previous_plans)
    if "extended_comfort" not in context.required_metrics:
        return previous_states

    listed = [
        scene
        for plan, scene in zip(
            context.previous_plans,
            context.previous_scenes,
            strict=True,
        )
        if plan is not None
    ]
    if not listed:
        return previous_states
    if any(scene is None for scene in listed):
        raise ValueError("each previous plan needs a previous scene")

    for scene in listed:
        if scene is not None and scene.ego is not None:
            require_grid_times(
                scene,
                scene.ego.odometry_timestamps_ns,
                start=scene.current_index,
                stop=scene.current_index + 1,
                name="extended comfort previous ego",
            )

    missing = []
    pairs: list[tuple[PlanningOutput, T4Scene]] = []
    for index, (plan, scene) in enumerate(
        zip(context.previous_plans, context.previous_scenes, strict=True)
    ):
        if plan is None:
            continue
        if scene is None:
            raise ValueError("each previous plan needs a previous scene")
        kept = None if simulated is None else simulated.get(plan, scene)
        if kept is None:
            missing.append(index)
            pairs.append((plan, scene))
        else:
            previous_states[index] = kept
    if not missing:
        return previous_states
    previous_plan = torch.as_tensor(
        _dense_poses([plan for plan, _ in pairs], config), device=device, dtype=dtype
    )
    previous_speed = torch.as_tensor(
        [float(ego_speed(scene.current_frame.ego_status)) for _, scene in pairs],
        device=device,
        dtype=dtype,
    )
    wheel_bases = [float(ego_wheel_base(scene)) for _, scene in pairs]
    previous_states_batch = _simulate(
        previous_plan,
        previous_speed,
        wheel_bases,
        config,
        dtype,
    )
    for local, index in enumerate(missing):
        previous_states[index] = previous_states_batch[local]
    return previous_states


def _score_batch_values(
    plan: torch.Tensor,
    model_states: Optional[torch.Tensor],
    human: Optional[torch.Tensor],
    human_states: Optional[torch.Tensor],
    previous_states: Sequence[torch.Tensor | None],
    prepared: Sequence[_PreparedScene],
    context: _BatchContext,
    config: Any,
) -> tuple[list[dict[str, float]], list[dict[str, float]], torch.Tensor]:
    model_comfort, human_comfort = None, None
    if config.version == "v2" and "history_comfort" in context.required_metrics:
        if model_states is None:
            raise ValueError("history comfort requires simulated states")
        histories = [np.asarray(history_poses(item.source), np.float64) for item in prepared]
        if context.needs_human_filter:
            if human_states is None:
                raise ValueError("history comfort requires simulated states")
            both = _history_comfort_rows(
                torch.cat((model_states, human_states)), histories * 2, config
            )
            model_comfort, human_comfort = both.split(len(prepared))
        else:
            model_comfort = _history_comfort_rows(model_states, histories, config)
    model_values = _components(
        plan,
        model_states,
        prepared,
        config,
        human,
        context.required_metrics,
        model_comfort,
    )
    human_values: dict[str, torch.Tensor] = {}
    if context.needs_human_filter:
        human_values = _components(
            human if human is not None else plan,
            human_states,
            prepared,
            config,
            human,
            context.required_metrics,
            human_comfort,
        )
    extended_values = _extended_comfort_values(
        plan, model_states, previous_states, prepared, context, config
    )
    count = len(prepared)
    human_host = _host_values(human_values, count) if context.needs_human_filter else []
    return _host_values(model_values, count), human_host, extended_values


def _host_values(values: dict[str, torch.Tensor], count: int) -> list[dict[str, float]]:
    """The metric tensors `(count,)` of every item as floats, copied to the host in one transfer."""
    if not values:
        return [{} for _ in range(count)]
    keys = list(values)
    host = torch.stack([values[key] for key in keys], dim=1).cpu().tolist()
    return [dict(zip(keys, row, strict=True)) for row in host]


def _history_comfort_rows(
    states: torch.Tensor,
    histories: Sequence[np.ndarray],
    config: Any,
) -> torch.Tensor:
    """The v2 history comfort `(N,)` of the simulated states `(N, T, 11)` after their recorded histories.

    A history `(H, 3)` has the current pose last. Histories are moved into the current ego axes
    and scored in one call per history length.
    """
    groups: dict[int, list[int]] = {}
    for index, history in enumerate(histories):
        groups.setdefault(len(history), []).append(index)
    dt = float(config.interval_s)
    values = torch.empty(states.shape[0], device=states.device, dtype=states.dtype)
    for indices in groups.values():
        rows = torch.as_tensor(indices, device=states.device)
        local = torch.as_tensor(
            local_histories(np.stack([histories[index] for index in indices]))[:, :-1],
            device=states.device,
            dtype=states.dtype,
        )
        combined = torch.cat((_states_from_poses(local, dt), states[rows]), dim=1)
        times = torch.arange(combined.shape[1], device=states.device, dtype=states.dtype) * dt
        values[rows] = ego_is_comfortable_torch(combined, times, "v2").all(dim=-1).to(states.dtype)
    return values


def _extended_comfort_values(
    plan: torch.Tensor,
    model_states: Optional[torch.Tensor],
    previous_states: Sequence[torch.Tensor | None],
    prepared: Sequence[_PreparedScene],
    context: _BatchContext,
    config: Any,
) -> torch.Tensor:
    """Extended comfort `(B,)` of each item against its previous prediction, NaN without one.

    One call scores the items with the same step shift between the two predictions.
    """
    values = torch.full((len(prepared),), float("nan"), device=plan.device, dtype=plan.dtype)
    if (
        config.version != "v2"
        or "extended_comfort" not in context.required_metrics
        or model_states is None
    ):
        return values
    dt = float(config.interval_s)
    shifts: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for index, item in enumerate(prepared):
        previous_scene = context.previous_scenes[index]
        previous_state = previous_states[index]
        if previous_state is None or previous_scene is None:
            continue
        delta_s = ns_to_s(
            int(item.source.timestamps_ns[item.source.current_index])
            - int(previous_scene.timestamps_ns[previous_scene.current_index])
        )
        if delta_s <= 0.0:
            delta_s = float(config.observation_interval_s)
        shift = round((delta_s if delta_s > 0.0 else dt) / dt)
        shifts.setdefault(shift, []).append((index, previous_state))
    for shift, members in shifts.items():
        rows = [index for index, _ in members]
        # Body acceleration and yaw derivatives are invariant to each plan's origin and yaw offset.
        values[rows] = extended_comfort_torch(
            torch.stack([state for _, state in members]), model_states[rows], dt, shift
        )
    return values


def _batch_outputs(
    model_values: Sequence[dict[str, float]],
    human_values: Sequence[dict[str, float]],
    extended_values: torch.Tensor,
    prepared: Sequence[_PreparedScene],
    *,
    needs_human_filter: bool,
) -> list[dict[str, Any]]:
    extended_host = extended_values.detach().cpu().numpy()
    return [
        {
            "components": model_values[index],
            "human_components": human_values[index] if needs_human_filter else None,
            "extended_comfort": (
                float(extended_host[index]) if np.isfinite(extended_host[index]) else None
            ),
            "metadata": item.metadata,
        }
        for index, item in enumerate(prepared)
    ]


def _grid(config: Any) -> tuple[int, int]:
    """The scoring grid of `config`: the number of poses after the current pose and their interval in nanoseconds."""
    return int(config.num_steps), interval_to_ns(float(config.interval_s))


def _dense_poses(plans: Sequence[PlanningOutput], config: Any) -> np.ndarray:
    """The selected poses `(B, num_steps + 1, 3)` of each plan on the scoring grid after the current pose, the plans of one grid resampled in one call."""
    count, interval_ns = _grid(config)
    groups: dict[tuple[int, int], list[int]] = {}
    for index, plan in enumerate(plans):
        groups.setdefault((int(plan.poses.shape[1]), int(plan.interval_ns)), []).append(index)
    values = np.zeros((len(plans), count + 1, 3), dtype=np.float64)
    for (_, source_ns), indices in groups.items():
        if plan_horizon_ns(plans[indices[0]]) < count * interval_ns:
            raise ValueError(f"plan must cover {config.horizon_s:g}s for PDM scoring")
        poses = torch.from_numpy(
            np.stack([to_numpy(plans[index].poses[0]) for index in indices]).astype(np.float64)
        )
        values[indices, 1:] = resample_poses(poses, source_ns, count, interval_ns).numpy()
    return values


@per_map
def _static_gpu_map(data: MapData, device: torch.device, dtype: torch.dtype) -> MapTensors:
    arrays = dict(static_map_geometry(data).arrays)
    arrays["map_on_route_idx"] = np.empty(0, dtype=np.int64)
    return _with_navsim_drivable(map_tensors_from_arrays(arrays, device, dtype))


def _with_navsim_drivable(tensors: MapTensors) -> MapTensors:
    """The map with NavSim's drivable area: its lanes and intersections, each once."""
    drivable = torch.cat((tensors.lane_indices, tensors.intersection_indices), dim=0).unique()
    return replace(tensors, drivable_area_indices=drivable)


#: The metrics that read the map as tensors: the collision oracle's, driving direction and lane
#: keeping (drivable area and traffic lights read it through `map_queries`).
TENSOR_MAP_METRICS = OBJECT_METRICS | {"driving_direction_compliance", "lane_keeping"}


def _lane_change_mask(
    scene: T4Scene,
    config: Any,
    required_metrics: Collection[str],
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """The lane-change exemption of the scene's grid when lane keeping is scored, else None."""
    lane_change: Optional[torch.Tensor] = None
    steps = int(config.num_steps) + 1
    indicators = (
        indicators_with_current(scene, steps, max_age_s=config.observation_max_age_s)
        if "lane_keeping" in required_metrics
        else None
    )
    if indicators is not None and len(indicators) >= steps:
        exempt = lane_change_exempt(
            indicators[:steps],
            float(config.interval_s),
            LANE_KEEPING_LANE_CHANGE_PRE_S,
            LANE_KEEPING_LANE_CHANGE_POST_S,
        )
        lane_change = torch.as_tensor(
            np.ma.filled(exempt.astype(float), np.nan),
            device=device,
            dtype=dtype,
        )
    return lane_change


def _annotation_window(
    scene: T4Scene, config: Any, required_metrics: Collection[str]
) -> tuple[list[np.ndarray], list[np.ndarray], list[Sequence[str | None] | None]]:
    """The boxes, labels and track IDs of each annotation frame the metrics read, padded to the TTC lookahead."""
    needs_annotations = bool(set(required_metrics) & OBJECT_METRICS)
    observation_frames = int(config.num_steps) + ttc_projection_steps(config.interval_s)[-1] + 1
    required_annotations = (
        observation_frames
        if "time_to_collision_within_bound" in required_metrics
        else int(config.num_steps) + 1
    )
    window = (
        boxes_with_current(scene, required_annotations, max_age_s=config.observation_max_age_s)
        if needs_annotations
        else None
    )
    boxes: list[np.ndarray]
    labels: list[np.ndarray]
    track_ids: list[Sequence[str | None] | None] = []
    if needs_annotations and (window is None or window.row_count < required_annotations):
        raise ValueError(
            f"PDM scoring requires at least {required_annotations} current/future annotation frames"
        )
    if window is None:
        empty_boxes = [np.zeros((0, 9), dtype=np.float64)] * required_annotations
        empty_labels = [np.zeros((0,), dtype=np.int64)] * required_annotations
        boxes, labels = empty_boxes, empty_labels
    else:
        # The window's boxes converted at once, then cut into its rows.
        found, rows = window.boxes, window.rows
        cuts = np.searchsorted(rows, np.arange(1, window.row_count))
        boxes = split_rows(np.asarray(to_t4_boxes(found), dtype=np.float64), cuts)
        labels = split_rows(object_kinds(found.labels), cuts)  # type: ignore[arg-type]
        ids = found.track_ids
        track_ids = [
            None if ids is None else tuple(ids[a:b])
            for a, b in zip([0, *cuts], [*cuts, len(rows)], strict=True)
        ]
    # The bundled oracle also computes TTC when only collision was requested.
    # Pad its unused lookahead instead of requiring unconsumed observations.
    padding = observation_frames - len(boxes)
    boxes += [np.empty((0, 9), dtype=np.float64)] * padding
    labels += [np.empty(0, dtype=np.int64)] * padding
    track_ids += [None] * (len(boxes) - len(track_ids))
    return boxes, labels, track_ids


def _route_segments(
    centerlines: Sequence[np.ndarray], device: torch.device, dtype: torch.dtype
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """The consecutive-pair starts and ends of the route centerlines, None without one."""
    if centerlines:
        # No segment joins two lines: each line contributes its own consecutive pairs. They
        # are joined as numpy and uploaded once, not one tensor per lane.
        return (
            torch.as_tensor(
                np.concatenate([line[:-1] for line in centerlines]), device=device, dtype=dtype
            ),
            torch.as_tensor(
                np.concatenate([line[1:] for line in centerlines]), device=device, dtype=dtype
            ),
        )
    return None


def _prepare_scene(
    scene: T4Scene,
    config: Any,
    device: torch.device,
    dtype: torch.dtype,
    required_metrics: Collection[str],
) -> _PreparedScene:
    validate_scene_sampling(scene, _grid(config)[1])
    if scene.ego is not None:
        require_grid_times(
            scene,
            scene.ego.odometry_timestamps_ns,
            start=0
            if config.version == "v2" and "history_comfort" in required_metrics
            else scene.current_index,
            stop=scene.current_index + 1,
            name="ego observations",
        )
    frame = scene.current_frame
    length, width, center_offset = ego_footprint(frame)
    needs_map = bool(set(required_metrics) & MAP_METRICS)
    map_data = frame.map if needs_map else None
    gpu_scene = None
    route_segments: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    to_scoring: Optional[torch.Tensor] = None
    intersection_starts = torch.empty((0, 0, 2), device=device, dtype=dtype)
    intersection_ends = torch.empty((0, 0, 2), device=device, dtype=dtype)
    coverage: dict[str, float] = {}

    lane_change = _lane_change_mask(scene, config, required_metrics, device, dtype)

    if needs_map and not isinstance(map_data, MapData):
        raise ValueError("PDM scoring requires a public Lanelet2 map")
    needs_tensor_map = bool(set(required_metrics) & TENSOR_MAP_METRICS)
    if needs_tensor_map:
        boxes, labels, track_ids = _annotation_window(scene, config, required_metrics)
        registered = registration(frame)
        layers = map_layers(frame, registered)
        to_scoring = torch.as_tensor(registered.to_scoring, device=device, dtype=dtype)
        arrays = map_scene_arrays(
            frame,
            registered,
            boxes,
            labels,
            layers=layers,
            interval_s=config.interval_s,
            track_ids=track_ids,
        )
        shared_map = None
        if registered.static:
            shared_map = replace(
                _static_gpu_map(cast(MapData, map_data), device, dtype),
                on_route_lane_indices=torch.as_tensor(
                    arrays["map_on_route_idx"], device=device, dtype=torch.long
                ),
            )
        tracks, gpu_map = window_scene_from_arrays(arrays, device, dtype, map_tensors=shared_map)
        if shared_map is None:
            gpu_map = _with_navsim_drivable(gpu_map)
        gpu_scene = WindowScene(
            tracks=tracks,
            map_tensors=gpu_map,
        )

        _, _, centerlines, _, _, coverage = layers
        route_segments = _route_segments(centerlines, device, dtype)
        intersections = gpu_map.intersection_indices
        intersection_starts = gpu_map.edge_starts[intersections]
        intersection_ends = gpu_map.edge_ends[intersections]

    return _PreparedScene(
        source=scene,
        gpu_scene=gpu_scene,
        route_segments=route_segments,
        to_scoring=to_scoring,
        intersection_starts=intersection_starts,
        intersection_ends=intersection_ends,
        lane_change=lane_change,
        vehicle=VehicleTensors(
            half_length=length / 2.0,
            half_width=width / 2.0,
            center_offset=center_offset,
        ),
        metadata=coverage,
    )


def _simulate_pair(
    plan: torch.Tensor,
    human: torch.Tensor,
    speeds: torch.Tensor,
    prepared: Sequence[_PreparedScene],
    config: Any,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_poses = torch.cat((plan, human), dim=0)
    all_speeds = torch.cat((speeds, speeds), dim=0)
    wheel_bases = [float(ego_wheel_base(item.source)) for item in prepared]
    states = _simulate(all_poses, all_speeds, wheel_bases * 2, config, dtype)
    batch = plan.shape[0]
    return states[:batch], states[batch:]


def _simulate(
    poses: torch.Tensor,
    speeds: torch.Tensor,
    wheel_bases: Sequence[float],
    config: Any,
    dtype: torch.dtype,
) -> torch.Tensor:
    batch, time = poses.shape[:2]
    proposal_states = torch.zeros((batch, time, 11), device=poses.device, dtype=dtype)
    proposal_states[..., :3] = poses
    initial_states = torch.zeros((batch, 11), device=poses.device, dtype=dtype)
    initial_states[:, StateIndex.VELOCITY_X] = speeds
    if len(wheel_bases) != batch:
        raise ValueError("wheelbase metadata must match the simulation batch")
    values = np.asarray([float(value) for value in wheel_bases], dtype=np.float64)
    bad = ~np.isfinite(values) | (values <= 0.0)
    if bad.any():
        raise ValueError(f"wheel base must be finite and positive, got {values[bad][0]}")
    compiled = bool(config.compile_rollout)
    # A captured rollout gets its rows padded with the first row to a power of two of at least
    # _MIN_ROLLOUT_ROWS, the wheel bases a graph input: one graph for every batch up to that size.
    rows = max(_MIN_ROLLOUT_ROWS, 1 << (batch - 1).bit_length()) if compiled else batch
    index = torch.cat(
        (
            torch.arange(batch, device=poses.device),
            torch.zeros(rows - batch, dtype=torch.long, device=poses.device),
        )
    )
    rollout = simulate_proposals_torch(
        proposal_states.index_select(0, index),
        initial_states.index_select(0, index),
        TorchSimulatorConfig(
            wheel_base=torch.as_tensor(values, device=poses.device, dtype=dtype).index_select(
                0, index
            ),
            dt=float(config.interval_s),
        ),
        compile_rollout=compiled,
    )
    return rollout[:batch].clone()


def _states_from_poses(poses: torch.Tensor, dt: float) -> torch.Tensor:
    if poses.shape[-2] == 0:
        return torch.zeros((*poses.shape[:-2], 0, 11), device=poses.device, dtype=poses.dtype)
    x, y, heading = poses.unbind(dim=-1)
    vx = _gradient(x, dt)
    vy = _gradient(y, dt)
    ax = _gradient(vx, dt)
    ay = _gradient(vy, dt)
    body = yaw_to_cos_sin(heading)
    states = torch.zeros((*poses.shape[:-1], 11), device=poses.device, dtype=poses.dtype)
    states[..., StateIndex.X] = x
    states[..., StateIndex.Y] = y
    states[..., StateIndex.HEADING] = heading
    # Velocity and acceleration in the vehicle frame.
    states[..., StateIndex.VELOCITY_X : StateIndex.VELOCITY_Y + 1] = rotate(
        torch.stack((vx, vy), dim=-1), body, inverse=True
    )
    states[..., StateIndex.ACCELERATION_X : StateIndex.ACCELERATION_Y + 1] = rotate(
        torch.stack((ax, ay), dim=-1), body, inverse=True
    )
    return states


def _gradient(values: torch.Tensor, dt: float) -> torch.Tensor:
    output = torch.empty_like(values)
    if values.shape[-1] == 1:
        output.zero_()
        return output
    output[..., 0] = (values[..., 1] - values[..., 0]) / dt
    output[..., -1] = (values[..., -1] - values[..., -2]) / dt
    if values.shape[-1] > 2:
        output[..., 1:-1] = (values[..., 2:] - values[..., :-2]) / (2.0 * dt)
    return output


def _map_states(states: torch.Tensor, prepared: Sequence[_PreparedScene]) -> torch.Tensor:
    """Move positions/headings of each item's states `(B, T, S)` into its scoring axes; dynamic body-frame motion stays unchanged."""
    if any(item.to_scoring is None for item in prepared):
        raise ValueError("map-dependent scoring requires a prepared map")
    transform = torch.stack([item.to_scoring for item in prepared]).to(  # type: ignore[misc]
        device=states.device, dtype=states.dtype
    )
    out = states.clone()
    out[..., :3] = move_poses(states[..., :3], transform[:, None])
    return out


def _components(
    poses: torch.Tensor,
    states: Optional[torch.Tensor],
    prepared: Sequence[_PreparedScene],
    config: Any,
    human_poses: Optional[torch.Tensor],
    metric_names: Collection[str],
    history_comfort: Optional[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Each metric `(B,)` of the items' plans `(B, T, 3)` with their simulated `states` `(B, T, 11)`, the items scored together."""
    required = set(metric_names)
    components: Optional[torch.Tensor] = None
    if required & OBJECT_METRICS:
        if states is None or any(item.gpu_scene is None for item in prepared):
            raise ValueError("selected metrics require simulated scene tensors")
        unknown = torch.zeros(states.shape[1], dtype=torch.bool, device=states.device)
        components = torch.stack(
            contact_metrics(
                _map_states(states, prepared),
                [cast(WindowScene, item.gpu_scene) for item in prepared],
                [item.vehicle for item in prepared],
                interval_s=float(config.interval_s),
                area_known=[
                    None if road_coverage_known(item.source.current_frame) else unknown
                    for item in prepared
                ],
            ),
            dim=-1,
        )

    values: dict[str, torch.Tensor] = {}
    if "no_at_fault_collisions" in required:
        values["no_at_fault_collisions"] = _component_value(components, 0)
    if "drivable_area_compliance" in required:
        if states is None:
            raise ValueError("drivable-area scoring requires simulated states")
        values["drivable_area_compliance"] = torch.stack(
            [
                _drivable_area(
                    states[index][:, [StateIndex.X, StateIndex.Y, StateIndex.HEADING]], item
                )
                for index, item in enumerate(prepared)
            ]
        )
    if "driving_direction_compliance" in required:
        values["driving_direction_compliance"] = _driving_direction(poses, prepared, config)
    if "traffic_light_compliance" in required:
        values["traffic_light_compliance"] = torch.stack(
            [_traffic_light(poses[index], item) for index, item in enumerate(prepared)]
        )
    if "ego_progress" in required:
        if human_poses is None:
            raise ValueError("ego progress requires a human reference plan")
        values["ego_progress"] = torch.stack(
            [
                _ego_progress(poses[index], human_poses[index], config)
                for index in range(len(prepared))
            ]
        )
    if "time_to_collision_within_bound" in required:
        values["time_to_collision_within_bound"] = _component_value(components, 1)
    if "lane_keeping" in required:
        values["lane_keeping"] = _lane_keeping(poses, prepared, config)
    if "history_comfort" in required:
        if config.version == "v1":
            if states is None:
                raise ValueError("history comfort requires simulated states")
            times = torch.arange(states.shape[1], device=states.device, dtype=states.dtype)
            values["history_comfort"] = (
                ego_is_comfortable_torch(states, times * float(config.interval_s), "v1")
                .all(dim=-1)
                .to(states.dtype)
            )
        else:
            if history_comfort is None:
                raise ValueError("history comfort was required but no history_comfort was given")
            values["history_comfort"] = history_comfort
    return values


def _component_value(components: Optional[torch.Tensor], index: int) -> torch.Tensor:
    if components is None:
        raise ValueError("selected metrics require computed component scores")
    return components[:, index]


def _ego_progress(poses: torch.Tensor, reference: torch.Tensor, config: Any) -> torch.Tensor:
    line = TorchPolyline(reference[:, :2])
    endpoints = torch.stack((poses[0, :2], poses[-1, :2]))
    progress = line.project(endpoints)
    raw = (progress[1] - progress[0]).clamp(min=0.0)
    reference_end = line.project(torch.stack((reference[0, :2], reference[-1, :2])))
    denominator = (reference_end[1] - reference_end[0]).clamp(min=0.0)
    maximum = torch.maximum(raw, denominator)
    return torch.where(
        maximum > PROGRESS_DISTANCE_THRESHOLD,
        (raw / maximum.clamp_min(1.0e-12)).clamp(0.0, 1.0),
        torch.ones_like(maximum),
    )


def _traffic_light(poses: torch.Tensor, prepared: _PreparedScene) -> torch.Tensor:
    frame = prepared.source.current_frame
    shape = None if frame.ego_status is None else frame.ego_status.ego_shape
    value = traffic_light_compliance(frame, poses.detach().cpu().numpy(), shape)
    return poses.new_tensor(value)


def _drivable_area(poses: torch.Tensor, prepared: _PreparedScene) -> torch.Tensor:
    frame = prepared.source.current_frame
    shape = None if frame.ego_status is None else frame.ego_status.ego_shape
    value = drivable_compliance(frame, poses.detach().cpu().numpy(), shape)
    return poses.new_tensor(value)


def _driving_direction(
    poses: torch.Tensor, prepared: Sequence[_PreparedScene], config: Any
) -> torch.Tensor:
    """The driving direction compliance `(B,)` of each item's plan `(B, T, 3)`.

    It is NaN for an item whose scene has no route lane. The route test is per item (each has its
    own lanes); the rest is one pass over the items that have one.
    """
    if any(item.gpu_scene is None for item in prepared):
        raise ValueError("driving direction requires prepared map tensors")
    result = poses.new_full((len(prepared),), float("nan"))
    routed = [
        index
        for index, item in enumerate(prepared)
        if cast(WindowScene, item.gpu_scene).map_tensors.on_route_lane_indices.numel()
    ]
    if not routed:
        return result
    points = _map_states(poses, prepared)[..., :2]
    route_hits = torch.zeros(points[routed].shape[:2], dtype=torch.bool, device=poses.device)
    for slot, row in enumerate(routed):
        map_tensors = cast(WindowScene, prepared[row].gpu_scene).map_tensors
        route_indices = map_tensors.on_route_lane_indices
        # Only the route lanes whose bounding box holds a pose are ray cast.
        inside, _ = polygons_containing(
            points[row],
            map_tensors.edge_starts[route_indices],
            map_tensors.edge_ends[route_indices],
        )
        route_hits[slot, inside] = True
    known = route_hits | _route_coverage(prepared, routed, poses.device)
    step = torch.zeros(route_hits.shape, device=poses.device, dtype=poses.dtype)
    if poses.shape[1] > 1:
        step[:, 1:] = torch.linalg.vector_norm(torch.diff(poses[routed][..., :2], dim=1), dim=-1)
    displacement = torch.where(~route_hits, step, torch.zeros_like(step))
    displacement[:, 1:] = torch.where(
        known[:, 1:] & known[:, :-1], displacement[:, 1:], torch.zeros_like(displacement[:, 1:])
    )
    cumulative = F.pad(torch.cumsum(displacement, dim=-1), (1, 0))
    horizon = int(1.0 / float(config.interval_s))
    indices = torch.arange(poses.shape[1], device=poses.device)
    windowed = cumulative[:, indices + 1] - cumulative[:, (indices - horizon).clamp(min=0)]
    worst = windowed.amax(dim=-1)
    score = torch.where(
        worst < 2.0,
        torch.ones_like(worst),
        torch.where(worst < 6.0, torch.full_like(worst, 0.5), torch.zeros_like(worst)),
    )
    result[routed] = torch.where(known.any(dim=-1), score, float("nan"))
    return result


def _route_coverage(
    prepared: Sequence[_PreparedScene], rows: Sequence[int], device: torch.device
) -> torch.Tensor:
    """Whether each listed item's route is known `(len(rows), 1)`."""
    return torch.tensor(
        [route_coverage_known(prepared[row].source.current_frame) for row in rows], device=device
    )[:, None]


def _lane_keeping(
    poses: torch.Tensor, prepared: Sequence[_PreparedScene], config: Any
) -> torch.Tensor:
    """The lane keeping score `(B,)` of each item's plan `(B, T, 3)`.

    It is NaN for an item whose scene has no route centerline. The distances to the route and to
    the intersections are per item (each has its own map); the rest is one pass over the items
    that have a route.
    """
    result = poses.new_full((len(prepared),), float("nan"))
    routed = [index for index, item in enumerate(prepared) if item.route_segments is not None]
    if not routed:
        return result
    points = _map_states(poses, prepared)[..., :2]
    nearest, intersecting = [], []
    for row in routed:
        item = prepared[row]
        # Each pose's distance to the nearest segment of any route centerline, in one projection.
        nearest.append(
            segment_projection(points[row], *cast(tuple, item.route_segments))[1].amin(dim=-1)
        )
        if item.intersection_starts.shape[0]:
            intersecting.append(
                points_in_polygons(
                    points[row][None],
                    item.intersection_starts[:, None],
                    item.intersection_ends[:, None],
                ).any(dim=0)
            )
        else:
            intersecting.append(torch.zeros_like(nearest[-1], dtype=torch.bool))
    distance, in_intersection = torch.stack(nearest), torch.stack(intersecting)
    interval = float(config.interval_s)
    step = torch.zeros(distance.shape, device=poses.device, dtype=poses.dtype)
    if poses.shape[1] > 1:
        # Local poses preserve small displacements far from the map origin.
        step[:, 1:] = torch.linalg.vector_norm(torch.diff(poses[routed][..., :2], dim=1), dim=-1)
        step[:, 0] = step[:, 1]
    speed = step / interval
    # The window is the trailing ``queue_window_s`` of travel: ``window`` inter-sample steps
    # ending here, so the subtrahend is ``window - 1`` back.
    window = max(1, round(LANE_KEEPING_QUEUE_WINDOW_S / interval))
    cumulative = F.pad(torch.cumsum(step, dim=-1), (1, 0))
    indices = torch.arange(poses.shape[1], device=poses.device, dtype=torch.long)
    progress = cumulative[:, 1:] - cumulative[:, indices.sub(window - 1).clamp(min=0)]
    queue = (speed <= LANE_KEEPING_QUEUE_SPEED_MPS) & (progress <= LANE_KEEPING_QUEUE_PROGRESS_M)
    last_queue = torch.cummax(
        torch.where(queue, indices, torch.full_like(indices, -(10**9))), dim=-1
    ).values
    release = (~queue) & (indices - last_queue <= round(LANE_KEEPING_QUEUE_RELEASE_S / interval))
    # An item without the channel has no lane change: zeros are known and not changing.
    lane_change = torch.stack(
        [
            lane if (lane := prepared[row].lane_change) is not None else torch.zeros_like(step[0])
            for row in routed
        ]
    )
    violation = (
        (distance > LANE_KEEPING_DEVIATION_M)
        & ~in_intersection
        & ~(lane_change == 1)
        & ~queue
        & ~release
    )
    known = ~violation | (
        torch.isfinite(lane_change) & _route_coverage(prepared, routed, poses.device)
    )
    violation &= known
    last_clear = torch.cummax(
        torch.where(violation, torch.full_like(indices, -1), indices), dim=-1
    ).values
    run = indices - last_clear
    # ``violation_duration >= max_continuous_violation_time`` measured from the
    # first violating sample, which is one sample more than the horizon's worth.
    failed = ((run - 1) * interval >= LANE_KEEPING_HORIZON_S).any(dim=-1)
    result[routed] = torch.where(known.any(dim=-1), (~failed).to(poses.dtype), float("nan"))
    return result


__all__ = ["score_navsim_batch"]
