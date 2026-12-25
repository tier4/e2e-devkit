"""Test oracle: the single-window NumPy adapter of the NavSim formulas.

The numeric formulas live in :mod:`tests.fixtures.pdms_reference`.  This
module adapts public Scene maps, recorded boxes, vehicle dimensions and
consecutive-plan state to those formulas.
"""

from __future__ import annotations

from math import isnan
from typing import Any, Collection, Mapping, Optional, Sequence

import numpy as np
from t4scene import PlanningOutput, T4Scene
from t4scene.data.map import MapData

from e2e_devkit.common.timestamps import interval_to_ns
from e2e_devkit.data.annotations import annotations_to_boxes, to_t4_boxes
from e2e_devkit.data.plans import (
    future_plan,
    history_poses,
    resample_plan,
    validate_scene_sampling,
)
from e2e_devkit.data.scene_pose import planar_heading_pose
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
    SCORING_POLYGON_POLICY,
)
from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
    map_layers,
    registration,
    road_coverage_known,
    route_coverage_known,
    scoring_boxes,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scene_reference import (
    annotation_rows,
    ego_footprint,
    ego_speed,
    ego_wheel_base,
    indicators_with_current,
    local_histories,
)
from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    NAVSIM_AGGREGATION,
    NAVSIM_COMPONENT_METRICS,
    NavSimScoringError,
    T4NavSimResult,
    T4NavSimScorerConfig,
    required_navsim_metric_names,
    resolve_navsim_metric_names,
)
from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
    lane_change_exempt,
    track_tokens,
)
from e2e_devkit.evaluation.object_kinds import object_kinds
from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import pose_to_world, unit_poses
from e2e_devkit.maps.queries import drivable_compliance, traffic_light_compliance
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType
from tests.fixtures import pdms_reference as formulas
from tests.fixtures.pdms_reference import (
    map_area_flags,
    scoring_poses,
    scoring_states,
    simulate_poses,
)


def _result_values(
    metric_names: Sequence[str],
    components: Mapping[str, Any],
    *,
    score: Optional[float],
    extended_comfort: Optional[float],
) -> dict[str, float]:
    """Keep the caller's metric order while omitting unavailable values."""

    values: dict[str, float] = {}
    for name in metric_names:
        if name == "score" and score is not None:
            values[name] = float(score)
        elif name == "extended_comfort" and extended_comfort is not None:
            values[name] = float(extended_comfort)
        elif name in components:
            values[name] = float(components[name])
    return values


class OracleScorer:
    """The NumPy/shapely scorer the torch scorer is checked against, one window at a time."""

    def __init__(self, config: Optional[T4NavSimScorerConfig] = None) -> None:
        self.config = config if config is not None else T4NavSimScorerConfig()
        self._simulated: Any = None

    def _resolve_metric_names(
        self,
        metric_names: Optional[Sequence[str]],
    ) -> tuple[str, ...]:
        return resolve_navsim_metric_names(
            self.config.version,
            self.config.metric_names if metric_names is None else metric_names,
        )

    def score(
        self,
        plan: PlanningOutput,
        scene: T4Scene,
        *,
        metric_names: Optional[Sequence[str]] = None,
        previous_plan: Optional[PlanningOutput] = None,
        previous_scene: Optional[T4Scene] = None,
        human_plan: Optional[PlanningOutput] = None,
        previous_human_plan: Optional[PlanningOutput] = None,
    ) -> T4NavSimResult:
        return self._score_cpu(
            plan,
            scene,
            metric_names=self._resolve_metric_names(metric_names),
            previous_plan=previous_plan,
            previous_scene=previous_scene,
            human_plan=human_plan,
            previous_human_plan=previous_human_plan,
        )

    def _score_cpu(
        self,
        plan: PlanningOutput,
        scene: T4Scene,
        *,
        metric_names: Sequence[str],
        previous_plan: Optional[PlanningOutput] = None,
        previous_scene: Optional[T4Scene] = None,
        human_plan: Optional[PlanningOutput] = None,
        previous_human_plan: Optional[PlanningOutput] = None,
    ) -> T4NavSimResult:
        """Score one window.

        For v2, pass the previous plan and scene when available.  The first
        window of a sequence legitimately has no EC; set
        ``require_extended_comfort`` to reject that incomplete score.
        """

        if (previous_plan is None) != (previous_scene is None):
            raise NavSimScoringError("previous_plan and previous_scene must be provided together")
        if previous_human_plan is not None and previous_plan is None:
            raise NavSimScoringError("previous_human_plan requires a previous prediction pair")
        required_metrics = required_navsim_metric_names(self.config.version, metric_names)
        current = self._score_components(
            plan,
            scene,
            metric_names=required_metrics,
        )
        extended = None
        needs_extended = self.config.version == "v2" and "extended_comfort" in required_metrics
        if needs_extended and previous_plan is not None:
            if previous_scene is None:
                raise NavSimScoringError("each previous trajectory needs a previous scene")
            extended = self._extended_comfort(plan, scene, previous_plan, previous_scene)
        elif needs_extended and self.config.require_extended_comfort:
            raise NavSimScoringError(
                "v2 EPDMS requires a previous consecutive plan for extended comfort"
            )

        human = None
        if (
            self.config.version == "v2"
            and self.config.use_human_filter
            and required_metrics.intersection(NAVSIM_COMPONENT_METRICS)
        ):
            reference = human_plan if human_plan is not None else self._human_plan(scene)
            human = self._score_components(
                reference,
                scene,
                metric_names=required_metrics,
            )
            if (
                "extended_comfort" in required_metrics
                and previous_human_plan is not None
                and previous_scene is not None
            ):
                human["extended_comfort"] = self._extended_comfort(
                    reference,
                    scene,
                    previous_human_plan,
                    previous_scene,
                )
            current = _apply_human_filter(current, human)

        values = {
            key: float(current[key])
            for key in required_metrics
            if key in NAVSIM_COMPONENT_METRICS and key in current
        }
        score = self._aggregate(values, extended) if "score" in metric_names else None
        metadata = dict(current["metadata"])
        metadata["human_filter_applied"] = float(human is not None)
        metadata["extended_comfort_available"] = float(extended is not None)
        if score is not None:
            metadata["weighted_metric_weight"] = float(self._available_weight(extended))
        return T4NavSimResult(
            version=self.config.version,
            metrics=_result_values(
                metric_names,
                current,
                score=score,
                extended_comfort=extended,
            ),
            token=scene.scene_metadata.scene_id,
            metadata=metadata,
        )

    def _score_components(
        self,
        plan: PlanningOutput,
        scene: T4Scene,
        *,
        metric_names: Collection[str],
    ) -> dict[str, Any]:

        validate_scene_sampling(scene, int(plan.interval_ns))
        validate_scene_sampling(scene, interval_to_ns(self.config.interval_s))
        required = set(metric_names)
        if scene.ego is not None:
            require_grid_times(
                scene,
                scene.ego.odometry_timestamps_ns,
                start=0
                if self.config.version == "v2" and "history_comfort" in required
                else scene.current_index,
                stop=scene.current_index + 1,
                name="ego observations",
            )
        poses = _dense_poses(plan, self.config)
        frame = scene.current_frame
        ego_shape = None if frame.ego_status is None else frame.ego_status.ego_shape
        map_metrics = {
            "no_at_fault_collisions",
            "drivable_area_compliance",
            "driving_direction_compliance",
            "traffic_light_compliance",
            "time_to_collision_within_bound",
            "lane_keeping",
        }
        needs_map = bool(required.intersection(map_metrics))
        map_data = frame.map if needs_map else None
        needs_annotations = bool(
            required.intersection({"no_at_fault_collisions", "time_to_collision_within_bound"})
        )
        needs_states = bool(
            required.intersection(
                {
                    "no_at_fault_collisions",
                    "time_to_collision_within_bound",
                    "history_comfort",
                    # Upstream reads DAC off the LQR rollout, not the raw plan.
                    "drivable_area_compliance",
                }
            )
        )
        if needs_map and not isinstance(map_data, MapData):
            raise NavSimScoringError("NavSim scoring requires a public Lanelet2 map")

        states = _simulate(poses, scene, self.config) if needs_states else None
        if required.intersection(
            {
                "no_at_fault_collisions",
                "time_to_collision_within_bound",
                "driving_direction_compliance",
                "lane_keeping",
            }
        ):
            (
                _,
                ddc_rings,
                route_centerlines,
                intersection_rings,
                _,
                coverage,
            ) = map_layers(frame, registration(frame))
        else:
            ddc_rings = []
            route_centerlines, intersection_rings = [], []
            coverage = {}

        area_flags = None
        area_known = None
        if required.intersection({"no_at_fault_collisions", "time_to_collision_within_bound"}):
            length, width, center_offset = ego_footprint(scene.current_frame)
            area_flags = map_area_flags(
                frame, _require_states(states), length, width, center_offset
            )
            area_known = np.full(len(_require_states(states)), road_coverage_known(frame))

        boxes: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        tokens: list[list[str]] = []
        if needs_annotations:
            # v1's TTC needs up to one second of observations beyond the final plan pose.
            observed = self.config.num_steps + (
                ttc_projection_steps(self.config.interval_s)[-1] + 1
                if "time_to_collision_within_bound" in required and self.config.version == "v1"
                else 1
            )
            # The scorer's checks of the window, then the rows converted one by one: the oracle
            # does not share the scorer's whole-window conversion.
            rows = annotation_rows(scene, observed, max_age_s=self.config.observation_max_age_s)
            future_annotations = None if rows is None else [scene.annotations.at(i) for i in rows]
            if future_annotations is None or len(future_annotations) < observed:
                raise NavSimScoringError(
                    "NavSim scoring requires current and future tracked-object annotations "
                    f"for {observed} frames"
                )
            box_annotations = [
                annotations_to_boxes(annotation, polygon_policy=SCORING_POLYGON_POLICY)
                for annotation in future_annotations[:observed]
            ]
            boxes = [
                np.asarray(to_t4_boxes(annotation), dtype=np.float64)
                for annotation in box_annotations
            ]
            labels = [object_kinds(annotation.labels) for annotation in box_annotations]
            # Both collision metrics need an identity per box: navsim retires a track after its
            # first not-at-fault contact and reads the track's heading and stopped state from its
            # first appearance. The tokens are the shared numpy ones the GPU backend uses (the
            # Scene's track IDs, association for boxes without one), so both agree by construction.
            boxes = scoring_boxes(registration(frame), boxes)
            tokens = track_tokens(
                boxes,
                labels,
                [annotation.track_ids for annotation in box_annotations],
                interval_s=self.config.interval_s,
            )

        values: dict[str, Any] = {}
        route_known = None
        if required.intersection({"driving_direction_compliance", "lane_keeping"}):
            route_known = np.full(len(poses), route_coverage_known(frame))
        if "no_at_fault_collisions" in required:
            length, width, center_offset = ego_footprint(scene.current_frame)
            values["no_at_fault_collisions"] = float(
                formulas.no_at_fault_collision(
                    scoring_states(frame, _require_states(states)),
                    boxes,
                    length,
                    width,
                    agent_labels_per_t=labels,
                    static_labels={int(TrackedObjectType.GENERIC_OBJECT)},
                    center_offset=center_offset,
                    area_flags=_require_area_flags(area_flags),
                    tokens_per_t=tokens,
                    area_known=area_known,
                )
            )
        if "drivable_area_compliance" in required:
            rollout = _state_poses(_require_states(states))
            values["drivable_area_compliance"] = drivable_compliance(
                frame, xy_cos_sin_to_xy_yaw(float64(rollout)).numpy(), ego_shape
            )

        if "driving_direction_compliance" in required:
            values["driving_direction_compliance"] = float(
                formulas.ddc_from_route_lanes(
                    scoring_poses(frame, poses),
                    ddc_rings,
                    self.config.interval_s,
                    route_known=route_known,
                    initial_position=scoring_poses(frame, poses[:1])[0, :2],
                )
                if ddc_rings
                else float("nan")
            )
        if "time_to_collision_within_bound" in required:
            length, width, center_offset = ego_footprint(scene.current_frame)
            judged = scoring_states(frame, _require_states(states))
            if self.config.version == "v2":
                # NavSim v2 projects only from the poses whose projection ends within the horizon.
                judged = judged[: -ttc_projection_steps(self.config.interval_s)[-1]]
            values["time_to_collision_within_bound"] = float(
                formulas.time_to_collision(
                    judged,
                    boxes,
                    length,
                    width,
                    self.config.interval_s,
                    center_offset=center_offset,
                    area_flags=_require_area_flags(area_flags),
                    tokens_per_t=tokens,
                    area_known=area_known,
                )
            )
        if "traffic_light_compliance" in required:
            values["traffic_light_compliance"] = traffic_light_compliance(
                frame, xy_cos_sin_to_xy_yaw(float64(poses)).numpy(), ego_shape
            )

        if "ego_progress" in required:
            human = _human_poses(scene, self.config)
            ep, ep_gated = formulas.ego_progress_with_gate(poses, human)
            values["ego_progress"] = float(ep)
            coverage["ego_progress_gated"] = float(ep_gated)
        if "lane_keeping" in required:
            values["lane_keeping"] = float(
                _lane_keeping(
                    scoring_poses(frame, poses),
                    route_centerlines,
                    intersection_rings,
                    self.config,
                    _lane_change_mask(scene, poses.shape[0], self.config),
                    route_known=route_known,
                )
            )
        if "history_comfort" in required:
            scored_states = _require_states(states)
            if self.config.version == "v1":
                # v1 PDMS reduces comfort over the plan alone; v2 EPDMS reduces
                # it over the history and the plan together.
                history = float(
                    np.asarray(
                        formulas.ego_is_comfortable(
                            scored_states[None],
                            np.arange(scored_states.shape[0], dtype=np.float64)
                            * self.config.interval_s,
                        )
                    ).all()
                )
            else:
                history = _history_comfort(scene, scored_states, self.config)
            values["history_comfort"] = float(history)
        values["metadata"] = coverage
        return values

    def _aggregate(self, values: Mapping[str, float], extended: Optional[float]) -> float:
        """``prod(multiplicative) * weighted mean``, per ``NAVSIM_AGGREGATION``.

        Which metrics fall in which group is the spec's to say, not this function's.
        """

        spec = NAVSIM_AGGREGATION[self.config.version]
        if spec.extended is not None and extended is None and self.config.require_extended_comfort:
            raise NavSimScoringError("v2 EPDMS cannot aggregate without extended comfort")
        # Missing component evidence passes for scoring; retain NaN in raw results.
        values = {name: 1.0 if isnan(value) else value for name, value in values.items()}
        weighted = [
            (float(getattr(self.config, attribute)), values[name])
            for name, attribute in spec.weighted
        ]
        if spec.extended is not None and extended is not None:
            weighted.append((float(getattr(self.config, spec.extended[1])), float(extended)))
        denominator = sum(weight for weight, _ in weighted)
        if denominator <= 0.0:
            raise NavSimScoringError("weighted metric denominator is zero")
        multiplier = 1.0
        for name in spec.multiplicative:
            multiplier *= values[name]
        return float(multiplier * sum(weight * value for weight, value in weighted) / denominator)

    def _available_weight(self, extended: Optional[float]) -> float:
        """The weight actually in play, which ``extended`` can be missing from."""

        spec = NAVSIM_AGGREGATION[self.config.version]
        total = sum(float(getattr(self.config, attribute)) for _, attribute in spec.weighted)
        if spec.extended is not None and extended is not None:
            total += float(getattr(self.config, spec.extended[1]))
        return total

    def _human_plan(self, scene: T4Scene) -> PlanningOutput:
        try:
            return future_plan(
                scene,
                self.config.num_steps,
                interval_to_ns(self.config.interval_s),
                current_ego_local=True,
            )
        except (TypeError, ValueError) as error:
            raise NavSimScoringError("T4 scene has no usable human future trajectory") from error

    def _extended_comfort(
        self,
        plan: PlanningOutput,
        scene: T4Scene,
        previous_plan: PlanningOutput,
        previous_scene: T4Scene,
    ) -> float:
        validate_scene_sampling(scene, int(plan.interval_ns))
        validate_scene_sampling(previous_scene, int(previous_plan.interval_ns))
        validate_scene_sampling(previous_scene, interval_to_ns(self.config.interval_s))
        if previous_scene.ego is not None:
            require_grid_times(
                previous_scene,
                previous_scene.ego.odometry_timestamps_ns,
                start=previous_scene.current_index,
                stop=previous_scene.current_index + 1,
                name="extended comfort previous ego",
            )
        current = _dense_poses(plan, self.config)
        previous = _dense_poses(previous_plan, self.config)
        current = _local_to_global(current, scene)
        previous = _local_to_global(previous, previous_scene)
        delta_s = (
            float(scene.current_frame.timestamp_ns - previous_scene.current_frame.timestamp_ns)
            / 1e9
        )
        if delta_s <= 0.0:
            delta_s = self.config.observation_interval_s
        if delta_s >= self.config.horizon_s:
            raise NavSimScoringError(
                "consecutive plan interval must be shorter than the score horizon"
            )
        return float(
            formulas.extended_comfort_navsim(
                previous,
                current,
                self.config.interval_s,
                observation_interval=delta_s,
                initial_velocity=(
                    ego_speed(previous_scene.current_frame.ego_status),
                    ego_speed(scene.current_frame.ego_status),
                ),
                wheel_base=ego_wheel_base(scene),
            )
        )


def _require_states(states: Optional[np.ndarray]) -> np.ndarray:
    if states is None:
        raise NavSimScoringError("selected NavSim metrics require simulated states")
    return states


def _require_area_flags(area_flags: Optional[np.ndarray]) -> np.ndarray:
    if area_flags is None:
        raise NavSimScoringError("collision metrics require computed ego area flags")
    return area_flags


def _dense_poses(plan: PlanningOutput, config: T4NavSimScorerConfig) -> np.ndarray:
    try:
        dense = resample_plan(plan, config.num_steps, interval_to_ns(config.interval_s))
    except ValueError as error:
        raise NavSimScoringError(
            f"trajectory must cover {config.horizon_s:g}s for NavSim scoring"
        ) from error

    zero = np.zeros((1, 3), dtype=np.float64)
    return xy_yaw_to_xy_cos_sin(float64(np.vstack((zero, np.asarray(dense.poses[0]))))).numpy()


def _simulate(poses4: np.ndarray, scene: T4Scene, config: T4NavSimScorerConfig) -> np.ndarray:

    xyh = xy_cos_sin_to_xy_yaw(float64(poses4)).numpy()
    status = scene.current_frame.ego_status
    if status is None or status.ego_shape is None:
        raise ValueError("this evaluation requires ego vehicle dimensions")
    shape = status.ego_shape
    if shape.wheel_base is None:
        raise ValueError("vehicle simulation requires wheel base")
    initial_velocity = np.asarray([ego_speed(scene.current_frame.ego_status)], dtype=np.float64)
    return simulate_poses(xyh[None], initial_velocity, shape.wheel_base, config.interval_s)[0]


def _human_poses(scene: T4Scene, config: T4NavSimScorerConfig) -> np.ndarray:
    try:
        human = future_plan(
            scene, config.num_steps, interval_to_ns(config.interval_s), current_ego_local=True
        )
    except (TypeError, ValueError) as error:
        raise NavSimScoringError("T4 scene has no usable human future trajectory") from error
    return _dense_poses(human, config)


def _history_comfort(scene: T4Scene, states: np.ndarray, config: T4NavSimScorerConfig) -> float:

    history = np.asarray(history_poses_local(scene), dtype=np.float64)
    history4 = xy_yaw_to_xy_cos_sin(float64(history)).numpy()
    if history4.shape[0] == 2:
        # Match Torch's zero-derivative convention for a lone history pose.
        repeated = np.repeat(history4[:1], 2, axis=0)
        history_states = formulas.states_from_poses(repeated[None], config.interval_s)[0, :1]
    elif history4.shape[0] > 2:
        history_states = formulas.states_from_poses(history4[:-1][None], config.interval_s)[0]
    else:
        history_states = np.zeros((0, formulas.STATE_SIZE), dtype=np.float64)
    combined = np.concatenate((history_states, states), axis=0)
    times = np.arange(combined.shape[0], dtype=np.float64) * config.interval_s
    return float(np.asarray(formulas.ego_is_comfortable(combined[None], times)).all())


def _state_poses(states: np.ndarray) -> np.ndarray:
    """Simulated footprint poses as ``[T, 4]`` (x, y, cos, sin).

    ``pdm_scorer.py`` builds ``_ego_coords`` from ``self._states``, the LQR
    rollout, so a plan the controller cannot track is judged on where the car
    actually ends up rather than on the waypoints that were asked for.
    """

    return xy_yaw_to_xy_cos_sin(
        float64(states[:, [formulas.STATE_X, formulas.STATE_Y, formulas.STATE_HEADING]])
    ).numpy()


def _lane_change_mask(
    scene: T4Scene, count: int, config: T4NavSimScorerConfig
) -> Optional[np.ndarray]:
    """The lane-change exemption over the scored poses, or ``None``.

    The current indicator is prepended to the future sequence so entry ``t``
    matches scored pose ``t``. A scene without the channel yields ``None``, so the metric
    applies no exemption rather than treating an unlabelled scene as one that never signalled.
    """

    indicators = indicators_with_current(scene, count, max_age_s=config.observation_max_age_s)
    if indicators is None or len(indicators) < count:
        return None
    return lane_change_exempt(
        indicators[:count],
        float(config.interval_s),
        LANE_KEEPING_LANE_CHANGE_PRE_S,
        LANE_KEEPING_LANE_CHANGE_POST_S,
    )


def _lane_keeping(
    poses: np.ndarray,
    centerlines: list,
    intersection_rings: list,
    config: T4NavSimScorerConfig,
    lane_change: Optional[np.ndarray] = None,
    route_known: Optional[np.ndarray] = None,
) -> float:
    """EPDMS lane keeping, ported from the Autoware planning_data_analyzer
    (``epdms/subscores/lane_keeping.cpp``) with its shipped parameters.

    The queue exemption is the load-bearing part: a sample at or under
    ``queue_speed_threshold`` that also covered no more than
    ``queue_progress_threshold`` over the last ``queue_progress_window_time``
    does not count, and neither does any sample within
    ``queue_release_grace_time`` of one. A car waiting at a light drifts off its
    centerline without failing to keep a lane, and without this exemption the metric
    would score such windows as violations.

    Failure is ``violation_duration >= max_continuous_violation_time`` measured
    from the FIRST violating sample, so the run needs one sample more than
    ``horizon / interval`` -- counting the samples instead fires a step early.

    Signalled samples are exempt too, via ``lane_change_exempt``; the caller
    passes ``None`` for a scene with no turn-indicator channel.

    T4 substitution: the analyzer reads speed and cumulative progress off its
    evaluation point, and a scored plan carries neither, so both come from the
    spacing of consecutive poses.
    """

    from shapely.geometry import LineString, Point, Polygon

    lines = [
        LineString(np.asarray(line, dtype=np.float64)) for line in centerlines if len(line) >= 2
    ]
    if not lines:
        return float("nan")
    intersections = []
    for ring in intersection_rings:
        polygon = Polygon(np.asarray(ring, dtype=np.float64))
        if polygon.is_valid and not polygon.is_empty:
            intersections.append(polygon)

    interval = float(config.interval_s)
    count = poses.shape[0]
    points = np.asarray(poses[:, :2], dtype=np.float64)
    step = np.zeros(count, dtype=np.float64)
    if count > 1:
        step[1:] = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        step[0] = step[1]
    speed = step / interval
    # ``C[i] - C[max(0, i - window)]`` in the analyzer, which is the last
    # ``window`` inter-sample steps ending at ``i``.
    window = max(1, round(LANE_KEEPING_QUEUE_WINDOW_S / interval))
    cumulative = np.concatenate(([0.0], np.cumsum(step)))
    index = np.arange(count)
    progress = cumulative[index + 1] - cumulative[np.maximum(index - window + 1, 0)]
    grace = round(LANE_KEEPING_QUEUE_RELEASE_S / interval)

    release_until: float | None = None
    violation_start: int | None = None
    observed = False
    for i in range(count):
        point = Point(float(points[i, 0]), float(points[i, 1]))
        queue = bool(
            speed[i] <= LANE_KEEPING_QUEUE_SPEED_MPS
            and progress[i] <= LANE_KEEPING_QUEUE_PROGRESS_M
        )
        if queue:
            release_until = float(i + grace)
        released = not queue and release_until is not None and i <= release_until
        in_intersection = any(polygon.covers(point) for polygon in intersections)
        change_unknown = lane_change is not None and np.ma.is_masked(lane_change[i])
        changing = lane_change is not None and not change_unknown and bool(lane_change[i])
        over = min(point.distance(line) for line in lines) > LANE_KEEPING_DEVIATION_M
        if in_intersection or changing or queue or released or not over:
            observed = True
            violation_start = None
            continue
        if change_unknown or (route_known is not None and not route_known[i]):
            violation_start = None
            continue
        observed = True
        if violation_start is None:
            violation_start = i
        if (i - violation_start) * interval >= LANE_KEEPING_HORIZON_S:
            return 0.0
    return 1.0 if observed else float("nan")


def _local_to_global(poses: np.ndarray, scene: T4Scene) -> np.ndarray:

    center = planar_heading_pose(scene.global_origin_3d)
    if center is None:
        return np.array(poses, dtype=np.float64, copy=True)
    center = np.asarray(center, dtype=np.float64).reshape(4)
    return pose_to_world(unit_poses(float64(poses)), float64(center)).numpy()


def _apply_human_filter(agent: Mapping[str, Any], human: Mapping[str, Any]) -> dict[str, Any]:
    filtered = dict(agent)
    for key in (
        "no_at_fault_collisions",
        "drivable_area_compliance",
        "driving_direction_compliance",
        "traffic_light_compliance",
        "ego_progress",
        "time_to_collision_within_bound",
        "lane_keeping",
        "history_comfort",
        "extended_comfort",
    ):
        if (
            key in human
            and human[key] is not None
            and float(human[key]) == 0.0
            and key in agent
            and agent[key] is not None
            and not isnan(float(agent[key]))
        ):
            filtered[key] = 1.0
    return filtered


__all__ = ["OracleScorer"]


def history_poses_local(scene: T4Scene) -> np.ndarray:
    """Copy aligned recorded history into the current ego axes used by predictions."""
    return local_histories(history_poses(scene))
