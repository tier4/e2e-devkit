"""T4 adapter for the NavSim v1 PDMS and v2 EPDMS formulas.

The numeric kernels live in :mod:`e2e_devkit.evaluation.evaluators.proposal_score.kernels`.  This
module adapts public Scene maps, recorded boxes, vehicle dimensions and
consecutive-plan state to those formulas.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from t4scene import PlanningOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.timestamps import FRAME_MATCH_TOLERANCE_NS, s_to_ns
from e2e_devkit.common.validation import require_int
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    PlanningRecordRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult, PlannerOutputRequirements
from e2e_devkit.evaluation.contacts.collisions import ttc_projection_steps
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    SCORING_POLYGON_POLICY,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    MAP_METRICS,
    OBJECT_METRICS,
    ROUTE_METRICS,
    SIMULATED_METRICS,
    T4NavSimResult,
    T4NavSimScorerConfig,
    required_navsim_metric_names,
)


class ProposalScoreEvaluator(EpisodeEvaluator):
    """Offline PDMS/EPDMS over related planning records, without a driving verdict.

    A single record scores its anchor with unavailable extended comfort. With two
    or more records, the first supplies context and only subsequent anchors count.
    Records must share a known recording ID, increase in time and match their
    Scene anchors. EC uses a predecessor only at the configured planning cadence,
    within the existing 20 ms T4 tolerance. A gap leaves EC unavailable; strict
    ``require_extended_comfort`` still raises. Batch adjacency has no meaning.
    Thus [a], [b] score both anchors independently, while [a, b] scores only b.
    Partitioning a sequence must repeat predecessor context at each boundary;
    batching supplies neither implicit context nor anchor deduplication.

    Planning Scenes contain recorded-reference futures, never executed motion.
    Requirements declare the metric-dependent ego/map/annotation evidence and
    horizon, including route/light blocks when selected metrics read them.
    The metrics of the simulated plan (``SIMULATED_METRICS``) need the row before the
    anchor: the simulation starts at the ego's speed between those two poses. V2 history
    comfort uses all supplied aligned history; the declared minimum does not limit it.
    The open-loop job requests 31 history rows including the anchor
    (``SCORING_WINDOW_HISTORY_FRAMES``), so reports compare.
    Sources may still lack requested evidence: missing components retain NaN,
    and missing EC is omitted, as in T4NavSimScorer. Predictions use current-ego
    x/y/metres and radians.
    Selected annotation/turn-indicator observations may precede their row by at
    most observation_max_age_s (default 0.2 s); known future/stale observations
    raise. Values and measurement times stay unchanged. Ego states remain aligned.

    Selected metric names and definitions are those in types: component
    and combined scores are dimensionless. No events are emitted; passed=None.
    diagnostics['proposal_score'] schema 1 contains version, observation_max_age_s,
    polygon_policy and original anchors:
    timestamp_ns (recording clock), token (sample ID), values and scorer metadata.
    One scored anchor retains its raw metrics; longer episodes report finite
    per-metric means. aggregate() pools original anchor values, excluding nonfinite
    or missing observations independently per metric, never episode means. Its
    num_scenes counts scored anchors, including those without EC; empty input
    returns num_scenes=0. Persisted null anchor values represent unavailable NaN.
    """

    #: Ego progress is measured against the recorded future, and the human filter scores it.
    reference = True

    def __init__(self, config: T4NavSimScorerConfig | None = None, /, **settings) -> None:
        """The scorer's settings, as a ``T4NavSimScorerConfig`` or as its keywords."""
        if config is not None and settings:
            raise TypeError("give a config or its settings, not both")
        self.scorer = T4NavSimScorer(T4NavSimScorerConfig(**settings) if config is None else config)
        self.config = self.scorer.config

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        required = required_navsim_metric_names(
            self.config.version, self.config.selected_metric_names
        )
        fields = {"ego"}
        if required & MAP_METRICS:
            fields.add("map")
        if required & OBJECT_METRICS:
            fields.add("annotations")
        if required & ROUTE_METRICS:
            fields.add("route")
        if "traffic_light_compliance" in required:
            fields.add("traffic_lights")
        future = self.config.num_steps
        if "time_to_collision_within_bound" in required:
            future += ttc_projection_steps(self.config.interval_s)[-1]
        return EpisodeEvaluatorRequirements(
            planning_records=PlanningRecordRequirements(
                previous_interval_ns=s_to_ns(self.config.observation_interval_s),
                planning_scene=SceneRequirements(
                    fields=frozenset(fields),
                    history_frames=1 if required & SIMULATED_METRICS else 0,
                    future_frames=future,
                ),
                planner_output=PlannerOutputRequirements(
                    minimum_horizon_ns=self.config.num_steps * s_to_ns(self.config.interval_s)
                ),
            )
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        return self.evaluate_batch([inputs])[0]

    def evaluate_batch(self, inputs: Sequence[EpisodeEvaluatorInput]) -> list[EvaluatorResult]:
        """Batch independent sequences through the one torch scorer."""
        plans: list[PlanningOutput] = []
        scenes: list[T4Scene] = []
        previous_plans: list[PlanningOutput | None] = []
        previous_scenes: list[T4Scene | None] = []
        spans = []
        for episode in inputs:
            records = episode.planning_records
            if not records:
                raise ValueError("proposal scoring requires nonempty planning_records")
            for index, record in enumerate(records):
                require_int(record.timestamp_ns, "planning record timestamp_ns")
                scene = record.planning_scene
                if scene is None or record.planner_output is None:
                    raise ValueError("proposal scoring requires planning_scene and planner_output")
                if record.timestamp_ns != record.planner_output.timestamp_ns:
                    raise ValueError("planning record timestamp must match its plan")
                if record.timestamp_ns != int(scene.timestamps_ns[scene.current_index]):
                    raise ValueError("planning record timestamp must match its Scene anchor")
                if index:
                    earlier = records[index - 1]
                    if record.timestamp_ns <= earlier.timestamp_ns:
                        raise ValueError("planning records must be strictly chronological")
                    if (
                        scene.scene_metadata.recording_id is None
                        or earlier.planning_scene is None
                        or scene.scene_metadata.recording_id
                        != earlier.planning_scene.scene_metadata.recording_id
                    ):
                        raise ValueError("planning records must share a known recording_id")
            start = len(scenes)
            for index in range(1 if len(records) > 1 else 0, len(records)):
                record = records[index]
                previous = records[index - 1] if index else None
                if (
                    previous is not None
                    and abs(
                        record.timestamp_ns
                        - previous.timestamp_ns
                        - s_to_ns(self.config.observation_interval_s)
                    )
                    > FRAME_MATCH_TOLERANCE_NS
                ):
                    previous = None
                # Validated above, including context-only records.
                if record.planning_scene is None or record.planner_output is None:
                    raise ValueError("proposal scoring requires planning_scene and planner_output")
                plans.append(record.planner_output)
                scenes.append(record.planning_scene)
                previous_plans.append(
                    None
                    if previous is None or previous.planner_output is None
                    else previous.planner_output
                )
                previous_scenes.append(None if previous is None else previous.planning_scene)
            spans.append((start, len(scenes)))
        if not scenes:
            return []
        scored = self.scorer.score_batch(
            plans,
            scenes,
            previous_plans=previous_plans,
            previous_scenes=previous_scenes,
        )
        results = []
        for start, end in spans:
            anchors = [
                {"timestamp_ns": int(scene.timestamps_ns[scene.current_index]), **result.as_dict()}
                for scene, result in zip(scenes[start:end], scored[start:end], strict=True)
            ]
            metrics = aggregate_navsim_results([anchor["values"] for anchor in anchors])
            metrics.pop("num_scenes")
            results.append(
                EvaluatorResult(
                    metrics=dict(scored[start].values if end - start == 1 else metrics),
                    diagnostics={
                        "proposal_score": {
                            "schema_version": 1,
                            "version": self.config.version,
                            "observation_max_age_s": self.config.observation_max_age_s,
                            "polygon_policy": SCORING_POLYGON_POLICY,
                            "anchors": anchors,
                        }
                    },
                )
            )
        return results

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, float]:
        values = []
        selected = set(self.config.selected_metric_names)
        required = selected - (
            {"extended_comfort"} if not self.config.require_extended_comfort else set()
        )
        for result in results:
            evidence = result.diagnostics.get("proposal_score", {})
            if (
                evidence.get("schema_version") != 1
                or evidence.get("version") != self.config.version
            ):
                raise ValueError(
                    "proposal aggregation requires matching proposal_score diagnostics"
                )
            anchors = evidence.get("anchors")
            if not anchors:
                raise ValueError("proposal aggregation requires original scored anchors")
            for anchor in anchors:
                row = T4NavSimResult(
                    version=anchor["version"],
                    metrics={
                        key: float("nan") if value is None else value
                        for key, value in anchor["values"].items()
                    },
                    token=anchor["token"],
                    metadata=anchor["metadata"],
                )
                if (
                    row.version != self.config.version
                    or not required <= row.metrics.keys() <= selected
                ):
                    raise ValueError(
                        "proposal aggregation requires the configured metric selection"
                    )
                values.append(row.values)
        return aggregate_navsim_results(values)


def aggregate_navsim_results(results: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Average NavSim fields independently, omitting unavailable EC values."""

    if not results:
        return {"num_scenes": 0.0}
    keys = sorted({str(key) for result in results for key in result})
    output = {"num_scenes": float(len(results))}
    for key in keys:
        values = [
            float(result[key])
            for result in results
            if key in result and np.isfinite(float(result[key]))
        ]
        if values:
            output[key] = float(np.mean(values))
    return output


__all__ = ["ProposalScoreEvaluator", "aggregate_navsim_results"]
