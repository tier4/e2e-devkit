"""Contract examples of episode evaluators; no production collision algorithm is introduced."""

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
    PlanningRecord,
    PlanningRecordRequirements,
)
from e2e_devkit.evaluation.base.evaluator import (
    EvaluatorResult,
    PlannerOutputRequirements,
)
from tests.fixtures.plans import ego_plan, plan_of


class CollisionEvaluator(EpisodeEvaluator):
    """Input: a timestamped contact history in the references.

    Metric: collision_count, the number of false-to-true contact transitions, counting
    contact at the first observation. fail_on_collision selects terminal failure;
    otherwise the verdict stays None. An empty history is rejected. Aggregation sums collision_count, returns zero for empty input
    and rejects missing counts. No events or diagnostics.
    """

    def __init__(self, *, fail_on_collision=False):
        self.fail_on_collision = fail_on_collision

    def aggregate(self, results):
        return {"collision_count": sum(r.metrics["collision_count"] for r in results)}

    @property
    def episode_requirements(self):
        return EpisodeEvaluatorRequirements(reference_keys=frozenset({"contact_history"}))

    def evaluate_episode(self, inputs):
        if "contact_history" not in inputs.references:
            raise ValueError("contact history unavailable")
        history = inputs.references["contact_history"]
        if not history:
            raise ValueError("episode evidence incomplete")
        times = [time for time, _ in history]
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("contact history must be chronological")
        contacts = [False] + [contact for _, contact in history]
        count = sum(now and not before for before, now in zip(contacts, contacts[1:], strict=False))
        passed = False if count and self.fail_on_collision else None
        return EvaluatorResult(metrics={"collision_count": count}, passed=passed)


def episode(contacts):
    return EpisodeEvaluatorInput(references={"contact_history": tuple(enumerate(contacts))})


@pytest.mark.parametrize("fail_on_collision, expected", [(False, None), (True, False)])
def test_episode_counts_contacts_and_the_verdict_is_configurable(fail_on_collision, expected):
    evaluator = CollisionEvaluator(fail_on_collision=fail_on_collision)
    final = evaluator.evaluate_episode(episode([False, True, True, False, True]))
    assert final.metrics == {"collision_count": 2}
    assert final.passed is expected
    clean = evaluator.evaluate_episode(episode([False]))
    assert clean.metrics == {"collision_count": 0}
    assert clean.passed is None  # absence of failure does not imply terminal success


def test_an_empty_or_missing_reference_is_not_passed():
    evaluator = CollisionEvaluator()
    with pytest.raises(ValueError, match="incomplete"):
        evaluator.evaluate_episode(episode([]))
    with pytest.raises(ValueError, match="unavailable"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput())


def test_scene_requirements_reuse_public_fields_and_reject_invalid_windows():
    requirements = SceneRequirements(
        fields=frozenset({"ego", "annotations"}), history_frames=30, future_frames=80
    )
    assert requirements.history_frames + 1 + requirements.future_frames == 111
    with pytest.raises(ValueError, match="Unknown scene fields"):
        SceneRequirements(fields=frozenset({"imaginary"}))
    with pytest.raises(ValueError, match="Unknown scene fields"):
        SceneRequirements(optional_fields=frozenset({"imaginary"}))
    for count in (-1, 0.5, True):
        with pytest.raises(ValueError, match="frame counts"):
            SceneRequirements(history_frames=count)


def test_missing_scene_fields_are_all_reported_in_a_fixed_order():
    scene = T4Scene(SceneMetadata("empty"), np.array([0]), 0)
    with pytest.raises(ValueError) as raised:
        SceneRequirements(fields=frozenset({"route", "ego", "map", "cameras"})).validate(scene)
    assert str(raised.value) == "missing Scene fields: cameras, ego, map, route"
    with pytest.raises(ValueError) as raised:
        SceneRequirements(fields=frozenset({"lidar"})).validate(scene)
    assert str(raised.value) == "missing Scene field: lidar"
    SceneRequirements(optional_fields=frozenset({"goal"})).validate(scene)
    with pytest.raises(ValueError, match="missing Scene field: goal"):
        SceneRequirements(fields=frozenset({"goal"})).validate(scene)


class DurationEvaluator(EpisodeEvaluator):
    """Executed timestamps -> duration_s in seconds; at least two timestamps required.

    No events, diagnostics or verdict. Aggregation sums durations as total_duration_s,
    returns zero for empty input and rejects missing duration values."""

    def aggregate(self, results):
        return {"total_duration_s": sum(r.metrics["duration_s"] for r in results)}

    @property
    def episode_requirements(self):
        return EpisodeEvaluatorRequirements(executed_scene=EpisodeSceneRequirements())

    def evaluate_episode(self, inputs):
        scene = inputs.executed_scene
        if scene is None or len(scene.timestamps_ns) < 2:
            raise ValueError("execution history unavailable")
        return EvaluatorResult(
            metrics={"duration_s": float(scene.timestamps_ns[-1] - scene.timestamps_ns[0]) / 1e9}
        )


def test_an_execution_history_is_scored_whole():
    executed = T4Scene(SceneMetadata("episode"), np.array([0, 100_000_000, 200_000_000]), 0)
    result = DurationEvaluator().evaluate_episode(EpisodeEvaluatorInput(executed_scene=executed))
    assert result.metrics == {"duration_s": 0.2}


def test_episode_aggregation_sums_final_results():
    evaluator = CollisionEvaluator()
    finals = [EvaluatorResult(metrics={"collision_count": n}) for n in (2, 3)]
    assert evaluator.aggregate(finals) == {"collision_count": 5}
    assert evaluator.aggregate([]) == {"collision_count": 0}


class PlanningChangeEvaluator(EpisodeEvaluator):
    """Contract example, not the extended-comfort formula.

    Input: same-recording planning records spaced 0.5 s apart, with Scenes and
    predictions. Metric: pair_count, excluding the first context-only record.
    Diagnostics: planning_change contains timestamp_ns and absolute differences
    in predicted endpoint x (metres, in each plan's local axes). No events/verdict.
    Aggregate sums pair_count; empty input returns zero, missing counts raise.
    """

    @property
    def episode_requirements(self):
        return EpisodeEvaluatorRequirements(
            planning_records=PlanningRecordRequirements(
                planning_scene=SceneRequirements(), planner_output=PlannerOutputRequirements()
            )
        )

    def evaluate_episode(self, inputs):
        records = inputs.planning_records
        if records is None or len(records) < 2:
            raise ValueError("a predecessor and a scored planning record are required")
        changes = []
        for previous, current in zip(records, records[1:], strict=False):
            if (
                current.timestamp_ns - previous.timestamp_ns != 500_000_000
                or current.planning_scene.scene_metadata.recording_id
                != previous.planning_scene.scene_metadata.recording_id
            ):
                raise ValueError("planning records must be consecutive within one recording")
            changes.append(
                {
                    "timestamp_ns": current.timestamp_ns,
                    "endpoint_change_m": abs(
                        float(current.planner_output.poses[0][-1, 0])
                        - float(previous.planner_output.poses[0][-1, 0])
                    ),
                }
            )
        return EvaluatorResult(
            metrics={"pair_count": len(changes)}, diagnostics={"planning_change": changes}
        )

    def aggregate(self, results):
        return {"pair_count": sum(r.metrics["pair_count"] for r in results)}


def test_short_open_loop_sequence_preserves_scored_anchors_without_execution():
    evaluator = PlanningChangeEvaluator()
    records = tuple(
        PlanningRecord(
            timestamp_ns=i * 500_000_000,
            planning_scene=T4Scene(
                SceneMetadata(str(i), "recording"), np.array([i * 500_000_000]), 0
            ),
            planner_output=ego_plan(plan_of(np.array([[x, 0.0, 0.0]]))),
        )
        for i, x in enumerate((1.0, 3.0, 6.0))
    )
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=records))
    assert result.metrics == {"pair_count": 2}
    assert result.diagnostics["planning_change"] == [
        {"timestamp_ns": 500_000_000, "endpoint_change_m": 2.0},
        {"timestamp_ns": 1_000_000_000, "endpoint_change_m": 3.0},
    ]
    first_pair = evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=records[:2]))
    assert first_pair.metrics == {"pair_count": 1}
    assert evaluator.aggregate([first_pair, result]) == {"pair_count": 3}
    with pytest.raises(ValueError, match="predecessor"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=records[:1]))
    with pytest.raises(ValueError, match="consecutive"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=records[::2]))
