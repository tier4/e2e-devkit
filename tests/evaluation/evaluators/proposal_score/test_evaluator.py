"""Proposal evaluation preserves original anchors, cadence and missing evidence."""

import json
from dataclasses import replace

import numpy as np
import pytest

from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluatorInput,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.evaluators.proposal_score.evaluator import ProposalScoreEvaluator
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from tests.fixtures.open_loop import record


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("missing_evidence", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_evaluator_matches_the_legacy_scorer(version, missing_evidence, device):
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    config = T4NavSimScorerConfig(version=version, device=device)
    previous, current = (
        record(missing_evidence=missing_evidence),
        record(0.5, missing_evidence=missing_evidence),
    )
    expected = T4NavSimScorer(config).score(
        current.planner_output,
        current.planning_scene,
        previous_plan=previous.planner_output,
        previous_scene=previous.planning_scene,
    )
    evaluator = ProposalScoreEvaluator(config)
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=(previous, current)))
    assert result.metrics.keys() == expected.values.keys()
    np.testing.assert_equal(list(result.metrics.values()), list(expected.values.values()))
    assert result.events == {} and result.passed is None
    assert evaluator.aggregate([result])["num_scenes"] == 1
    anchors = result.diagnostics["proposal_score"]["anchors"]
    assert [anchor["token"] for anchor in anchors] == [
        current.planning_scene.scene_metadata.scene_id
    ]
    assert anchors[0]["metadata"] == expected.metadata


def test_batch_adjacency_does_not_supply_extended_comfort():
    evaluator = ProposalScoreEvaluator(
        T4NavSimScorerConfig(device="cpu", metric_names=["extended_comfort"])
    )
    records = (record(), record(0.5))
    episodes = [EpisodeEvaluatorInput(planning_records=(item,)) for item in records]
    results = evaluator.evaluate_batch(episodes)
    assert [result.metrics for result in results] == [{}, {}]
    assert evaluator.aggregate(results) == {"num_scenes": 2}
    assert [
        anchor["token"]
        for result in results
        for anchor in result.diagnostics["proposal_score"]["anchors"]
    ] == [item.planning_scene.scene_metadata.scene_id for item in records]
    combined = evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=records))
    assert combined.metrics == {"extended_comfort": 1.0}
    assert evaluator.aggregate([combined]) == {"num_scenes": 1, "extended_comfort": 1.0}
    assert [anchor["token"] for anchor in combined.diagnostics["proposal_score"]["anchors"]] == [
        records[1].planning_scene.scene_metadata.scene_id
    ]
    assert evaluator.evaluate_batch([]) == []
    assert evaluator.aggregate([]) == {"num_scenes": 0}


@pytest.mark.parametrize(
    "cadence_offset_ns, available",
    [(0, True), (20_000_000, True), (20_000_001, False), (100_000_000, False)],
)
@pytest.mark.parametrize("observation_interval_s", [0.1, 0.5])
def test_episode_cadence_and_strict_extended_comfort(
    observation_interval_s, cadence_offset_ns, available
):
    elapsed_ns = round(observation_interval_s * 1e9) + cadence_offset_ns
    records = (record(), record(elapsed_ns / 1e9))
    config = T4NavSimScorerConfig(
        device="cpu",
        metric_names=["extended_comfort"],
        observation_interval_s=observation_interval_s,
    )
    inputs = EpisodeEvaluatorInput(planning_records=records)
    result = ProposalScoreEvaluator(config).evaluate_episode(inputs)
    assert ("extended_comfort" in result.metrics) == available
    strict = ProposalScoreEvaluator(replace(config, require_extended_comfort=True))
    if available:
        strict.evaluate_episode(inputs)
    else:
        with pytest.raises(ValueError, match="previous consecutive plan"):
            strict.evaluate_episode(inputs)


def test_unequal_episodes_reload_and_aggregate_original_anchors():
    evaluator = ProposalScoreEvaluator(
        T4NavSimScorerConfig(device="cpu", metric_names=["ego_progress"])
    )
    records = [record(t) for t in (0, 0.5, 1, 1.5)]
    # One later prediction stops: averaging episode averages would weight it incorrectly.
    records[-1].planner_output.poses[:] = 0
    results = evaluator.evaluate_batch(
        [
            EpisodeEvaluatorInput(planning_records=tuple(records[:3])),
            EpisodeEvaluatorInput(planning_records=tuple(records[2:])),
        ]
    )
    assert [len(r.diagnostics["proposal_score"]["anchors"]) for r in results] == [2, 1]
    anchors = [
        anchor for result in results for anchor in result.diagnostics["proposal_score"]["anchors"]
    ]
    expected_anchors = [
        (item.timestamp_ns, item.planning_scene.scene_metadata.scene_id) for item in records[1:]
    ]
    assert [(anchor["timestamp_ns"], anchor["token"]) for anchor in anchors] == expected_anchors
    assert len(set(expected_anchors)) == len(anchors)
    whole = evaluator.evaluate_episode(EpisodeEvaluatorInput(planning_records=tuple(records)))
    assert anchors == whole.diagnostics["proposal_score"]["anchors"]
    reloaded = [
        EvaluatorResult(
            **json.loads(json.dumps({"metrics": r.metrics, "diagnostics": r.diagnostics}))
        )
        for r in results
    ]
    pooled = evaluator.aggregate(reloaded)
    assert pooled == {"num_scenes": 3, "ego_progress": pytest.approx(2 / 3)}
    assert pooled == evaluator.aggregate([whole])
    with pytest.raises(ValueError, match="matching proposal_score"):
        evaluator.aggregate([EvaluatorResult(metrics=results[0].metrics)])


@pytest.mark.parametrize(
    "failure",
    [
        "empty",
        "scene",
        "output",
        "timestamp",
        "plan_timestamp",
        "float_timestamp",
        "order",
        "recording",
        "unknown_recording",
    ],
)
def test_invalid_episode_evidence_is_rejected(failure):
    previous, current = record(), record(0.5)
    records = (previous, current)
    if failure == "empty":
        records = ()
    elif failure == "scene":
        records = (replace(current, planning_scene=None),)
    elif failure == "output":
        records = (replace(previous, planner_output=None), current)
    elif failure == "timestamp":
        records = (replace(current, timestamp_ns=current.timestamp_ns + 1),)
    elif failure == "plan_timestamp":
        stale = replace(current.planner_output, timestamp_ns=current.timestamp_ns + 999)
        records = (previous, replace(current, planner_output=stale))
    elif failure == "float_timestamp":
        records = (replace(current, timestamp_ns=float(current.timestamp_ns)),)
    elif failure == "order":
        records = (current, previous)
    else:
        current.planning_scene.scene_metadata.recording_id = (
            None if failure == "unknown_recording" else "other"
        )
    with pytest.raises(ValueError):
        ProposalScoreEvaluator(T4NavSimScorerConfig(device="cpu")).evaluate_episode(
            EpisodeEvaluatorInput(planning_records=records)
        )


def test_requirements_follow_metric_selection_and_ttc_evidence():
    evaluator = ProposalScoreEvaluator(
        T4NavSimScorerConfig(device="cpu", metric_names=["ego_progress"])
    )
    scene = evaluator.episode_requirements.planning_records.planning_scene
    assert scene.fields == {"ego"} and scene.future_frames == 40
    for version, future_frames in (("v1", 49), ("v2", 40)):
        evaluator = ProposalScoreEvaluator(
            T4NavSimScorerConfig(
                device="cpu", version=version, metric_names=["time_to_collision_within_bound"]
            )
        )
        scene = evaluator.episode_requirements.planning_records.planning_scene
        assert scene.fields == {"ego", "map", "annotations"}
        assert scene.future_frames == future_frames


@pytest.mark.parametrize(
    "version, metrics, fields, history",
    [
        ("v2", ["ego_progress"], {"ego"}, 0),
        ("v2", ["driving_direction_compliance"], {"ego", "map", "route"}, 0),
        ("v2", ["lane_keeping"], {"ego", "map", "route"}, 0),
        (
            "v2",
            ["traffic_light_compliance"],
            {"ego", "map", "route", "traffic_lights"},
            0,
        ),
        ("v1", ["history_comfort"], {"ego"}, 0),
        ("v2", ["history_comfort"], {"ego"}, 0),
        (
            "v2",
            ["score"],
            {"ego", "map", "annotations", "route", "traffic_lights"},
            0,
        ),
    ],
)
def test_requirements_include_the_selected_route_light_and_history_evidence(
    version, metrics, fields, history
):
    evaluator = ProposalScoreEvaluator(
        T4NavSimScorerConfig(device="cpu", version=version, metric_names=metrics)
    )
    scene = evaluator.episode_requirements.planning_records.planning_scene
    assert scene.fields == fields
    assert scene.history_frames == history


@pytest.mark.parametrize("history_frames", [0, 1, 2, 5, 10])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_history_comfort_accepts_short_and_zero_history(history_frames, device):
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    current = record()
    scene = current.planning_scene
    scene = scene.slice_time(scene.current_index - history_frames, len(scene.timestamps_ns))
    evaluator = ProposalScoreEvaluator(
        T4NavSimScorerConfig(
            device=device,
            version="v2",
            metric_names=["history_comfort"],
            human_penalty_filter=False,
        )
    )
    assert scene.current_index == history_frames
    assert evaluator.episode_requirements.planning_records.planning_scene.history_frames == 0
    result = evaluator.evaluate_episode(
        EpisodeEvaluatorInput(planning_records=(replace(current, planning_scene=scene),))
    )
    assert result.metrics == {"history_comfort": 1.0}
