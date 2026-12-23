"""Previous-message evidence preserves legacy selected-value scoring; scoring respects unavailable ego observations."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, planar_pose_3d

from e2e_devkit.data.annotations import annotations_to_boxes
from e2e_devkit.data.scene_times import require_grid_times
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import _prepare_scene
from e2e_devkit.evaluation.evaluators.proposal_score.scene_reference import (
    boxes_with_current,
    indicators_with_current,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from tests.fixtures.open_loop import observed_record
from tests.fixtures.plans import recorded_future


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("age_ns", [0, 1, 40_000_000, 200_000_000])
def test_previous_observations_score_identically_without_retiming(device, version, age_ns):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    current = observed_record()
    scene, trajectory = current.planning_scene, current.planner_output
    config = T4NavSimScorerConfig(device=device, version=version, human_penalty_filter=False)
    scorer = T4NavSimScorer(config)
    expected = scorer.score(trajectory, scene)
    positions = scene.annotations.values.boxes.positions.copy()
    indicators = scene.ego.turn_indicators.copy()
    times = scene.timestamps_ns - age_ns
    scene.annotations.timestamps_ns = times.copy()
    scene.ego.turn_indicator_timestamps_ns = times.copy()
    result = scorer.score(trajectory, scene)
    np.testing.assert_equal(result.as_dict(), expected.as_dict())
    np.testing.assert_array_equal(scene.annotations.values.boxes.positions, positions)
    np.testing.assert_array_equal(scene.ego.turn_indicators, indicators)
    np.testing.assert_array_equal(scene.annotations.timestamps_ns, times)
    np.testing.assert_array_equal(scene.ego.turn_indicator_timestamps_ns, times)
    found, rows, _ = boxes_with_current(scene)  # a BoxWindow
    np.testing.assert_array_equal(
        found.positions[rows == 0],
        annotations_to_boxes(
            scene.annotations.at(scene.current_index), polygon_policy="filter"
        ).positions,
    )
    np.testing.assert_array_equal(indicators_with_current(scene), indicators[scene.current_index :])


@pytest.mark.parametrize("offset_ns", [141, 736, 1000])
def test_annotation_skew_preserves_scores_and_original_timestamps(offset_ns):
    current = observed_record()
    scene, trajectory = current.planning_scene, current.planner_output
    metric = "time_to_collision_within_bound"
    config = T4NavSimScorerConfig(device="cpu", metric_names=[metric])
    scorer = T4NavSimScorer(config)
    expected = scorer.score(trajectory, scene)
    times = scene.timestamps_ns + offset_ns
    scene.annotations.timestamps_ns = times.copy()

    np.testing.assert_equal(scorer.score(trajectory, scene).as_dict(), expected.as_dict())
    _prepare_scene(scene, config, torch.device("cpu"), torch.float64, [metric])
    np.testing.assert_array_equal(scene.annotations.timestamps_ns, times)


@pytest.mark.parametrize(
    ("stream", "offset_ns", "max_age_s"),
    [("annotations", 1001, 0.2), ("annotations", 1, 0), ("indicator", 1, 0.2)],
)
def test_future_observation_outside_tolerance_fails_at_both_boundaries(
    stream, offset_ns, max_age_s
):
    current = observed_record()
    scene = current.planning_scene
    times = scene.timestamps_ns + offset_ns
    if stream == "annotations":
        scene.annotations.timestamps_ns = times
        metric = "time_to_collision_within_bound"
    else:
        scene.ego.turn_indicator_timestamps_ns = times
        metric = "lane_keeping"
    config = T4NavSimScorerConfig(
        device="cpu", metric_names=[metric], observation_max_age_s=max_age_s
    )
    with pytest.raises(ValueError, match="contains a future observation"):
        T4NavSimScorer(config).score(current.planner_output, scene)
    with pytest.raises(ValueError, match="contains a future observation"):
        _prepare_scene(scene, config, torch.device("cpu"), torch.float64, [metric])


@pytest.mark.parametrize("stream", ["annotations", "indicator"])
@pytest.mark.parametrize("max_age_s", [0, 0.05, 0.2, 0.4])
def test_expired_observations_fail_at_the_boundary(stream, max_age_s):
    current = observed_record()
    scene = current.planning_scene
    times = scene.timestamps_ns - round(max_age_s * 1e9) - 1
    if stream == "annotations":
        scene.annotations.timestamps_ns = times
        metric = "time_to_collision_within_bound"
    else:
        scene.ego.turn_indicator_timestamps_ns = times
        metric = "lane_keeping"
    config = T4NavSimScorerConfig(
        device="cpu", metric_names=[metric], observation_max_age_s=max_age_s
    )
    with pytest.raises(ValueError, match="exceeds observation_max_age_s"):
        T4NavSimScorer(config).score(current.planner_output, scene)
    with pytest.raises(ValueError, match="exceeds observation_max_age_s"):
        _prepare_scene(scene, config, torch.device("cpu"), torch.float64, [metric])


def test_missing_times_remain_legacy_and_strict_grid_consumers_stay_strict():
    current = observed_record()
    scene = current.planning_scene
    config = T4NavSimScorerConfig(device="cpu", human_penalty_filter=False)
    scorer = T4NavSimScorer(config)
    expected = scorer.score(current.planner_output, scene)
    times = np.ma.array(scene.timestamps_ns + 1, mask=True)
    times[scene.current_index] = scene.timestamps_ns[scene.current_index] - 1
    scene.annotations.timestamps_ns = times
    scene.ego.turn_indicator_timestamps_ns = times.copy()
    np.testing.assert_equal(
        scorer.score(current.planner_output, scene).as_dict(),
        expected.as_dict(),
    )
    with pytest.raises(ValueError, match="aligned to Scene rows"):
        require_grid_times(scene, times, name="synchronized consumer")
    # A tighter declared policy is enforced, without changing Source timestamps.
    strict = T4NavSimScorer(replace(config, observation_max_age_s=0))
    with pytest.raises(ValueError, match="exceeds observation_max_age_s"):
        strict.score(current.planner_output, scene)


@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf")])
def test_invalid_freshness_policy_is_rejected(value):
    with pytest.raises(ValueError, match="observation_max_age_s"):
        T4NavSimScorerConfig(observation_max_age_s=value)


def test_invalid_timestamp_type_is_rejected_without_rounding():
    current = observed_record()
    current.planning_scene.annotations.timestamps_ns = (
        current.planning_scene.timestamps_ns.astype(float) + 0.5
    )
    scorer = T4NavSimScorer(T4NavSimScorerConfig(device="cpu"))
    with pytest.raises(ValueError, match="signed integer nanoseconds"):
        scorer.score(current.planner_output, current.planning_scene)


def test_scoring_respects_unavailable_ego_rows_with_backing_values():
    from e2e_devkit.data.plans import history_poses
    from e2e_devkit.evaluation.evaluators.proposal_score.scene_reference import (
        indicators_with_current,
    )

    scene = T4Scene(
        SceneMetadata("case"),
        np.array([0, 100_000_000, 200_000_000]),
        1,
        ego=EgoSequence.from_planar(
            poses=np.zeros((3, 3)),
            available=np.array([True, True, False]),
            turn_indicators=np.ones(3, dtype=int),
        ),
    )
    scene.validate()
    assert scene.frame_at(2).ego_status is None
    assert indicators_with_current(scene).tolist() == [1, None]
    with pytest.raises(ValueError, match="ego observations do not support"):
        recorded_future(scene, 1, 0.1)

    scene.ego.available[:] = [True, False, True]
    with pytest.raises(ValueError, match="ego poses are required"):
        history_poses(scene)
    # Valid surrounding observations can interpolate the missing anchor pose;
    # its backing value must never be treated as an observation.
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[:, 0] = [0, 99, 2]
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    result = recorded_future(scene, 1, 0.1, current_ego_local=True)
    np.testing.assert_allclose(result, [[1, 0, 0]])
    assert indicators_with_current(scene).tolist() == [None, 1]
