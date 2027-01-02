"""The debug picture and series of a scored drive."""

import json

import numpy as np
import pytest
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.cli import main
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.debug_images import write_debug_images, write_debug_video
from e2e_devkit.evaluation.evaluators.driving_quality.drac import DracEvaluator
from e2e_devkit.evaluation.evaluators.driving_quality.speed_limit import SpeedLimitEvaluator
from e2e_devkit.evaluation.evaluators.driving_quality.sudden_speed_change import (
    SuddenAccelerationEvaluator,
    SuddenBrakingEvaluator,
)
from e2e_devkit.evaluation.evaluators.driving_quality.time_to_collision import (
    TimeToCollisionEvaluator,
)
from e2e_devkit.evaluation.evaluators.driving_quality.unnecessary_stop import (
    UnnecessaryStopEvaluator,
)
from e2e_devkit.evaluation.evaluators.driving_quality.weaving import WeavingEvaluator
from e2e_devkit.evaluation.recording import EvaluationCase, EvaluationRunWriter
from tests.evaluation.evaluators.driving_quality.test_speed_limit import driving, posted_road
from tests.fixtures.margin import RIGHT, ROAD, road_user
from tests.fixtures.margin import scene as ttc_scene


def test_writes_a_picture_and_its_series(tmp_path):
    scene = driving(12.5, RIGHT, posted_road()[0])
    evaluator = SpeedLimitEvaluator()
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=scene))
    case = EvaluationCase(case_id="drive", executed_scene=scene, reference_scene=scene)

    assert write_debug_images(tmp_path, case, "speed_limit", evaluator, result)
    assert (tmp_path / "drive" / "speed_limit.png").stat().st_size > 0
    series = json.loads((tmp_path / "drive" / "speed_limit.json").read_text())
    assert series["metrics"] == result.metrics


def test_other_evaluators_draw_nothing(tmp_path):
    case = EvaluationCase(case_id="drive")
    assert not write_debug_images(tmp_path, case, "other", object(), None)


def test_evaluate_command_writes_the_pictures(tmp_path):
    writer = EvaluationRunWriter(tmp_path / "run")
    scene = driving(12.5, RIGHT, posted_road()[0])
    writer.append(EvaluationCase(case_id="drive", executed_scene=scene, reference_scene=scene))
    run = writer.finish()
    config = tmp_path / "speed_limit.yaml"
    config.write_text("evaluators:\n  speed_limit:\n    type: speed_limit\n")
    output = tmp_path / "scores"

    argv = ["evaluate", "--run", str(run), "--config", str(config), "--output-dir", str(output)]
    assert main([*argv, "--debug-images", "--debug-videos"]) == 0
    assert (output / "debug" / "drive" / "speed_limit.png").is_file()
    assert (output / "debug" / "drive" / "speed_limit.mp4").stat().st_size > 0


def test_writes_the_time_to_collision_graph_and_marked_video(tmp_path):
    poses = np.column_stack([np.arange(22.0), np.full(22, RIGHT), np.zeros(22)])
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(22))
    executed = ttc_scene(poses, [car])
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = TimeToCollisionEvaluator(device="cpu")
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    assert write_debug_images(tmp_path, case, "ttc", evaluator, result)
    assert write_debug_video(tmp_path, case, "ttc", evaluator, result)

    assert result.diagnostics["time_to_collision"]["track_ids"][-1] == "car"
    assert (tmp_path / "drive" / "ttc.png").stat().st_size > 0
    assert (tmp_path / "drive" / "ttc.mp4").stat().st_size > 0


def test_writes_the_drac_graph_and_marked_video(tmp_path):
    poses = np.column_stack([np.arange(22.0), np.full(22, RIGHT), np.zeros(22)])
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(22))
    executed = ttc_scene(poses, [car])
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = DracEvaluator(device="cpu")
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    assert write_debug_images(tmp_path, case, "drac", evaluator, result)
    assert write_debug_video(tmp_path, case, "drac", evaluator, result)

    assert (tmp_path / "drive" / "drac.png").stat().st_size > 0
    assert (tmp_path / "drive" / "drac.mp4").stat().st_size > 0


@pytest.mark.parametrize("evaluator_type", [TimeToCollisionEvaluator, DracEvaluator])
def test_draws_a_drive_that_never_closes_in_on_anyone(tmp_path, evaluator_type):
    poses = np.column_stack([np.arange(22.0), np.full(22, RIGHT), np.zeros(22)])
    executed = ttc_scene(poses, [])
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = evaluator_type(device="cpu")
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    assert write_debug_images(tmp_path, case, "empty", evaluator, result)
    assert write_debug_video(tmp_path, case, "empty", evaluator, result)


def test_draws_a_drac_whose_closing_speed_exceeds_the_ego_speed(tmp_path):
    # An oncoming car: the gap closes faster than the ego drives.
    ticks = np.arange(22)
    poses = np.column_stack([ticks * 0.4, np.full(22, RIGHT), np.zeros(22)])
    car = road_user("car", PerceptionLabelV1.CAR, 30.0 - ticks * 2.0, RIGHT, ticks=ticks)
    executed = ttc_scene(poses, [car])
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = DracEvaluator(device="cpu")
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    closing = [v for v in result.diagnostics["drac"]["closing_mps"] if v is not None]
    assert max(closing) > 2.0 * 1.1
    assert write_debug_images(tmp_path, case, "drac", evaluator, result)


@pytest.mark.parametrize("offset", [RIGHT, 50.0], ids=["on the lane", "off every lane"])
def test_writes_the_weaving_graph_and_video(tmp_path, offset):
    ticks = np.arange(60)
    poses = np.column_stack([ticks * 0.5, offset + 0.4 * np.sin(ticks / 3.0), np.zeros(60)])
    executed = ttc_scene(poses, [], map_data=ROAD)
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = WeavingEvaluator()
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    assert write_debug_images(tmp_path, case, "weaving", evaluator, result)
    assert write_debug_video(tmp_path, case, "weaving", evaluator, result)


@pytest.mark.parametrize("evaluator_type", [SuddenAccelerationEvaluator, SuddenBrakingEvaluator])
def test_writes_the_sudden_speed_change_graph_and_video(tmp_path, evaluator_type):
    poses = np.column_stack([np.arange(22.0) ** 2 * 0.02, np.full(22, RIGHT), np.zeros(22)])
    executed = ttc_scene(poses, [])
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = evaluator_type()
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    assert write_debug_images(tmp_path, case, "speed", evaluator, result)
    assert write_debug_video(tmp_path, case, "speed", evaluator, result)


def test_writes_the_unnecessary_stop_graph_and_video(tmp_path):
    poses = np.column_stack([np.minimum(np.arange(40.0), 10.0), np.full(40, RIGHT), np.zeros(40)])
    executed = ttc_scene(poses, [], map_data=ROAD)
    case = EvaluationCase(case_id="drive", executed_scene=executed, reference_scene=executed)
    evaluator = UnnecessaryStopEvaluator(device="cpu")
    result = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=case.executed_scene))

    assert write_debug_images(tmp_path, case, "stop", evaluator, result)
    assert write_debug_video(tmp_path, case, "stop", evaluator, result)
