"""The debug picture and series of a scored drive."""

import json

from e2e_devkit.cli import main
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.debug_images import write_debug_images
from e2e_devkit.evaluation.evaluators.driving_quality.speed_limit import SpeedLimitEvaluator
from e2e_devkit.evaluation.recording import EvaluationCase, EvaluationRunWriter
from tests.evaluation.evaluators.driving_quality.test_speed_limit import driving, posted_road
from tests.fixtures.margin import RIGHT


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
