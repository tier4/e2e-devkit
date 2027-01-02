"""The examples under docs/examples load with the constructors real jobs use, and show the defaults."""

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from e2e_devkit.cli.options import RUN_KEYS
from e2e_devkit.common.errors import DevkitError
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluator
from e2e_devkit.evaluation.evaluators.builders import (
    BUILTINS,
    build_evaluators,
    evaluator_class,
    reads_reference,
)
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import LaneGoalConfig
from e2e_devkit.evaluation.evaluators.lead_departure.evaluator import LeadDepartureConfig
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginConfig
from e2e_devkit.evaluation.evaluators.yield_crossing.evaluator import YieldCrossingConfig
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.runtime.scoring_identity import scoring_identity

EXAMPLES = Path(__file__).resolve().parents[3] / "docs" / "examples"
EVALUATORS = sorted((EXAMPLES / "evaluators").glob("*.yaml"))
CLOSED_LOOP = {
    "yield_crossing": YieldCrossingConfig,
    "margin": MarginConfig,
    "lane_goal": LaneGoalConfig,
    "lead_departure": LeadDepartureConfig,
}
#: Options an evaluator cannot do without.
REQUIRED = {"turn_indicator": ("expected",)}


def entry(path):
    """The example's one `(instance name, options)`."""
    ((name, options),) = yaml.safe_load(path.read_text())["evaluators"].items()
    return name, options


def test_each_builtin_has_one_example_named_by_its_type():
    assert sorted(path.stem for path in EVALUATORS) == sorted(BUILTINS)
    assert all(entry(path)[1]["type"] == path.stem for path in EVALUATORS)


@pytest.mark.parametrize("path", EVALUATORS, ids=lambda path: path.stem)
def test_an_example_lists_every_option_at_its_default(path):
    """Copying an example changes nothing: its settings, and so its scoring fingerprint, are
    those of the bare type, and it leaves no option out."""
    name, options = entry(path)
    bare = {key: options[key] for key in ("type", *REQUIRED.get(path.stem, ()))}
    devkit = {"commit": "a" * 40, "dirty": False, "version": "1.0"}
    shown = scoring_identity({name: options}, devkit=devkit)
    default = scoring_identity({name: bare}, devkit=devkit)
    assert shown["evaluators"][name]["settings"] == default["evaluators"][name]["settings"]
    assert shown["fingerprint"] == default["fingerprint"]
    assert set(default["evaluators"][name]["settings"]) - {"type"} <= set(options)


@pytest.mark.parametrize("path", EVALUATORS, ids=lambda path: path.stem)
def test_a_whole_number_option_scores_the_same_written_as_an_integer(path):
    """YAML reads `8` as an int and `8.0` as a float: both, and leaving the option out at its
    default, are one setting and one scoring fingerprint, so merged ranks agree."""
    name, options = entry(path)
    devkit = {"commit": "a" * 40, "dirty": False, "version": "1.0"}
    shown = scoring_identity({name: options}, devkit=devkit)["fingerprint"]
    whole = {
        key: int(value)
        for key, value in options.items()
        if isinstance(value, float) and value.is_integer()
    }
    if not whole:
        pytest.skip("no whole-number float option")
    as_int = scoring_identity({name: {**options, **whole}}, devkit=devkit)["fingerprint"]
    assert as_int == shown, sorted(whole)


def test_every_builtin_says_whether_it_reads_the_recorded_ego_future():
    reading = {kind for kind in BUILTINS if reads_reference(kind)}
    assert all(type(reads_reference(kind)) is bool for kind in BUILTINS)
    assert reading == {
        "arrival",
        "stop_overshoot",
        "lane_change",
        "prediction_error",
        "trajectory_hit",
        "proposal_score",
        "yield_crossing",
        "margin",
        "lane_goal",
    }
    with pytest.raises(KeyError):
        reads_reference("no_such_type")


def test_every_episode_evaluator_says_whether_it_takes_a_device_setting():
    for path in EVALUATORS:
        for name, spec in yaml.safe_load(path.read_text())["evaluators"].items():
            if not issubclass(evaluator_class(spec["type"]), EpisodeEvaluator):
                continue
            settings = {name: {**spec, "device": "cpu"}}
            if evaluator_class(spec["type"]).takes_device:
                build_evaluators(settings)
            else:
                with pytest.raises(DevkitError, match="device"):
                    build_evaluators(settings)
    episodes = [kind for kind in BUILTINS if issubclass(evaluator_class(kind), EpisodeEvaluator)]
    assert {kind for kind in episodes if not evaluator_class(kind).takes_device} == {
        "lead_departure",
        "simulation_health",
        "speed_limit",
        "sudden_acceleration",
        "sudden_braking",
        "weaving",
    }


@pytest.mark.parametrize("path", EVALUATORS, ids=lambda path: path.stem)
def test_example_parameters_build_real_evaluator(path):
    _, options = entry(path)
    evaluator = next(iter(build_evaluators(dict([entry(path)])).values()))
    if path.stem == "simulation_health":
        assert evaluator.episode_requirements.simulation_context is not None
        assert evaluator.aggregate([])["completion_rate"] is None
        return
    if path.stem in (
        "road_user_contact",
        "speed_limit",
        "time_to_collision",
        "drac",
        "weaving",
        "sudden_acceleration",
        "sudden_braking",
        "unnecessary_stop",
    ):
        assert evaluator.episode_requirements.executed_scene is not None
        assert evaluator.aggregate([]) == {}
        return
    if path.stem in CLOSED_LOOP:
        config = CLOSED_LOOP[path.stem]
        assert evaluator.episode_requirements.executed_scene is not None
        assert evaluator.aggregate([])["num_episodes"] == 0
        assert set(options) == {"type", *(field.name for field in fields(config))}
        assert evaluator.config == config(
            **{key: options[key] for key in REQUIRED.get(path.stem, ())}
        )
        return
    if path.stem == "proposal_score":
        assert evaluator.episode_requirements.planning_records is not None
        assert evaluator.aggregate([]) == {"num_scenes": 0}
    else:
        assert evaluator.requirements is not None
        assert evaluator.aggregate([]) == {}
    assert evaluator.evaluate_batch([]) == []
    if hasattr(evaluator, "defaults"):  # a behavior evaluator
        expected = {"type", "horizon_s", *evaluator.defaults}
        if evaluator.geometry:
            expected.add("map_range_m")
        assert set(options) == expected


def test_tool_sample_explains_complete_configuration():
    settings = yaml.safe_load((EXAMPLES / "scene_open_loop.yaml").read_text())
    launcher_fields = set(RUN_KEYS)
    alternate_input = {"source"}
    assert (
        set(settings)
        == {field.name for field in fields(SceneOpenLoopConfig)} - launcher_fields - alternate_input
    )
    config = SceneOpenLoopConfig(**settings, output="out")
    assert config.batch_size > 0
    assert "revision" not in config.driver
    source_settings = {key: value for key, value in settings.items() if key != "input"}
    source_settings["source"] = {
        "factory": "e2e_devkit.data.t4.source:SceneSource",
        "kwargs": {"path": "windows.json"},
    }
    assert SceneOpenLoopConfig(**source_settings, output="out").input is None


def test_proposal_example_builds_without_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = yaml.safe_load((EXAMPLES / "evaluators/proposal_score.yaml").read_text())
    assert build_evaluators(settings["evaluators"])["epdms"].config.device == "cpu"


def test_closed_loop_example_shows_every_key_the_job_takes():
    from e2e_devkit.evaluation.closed_loop.job import (
        CONFIG_KEYS,
        INPUT_KEYS,
        SIMULATOR_KEYS,
        PassRules,
    )
    from e2e_devkit.evaluation.closed_loop.mining import LabelRules, MiningRules
    from e2e_devkit.evaluation.closed_loop.rollout import Perturbation
    from e2e_devkit.evaluation.runtime.inference_identity import inference_identity
    from e2e_devkit.sim.batched.executors import ExecutorSpec

    job = yaml.safe_load((EXAMPLES / "closed_loop.yaml").read_text())
    # The sensors read are the Driver adapter's own, so the job has no sensors key.
    assert set(job) == CONFIG_KEYS
    assert set(job["input"]) == INPUT_KEYS and set(job["simulator"]) == SIMULATOR_KEYS
    assert inference_identity(job["driver"])["model_revision"] is None
    assert ExecutorSpec(**job["executor"]).name == "placed"
    assert [Perturbation(**p) for p in job["perturbations"]] == [Perturbation()]
    assert PassRules.read(job["pass_conditions"]).default["red_light_violation"] is False
    assert MiningRules.read(job["mining"]) == MiningRules(label=LabelRules())


def test_executed_scenes_example_holds_one_closed_loop_judge_of_each_type():
    from e2e_devkit.common.artifact_io import read_config
    from e2e_devkit.evaluation.closed_loop.executed_scenes import judge_settings

    assert set(judge_settings(read_config(EXAMPLES / "executed_scenes.yaml"), "cpu")) == set(
        CLOSED_LOOP
    )


def test_the_open_loop_command_accepts_its_example(monkeypatch, tmp_path):
    """The example runs as written: the command loads it and hands the job its config."""
    from e2e_devkit.cli import main
    from e2e_devkit.evaluation.open_loop import job

    seen = []
    monkeypatch.setattr(job, "run", lambda config: seen.append(config) or {})
    monkeypatch.setattr(job, "merge", lambda config: {"errors": 0})
    example = str(EXAMPLES / "scene_open_loop.yaml")
    assert main(["evaluate-scene-open-loop", example, "--output-dir", str(tmp_path)]) == 0
    assert seen[0].rank == 0 and seen[0].world_size == 1
    assert seen[0].output == str(tmp_path)
