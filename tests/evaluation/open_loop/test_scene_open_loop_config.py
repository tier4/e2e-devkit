"""The Scene open-loop configuration: explicit input coverage, and the CLI dispatching it."""

import json
import subprocess
import sys

import pytest
import yaml

from e2e_devkit.cli import main as cli_main
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.runner import EvaluationRunner

VALID = {
    "source": {"factory": "toy:Source"},
    "driver": {"factory": "toy:Planner"},
    "evaluators": {"error": {"type": "prediction_error"}},
    "output": "out",
}


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ({"batch_size": 1.5}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"rank": 0.5}, "rank"),
        ({"world_size": True}, "world_size"),
        ({"rank": 2, "world_size": 2}, "rank"),
        ({"source": "toy:Source"}, "source"),
        ({"driver": {"factory": 3}}, "driver.factory"),
        ({"driver": {"factory": "toy:P", "kwargs": [1]}}, "driver.kwargs"),
        ({"case_policy": ["x"]}, "case_policy"),
        ({"span_policy": {"factory": 3}}, "span_policy.factory"),
        ({"output": 3}, "output"),
        ({"device": None}, "device"),
        ({"visualize": True}, "visualize"),
    ],
)
def test_constructor_rejects_bad_types(override, field):
    with pytest.raises(ValueError, match=field):
        SceneOpenLoopConfig(**{**VALID, **override})


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ([], "evaluators"),
        ({1: {"type": "prediction_error"}}, "evaluators key"),
        ({"": {"type": "prediction_error"}}, "evaluators key"),
        ({"error": [["type", "prediction_error"]]}, "evaluators.error"),
        ({"error": {}}, "evaluators.error.type"),
        ({"error": {"type": 1}}, "evaluators.error.type"),
        ({"error": {"type": "missing_metric"}}, "evaluators.error.type"),
    ],
)
def test_runner_and_open_loop_reject_invalid_evaluator_settings(settings, field):
    """Replay and live jobs reject the same malformed evaluator settings."""
    with pytest.raises(ValueError, match=field):
        EvaluationRunner(settings)
    with pytest.raises(ValueError, match=field):
        SceneOpenLoopConfig(**{**VALID, "evaluators": settings})


def test_valid_config_keeps_values():
    config = SceneOpenLoopConfig(**VALID, tag_groups=["lateral"], batch_size=2)
    assert config.tag_groups == ("lateral",) and config.batch_size == 2


@pytest.mark.parametrize(
    ("extra", "devices"),
    [
        ({"batch_size": 1.5}, []),
        ({"world_size": True}, []),
        ({"rank": 0.5}, []),
        ({"batch_size": 1.5}, ["--launch-ranks", "2"]),
        # Where and how the job runs are options, never config keys.
        ({"output": "elsewhere"}, []),
        ({"device": "cpu"}, []),
    ],
)
def test_cli_rejects_before_side_effects(tmp_path, extra, devices):
    output = tmp_path / "results"
    output.mkdir()
    marker = output / "report.json"
    marker.write_text("{}")
    path = tmp_path / "config.yaml"
    job_file = {key: value for key, value in VALID.items() if key != "output"}
    path.write_text(yaml.safe_dump({**job_file, **extra}))
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "e2e_devkit.cli",
            "evaluate-scene-open-loop",
            str(path),
            "--output-dir",
            str(output),
            *devices,
        ],
        text=True,
        capture_output=True,
        timeout=90,
    )
    field = next(iter(extra))
    assert process.returncode != 0
    assert field in process.stderr
    assert json.loads(marker.read_text()) == {}
    assert sorted(p.name for p in output.iterdir()) == ["report.json"]


def test_standard_dataset_input_needs_no_source_factory():
    settings = {k: v for k, v in VALID.items() if k != "source"}
    config = SceneOpenLoopConfig(**settings, input={"data_list": "lists/open.json"})
    assert config.source["factory"] == "e2e_devkit.evaluation.open_loop.datalist:OpenLoopDataList"
    assert config.source["kwargs"] == {"path": "lists/open.json"}
    with pytest.raises(ValueError, match="exactly one"):
        SceneOpenLoopConfig(**VALID, input={"data_list": "lists/open.json"})
    with pytest.raises(ValueError, match="exactly one"):
        SceneOpenLoopConfig(**settings)


@pytest.mark.parametrize("validate", [False, True])
def test_standard_input_preserves_explicit_scene_validation_policy(validate):
    config = SceneOpenLoopConfig(
        input={"data_list": "lists/open.json", "validate": validate},
        driver={"factory": "example:driver"},
        output="out",
        evaluators={"trajectory": {"type": "prediction_error"}},
    )
    assert config.source["kwargs"] == {"path": "lists/open.json", "validate": validate}


@pytest.mark.parametrize("action", ["all", "merge"])
def test_cli_dispatches_public_configuration(tmp_path, monkeypatch, action):
    settings = {
        "source": {},
        "driver": {},
        "evaluators": {"error": {"type": "prediction_error"}},
        "visualize": "none",
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(settings))
    seen = []
    monkeypatch.setattr(job, "run", lambda config: seen.append((config, "run")) or {"errors": 0})
    monkeypatch.setattr(
        job, "merge", lambda config: seen.append((config, "merge")) or {"errors": 0}
    )
    assert (
        main([str(config_path), "--output-dir", str(tmp_path / "results"), "--action", action]) == 0
    )
    config, ran = seen[0]
    assert type(config) is SceneOpenLoopConfig
    assert ran == {"all": "run", "merge": "merge"}[action]


def main(argv):
    return cli_main(["evaluate-scene-open-loop", *argv])


def test_standard_input_can_be_replaced_without_becoming_two_inputs():
    from dataclasses import replace

    config = SceneOpenLoopConfig(
        input={"data_list": "lists/open.json", "validate": False},
        driver={"factory": "example:driver"},
        output="first",
        evaluators={"trajectory": {"type": "prediction_error"}},
    )
    copied = replace(config, output="second", rank=1, world_size=2)
    assert copied.input is None
    assert (
        copied.source
        == config.source
        == {
            "factory": "e2e_devkit.evaluation.open_loop.datalist:OpenLoopDataList",
            "kwargs": {"path": "lists/open.json", "validate": False},
        }
    )
    assert (copied.output, copied.rank, copied.world_size) == ("second", 1, 2)
    assert (config.output, config.rank, config.world_size) == ("first", 0, 1)
