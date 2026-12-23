"""Strategy-declared reads retain Source, cache and coverage ownership."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from t4scene.requirements import SceneRequirements

from e2e_devkit.cli import main
from e2e_devkit.drivers.contract import ModelDriver
from e2e_devkit.evaluation.base.evaluator import Evaluator as BaseEvaluator
from e2e_devkit.evaluation.base.evaluator import EvaluatorRequirements, EvaluatorResult
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.results import case_records
from tests.fixtures.planners import Model, SensorAdapter, Source


class Evaluator(BaseEvaluator):
    requirements = None

    def __init__(self, *, fields=(), optional_fields=(), history=0, future=0):
        self.requirements = EvaluatorRequirements(
            planning_scene=SceneRequirements(
                fields=frozenset(fields),
                optional_fields=frozenset(optional_fields),
                history_frames=history,
                future_frames=future,
            )
        )

    def evaluate(self, inputs):
        return EvaluatorResult(metrics={"value": 1.0})

    def aggregate(self, results):
        return {"value": {"mean": 1.0, "count": len(results)}}


def build_driver(*, sensor, history, future=0, device, marker=None):
    if marker is not None:
        with Path(marker).open("a") as stream:
            stream.write(device + "\n")
    return ModelDriver(Model(), SensorAdapter(sensor, history, future))


def run_job(tmp_path, monkeypatch, *, source, adapter, evaluator=None, **settings):
    config = SceneOpenLoopConfig(
        source={"factory": "source"},
        driver={"factory": "driver"},
        evaluators={"check": {"type": "departure"}},
        output=str(tmp_path),
        **settings,
    )
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runner.build_evaluators",
        lambda _: {"check": evaluator or Evaluator()},
    )
    driver = ModelDriver(Model(), adapter)
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: driver if kwargs else source,
    )
    return job.run(config)


@pytest.mark.parametrize("sensor,history", [("cameras", 3), ("lidar", 7)])
def test_driver_evaluator_and_visualization_fields_are_added(
    tmp_path, monkeypatch, sensor, history
):
    source = Source(history=history)
    adapter = SensorAdapter(sensor, history)
    report = run_job(
        tmp_path,
        monkeypatch,
        source=source,
        adapter=adapter,
        evaluator=Evaluator(fields={"goal"}),
        visualize="failures",
    )
    assert report["errors"] == 0
    assert source.reads == [frozenset({"ego", sensor, "goal", "map", "annotations"})]
    assert adapter.seen[0].current_index == history
    assert len(adapter.seen[0].timestamps_ns) == history + 1


@pytest.mark.parametrize("dimension", ["history", "future"])
def test_window_checks_do_not_extend_the_source(tmp_path, monkeypatch, dimension):
    available, driver = 6, 7
    source = Source(**{dimension: available})
    adapter = SensorAdapter(
        "lidar", driver if dimension == "history" else 0, driver if dimension == "future" else 0
    )
    report = run_job(
        tmp_path,
        monkeypatch,
        source=source,
        adapter=adapter,
        visualize="none",
    )
    assert report["errors"] == 1
    (row,) = case_records(tmp_path / "rank-0").values()
    assert f"{dimension} {available}/{driver}" in row["errors"]["runtime.prediction"]
    assert "configure the Source window accordingly" in row["errors"]["runtime.prediction"]


def test_evaluator_coverage_is_validated_on_the_original_scene(tmp_path, monkeypatch):
    report = run_job(
        tmp_path,
        monkeypatch,
        source=Source(future=3),
        adapter=SensorAdapter("lidar", 3, 2),
        evaluator=Evaluator(future=4),
        visualize="none",
    )
    assert report["errors"] == 1
    (row,) = case_records(tmp_path / "rank-0").values()
    assert "future 3/4" in row["errors"]["evaluator.check"]
    assert "configure the Source window accordingly" in row["errors"]["evaluator.check"]
    assert "runtime.prediction" not in row["errors"]


def test_declared_missing_sensor_is_not_silently_dropped(tmp_path, monkeypatch):
    report = run_job(
        tmp_path,
        monkeypatch,
        source=Source(omit={"lidar"}),
        adapter=SensorAdapter("lidar", 7),
        visualize="none",
    )
    assert report["errors"] == 1
    (row,) = case_records(tmp_path / "rank-0").values()
    assert "missing Scene field: lidar" in row["errors"]["runtime.prediction"]


@pytest.mark.parametrize("goal_present", [False, True])
@pytest.mark.parametrize("owner", ["driver", "evaluator"])
def test_optional_goal_is_requested_without_rejecting_its_absence(
    tmp_path, monkeypatch, goal_present, owner
):
    source = Source(history=3, omit=() if goal_present else {"goal"})
    adapter = SensorAdapter("lidar", 3)
    if owner == "driver":
        adapter.required = replace(adapter.required, optional_fields=frozenset({"goal"}))
    evaluator = Evaluator(optional_fields={"goal"} if owner == "evaluator" else ())
    report = run_job(
        tmp_path, monkeypatch, source=source, adapter=adapter, evaluator=evaluator, visualize="none"
    )
    assert report["errors"] == 0
    assert "goal" in source.reads[0]
    assert (adapter.seen[0].goal_pose_3d is not None) == goal_present


def test_validated_cache_keeps_its_adapter_owned_coverage_policy(tmp_path, monkeypatch):
    source = Source(history=0, future=0, cached=True)
    report = run_job(
        tmp_path,
        monkeypatch,
        source=source,
        adapter=SensorAdapter("lidar", 30, 80, cached=True),
        visualize="none",
    )
    assert report["errors"] == 0
    assert source.reads == [frozenset({"ego", "lidar", "model_data"})]


def test_invalid_cache_is_still_rejected_by_the_adapter(tmp_path, monkeypatch):
    source = Source(history=0, future=0, cached=True)
    read = source.get_scene
    monkeypatch.setattr(
        source,
        "get_scene",
        lambda index, **kwargs: replace(read(index, **kwargs), model_data={"cache": "invalid"}),
    )
    report = run_job(
        tmp_path,
        monkeypatch,
        source=source,
        adapter=SensorAdapter("lidar", 30, 80, cached=True),
        visualize="none",
    )
    assert report["errors"] == 1
    (row,) = case_records(tmp_path / "rank-0").values()
    assert "invalid prepared cache" in row["errors"]["runtime.prediction"]


def test_merge_does_not_construct_inference_resources(tmp_path, monkeypatch):
    source = Source()
    evaluator = Evaluator(fields={"goal"})
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runner.build_evaluators", lambda _: {"check": evaluator}
    )
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        evaluators={"check": {"type": "departure"}},
        output=str(tmp_path),
        visualize="none",
    )
    driver = ModelDriver(Model(), SensorAdapter("lidar", 7))
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: driver if kwargs else source,
    )
    assert job.run(config)["errors"] == 0
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda *args, **kw: pytest.fail("merge opened a resource"),
    )
    assert job.merge(config)["errors"] == 0


@pytest.mark.parametrize("sensor,history", [("cameras", 3), ("lidar", 7)])
def test_spawned_strategies_keep_empty_ranks(tmp_path, sensor, history):
    module = "tests.evaluation.open_loop.test_driver_loading"
    output, marker = tmp_path / "results", tmp_path / "driver-starts.txt"
    config = {
        "source": {"factory": f"{module}:Source", "kwargs": {"history": history}},
        "driver": {
            "factory": f"{module}:build_driver",
            "kwargs": {
                "sensor": sensor,
                "history": history,
                "marker": str(marker),
            },
        },
        "evaluators": {"error": {"type": "prediction_error", "horizon_s": 0.1}},
        "visualize": "none",
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    command = ["evaluate-scene-open-loop", str(path), "--output-dir", str(output)]
    assert main([*command, "--launch-ranks", "2"]) == 0
    assert marker.read_text() == "cpu\n"
    original = json.loads((output / "report.json").read_text())
    assert original["completed"] == 1 and original["errors"] == 0
    assert json.loads((output / "rank-1/summary.json").read_text())["completed"] == 0
