"""Declarative proposal scoring uses real predictions and job-owned context, through the actual YAML job with timestamp-preserving Protobuf Sources."""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from e2e_devkit.cli import main as cli_main
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.evaluators.builders import build_evaluators
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.results import (
    ResultWriter,
    case_records,
    stored_results,
    summarize,
)
from e2e_devkit.evaluation.open_loop.runner import (
    OpenLoopCase,
    SceneBatchOpenLoopRunner,
)
from e2e_devkit.evaluation.runner import EvaluationRunner
from tests.fixtures.open_loop import Driver, Source, observed_record, record


def settings(tmp_path, device="cpu", recording_count=1):
    return {
        "source": {
            "factory": f"{__name__}:Source",
            "kwargs": {"recording_count": recording_count},
        },
        "driver": {"factory": f"{__name__}:Driver"},
        "batch_size": 2,
        "visualize": "none",
        "evaluators": {
            "arrival": {"type": "arrival", "horizon_s": 4.0},
            "epdms": {
                "type": "proposal_score",
                "version": "v2",
                "observation_interval_s": 0.1,
                "device": device,
                "metric_names": ["score", "extended_comfort", "history_comfort"],
                "human_penalty_filter": False,
            },
            "slow": {
                "type": "proposal_score",
                "version": "v2",
                "observation_interval_s": 0.5,
                "device": device,
                "metric_names": ["extended_comfort"],
                "human_penalty_filter": False,
            },
        },
    }


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("recording_count", [1, 2])
def test_yaml_infer_score_and_merge(tmp_path, device, recording_count):
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    Source.calls.clear()
    Driver.calls.clear()
    config = settings(tmp_path, device, recording_count)
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "results"
    assert main([str(path), "--output-dir", str(output)]) == 0
    assert Driver.calls == [2, 2, 2]
    records = case_records(output / "rank-0")
    assert len(records) == 6
    expected_previous = [None, "sample-0", "sample-0.1", None, "sample-0.4", "sample-0.5"]
    for case_id, previous in zip(
        [f"sample-{t}" for t in (0, 0.1, 0.2, 0.4, 0.5, 0.6)], expected_previous, strict=True
    ):
        row = records[case_id]
        assert row["errors"] == {}
        context = row["logs"]["proposal_context"]["epdms"]
        assert context["previous_token"] == previous
        for name in ("epdms", "slow"):
            anchors = row["evaluators"][name]["diagnostics"]["proposal_score"]["anchors"]
            assert [anchor["token"] for anchor in anchors] == [case_id]
            assert anchors[0]["timestamp_ns"] == row["metadata"]["frame_time_ns"]
    assert main([str(path), "--output-dir", str(output), "--action", "merge"]) == 0
    original = json.loads((output / "report.json").read_text())
    assert original["expected"] == original["completed"] == 6
    assert original["errors"] == 0
    assert original["groups"]["all"]["epdms"] == {
        "num_scenes": 6,
        "score": 0.0,
        "history_comfort": 1.0,
        "extended_comfort": 1.0,
    }
    assert original["proposal_context"]["all"] == {
        "epdms": {"observation_interval_s": 0.1, "paired": 4, "missing": 2},
        "slow": {
            "observation_interval_s": 0.5,
            "paired": 2 if recording_count == 1 else 0,
            "missing": 4 if recording_count == 1 else 6,
        },
    }
    assert all(
        {"ego", "map", "annotations", "route", "traffic_lights"} <= fields
        for fields in Source.calls
    )


def test_pairing_uses_timestamps_and_strict_missing_context_is_reported(tmp_path):
    config = settings(tmp_path)
    config["source"]["kwargs"] = {"times": [0, 0.121, 0.221]}
    config["evaluators"]["epdms"]["require_extended_comfort"] = True
    report = job.run(SceneOpenLoopConfig(**config, output=str(tmp_path / "results")))
    assert report["completed"] == 3
    assert report["errors"] == 2
    assert report["proposal_context"]["all"]["epdms"] == {
        "observation_interval_s": 0.1,
        "paired": 1,
        "missing": 2,
    }
    assert report["groups"]["all"]["epdms"]["num_scenes"] == 1
    rows = case_records(tmp_path / "results/rank-0").values()
    assert len(rows) == 3
    assert sum("evaluator.epdms" in row["errors"] for row in rows) == 2
    assert all("arrival" in row["evaluators"] for row in rows)


@pytest.mark.parametrize("failure", ["read", "predict", "same_recording"])
def test_comfort_history_after_a_failed_window(tmp_path, monkeypatch, failure):
    """Live and replay may bridge a failed prediction only within a known recording."""
    from e2e_devkit.evaluation.recording import EvaluationRunReader

    source = Source(times=(0, 0.05, 0.1))
    if failure != "same_recording":
        source.scenes[1].scene_metadata.recording_id = None
    original = Driver.drive_batch

    def read(index, *, fields):
        if failure == "read" and index == 1:
            raise OSError("missing Scene")
        return source.scenes[index]

    def predict(self, scenes):
        if any(s is source.scenes[1] for s in scenes):
            raise RuntimeError("prediction failed")
        return original(self, scenes)

    monkeypatch.setattr(source, "get_scene", read)
    monkeypatch.setattr(Driver, "drive_batch", predict)
    monkeypatch.setattr(__name__ + ".Source", lambda: source)
    config = settings(tmp_path)
    config["source"].pop("kwargs")
    config["evaluators"] = {"epdms": config["evaluators"]["epdms"]}
    live = job.run(SceneOpenLoopConfig(**config, output=str(tmp_path), recording="portable"))
    rank = tmp_path / "rank-0"
    first, failed, last = case_records(rank).values()
    assert not first["errors"] and not last["errors"]
    assert ("source" if failure == "read" else "runtime.prediction") in failed["errors"]
    replay = EvaluationRunner(config["evaluators"]).evaluate(
        EvaluationRunReader(rank / "recording/run.json")
    )
    metrics = last["evaluators"]["epdms"]["metrics"]
    assert ("extended_comfort" in metrics) == (failure == "same_recording")
    assert metrics == replay["cases"][-1]["evaluators"]["epdms"][0]["metrics"]
    counts = live["evaluator_counts"]["epdms"]
    assert counts == {"scored": 2, "errors": 0, "unavailable": 1}
    assert counts.items() <= replay["summary"]["epdms"].items()


def test_invalid_yaml_and_unsupported_evaluators_fail_before_opening_source(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="observation_interval_s"):
        build_evaluators({"bad": {"type": "proposal_score", "observation_interval_s": 0}})
    with pytest.raises(TypeError, match="unexpected keyword"):
        build_evaluators({"bad": {"type": "proposal_score", "unknown": 1}})

    class Unsupported(EpisodeEvaluator):
        """An episode evaluator other than proposal_score: open loop cannot feed it."""

        @property
        def episode_requirements(self):
            return EpisodeEvaluatorRequirements()

        def evaluate_episode(self, inputs):
            raise AssertionError("never evaluated")

        def aggregate(self, results):
            return {}

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runner.build_evaluators", lambda _: {"unsupported": Unsupported()}
    )
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda *args, **kw: pytest.fail("opened a resource"),
    )
    config = settings(tmp_path)
    with pytest.raises(ValueError, match="open loop"):
        job.run(SceneOpenLoopConfig(**config, output=str(tmp_path / "results")))


def test_serialized_missing_metric_stays_missing_in_aggregation(tmp_path):
    evaluation = EvaluationRunner(
        {"epdms": {"type": "proposal_score", "metric_names": ["ego_progress"]}}
    )
    value = EvaluatorResult(
        metrics={"ego_progress": float("nan")},
        diagnostics={
            "proposal_score": {
                "schema_version": 1,
                "version": "v2",
                "anchors": [
                    {
                        "version": "v2",
                        "timestamp_ns": 1,
                        "token": "a",
                        "metadata": {},
                        "values": {"ego_progress": float("nan")},
                    }
                ],
            }
        },
    )
    writer = ResultWriter(tmp_path)
    writer.write_result(EvaluationResult(case_id="a", evaluators={"epdms": value}), {})
    writer.flush()
    reloaded = case_records(tmp_path)["a"]
    assert reloaded["evaluators"]["epdms"]["metrics"]["ego_progress"] is None
    summary = summarize(stored_results([reloaded], evaluation), evaluation)
    assert summary["groups"]["all"]["epdms"] == {"num_scenes": 1}


def test_stale_context_is_excluded_and_out_of_order_anchors_are_rejected():
    """An expired plan cannot supply comfort context across a gap."""
    evaluation = EvaluationRunner(
        {
            "epdms": {
                "type": "proposal_score",
                "metric_names": ["extended_comfort"],
                "observation_interval_s": 0.1,
                "device": "cpu",
            }
        }
    )
    assert evaluation.requirements["epdms"].planning_scene.requested_fields == {"ego"}
    runner = SceneBatchOpenLoopRunner(driver=Driver(device="cpu"), evaluation=evaluation)
    for i in range(10):
        current = record(i / 10)
        case = OpenLoopCase(case_id=str(i), scene=current.planning_scene, evaluators=("epdms",))
        (result,) = runner.run_batch([case])
        assert not result.errors
    later = replace(case, case_id="later", scene=record(1.2).planning_scene)
    (result,) = runner.run_batch([later])
    assert result.logs["proposal_context"]["epdms"]["previous_timestamp_ns"] is None
    (earlier,) = runner.run_batch([case])
    assert "chronological" in earlier.errors["evaluator.epdms"]


def main(argv):
    return cli_main(["evaluate-scene-open-loop", *argv])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("invalid_age_ns", [None, -1, 200_000_001])
@pytest.mark.parametrize("mixed_geometry", [False, True])
def test_protobuf_previous_observations_infer_and_merge(
    tmp_path, device, invalid_age_ns, mixed_geometry
):
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    source_path = tmp_path / "source"
    writer = SceneDatasetWriter(
        source_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    original_times = []
    for index, offset in enumerate((0, 0.1, 0.2)):
        scene = observed_record(offset).planning_scene
        if mixed_geometry:
            from t4scene.data.objects import Objects, ObjectSequence
            from t4scene.taxonomy import PerceptionLabelV1

            from tests.fixtures.objects import polygon

            frames = []
            for row in range(len(scene.timestamps_ns)):
                boxes = scene.annotations.at(row).boxes
                boxes = replace(boxes, labels=np.full(len(boxes), PerceptionLabelV1.TRAILER))
                frames.append(Objects(boxes=boxes, polygons=polygon()))
            scene.annotations = ObjectSequence.from_frames(frames)
        age = invalid_age_ns if index == 1 and invalid_age_ns is not None else 40_000_000
        times = scene.timestamps_ns - age
        scene.annotations.timestamps_ns = times.copy()
        scene.ego.turn_indicator_timestamps_ns = times.copy()
        original_times.append(times)
        writer.write(scene)
    writer.finish()
    source = SceneSource(source_path)
    for index, times in enumerate(original_times):
        scene = source.get_scene(index)
        np.testing.assert_array_equal(scene.annotations.timestamps_ns, times)
        np.testing.assert_array_equal(scene.ego.turn_indicator_timestamps_ns, times)
    source.close()
    output = tmp_path / "results"
    config = {
        "source": {
            "factory": "e2e_devkit.data.t4.source:SceneSource",
            "kwargs": {"path": str(source_path)},
        },
        "driver": {"factory": f"{Driver.__module__}:Driver"},
        "batch_size": 1,
        "visualize": "none",
        "evaluators": {
            "arrival": {"type": "arrival", "horizon_s": 4.0},
            "epdms": {
                "type": "proposal_score",
                "version": "v2",
                "device": device,
                "observation_interval_s": 0.1,
                "observation_max_age_s": 0.2,
            },
        },
    }
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(config))
    errors = int(invalid_age_ns is not None)
    assert main([str(path), "--output-dir", str(output)]) == errors
    assert main([str(path), "--output-dir", str(output), "--action", "merge"]) == errors
    expected = json.loads((output / "report.json").read_text())
    assert expected["errors"] == errors
    assert expected["completed"] == 3
    assert expected["groups"]["all"]["epdms"]["num_scenes"] == 3 - errors
    assert expected["proposal_context"]["all"]["epdms"]["paired"] == 2
    rows = [row for rank in output.glob("rank-*") for row in case_records(rank).values()]
    assert len(rows) == 3
    for row in rows:
        assert "arrival" in row["evaluators"]
        if row["errors"]:
            message = (
                "future observation" if invalid_age_ns == -1 else "exceeds observation_max_age_s"
            )
            assert message in row["errors"]["evaluator.epdms"]
            assert "epdms" not in row["evaluators"]
            continue
        evidence = row["evaluators"]["epdms"]["diagnostics"]["proposal_score"]
        assert evidence["observation_max_age_s"] == 0.2
        assert [anchor["token"] for anchor in evidence["anchors"]] == [row["case_id"]]


def skip_initial_score():
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    return lambda meta: CaseOptions(
        evaluators=("arrival",) if meta.scene_id == "sample-0" else None
    )


def test_skipped_predecessor_loads_the_fields_for_the_next_plan(tmp_path):
    config = settings(tmp_path)
    config["source"]["kwargs"]["times"] = [0, 0.1]
    Source.calls.clear()
    job.run(
        SceneOpenLoopConfig(
            **config,
            output=str(tmp_path),
            case_policy={"factory": f"{__name__}:skip_initial_score"},
        )
    )
    first, second = Source.calls
    assert {"annotations", "route", "map"} <= first
    assert first == second
