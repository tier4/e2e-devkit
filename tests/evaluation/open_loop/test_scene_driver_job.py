"""A model-owned Driver runs through the Scene open-loop job: its Source, inference,
identities and failures."""

import threading
from pathlib import Path

import numpy as np
import pytest

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import ModelDriver, Planner, SessionDriver
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.results import case_records
from e2e_devkit.evaluation.runtime.construction import factory as construct
from e2e_devkit.evaluation.runtime.inference_identity import inference_identity
from tests.fixtures.open_loop import prediction
from tests.fixtures.scene_driver import Adapter, Model, Source, mark


def build_driver(*, device, seed=0, bad=False, marker=None):
    mark(marker, "driver")

    class ClosableDriver(ModelDriver):
        def close(self):
            mark(marker, "driver-close")

    return ClosableDriver(Model(seed, bad), Adapter())


def config(output, *, count=5, bad_index=None, marker=None, **kwargs):
    module = "tests.evaluation.open_loop.test_scene_driver_job"
    return SceneOpenLoopConfig(
        source={
            "factory": f"{module}:Source",
            "kwargs": {
                "count": count,
                "bad_index": bad_index,
                "marker": marker,
            },
        },
        driver={
            "factory": f"{module}:build_driver",
            "kwargs": {"marker": marker},
            "identity": {
                "preprocessing": {"version": "fixture-v1"},
                "sampling": {"seed": 0, "policy": "fixture-index-v1"},
            },
        },
        output=str(output),
        evaluators={"error": {"type": "prediction_error", "horizon_s": 0.2}},
        visualize="none",
        **kwargs,
    )


def saved_plans(output):
    """The evaluator results of the cases of a run that were planned, by case."""
    found = {}
    for folder in sorted(Path(output).glob("rank-*")):
        found.update(
            {
                case: record["evaluators"]
                for case, record in case_records(folder).items()
                if record["evaluators"]
            }
        )
    return found


def test_stochastic_predictions_match_across_batch_and_rank_order(tmp_path):
    single = config(tmp_path / "single", batch_size=1)
    expected = job.run(single)
    ranked = config(tmp_path / "ranked", batch_size=4, world_size=6)
    for rank in range(6):
        ranked.rank = rank
        job.run(ranked)
    merged = job.merge(ranked)
    assert saved_plans(ranked.output) == saved_plans(single.output)
    assert len(saved_plans(single.output)) == 5
    assert merged["inference_identity"] == expected["inference_identity"]


def test_source_failure_is_accounted_and_source_stays_on_reader_thread(tmp_path):
    marker = tmp_path / "lifetime.txt"
    summary = job.run(config(tmp_path / "output", bad_index=1, marker=str(marker)))
    assert summary["expected"] == 5 and summary["errors"] == 1
    assert len(saved_plans(tmp_path / "output")) == 4
    events = [line.split(":") for line in marker.read_text().splitlines()]
    reader_ids = {thread for action, thread in events if action in {"open", "read", "close"}}
    assert len(reader_ids) == 1
    assert next(thread for action, thread in events if action == "driver") not in reader_ids
    assert [action for action, _ in events].count("driver-close") == 1


def test_empty_rank_skips_model_and_checkpoint_initialization(tmp_path):
    current = config(tmp_path / "empty", count=0)
    current.driver = {
        "factory": "missing.model:build",
        "identity": {"artifacts": {"model": "/absent"}},
    }
    assert job.run(current)["expected"] == 0


@pytest.mark.parametrize("batch_size", [1, 3])
def test_stale_session_plans_fail_their_case_without_dropping_fresh_peers(
    tmp_path, monkeypatch, batch_size
):
    closed = []

    class Cached(ModelDriver):
        def finish(self, plan, scene, session):
            if scene.scene_metadata.scene_id == "case-1":
                assert plan.timestamp_ns == 200_000_000
                plan.timestamp_ns = 100_000_000
            return plan

        def close(self):
            closed.append(True)

    driver = Cached(Model(), Adapter())
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: driver if kwargs else construct(spec),
    )
    current = config(tmp_path / "output", count=3, batch_size=batch_size)
    summary = job.run(current)
    assert summary["errors"] == 1
    assert sorted(saved_plans(current.output)) == ["case-0", "case-2"]
    records = case_records(Path(current.output) / "rank-0")
    assert "Scene anchor" in records["case-1"]["errors"]["runtime.prediction"]
    assert not records["case-0"]["errors"] and not records["case-2"]["errors"]
    assert closed == [True] and not driver._sessions


@pytest.mark.parametrize("defect", ["count", "decision"])
def test_invalid_planning_outputs_fail_every_case(tmp_path, monkeypatch, defect):
    closed = []

    class InvalidDriver(SessionDriver):
        def drive_batch(self, scenes):
            if defect == "count":
                return []
            return [object() for _ in scenes]

        def close(self):
            closed.append(True)

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: InvalidDriver() if kwargs else construct(spec),
    )
    current = config(tmp_path / "output", count=2)
    assert job.run(current)["errors"] == 2
    failures = case_records(Path(current.output) / "rank-0").values()
    assert len(failures) == 2
    assert all(
        "one DriverOutput per Scene" in row["errors"]["runtime.prediction"] for row in failures
    )
    assert closed == [True]


BROKEN = {
    "requirements": (AttributeError, "fields"),
    "drive_batch is None": (TypeError, "must return a Driver"),
    "drive_batch is 42": (TypeError, "must return a Driver"),
    "prepare_map is None": (TypeError, "prepare_map must be callable"),
    "prepare_map is 42": (TypeError, "prepare_map must be callable"),
    "bind_map_resources is None": (TypeError, "bind_map_resources must be callable"),
}


@pytest.mark.parametrize("broken", list(BROKEN))
def test_invalid_scene_driver_is_closed_before_source_reads(tmp_path, monkeypatch, broken):
    marker = tmp_path / "lifetime.txt"

    class InvalidDriver(SessionDriver):
        requirements = None
        drive_batch = {
            "drive_batch is None": None,
            "drive_batch is 42": 42,
        }.get(broken, lambda self, scenes: [])

        def close(self):
            mark(marker, "driver-close")

    if broken.startswith("prepare_map"):
        InvalidDriver.prepare_map = {"prepare_map is None": None, "prepare_map is 42": 42}[broken]
    if broken.startswith("bind_map_resources"):
        InvalidDriver.bind_map_resources = None
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: InvalidDriver() if kwargs else construct(spec),
    )
    exception, error = BROKEN[broken]
    with pytest.raises(exception, match=error):
        job.run(config(tmp_path / "output", count=2, marker=str(marker)))
    actions = [line.split(":")[0] for line in marker.read_text().splitlines()]
    assert actions == ["open", "driver-close", "close"]


@pytest.mark.parametrize("member", [None, 1])
def test_a_driver_whose_close_is_not_callable_is_refused(tmp_path, monkeypatch, member):
    class InvalidDriver(SessionDriver):
        close = member

        def drive_batch(self, scenes, session_ids=None):
            return []

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: InvalidDriver() if kwargs else construct(spec),
    )
    with pytest.raises(TypeError, match="close must be callable"):
        job.run(config(tmp_path / "output", count=1))


def test_checkpoint_content_and_policy_change_identity(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights-one")
    spec = {
        "factory": "model:build",
        "identity": {
            "model_revision": "model-commit",
            "artifacts": {"planner": str(checkpoint)},
            "preprocessing": {"version": "v1", "future_signals": False},
            "sampling": {"seed": 0, "policy": "fixture-index-v1"},
        },
    }
    original = inference_identity(spec)
    assert inference_identity({**spec, "controller": {"factory": "unused:tracker"}}) == original
    checkpoint.write_bytes(b"weights-two")
    assert inference_identity(spec) != original
    checkpoint.write_bytes(b"weights-one")
    spec["identity"]["sampling"]["seed"] = 1
    assert inference_identity(spec) != original
    spec["identity"]["sampling"]["seed"] = True
    with pytest.raises(ValueError, match="seed"):
        inference_identity(spec)


def test_scene_merge_rejects_checkpoint_replacement_between_ranks(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    current = config(tmp_path / "score", count=2)
    current.driver["identity"]["artifacts"] = {"model": str(checkpoint)}
    current.world_size = 2
    for rank in range(2):
        checkpoint.write_bytes(f"weights-{rank}".encode())
        current.rank = rank
        job.run(current)
    with pytest.raises(ValueError, match="inference identities"):
        job.merge(current)


def test_explicit_future_signal_policy_keeps_future_targets_out_of_inputs():
    from dataclasses import replace

    class SignalAdapter(Adapter):
        def prepare_scene(self, scene):
            selected = super().prepare_scene(scene)
            return replace(selected, model_data={"signal": scene.model_data["signal"].copy()})

        def _build_input(self, scene):
            assert not scene.future_frames and len(scene.ego.poses) == 3
            assert set(scene.model_data) == {"signal"}
            return {"signal": float(scene.model_data["signal"][0]), "key": plan_key(scene)}

        def collate_inputs(self, inputs):
            return {
                "signals": [item["signal"] for item in inputs],
                "ids": list(range(len(inputs))),
                "keys": [item["key"] for item in inputs],
            }

    class SignalModel(Planner):
        def plan_batch(self, batch):
            return [np.array([[value, 0, 0], [value, 0, 0]]) for value in batch["signals"]]

    source = Source(count=1)
    scene = source.get_scene(0, fields={"ego", "model_data"})
    scene.model_data["signal"] = np.array([1.0])
    driver = ModelDriver(SignalModel(), SignalAdapter())
    first = driver.drive(scene).planning
    changed = scene.ego.poses_3d.copy()
    changed[3:, :2, 3] += 1000
    second = driver.drive(replace(scene, ego=replace(scene.ego, poses_3d=changed))).planning
    np.testing.assert_array_equal(first.poses, second.poses)
    scene.model_data["signal"] = np.array([2.0])
    third = driver.drive(scene).planning
    assert not np.array_equal(first.poses, third.poses)
    source.close()


class ThreadAffineDriver(SessionDriver):
    """Prepares only on the reader thread; the Scene `case-2` fails its preparation or its drive."""

    def __init__(self, *, device, at):
        super().__init__()
        self.at = at

    def prepare_batch(self, scenes):
        assert threading.current_thread().name.startswith("scene-reader"), "off the reader thread"
        if self.at == "prepare" and any(s.scene_metadata.scene_id == "case-2" for s in scenes):
            raise RuntimeError("bad input")
        return {"count": len(scenes)}

    def plan_batch(self, scenes, sessions, *, model_batch=None):
        if self.at == "drive" and any(s.scene_metadata.scene_id == "case-2" for s in scenes):
            raise RuntimeError("bad input")
        assert model_batch["count"] == len(scenes)
        return [prediction(scene=scene) for scene in scenes]


@pytest.mark.parametrize("at", ["prepare", "drive"])
def test_a_failing_batch_is_retried_with_preparation_on_the_reader_thread(tmp_path, at):
    # Two batches: the retry of the first queues its preparation behind the read of the second.
    current = config(tmp_path / "output", count=10, batch_size=5)
    current.driver = {
        "factory": "tests.evaluation.open_loop.test_scene_driver_job:ThreadAffineDriver",
        "kwargs": {"at": at},
        "identity": {"preprocessing": {"version": "fixture-v1"}},
    }
    summary = job.run(current)
    assert summary["expected"] == 10 and summary["errors"] == 1
    assert sorted(saved_plans(tmp_path / "output")) == sorted(
        f"case-{i}" for i in range(10) if i != 2
    )
