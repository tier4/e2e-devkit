"""Stage overlap preserves ordering, bounded work and durable failure reporting."""

import threading

import numpy as np
import pytest
from t4scene import SceneMetadata

from e2e_devkit.drivers.contract import ModelDriver
from e2e_devkit.evaluation.evaluators.trajectory.prediction_error import (
    PredictionErrorEvaluator,
)
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.results import ResultWriter
from tests.fixtures.scene_driver import Adapter, Model, Source


def config(path):
    return SceneOpenLoopConfig(
        source={},
        driver={},
        evaluators={"error": {"type": "prediction_error", "horizon_s": 0.2}},
        output=str(path),
        batch_size=1,
        scoring_batch_size=1,
    )


def test_read_prepare_infer_and_finish_overlap_with_one_batch_per_stage(tmp_path, monkeypatch):
    second_prepared = threading.Event()
    write_started = threading.Event()
    second_inferred = threading.Event()
    events = []
    reads = []
    sources = []

    def mark(action):
        events.append((action, threading.get_ident()))

    class RecordedSource(Source):
        def __init__(self):
            super().__init__(count=3)
            sources.append(self)
            mark("open")

        def sample_metadata(self, index):
            return SceneMetadata(f"case-{index}", "recording")

        def get_scene(self, index, *, fields):
            mark("read")
            reads.append(index)
            return super().get_scene(index, fields=fields)

        def close(self):
            mark("close")
            super().close()

    class PreparedAdapter(Adapter):
        def _build_input(self, scene):
            mark("prepare")
            result = super()._build_input(scene)
            if result["id"] == "case-1":
                second_prepared.set()
            return result

        def collate_inputs(self, inputs):
            mark("collate")
            return super().collate_inputs(inputs)

    class OverlappingModel(Model):
        def __init__(self):
            super().__init__()
            self.buffer = np.zeros((2, 3))

        def plan_batch(self, batch):
            mark("infer")
            if batch["ids"] == ["case-0"]:
                assert second_prepared.wait(5), "next input was not prepared during inference"
            elif batch["ids"] == ["case-1"]:
                assert write_started.wait(5), "result writing did not overlap inference"
                second_inferred.set()
            self.buffer[:] = super().plan_batch(batch)[0]
            return [self.buffer]

    class PreparedDriver(ModelDriver):
        def prepare_batch(self, scenes):
            return self.adapter.build_input_batch(scenes)

    driver = PreparedDriver(OverlappingModel(), PreparedAdapter())
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: driver if kwargs else RecordedSource(),
    )
    original_write = ResultWriter.write_result

    def write(writer, result, metadata):
        mark("write")
        if result.case_id == "case-0":
            write_started.set()
            assert second_inferred.wait(5), "writer blocked the next model batch"
            assert max(reads) <= 2, "read-ahead grew beyond one batch"
        return original_write(writer, result, metadata)

    monkeypatch.setattr(ResultWriter, "write_result", write)
    evaluate_batch = PredictionErrorEvaluator.evaluate_batch

    def score(evaluator, inputs):
        mark("score")
        return evaluate_batch(evaluator, inputs)

    monkeypatch.setattr(PredictionErrorEvaluator, "evaluate_batch", score)
    result = job.run(config(tmp_path))
    assert result["completed"] == result["expected"] == 3
    assert result["errors"] == 0
    assert result["case_ids"] == ["case-0", "case-1", "case-2"]
    threads = {action: {tid for name, tid in events if name == action} for action, _ in events}
    assert threads["open"] == threads["read"] == threads["prepare"] == threads["collate"]
    assert threads["close"] == threads["open"]
    assert threads["infer"] == {threading.get_ident()}
    assert threads["score"] == threads["write"]
    assert len(threads["write"]) == 1
    assert not threads["infer"] & threads["read"]
    assert not threads["write"] & (threads["infer"] | threads["read"])


def test_background_write_failure_closes_resources_without_completion_marker(tmp_path, monkeypatch):
    closed = []

    class RecordedSource(Source):
        def close(self):
            closed.append("source")
            super().close()

    class ClosableDriver(ModelDriver):
        def close(self):
            closed.append("driver")

    driver = ClosableDriver(Model(), Adapter())
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: driver if kwargs else RecordedSource(count=3),
    )

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(ResultWriter, "write_result", fail)
    with pytest.raises(OSError, match="disk full"):
        job.run(config(tmp_path))
    assert sorted(closed) == ["driver", "source"]
    assert not (tmp_path / "rank-0/summary.json").exists()
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "report.json").exists()


def gpu_config(path, scorer_device="cuda"):
    return SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(path),
        device="cuda:1",
        visualize="none",
        evaluators={
            "proposal": {
                "type": "proposal_score",
                "device": scorer_device,
                "metric_names": ["history_comfort"],
            }
        },
        batch_size=1,
        scoring_batch_size=1,
    )


def test_gpu_scoring_keeps_the_callers_cuda_device(tmp_path, monkeypatch):
    import torch

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels import navsim
    from tests.fixtures.open_loop import Driver, Source

    caller = threading.get_ident()
    # CUDA's current device belongs to the host thread; fresh workers default to 0.
    state = threading.local()
    state.device = 1
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: getattr(state, "device", 0))
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda device: setattr(state, "device", torch.device(device).index),
    )

    def score(trajectories, scenes, settings, **kwargs):
        device, _ = navsim._resolve_device_dtype(settings)
        seen.append((threading.get_ident(), str(device)))
        return [{"components": {"history_comfort": 1.0}} for _ in scenes]

    monkeypatch.setattr(navsim, "score_navsim_batch", score)
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: Driver(device=kwargs["device"]) if kwargs else Source(times=(0,)),
    )
    settings = gpu_config(tmp_path)
    assert job.run(settings)["errors"] == 0
    assert seen == [(caller, "cuda:1")]


@pytest.mark.parametrize(
    "runs_torch, model_device", [(False, "cuda"), (False, "cpu"), (True, "cuda")]
)
def test_overlapped_gpu_scoring_keeps_the_callers_cuda_card(
    tmp_path, monkeypatch, runs_torch, model_device
):
    """Beside a driver whose model is not torch (`runs_torch` False), on the GPU or the CPU, an
    index-less GPU scorer runs on the results thread on the caller's current card; beside a torch
    model it scores on the caller's thread.
    """
    import contextlib
    from dataclasses import replace

    import torch

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels import navsim
    from tests.fixtures.open_loop import Driver as RecordedDriver
    from tests.fixtures.open_loop import Source as RecordedSource

    caller = threading.get_ident()
    state = threading.local()
    state.device = 1
    seen = []

    @contextlib.contextmanager
    def current(device):
        previous = getattr(state, "device", 0)
        state.device = torch.device(device).index
        try:
            yield
        finally:
            state.device = previous

    class OtherRuntime(RecordedDriver):
        runs_torch = False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: getattr(state, "device", 0))
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda device: setattr(state, "device", torch.device(device).index),
    )
    monkeypatch.setattr(torch.cuda, "device", current)

    def score(trajectories, scenes, settings, **kwargs):
        device, _ = navsim._resolve_device_dtype(settings)
        seen.append((threading.get_ident() == caller, str(device)))
        return [{"components": {"history_comfort": 1.0}} for _ in scenes]

    driver = OtherRuntime if runs_torch is False else RecordedDriver
    monkeypatch.setattr(navsim, "score_navsim_batch", score)
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: (
            driver(device=kwargs["device"]) if kwargs else RecordedSource(times=(0,))
        ),
    )
    # A bare `cuda` follows its rank, so beside a CPU model the card is named.
    scorer = "cuda:1" if model_device == "cpu" else "cuda"
    assert job.run(replace(gpu_config(tmp_path, scorer), device=model_device))["errors"] == 0
    assert seen == [(runs_torch, "cuda:1")]


def test_cpu_scorers_on_a_host_without_cuda_never_ask_cuda_for_a_card(tmp_path, monkeypatch):
    """An `auto` rank with CPU scorers runs on a host without CUDA without asking CUDA for a card."""
    from dataclasses import replace

    import torch

    from tests.fixtures.open_loop import Driver as RecordedDriver
    from tests.fixtures.open_loop import Source as RecordedSource

    def no_card():
        raise AssertionError("asked CUDA for a card")

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: (
            RecordedDriver(device=kwargs["device"]) if kwargs else RecordedSource(times=(0,))
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", no_card)
    assert job.run(replace(gpu_config(tmp_path, scorer_device="cpu"), device="auto"))["errors"] == 0


def test_a_gpu_run_merges_on_a_host_without_cuda(tmp_path, monkeypatch):
    """The rank results of a run scored with a GPU scorer merge where CUDA is not available:
    aggregation builds the evaluators as a CPU rank would, under the same configuration.
    """
    import json

    import torch

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels import navsim
    from tests.fixtures.open_loop import Driver as RecordedDriver
    from tests.fixtures.open_loop import Source as RecordedSource

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(
        navsim,
        "score_navsim_batch",
        lambda trajectories, scenes, settings, **kwargs: [
            {"components": {"history_comfort": 1.0}} for _ in scenes
        ],
    )
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: (
            RecordedDriver(device=kwargs["device"]) if kwargs else RecordedSource(times=(0,))
        ),
    )
    settings = gpu_config(tmp_path)
    assert job.run(settings)["errors"] == 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert job.merge(settings)["completed"] == 1
    assert json.loads((tmp_path / "report.json").read_text())["completed"] == 1


@pytest.mark.parametrize(
    "devices, overlapped",
    [(("cuda", "cuda:1"), True), (("cuda:0", "cuda:1"), False)],
)
def test_two_gpu_scorers_overlap_only_on_one_shared_card(
    tmp_path, monkeypatch, devices, overlapped
):
    """Beside a non-torch driver, two GPU proposal scorers that resolve to one card (an implicit one
    and an explicit `cuda:1`, the caller on card 1) score overlapped on it; scorers on different
    cards score on the caller's thread.
    """
    import contextlib
    from dataclasses import replace

    import torch

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels import navsim
    from tests.fixtures.open_loop import Driver as RecordedDriver
    from tests.fixtures.open_loop import Source as RecordedSource

    caller = threading.get_ident()
    state = threading.local()
    state.device = 1
    seen = []

    @contextlib.contextmanager
    def current(device):
        previous = getattr(state, "device", 0)
        state.device = torch.device(device).index
        try:
            yield
        finally:
            state.device = previous

    class OtherRuntime(RecordedDriver):
        runs_torch = False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: getattr(state, "device", 0))
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda device: setattr(state, "device", torch.device(device).index),
    )
    monkeypatch.setattr(torch.cuda, "device", current)

    def score(trajectories, scenes, settings, **kwargs):
        seen.append(threading.get_ident() == caller)
        return [{"components": {"history_comfort": 1.0}} for _ in scenes]

    monkeypatch.setattr(navsim, "score_navsim_batch", score)
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kwargs: (
            OtherRuntime(device=kwargs["device"]) if kwargs else RecordedSource(times=(0,))
        ),
    )
    proposal = gpu_config(tmp_path).evaluators["proposal"]
    evaluators = {
        f"proposal_{i}": {**proposal, "device": device} for i, device in enumerate(devices)
    }
    settings = replace(gpu_config(tmp_path), device="cuda:1", evaluators=evaluators)
    assert job.run(settings)["errors"] == 0
    assert seen == [not overlapped, not overlapped]


def test_a_labeled_recording_is_read_by_the_scoring_reader(tmp_path):
    from e2e_devkit.data.t4.datalists import load_data_list
    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.evaluation.open_loop.pipeline import ScenePrefetcher
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import make_scene, window_manifest

    recording = make_scene(tmp_path).relative_to(tmp_path).as_posix()  # labeled "online"
    path = identified(tmp_path, [(recording, 30)], manifest=window_manifest(31, 80)).write(
        tmp_path / "list.json"
    )
    with SceneSource(load_data_list(path), verify_scenes=False) as source:
        assert source.sample_metadata(0).object_annotation_source == "online"
        reader = ScenePrefetcher(config(tmp_path / "out"), {})
        reader.source = source
        try:
            ((case, _, _, error),) = reader._load([0], preloader=None)
        finally:
            reader.reader.shutdown()
    assert error is None
    assert case.scene.scene_metadata.object_annotation_source == "online"
