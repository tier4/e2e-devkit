"""Canonical driver composition, worker batches and session hooks."""

from dataclasses import replace

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import TurnIndicator

from e2e_devkit.drivers.contract import ModelDriver, SessionDriver
from tests.fixtures.planners import Adapter, Model


def scene(anchor=1):
    return T4Scene(
        SceneMetadata("sample"),
        np.arange(4, dtype=np.int64) * 100_000_000,
        anchor,
        model_data={"opaque_future": np.ones(4)},
    )


def test_one_execution_contract_for_open_loop_rollout_and_workers():
    adapter, model = Adapter(), Model()
    driver = ModelDriver(model, adapter)
    assert driver.start_session("episode") is None  # a stateless driver keeps no session
    samples = [scene(2), scene(1), scene(2)]
    plans = driver.drive_batch(samples)
    assert all(actual is decoded for actual, decoded in zip(plans, adapter.outputs, strict=True))
    assert not hasattr(model, "adapter")
    assert model.calls == 1
    assert [len(s.timestamps_ns) for s in adapter.seen] == [3, 2, 3]
    assert all(not s.model_data for s in adapter.seen)
    assert all(len(s.timestamps_ns) == 4 and s.model_data for s in samples)
    assert [p.timestamp_ns for p in plans] == [200_000_000, 100_000_000, 200_000_000]
    assert all(p.turn_indicator == TurnIndicator.LEFT for p in plans)

    prepared = adapter.collate_inputs([adapter.build_input(s) for s in samples])
    worker_plans = driver.predict_batch(prepared)
    driver = SessionDriver(model, adapter)
    session = driver.start_session("episode")
    rollout = driver.drive(samples[0], "episode")
    assert session.tick == 1
    for actual, expected in zip(worker_plans, plans, strict=True):
        np.testing.assert_array_equal(actual.poses, expected.poses)
    np.testing.assert_array_equal(rollout.poses, plans[0].poses)
    driver.close_session("episode")
    with pytest.raises(KeyError):
        driver.get_session("episode")


def test_invalid_batch_does_not_advance_any_session():
    class BadAdapter(Adapter):
        def convert_output(self, raw, batch):
            return super().convert_output(raw, batch)[:-1]

    driver = SessionDriver(Model(), BadAdapter())
    sessions = [driver.start_session(key) for key in ("a", "b")]
    with pytest.raises(ValueError, match="returned 1 plans"):
        driver.drive_batch([scene(), scene()], ["a", "b"])
    assert [s.tick for s in sessions] == [0, 0]


def test_torch_planner_loads_once_without_owning_adapter():
    import torch

    from e2e_devkit.drivers.contract import TorchPlanner

    class TorchModel(TorchPlanner):
        loads = 0

        def load_model(self):
            self.loads += 1
            return torch.nn.Identity()

        def run(self, model, batch):
            assert not model.training
            assert torch.is_inference_mode_enabled()
            return (
                model(torch.as_tensor(batch["anchors"], dtype=torch.float64)).numpy() / 100_000_000
            )

    with pytest.raises(TypeError):
        TorchPlanner()
    model = TorchModel()
    driver = ModelDriver(model, Adapter())
    assert model.loads == 0
    driver.drive(scene())
    driver.drive(scene())
    assert model.loads == 1
    assert not hasattr(model, "adapter")


def test_a_torch_planner_takes_its_device_as_every_component_does():
    from e2e_devkit.common.devices import resolve_device
    from e2e_devkit.drivers.contract import TorchPlanner

    class TorchModel(TorchPlanner):
        def load_model(self):
            raise NotImplementedError

        def run(self, model, batch):
            raise NotImplementedError

    assert TorchModel("auto").device == TorchModel().device == resolve_device("auto")
    assert TorchModel("cpu").device.type == "cpu"
    with pytest.raises(ValueError, match="is not a torch device"):
        TorchModel("gpu")


def test_batched_open_loop_factory_returns_driver(tmp_path):
    from e2e_devkit.evaluation.open_loop.runner import (
        OpenLoopCase,
        SceneBatchOpenLoopRunner,
    )
    from e2e_devkit.evaluation.runner import EvaluationRunner

    adapter = Adapter()
    runner = SceneBatchOpenLoopRunner(
        driver=ModelDriver(Model(), adapter), evaluation=EvaluationRunner({})
    )
    original = scene()
    case = OpenLoopCase(case_id="sample", scene=original, evaluators=())
    batch = runner.prepare_batch([case])
    runner.predict_batch(batch)
    ((result, output),) = runner.finish_batches([batch])
    assert not result.errors
    assert len(adapter.seen[0].timestamps_ns) == 2
    assert len(original.timestamps_ns) == 4
    assert output.turn_indicator == TurnIndicator.LEFT


def test_adapter_requirements_are_the_single_input_contract():
    from t4scene.requirements import SceneRequirements

    class History(Adapter):
        @property
        def requirements(self):
            return SceneRequirements(history_frames=2)

    driver = ModelDriver(Model(), History())
    assert driver.requirements == driver.adapter.requirements
    with pytest.raises(ValueError, match="history/future"):
        driver.drive(scene(1))
    assert driver.planner.calls == 0
    assert len(driver.drive(scene(2)).poses[0]) == 2


def test_session_hooks_isolate_policy_state_and_prepared_calls_do_not_advance_it():
    class RememberingDriver(SessionDriver):
        def on_session_start(self, session):
            session.state["accepted"] = 0

        previous = []

        def finish(self, plan, scene, session):
            self.previous.append(session.state["accepted"])
            return plan

        def on_tick(self, session, plan, scene):
            session.state["accepted"] += 1

    adapter = Adapter()
    driver = RememberingDriver(Model(), adapter)
    a, b = [driver.start_session(key) for key in ("a", "b")]
    driver.drive(scene(), "a")
    plans = driver.drive_batch([scene(), scene()], ["a", "b"])
    assert len(plans) == 2
    assert driver.previous[-2:] == [1, 0]
    assert [a.tick, b.tick] == [2, 1]
    prepared = adapter.build_input_batch([scene()])
    assert len(driver.predict_batch(prepared)) == 1
    assert [a.state["accepted"], b.state["accepted"]] == [2, 1]
    assert [a.tick, b.tick] == [2, 1]
    driver.close_session("a")
    assert driver.start_session("a").state["accepted"] == 0
    assert driver.get_session("b").state["accepted"] == 1


@pytest.mark.parametrize("recorded_signals", [False, True])
def test_driver_supplies_full_scene_and_adapter_owns_future_signal_visibility(recorded_signals):
    from t4scene.data.traffic_light import SignalState, TrafficLights, TrafficLightSequence
    from t4scene.requirements import SceneRequirements

    class SignalAdapter(Adapter):
        @property
        def requirements(self):
            return SceneRequirements(
                fields=frozenset({"traffic_lights"}), future_frames=2 if recorded_signals else 0
            )

        def prepare_scene(self, scene):
            return scene if recorded_signals else super().prepare_scene(scene)

        def _build_input(self, scene):
            return {
                **super()._build_input(scene),
                "signal": scene.traffic_lights.at(len(scene.timestamps_ns) - 1).element_colors[0],
            }

        def collate_inputs(self, inputs):
            return {**super().collate_inputs(inputs), "signals": [i["signal"] for i in inputs]}

    class SignalModel(Model):
        def plan_batch(self, batch):
            return batch["signals"]

    seen = []

    class ObservingDriver(SessionDriver):
        def validate_session_scene(self, scene, session):
            seen.append(scene)

        def finish(self, plan, scene, session):
            seen.append(scene)
            return plan

        def on_tick(self, session, plan, scene):
            seen.append(scene)
            session.state["latest_observation"] = scene

    original = scene()
    original.traffic_lights = TrafficLightSequence.from_frames(
        [
            TrafficLights(
                group_ids=np.array([1]),
                element_offsets=np.array([0, 1]),
                element_colors=np.array([color]),
            )
            for color in [SignalState.GREEN, SignalState.GREEN, SignalState.RED, SignalState.RED]
        ]
    )
    adapter = SignalAdapter()
    driver = ObservingDriver(SignalModel(), adapter)
    session = driver.start_session("rollout")
    result = driver.drive(original, "rollout")
    assert driver.requirements.future_frames == (2 if recorded_signals else 0)
    assert len(seen) == 3 and all(supplied is original for supplied in seen)
    assert len(adapter.seen[0].timestamps_ns) == (4 if recorded_signals else 2)
    assert result.poses[0][0, 0] == (SignalState.RED if recorded_signals else SignalState.GREEN)
    assert session.state["latest_observation"] is original
    assert len(original.timestamps_ns) == 4 and "opaque_future" in original.model_data


def test_temporary_session_cleanup_failure_is_raised_after_every_cleanup_ran():
    class Cleanup(SessionDriver):
        closed = []

        def on_session_end(self, session):
            self.closed.append(session.session_id)
            if session.session_id is None:
                raise RuntimeError("temporary cleanup failed")

    driver = Cleanup(Model(), Adapter())
    driver.start_session("a")
    with pytest.raises(RuntimeError, match="temporary cleanup failed"):
        driver.drive_batch([scene()] * 3, ["a", None, None])
    assert driver.closed == [None, None]
    assert driver.get_session("a").tick == 1


def test_failed_batch_with_failed_cleanup_raises_the_batch_error():
    class BadAdapter(Adapter):
        def convert_output(self, raw, batch):
            raise ValueError("decode failed")

    class Cleanup(SessionDriver):
        def on_session_end(self, session):
            raise RuntimeError("cleanup failed")

    with pytest.raises(ValueError, match="decode failed") as caught:
        Cleanup(Model(), BadAdapter()).drive_batch([scene()], [None])
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_final_future_plan_is_rejected_before_any_tick():
    class FuturePlan(SessionDriver):
        def finish(self, plan, scene, session):
            if session.session_id == "b":
                return replace(
                    plan,
                    timestamp_ns=int(scene.timestamps_ns[scene.current_index]) + 500_000_000,
                )
            return plan

    driver = FuturePlan(Model(), Adapter())
    sessions = [driver.start_session(name) for name in ("a", "b")]
    with pytest.raises(ValueError, match="final plan timestamp cannot be after"):
        driver.drive_batch([scene(), scene()], ["a", "b"])
    assert [session.tick for session in sessions] == [0, 0]


@pytest.mark.parametrize("timestamp", [0, 100_000_000])
def test_final_plan_preserves_cached_time(timestamp):
    class SelectPlan(SessionDriver):
        def finish(self, plan, scene, session):
            return replace(plan, timestamp_ns=timestamp)

    assert SelectPlan(Model(), Adapter()).drive(scene()).timestamp_ns == timestamp
