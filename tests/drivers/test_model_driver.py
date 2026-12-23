"""Canonical driver composition, worker batches and session hooks."""

from asyncio import CancelledError
from dataclasses import replace

import numpy as np
import pytest
from t4scene import ControlOutput, SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, TurnIndicator
from t4scene.requirements import SceneRequirements

from e2e_devkit.drivers.contract import DecisionRequest, ModelDriver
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
    samples = [scene(2), scene(1), scene(2)]
    plans = [d.planning for d in driver.drive_batch(samples)]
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
    session = driver.start_session("episode")
    rollout = driver.drive(samples[0], "episode").planning
    assert driver.get_session("episode") is session
    for actual, expected in zip(worker_plans, plans, strict=True):
        np.testing.assert_array_equal(actual.poses, expected.poses)
    np.testing.assert_array_equal(rollout.poses, plans[0].poses)
    driver.close_session("episode")
    with pytest.raises(KeyError):
        driver.get_session("episode")


def reject_commit(session, plan, scene):
    pytest.fail(f"committed an invalid batch to {session.session_id}")


def test_invalid_batch_does_not_advance_any_session(monkeypatch):
    class BadAdapter(Adapter):
        def convert_output(self, raw, batch):
            return super().convert_output(raw, batch)[:-1]

    driver = ModelDriver(Model(), BadAdapter())
    monkeypatch.setattr(driver, "on_tick", reject_commit)
    for key in ("a", "b"):
        driver.start_session(key)
    with pytest.raises(ValueError, match="returned 1 plans"):
        driver.drive_batch([scene(), scene()], ["a", "b"])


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
    assert len(driver.drive(scene(2)).planning.poses[0]) == 2


def test_session_hooks_isolate_policy_state_and_prepared_calls_do_not_advance_it():
    class RememberingDriver(ModelDriver):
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
    prepared = adapter.build_input_batch([scene()])
    assert len(driver.predict_batch(prepared)) == 1
    assert [a.state["accepted"], b.state["accepted"]] == [2, 1]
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

    class ObservingDriver(ModelDriver):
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
    result = driver.drive(original, "rollout").planning
    assert driver.requirements.future_frames == (2 if recorded_signals else 0)
    assert len(seen) == 3 and all(supplied is original for supplied in seen)
    assert len(adapter.seen[0].timestamps_ns) == (4 if recorded_signals else 2)
    assert result.poses[0][0, 0] == (SignalState.RED if recorded_signals else SignalState.GREEN)
    assert session.state["latest_observation"] is original
    assert len(original.timestamps_ns) == 4 and "opaque_future" in original.model_data


@pytest.mark.parametrize("hook", ["on_tick", "on_session_end"])
@pytest.mark.parametrize("stateful", [False, True])
def test_failed_plan_batch_discards_only_irreversible_planner_state(hook, stateful):
    """A later hook failure cannot make control track a plan the caller never received."""

    class FailingDriver(ModelDriver):
        planning_advances_session = stateful

        def on_tick(self, session, plan, scene):
            """Fail on the second row after the named session's tick."""
            if session.session_id is None and hook == "on_tick":
                raise RuntimeError(hook)

        def on_session_end(self, session):
            """Fail while releasing the temporary session."""
            if session.session_id is None and hook == "on_session_end":
                raise RuntimeError(hook)

    driver = FailingDriver(Model(), Adapter(), controller_factory=Tracking)
    driver.start_session("named")
    driver.drive(frame(1), "named")
    with pytest.raises(RuntimeError, match=hook):
        driver.drive_batch([frame(2)] * 2, ["named", None])
    control = DecisionRequest(plan=False, control=True)
    if stateful:
        with pytest.raises(KeyError, match="no open session"):
            driver.drive(frame(3), "named", request=control)
        driver.start_session("named")
        assert driver.drive(frame(3), "named", request=control).control is None
    else:
        assert driver.drive(frame(3), "named", request=control).control.velocity_mps == 1
    driver.close()


@pytest.mark.parametrize("failure", [RuntimeError, CancelledError])
def test_temporary_cleanup_failure_discards_only_controllers_that_ran(failure):
    """A failed mixed batch must allow control to restart at the same tick."""

    class Cleanup(ModelDriver):
        closed = []

        def on_session_end(self, session):
            self.closed.append(session.session_id)
            if session.session_id is None:
                raise failure("temporary cleanup failed")

    sample = frame(1)
    driver = Cleanup(Model(), Adapter(), controller_factory=Tracking)
    named = driver.start_session("a")
    controlled = driver.start_session("b")
    both = DecisionRequest(control=True)
    with pytest.raises(failure, match="temporary cleanup failed"):
        driver.drive_batch(
            [sample] * 4, ["b", "a", None, None], requests=[both] + [DecisionRequest()] * 3
        )
    assert driver.closed.count(None) == 2
    assert driver.get_session("a") is named
    assert not named.controller.closed
    assert controlled.controller.closed
    with pytest.raises(KeyError):
        driver.get_session("b")
    driver.start_session("b")
    assert driver.drive(sample, "b", request=both).control is not None
    driver.close()


def test_failed_batch_with_failed_cleanup_raises_the_batch_error():
    class BadAdapter(Adapter):
        def convert_output(self, raw, batch):
            raise ValueError("decode failed")

    class Cleanup(ModelDriver):
        def on_session_end(self, session):
            raise RuntimeError("cleanup failed")

    with pytest.raises(ValueError, match="decode failed") as caught:
        Cleanup(Model(), BadAdapter()).drive_batch([scene()], [None])
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_final_future_plan_is_rejected_before_any_tick(monkeypatch):
    class FuturePlan(ModelDriver):
        def finish(self, plan, scene, session):
            if session.session_id == "b":
                return replace(
                    plan,
                    timestamp_ns=int(scene.timestamps_ns[scene.current_index]) + 500_000_000,
                )
            return plan

    driver = FuturePlan(Model(), Adapter())
    monkeypatch.setattr(driver, "on_tick", reject_commit)
    for key in ("a", "b"):
        driver.start_session(key)
    with pytest.raises(ValueError, match="final plan timestamp cannot be after"):
        driver.drive_batch([scene(), scene()], ["a", "b"])


@pytest.mark.parametrize("timestamp", [0, 100_000_000])
def test_final_plan_preserves_cached_time(timestamp):
    class SelectPlan(ModelDriver):
        def finish(self, plan, scene, session):
            return replace(plan, timestamp_ns=timestamp)

    assert SelectPlan(Model(), Adapter()).drive(scene()).planning.timestamp_ns == timestamp


@pytest.mark.parametrize("subclass", [False, True])
def test_unmodified_predictions_are_validated_once_per_batch(subclass):
    """A plain driver checks each batch once, including direct worker calls."""

    class Checked(Adapter):
        batches = 0

        def validate_outputs(self, outputs):
            """Count successful batch checks."""
            super().validate_outputs(outputs)
            self.batches += 1

    class Inherited(ModelDriver):
        """Customize a driver without overriding prediction."""

    adapter = Checked()
    driver = (Inherited if subclass else ModelDriver)(Model(), adapter)
    driver.drive_batch([scene(1), scene(2)])
    assert adapter.batches == 1
    driver.predict_batch(adapter.build_input_batch([scene()]))
    assert adapter.batches == 2


@pytest.mark.parametrize("custom", [False, True])
def test_in_place_postprocessing_is_checked_before_the_session_advances(monkeypatch, custom):
    """Validate every changed plan before publishing a controller reference."""

    class Custom(ModelDriver):
        pass

    def corrupt(self, plan, scene, session):
        """Simulate an in-place hook that produced a nonfinite plan."""
        plan.poses[0, 0, 0] = np.nan
        return plan

    cls = Custom if custom else ModelDriver
    monkeypatch.setattr(cls, "finish", corrupt)
    driver = cls(Model(), Adapter())
    monkeypatch.setattr(driver, "on_tick", reject_commit)
    driver.start_session("case")
    with pytest.raises(ValueError):
        driver.drive(scene(), "case")


class Tracking:
    """Expose the active reference through the commanded speed."""

    name = "tracking"
    requirements = SceneRequirements()
    period_ns = None
    closed = False

    def control(self, live, reference):
        """Track the reference from the observed history."""
        assert not live.model_data
        assert live.current_index == len(live.timestamps_ns) - 1
        return ControlOutput(
            timestamp_ns=int(live.timestamps_ns[-1]),
            steering_tire_angle_rad=0.0,
            velocity_mps=float(reference.plan.poses[0, 0, 0]),
        )

    def close(self):
        """Record when the driver releases the controller."""
        self.closed = True


def frame(tick):
    """Supply the world pose required by control."""
    return replace(
        scene(tick),
        ego=EgoSequence.from_planar(poses=np.zeros((4, 3))),
        global_origin_3d=np.eye(4),
    )


def test_mixed_decisions_keep_row_order_and_freeze_each_sessions_reference():
    driver = ModelDriver(Model(), Adapter(), controller_factory=Tracking)
    a, b = [driver.start_session(key) for key in ("a", "b")]
    control = DecisionRequest(plan=False, control=True)
    both = DecisionRequest(control=True)
    assert driver.drive(frame(0), "a", request=control).control is None
    original = driver.drive(frame(1), "a")
    original.planning.poses[:] = 99
    left, right, independent = driver.drive_batch(
        [frame(2)] * 3, ["b", "a", None], requests=[both, control, DecisionRequest()]
    )
    assert driver.planner.calls == 2
    assert len(driver.adapter.seen) == 3
    assert left.planning is not None and left.control.velocity_mps == 2
    assert right.planning is None and right.control.velocity_mps == 1
    assert independent.planning is not None and independent.control is None
    assert a.reference.plan.timestamp_ns == original.planning.timestamp_ns
    assert b.reference.plan.timestamp_ns == left.planning.timestamp_ns
    with pytest.raises(ValueError, match="twice"):
        driver.drive_batch([frame(2)] * 2, ["a", "a"])
    with pytest.raises(ValueError, match="named session"):
        driver.drive(frame(2), request=control)
    with pytest.raises(ValueError, match="prepared inputs"):
        driver.drive_batch([frame(2)], ["a"], requests=[control], model_batch={})

    def fail(*args):
        raise RuntimeError("controller failed")

    b.controller.control = fail
    with pytest.raises(RuntimeError, match="controller failed"):
        driver.drive_batch([frame(3)] * 2, ["a", "b"], requests=[both, both])
    for key in ["a", "b"]:
        with pytest.raises(KeyError):
            driver.get_session(key)
        driver.start_session(key)
        assert driver.drive(frame(0), key, request=control).control is None
    driver.close()


def test_custom_adapter_can_reject_a_later_output_before_any_session_advances(monkeypatch):
    """Single-plan adapter checks also apply to every member of a batch."""

    class Checked(Adapter):
        def validate_output(self, output):
            super().validate_output(output)
            if output.timestamp_ns == 200_000_000:
                raise ValueError("unexpected anchor")

    driver = ModelDriver(Model(), Checked())
    monkeypatch.setattr(driver, "on_tick", reject_commit)
    driver.start_session("first")
    driver.start_session("second")
    with pytest.raises(ValueError, match="unexpected anchor"):
        driver.drive_batch([scene(1), scene(2)], ["first", "second"])


@pytest.mark.parametrize("hook", ["on_session_start", "on_session_end"])
def test_session_cancellation_survives_controller_close_failure(hook, monkeypatch):
    """Keep cancellation primary and still release the failed session."""

    class Broken(Tracking):
        def close(self):
            super().close()
            raise RuntimeError("controller close failed")

    def cancel(session):
        raise KeyboardInterrupt("cancelled")

    controller = Broken()
    driver = ModelDriver(Model(), Adapter(), controller_factory=lambda: controller)
    monkeypatch.setattr(driver, hook, cancel)
    with pytest.raises(KeyboardInterrupt, match="cancelled") as caught:
        driver.start_session("a")
        driver.close_session("a")
    assert controller.closed
    assert "controller close failed" in str(caught.value.__cause__)
    with pytest.raises(KeyError):
        driver.get_session("a")


def test_temporary_cancellation_survives_later_cleanup_failure():
    """Run all temporary hooks even if an earlier one was cancelled."""

    class Cleanup(ModelDriver):
        calls = 0

        def on_session_end(self, session):
            self.calls += 1
            if self.calls == 1:
                raise CancelledError("cancelled")
            raise RuntimeError("close failed")

    driver = Cleanup(Model(), Adapter())
    with pytest.raises(CancelledError, match="cancelled") as caught:
        driver.drive_batch([scene(), scene()])
    assert driver.calls == 2
    assert "close failed" in str(caught.value.__cause__)


def test_controllers_batch_only_due_sessions_and_keep_state_when_rows_change():
    """A session keeps its own controller when a neighbour exits and its row moves."""

    class Counter(Tracking):
        ticks = 0

        @staticmethod
        def control_batch(controllers, scenes, references):
            """Advance independent clocks and return the count for each persistent controller."""
            commands = []
            for controller, live, ref in zip(controllers, scenes, references, strict=True):
                controller.ticks += 1
                command = controller.control(live, ref)
                commands.append(replace(command, velocity_mps=float(controller.ticks)))
            return commands

    driver = ModelDriver(Model(), Adapter(), controller_factory=Counter)
    both = DecisionRequest(control=True)
    control = DecisionRequest(plan=False, control=True)
    for name in ("a", "b", "c"):
        driver.start_session(name)
    first = driver.drive_batch(
        [frame(0), frame(1), frame(0)], ["a", "b", "c"], requests=[both, both, control]
    )
    assert [item.control.velocity_mps for item in first[:2]] == [1, 1]
    assert first[2].control is None
    driver.close_session("a")
    second = driver.drive_batch([frame(2), frame(0)], ["b", "c"], requests=[control, both])
    assert [item.control.velocity_mps for item in second] == [2, 1]
    driver.start_session("b")
    last = driver.drive_batch([frame(1), frame(0)], ["c", "b"], requests=[control, both])
    assert [item.control.velocity_mps for item in last] == [2, 1]
    driver.close()
