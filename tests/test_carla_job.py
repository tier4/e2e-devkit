"""Exercise the CARLA job and ACS process boundary without Unreal or a GPU."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from contextlib import contextmanager

import pytest

from e2e_devkit.cli import main
from e2e_devkit.evaluation.closed_loop import carla
from e2e_devkit.sim.carla import backend


def test_carla_cli_classifies_pass_fail_and_missing_verdict(tmp_path, monkeypatch):
    runner = tmp_path / "scenario.py"
    runner.write_text(
        """import json
import os
import sys
from pathlib import Path

flags = dict(arg.split("=", 1) for arg in sys.argv[1:])
assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
assert flags["ego.entity"] == "carla_driver"
assert flags["t4scene.step_s"] == "${server.fixed_delta_seconds}"
assert "driver.output_mode" not in flags
assert "driver.policy_timestep_s" not in flags
assert flags["driver.address"] == "127.0.0.1:1234"
assert flags["driver.carla_protocol"] == "true"
assert flags["driver.policy"] == "null" and flags["driver.transport"] == "tcp"
assert flags["driver.cameras"] == flags["driver.lidars"] == "[]"
assert flags["driver.t4_scene"] == flags["driver.send_renderer_data"] == "true"
assert Path(json.loads(flags["driver.map_dir"])).is_dir()
if flags["scenario"] == "missing":
    raise SystemExit(1)
passed = flags["scenario"] == "pass"
out = Path(json.loads(flags["hydra.run.dir"]))
out.mkdir()
result = {"passed": passed, "message": flags["scenario"]}
if flags["scenario"] == "infrastructure":
    result["failure"] = {"category": "infrastructure"}
(out / "Stub_result.json").write_text(json.dumps(result))
if passed:
    for suffix in ("pb", "map.pb", "planning.pb"):
        (out / f"Stub.t4scene.{suffix}").touch()
raise SystemExit(int(not passed))
"""
    )
    calls = []

    @contextmanager
    def serving(driver, *, map_dir, on_attempt_start, on_plan):
        assert driver.controller_info is None
        calls.append((driver, map_dir))
        yield "127.0.0.1:1234"

    monkeypatch.setattr(backend, "serving_driver", serving)
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "driver": {
                    "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"
                },
                "scenario_command": [sys.executable, str(runner)],
                "cases": [
                    {
                        "id": key,
                        "overrides": [f"scenario={key}"],
                        "tags": ["suite:smoke", "suite:smoke", f"scenario:{key}"],
                    }
                    for key in ("pass", "fail", "missing", "infrastructure")
                ],
            }
        )
    )
    finished = tmp_path / "results with spaces"
    invalid = json.loads(config.read_text())
    invalid["driver"]["kwargs"] = {"invalid_driver_option": True}
    with pytest.raises(TypeError, match="invalid_driver_option"):
        carla.run_job(invalid, finished, device="cpu")
    assert not finished.exists()
    assert (
        main(["evaluate-carla", str(config), "--output-dir", str(finished), "--device", "cpu"]) == 2
    )
    report = json.loads((finished / "run.json").read_text())
    assert report["format_version"] == 1
    assert report["planner_latency_ns"] == 0
    assert report["output_mode"] == "trajectory"
    assert report["num_cases"] == 4
    assert report["num_passed"] == report["num_failed"] == 1
    assert report["num_error"] == 2
    assert len({id(driver) for driver, _ in calls}) == 1
    assert [directory.parent.name for _, directory in calls] == [
        "pass",
        "fail",
        "missing",
        "infrastructure",
    ]
    assert report["cases"][0]["recording"] == {
        "scene": "cases/pass/acs/Stub.t4scene.pb",
        "map": "cases/pass/acs/Stub.t4scene.map.pb",
        "planning_outputs": "cases/pass/acs/Stub.t4scene.planning.pb",
    }
    assert "recording" not in report["cases"][1]
    assert report["cases"][1]["result"] == "cases/fail/acs/Stub_result.json"
    assert (finished / "cases/missing/scenario.log").exists()
    assert report["cases"][3]["status"] == "error"

    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from e2e_devkit.evaluation.runner import EvaluationRunner

    runner = EvaluationRunner({"health": {"type": "simulation_health", "simulator": "carla"}})
    reader = EvaluationRunReader(finished / "run.json")
    scores = runner.evaluate(reader.attempts(), tag_groups=["suite", "scenario"])
    health = scores["summary"]["health"]["aggregate"]
    assert scores["groups"]["suite:smoke"]["health"] == health
    assert scores["groups"]["scenario:missing"]["health"]["errors"] == 1
    assert report["cases"][0]["tags"] == ["suite:smoke", "scenario:pass"]
    assert health["attempted"] == 4
    assert health["completed"] == 2
    assert health["errors"] == 2
    assert health["error_codes"]["infrastructure"] == 1
    assert "infrastructure" in scores["cases"][3]["simulation_context"]["error_message"]
    assert scores["cases"][1]["evaluators"]["health"][0]["passed"]


@pytest.mark.parametrize(
    "override",
    [
        "driver.address=10.0.0.1:80",
        "+hydra.run.dir=elsewhere",
        "--multirun",
        "driver={address:other}",
    ],
)
def test_job_owns_policy_connection_and_output(override):
    with pytest.raises(ValueError, match="managed by the CARLA job|key=value"):
        carla._cases([{"id": "cut-in", "overrides": ["scenario=cut_in/left", override]}])


@pytest.mark.parametrize("labels", [{"tags": ["invalid"]}, {"tag": ["scenario:cut_in"]}])
def test_bad_case_tags_fail_before_launch(tmp_path, labels):
    """Reject malformed tags and misspelled case keys before building the driver."""
    config = {
        "driver": {},
        "cases": [{"id": "test", "overrides": ["scenario=test"], **labels}],
    }
    with pytest.raises(ValueError, match="tag"):
        carla.run_job(config, tmp_path / "job", device="cpu")


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"timeout_s": 10**310}, "timeout_s"),
        ({"controller": {}}, "factory"),
        ({"controller": {"factory": "unknown_controller:build"}}, "unknown_controller"),
        ({"controller": {"factory": "e2e_devkit:unknown"}}, "unknown"),
        ({"controller": {"factory": "math:pi"}}, "math:pi"),
    ],
)
def test_carla_cli_reports_configuration_errors_before_launch(tmp_path, settings, field, capsys):
    """Name the invalid setting and leave the output directory available for a retry."""
    driver = {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"}
    config = {"driver": driver, "cases": [{"id": "a", "overrides": ["scenario=test"]}]}
    if "controller" in settings:
        driver.update(settings)
    else:
        config.update(settings)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "run"
    assert main(["evaluate-carla", str(path), "--output-dir", str(output), "--device", "cpu"]) == 2
    assert field in capsys.readouterr().err
    assert not output.exists()


def test_carla_cli_refuses_malformed_yaml(tmp_path, capsys):
    """An invalid job is an input error, before a scenario can fail."""
    config = tmp_path / "job.yaml"
    config.write_text("driver: [")
    output = tmp_path / "run"
    assert main(["evaluate-carla", str(config), "--output-dir", str(output)]) == 2
    assert "line 1" in capsys.readouterr().err
    assert not output.exists()


def test_carla_cli_reports_controller_startup_failure(tmp_path, monkeypatch, capsys):
    """An unavailable native controller must leave the destination free for a retry."""
    from e2e_devkit.evaluation.runtime import construction

    def unavailable(spec, *, device):
        raise RuntimeError("cannot initialize native controller")

    monkeypatch.setattr(construction, "build_controller", unavailable)
    config = tmp_path / "job.yaml"
    config.write_text(
        "driver:\n"
        "  factory: e2e_devkit.drivers.constant_velocity:constant_velocity_driver\n"
        "  controller: {factory: native:build}\n"
        "cases: [{id: cut, overrides: [scenario=test]}]\n"
    )
    output = tmp_path / "run"
    assert main(["evaluate-carla", str(config), "--output-dir", str(output)]) == 2
    assert "cannot initialize native controller" in capsys.readouterr().err
    assert not output.exists()


def test_driver_export_failure_preserves_completed_cases(tmp_path, monkeypatch, capsys):
    """A Driver-side export cannot invalidate ACS evidence or swallow cancellation."""
    from e2e_devkit.drivers.constant_velocity import constant_velocity_driver
    from e2e_devkit.evaluation.recording import EvaluationRunReader

    def export():
        raise subprocess.CalledProcessError(1, "export-plans")

    def run(command, overrides, driver, output, **kwargs):
        return backend.CaseResult(True, "", output / "Drive_result.json")

    driver = constant_velocity_driver()
    monkeypatch.setattr(driver, "close", export)
    monkeypatch.setattr(carla, "build_driver", lambda *args, **kwargs: driver)
    monkeypatch.setattr(carla, "run_case", run)
    config = tmp_path / "job.yaml"
    config.write_text(
        "driver: {factory: custom:driver}\ncases: [{id: cut, overrides: [scenario=test]}]"
    )
    output = tmp_path / "run"
    assert main(["evaluate-carla", str(config), "--output-dir", str(output)]) == 2
    assert "export-plans" in capsys.readouterr().err
    (case,) = EvaluationRunReader(output / "run.json")
    assert (case.case_id, case.status, case.errors) == ("cut", "passed", {})

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(carla, "run_case", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(["evaluate-carla", str(config), "--output-dir", str(tmp_path / "cancelled")])
    assert not (tmp_path / "cancelled/run.json").exists()


@pytest.mark.parametrize("control_step_s", [None, 0.03])
def test_carla_cli_builds_a_controller_per_case_and_selects_control_mode(
    tmp_path, monkeypatch, control_step_s
):
    """Create one controller per case and use its job-wide control schedule."""
    runner = tmp_path / "scenario.py"
    runner.write_text(
        """import json
import sys
from pathlib import Path

period = sys.argv[1]
flags = dict(arg.split("=", 1) for arg in sys.argv[2:])
assert flags["driver.output_mode"] == "control"
assert flags["driver.carla_protocol"] == "true"
assert flags["driver.policy_timestep_s"] == period
assert flags["driver.planning_timestep_s"] == "0.1"
assert flags.get("server.fixed_delta_seconds", "0.05") == ("0.01" if period == "0.03" else "0.05")
assert flags["driver.warmup_s"] == (f"{0.1 + float(period):g}" if flags["scenario"] == "default" else "2")
assert flags["driver.t4_scene_history_s"] == "3"
out = Path(json.loads(flags["hydra.run.dir"]))
out.mkdir()
(out / "Stub_result.json").write_text(json.dumps({"passed": True}))
"""
    )
    controllers = []

    @contextmanager
    def serving(driver, *, map_dir, on_attempt_start, on_plan):
        controller = driver.start_session("case").controller
        assert controller.lookahead_s == 0.7
        controllers.append(controller)
        yield "127.0.0.1:1234"
        driver.close_session("case")

    monkeypatch.setattr(backend, "serving_driver", serving)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "driver": {
                    "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
                    "controller": {
                        "factory": "e2e_devkit.drivers.controllers.pure_pursuit:pure_pursuit_controller",
                        "kwargs": {"lookahead_s": 0.7},
                    },
                },
                **({"control_step_s": control_step_s} if control_step_s is not None else {}),
                "scenario_command": [sys.executable, str(runner), str(control_step_s or 0.05)],
                "cases": [
                    {"id": "default", "overrides": ["scenario=default"]},
                    {"id": "warmup", "overrides": ["scenario=warmup", "driver.warmup_s=2"]},
                ],
            }
        )
    )
    output = tmp_path / "results"
    assert (
        main(["evaluate-carla", str(config), "--output-dir", str(output), "--device", "cpu"]) == 0
    )
    assert len(controllers) == 2 and controllers[0] is not controllers[1]
    report = json.loads((output / "run.json").read_text())
    assert report["output_mode"] == "control"
    assert report["simulation_step_s"] == (0.01 if control_step_s == 0.03 else 0.05)
    assert report["planning_step_s"] == 0.1
    assert report["control_step_s"] == (control_step_s or 0.05)
    assert report["num_passed"] == 2 and report["num_error"] == 0
    assert [row["controller"] for row in report["cases"]] == ["pure_pursuit"] * 2
    assert [row["warmup_s"] for row in report["cases"]] == [0.13 if control_step_s else 0.15, 2.0]


@pytest.mark.parametrize(
    "override",
    [
        "driver.output_mode=control",
        "+driver.policy_timestep_s=0.02",
        "driver.planning_timestep_s=0.05",
        "server.fixed_delta_seconds=0.02",
        "server={fixed_delta_seconds:0.02}",
    ],
)
def test_control_job_owns_the_clocks(tmp_path, override):
    """Reject case overrides that would change the control job clocks."""
    config = {
        "driver": {"controller": {}},
        "cases": [{"id": "one", "overrides": ["scenario=cut_in/left", override]}],
    }
    with pytest.raises(ValueError, match="managed by the CARLA job"):
        carla.run_job(config, tmp_path / "job", device="cpu")


@pytest.mark.parametrize("requested", [None, 0.05])
def test_fixed_period_is_inferred_or_rejected_before_launch(tmp_path, monkeypatch, requested):
    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    calls = []
    controller = pure_pursuit_controller()
    controller.period_ns = 30_000_000
    controller.close = lambda: calls.append("close")
    from e2e_devkit.evaluation.runtime import construction

    monkeypatch.setattr(construction, "build_controller", lambda *args, **kwargs: controller)

    def run_case(command, overrides, driver, output, **kwargs):
        calls.append(kwargs["control_step_s"])
        return backend.CaseResult(True, "", output / "verdict.json")

    monkeypatch.setattr(carla, "run_case", run_case)
    config = {
        "driver": {
            "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
            "controller": {
                "factory": "e2e_devkit.drivers.controllers.pure_pursuit:pure_pursuit_controller"
            },
        },
        "cases": [{"id": "test", "overrides": ["scenario=test"]}],
    }
    if requested is not None:
        config["control_step_s"] = requested
    report = carla.run_job(config, tmp_path / "job", device="cpu")
    if requested is None:
        assert calls == [0.03, "close"]
        assert report["control_step_s"] == 0.03
    else:
        assert calls == ["close"]
        assert "period_ns" in report["cases"][0]["simulation_context"]["error_message"]


def test_invalid_controller_is_released(monkeypatch):
    from types import SimpleNamespace

    from e2e_devkit.evaluation.runtime import construction

    closed = []
    component = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(construction, "factory", lambda *args, **kwargs: component)
    with pytest.raises(TypeError, match="controller factory"):
        construction.build_controller({}, device="cpu")
    assert closed == [True]


@pytest.mark.parametrize("period", [0.03, 0.05])
def test_comparison_keeps_physics_and_warmup_fixed(tmp_path, monkeypatch, period):
    """Changing the control period must not override the comparison conditions."""

    @contextmanager
    def serve(driver, *, map_dir, on_attempt_start, on_plan):
        yield "127.0.0.1:1234"

    def run(argv, log, timeout_s):
        flags = dict(arg.split("=", 1) for arg in argv[1:])
        assert float(flags["driver.policy_timestep_s"]) == period
        assert float(flags["server.fixed_delta_seconds"]) == 0.01
        assert float(flags["driver.warmup_s"]) == 0.3
        folder = tmp_path / "job/cases/a/acs"
        folder.mkdir()
        (folder / "Case_result.json").write_text('{"passed": true}')
        return 0

    monkeypatch.setattr(backend, "serving_driver", serve)
    monkeypatch.setattr(backend, "_run", run)
    config = {
        "control_step_s": period,
        "simulation_step_s": 0.01,
        "warmup_s": 0.3,
        "cases": [{"id": "a", "overrides": ["scenario=test"]}],
        "driver": {
            "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
            "controller": {
                "factory": "e2e_devkit.drivers.controllers.pure_pursuit:pure_pursuit_controller"
            },
        },
    }
    report = carla.run_job(config, tmp_path / "job", device="cpu")
    assert report["num_passed"] == 1
    assert report["simulation_step_s"] == 0.01
    assert report["cases"][0]["warmup_s"] == 0.3


@pytest.mark.parametrize("step", [0.02, 0.03, 0.0000005])
def test_physics_tick_must_fit_both_clocks_in_whole_microseconds(step):
    with pytest.raises(ValueError, match="simulation_step_s"):
        backend.simulation_step_s(0.03, step)


@pytest.mark.parametrize(
    ("warmup_s", "overrides", "message"),
    [
        (0.1, [], "at least"),
        (0.155, [], "whole number"),
        (0.3, ["driver.warmup_s=0.4"], "not both"),
    ],
)
def test_invalid_warmup_fails_before_starting_acs(tmp_path, warmup_s, overrides, message):
    config = {
        "driver": {
            "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
            "controller": {
                "factory": "e2e_devkit.drivers.controllers.pure_pursuit:pure_pursuit_controller"
            },
        },
        "warmup_s": warmup_s,
        "cases": [{"id": "a", "overrides": ["scenario=test", *overrides]}],
    }
    report = carla.run_job(config, tmp_path / "job", device="cpu")
    assert report["num_error"] == 1
    assert message in report["cases"][0]["simulation_context"]["error_message"]
    assert not (tmp_path / "job/cases/a/scenario.log").exists()


@pytest.mark.parametrize("key", ["simulation_step_s", "warmup_s", "control_step_s"])
def test_trajectory_job_rejects_control_timing_settings(tmp_path, key):
    with pytest.raises(ValueError, match=f"{key} requires a controller"):
        carla.run_job({"driver": {}, key: 0.1}, tmp_path, device="cpu")


@pytest.mark.parametrize("exported, aborted", [(True, False), (False, False), (True, True)])
def test_record_plan_inputs_can_replay_an_attempt_without_the_driver(
    tmp_path, monkeypatch, exported, aborted
):
    """Only the final attempt contributes original planning observations."""
    from t4scene import (
        ControlOutput,
        ControlOutputMetadata,
        ControlOutputs,
        PlanningOutputMetadata,
        PlanningOutputs,
    )
    from t4scene.protobuf import to_proto

    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from e2e_devkit.evaluation.runner import EvaluationRunner
    from tests.fixtures.open_loop import record
    from tests.fixtures.plans import ego_plan, recorded_future

    def run_case(command, overrides, driver, output, *, on_attempt_start, on_plan, **kwargs):
        attempt = record().planning_scene
        on_attempt_start()
        on_plan(attempt)
        on_plan(attempt)
        scene = record(1).planning_scene
        on_attempt_start()
        on_plan(scene)
        output = output / "acs"
        output.mkdir(parents=True)
        result = backend.CaseResult(True, "", output / "Drive_result.json")
        result.result_path.write_text('{"passed": true}')
        if not exported:
            return result
        plan = ego_plan(
            recorded_future(scene, 40, 0.1, current_ego_local=True),
            timestamp_ns=int(scene.current_frame.timestamp_ns),
        )
        plans = PlanningOutputs(PlanningOutputMetadata(scene.scene_metadata.scene_id), [plan])
        from t4scene.protobuf import MapResourceStore

        maps = MapResourceStore(map_encoding="simple_lanelet2_snapshot")
        resource = maps.export_map(scene.map)
        (output / "Drive.t4scene.map.pb").write_bytes(resource.SerializeToString())
        (output / "Drive.t4scene.pb").write_bytes(
            to_proto(scene, map_resources=maps).SerializeToString()
        )
        (output / "Drive.t4scene.planning.pb").write_bytes(plans.to_proto().SerializeToString())
        if aborted:
            controls = ControlOutputs(
                ControlOutputMetadata(scene.scene_metadata.scene_id),
                [ControlOutput(plan.timestamp_ns, 0.0, 2.0)],
            )
            (output / "Drive.t4scene.control.pb").write_bytes(
                controls.to_proto().SerializeToString()
            )
            raise RuntimeError("policy teardown failed")
        return result

    monkeypatch.setattr(carla, "run_case", run_case)
    config = {
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "cases": [{"id": "test", "overrides": ["scenario=test", "t4scene.enabled=true"]}],
        "record_planning_inputs": True,
    }
    output = tmp_path / "run"
    report = carla.run_job(config, output, device="cpu")
    assert json.loads((output / "run.json").read_text())["cases"] == report["cases"]
    assert report["num_passed"] == int(not aborted)
    assert report["num_error"] == int(aborted)
    assert report["cases"][0]["result"] == "cases/test/acs/Drive_result.json"
    assert len(report["cases"][0]["recording"]["observations"]) == 1
    reader = EvaluationRunReader(output / "run.json")
    (case,) = reader
    assert not case.errors
    assert case.planning_scenes[0].scene_metadata.scene_id == "sample-1"
    runner = EvaluationRunner({"plan": {"type": "departure", "device": "cpu", "horizon_s": 4.0}})
    result = runner.evaluate([case])
    if aborted:
        assert case.executed_scene is not None
        assert case.planning_outputs is not None
        assert case.control_outputs is not None
        assert not result["cases"][0]["errors"]
        assert case.simulation_context.error_message == "policy teardown failed"
    assert result["summary"]["plan"]["scored"] == int(exported and not aborted)


@pytest.mark.parametrize("exits", [True, False])
def test_stop_terminates_surviving_children_even_if_launcher_exits(monkeypatch, exits):
    """The launcher leaving does not mean the whole process group is gone."""
    signals = []

    class Launcher:
        pid = 123

        def wait(self, timeout=None):
            if timeout and not exits:
                raise subprocess.TimeoutExpired("launcher", timeout)
            return 0

    monkeypatch.setattr(backend.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    backend._stop(Launcher())
    assert signals == [(123, signal.SIGTERM), (123, signal.SIGKILL)]
