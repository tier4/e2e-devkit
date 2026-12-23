"""Run one case in the external autoware_carla_scenario process."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import TYPE_CHECKING, Any

from e2e_devkit.common.timestamps import NS_PER_US, interval_to_ns, ns_to_s
from e2e_devkit.sim.carla.policy import required_history, serving_driver

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from t4scene import T4Scene

    from e2e_devkit.drivers.contract import Driver


# These values tie the runner to this job's policy, map resources and artifacts.
MANAGED_OVERRIDES = frozenset(
    {
        "driver.address",
        "driver.cameras",
        "driver.carla_protocol",
        "driver.lidars",
        "driver.map_dir",
        "driver.output_mode",
        "driver.policy",
        "driver.send_renderer_data",
        "driver.t4_scene",
        "driver.transport",
        "ego.entity",
        "hydra.run.dir",
        "launcher",
    }
)

CONTROL_MANAGED_OVERRIDES = frozenset(
    {"driver.policy_timestep_s", "driver.planning_timestep_s", "server.fixed_delta_seconds"}
)
PLANNING_STEP_S = 0.1
CONTROL_STEP_S = 0.05
_DEFAULT_SIM_STEP_S = 0.05


class ScenarioInfrastructureError(RuntimeError):
    """ACS identified an infrastructure failure in its scenario verdict."""


@dataclass(frozen=True)
class CaseResult:
    passed: bool
    message: str
    result_path: Path
    warmup_s: float | None = None


def result_file(output: Path) -> Path | None:
    """Only one ACS verdict can identify the final attempt's recording."""
    paths = list((output / "acs").glob("*_result.json"))
    if len(paths) > 1:
        raise RuntimeError(f"expected one ACS result, got {len(paths)}; see scenario.log")
    return paths[0] if paths else None


def recording(result_path: Path, root: Path) -> dict[str, str]:
    """Discover ACS sidecars without importing the simulator into replay code."""
    stem = result_path.name.removesuffix("_result.json")
    paths = {
        "scene": ".t4scene.pb",
        "map": ".t4scene.map.pb",
        "planning_outputs": ".t4scene.planning.pb",
        "control_outputs": ".t4scene.control.pb",
    }
    return {
        key: str(path.relative_to(root))
        for key, suffix in paths.items()
        if (path := result_path.with_name(stem + suffix)).is_file()
    }


def run_case(
    command: Sequence[str],
    overrides: Sequence[str],
    driver: Driver,
    output: Path,
    *,
    timeout_s: float,
    on_attempt_start: Callable[[], None] | None = None,
    on_plan: Callable[[T4Scene], None] | None = None,
    control_step_s: float = CONTROL_STEP_S,
    physics_step_s: float | None = None,
    warmup_s: float | None = None,
) -> CaseResult:
    """Run one ACS scenario; CARLA's tick, traffic and trajectory tracking belong to ACS."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    artifacts = output / "acs"
    map_dir = output / "maps"
    map_dir.mkdir()
    job_overrides: list[str] = []
    if driver.controller_info is not None:
        job_overrides, warmup_s = _control_overrides(
            overrides, required_history(driver), control_step_s, physics_step_s, warmup_s
        )
    # Sample every physics tick by default. The first recorded tick can
    # fall between two planner calls after warm-up.
    if not any(opt.lstrip("+").startswith("t4scene.step_s=") for opt in overrides):
        job_overrides.append("t4scene.step_s=${server.fixed_delta_seconds}")
    with serving_driver(
        driver, map_dir=map_dir, on_attempt_start=on_attempt_start, on_plan=on_plan
    ) as address:
        argv = [
            *command,
            *overrides,
            *job_overrides,
            "ego.entity=carla_driver",
            f"driver.address={address}",
            "driver.carla_protocol=true",
            "driver.policy=null",
            "driver.transport=tcp",
            "driver.cameras=[]",
            "driver.lidars=[]",
            f"driver.map_dir={json.dumps(str(map_dir), ensure_ascii=False)}",
            "driver.send_renderer_data=true",
            "driver.t4_scene=true",
            f"hydra.run.dir={json.dumps(str(artifacts), ensure_ascii=False)}",
        ]
        with (output / "scenario.log").open("wb") as log:
            status = _run(argv, log, timeout_s)
        result = _result(output, status, warmup_s)
    # A failed policy RPC can abort ACS before it writes a verdict.
    if result is None:
        raise RuntimeError(f"expected one ACS result, got 0 (exit {status}); see scenario.log")
    return result


def simulation_step_s(control_step_s: float, requested: float | None = None) -> float:
    """Use the chosen physics grid or derive one that fits both decision clocks."""
    control_ns = interval_to_ns(control_step_s)
    planning_ns = interval_to_ns(PLANNING_STEP_S)
    if control_ns % NS_PER_US:
        raise ValueError("CARLA control_step_s must be a whole number of microseconds")
    if requested is None:
        return ns_to_s(gcd(interval_to_ns(_DEFAULT_SIM_STEP_S), planning_ns, control_ns))
    step_ns = interval_to_ns(requested)
    if step_ns % NS_PER_US or planning_ns % step_ns or control_ns % step_ns:
        raise ValueError(
            "simulation_step_s must be a whole number of microseconds dividing "
            "both the planning and control periods"
        )
    return requested


def _control_overrides(
    overrides: Sequence[str],
    history_frames: int,
    control_step_s: float,
    physics_step_s: float | None,
    warmup_s: float | None,
) -> tuple[list[str], float]:
    """Resolve history and warm-up once for the ACS command and the case report."""
    history_ns = history_frames * interval_to_ns(PLANNING_STEP_S)
    minimum_ns = history_ns + interval_to_ns(control_step_s)
    tick_s = simulation_step_s(control_step_s, physics_step_s)
    configured = dict(option.lstrip("+").split("=", maxsplit=1) for option in overrides)
    options = [
        "driver.output_mode=control",
        f"driver.policy_timestep_s={control_step_s}",
        f"driver.planning_timestep_s={PLANNING_STEP_S}",
        f"server.fixed_delta_seconds={tick_s}",
    ]
    if "driver.warmup_s" in configured:
        if warmup_s is not None:
            raise ValueError("specify either job warmup_s or case driver.warmup_s, not both")
        warmup_s = float(configured["driver.warmup_s"])
    else:
        if warmup_s is None:
            warmup_s = ns_to_s(minimum_ns)
        options.append(f"driver.warmup_s={warmup_s}")
    if not math.isfinite(warmup_s) or warmup_s < ns_to_s(minimum_ns):
        raise ValueError(
            f"driver.warmup_s must be at least {ns_to_s(minimum_ns):g} s for scheduled control"
        )
    if interval_to_ns(warmup_s) % interval_to_ns(tick_s):
        raise ValueError("warmup_s must be a whole number of physics ticks")
    history_s = ns_to_s(history_ns)
    if "driver.t4_scene_history_s" in configured:
        value = float(configured["driver.t4_scene_history_s"])
        if not math.isfinite(value) or value < history_s:
            raise ValueError(
                f"driver.t4_scene_history_s must be at least {history_s:g} s for scheduled control"
            )
    else:
        options.append(f"driver.t4_scene_history_s={max(3.0, history_s):g}")
    return options, warmup_s


def _run(argv, log, timeout_s: float) -> int:
    """Run ACS without importing the policy process's Python overlay."""
    env = {
        key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}
    }
    with subprocess.Popen(
        argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
    ) as proc:
        try:
            return proc.wait(timeout=timeout_s)
        except BaseException:
            _stop(proc)
            raise


def _stop(proc: subprocess.Popen) -> None:
    """Give ACS time to clean up the simulator before terminating the process group."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)
    # The launcher may exit while a child still owns the simulator connection.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _result(output: Path, status: int, warmup_s: float | None) -> CaseResult | None:
    """Read the single ACS verdict and distinguish it from infrastructure errors."""
    if status not in (0, 1):
        raise RuntimeError(f"scenario exited with code {status}; see scenario.log")
    path = result_file(output)
    if path is None:
        return None
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    passed = data.get("passed") if isinstance(data, dict) else None
    if not isinstance(passed, bool) or passed != (status == 0):
        raise RuntimeError(f"{path.name}: verdict disagrees with scenario exit code {status}")
    message = str(data.get("message", ""))
    failure = data.get("failure")
    if not passed and isinstance(failure, dict) and failure.get("category") == "infrastructure":
        raise ScenarioInfrastructureError(
            f"scenario infrastructure failure: {message or path.name}"
        )
    return CaseResult(passed, message, path, warmup_s)
