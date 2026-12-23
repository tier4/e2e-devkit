"""Evaluate one Driver across a list of CARLA scenarios, independently of recorded replay."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Any

from t4scene.data.tags import normalize_tags

from e2e_devkit.common.artifact_io import write_json_atomic
from e2e_devkit.common.timestamps import interval_to_ns, ns_to_s
from e2e_devkit.common.validation import (
    require_bool,
    require_float,
    require_mapping,
)
from e2e_devkit.drivers.contract import Closes, driver_cleanup
from e2e_devkit.evaluation.base.episode_evaluator import SimulationContext
from e2e_devkit.evaluation.recording import EvaluationRunWriter
from e2e_devkit.evaluation.runtime.construction import build_driver
from e2e_devkit.evaluation.runtime.inference_identity import inference_identity
from e2e_devkit.sim.carla.backend import (
    CONTROL_MANAGED_OVERRIDES,
    CONTROL_STEP_S,
    MANAGED_OVERRIDES,
    PLANNING_STEP_S,
    ScenarioInfrastructureError,
    recording,
    result_file,
    run_case,
    simulation_step_s,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Case:
    id: str
    overrides: tuple[str, ...]
    tags: tuple[str, ...]


def _strings(items: Any, label: str) -> tuple[str, ...]:
    """Validate a list of nonempty command or override strings."""
    if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError(f"{label} must be a list of nonempty strings")
    return tuple(items)


def _cases(raw: Any, *, control: bool = False) -> list[Case]:
    """Reject duplicate cases and overrides owned by the runner."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("cases must be a nonempty list")
    managed = MANAGED_OVERRIDES | CONTROL_MANAGED_OVERRIDES if control else MANAGED_OVERRIDES
    cases: list[Case] = []
    seen: set[str] = set()
    for item in raw:
        spec = require_mapping(item, "case")
        if unknown := spec.keys() - {"id", "overrides", "tags"}:
            raise ValueError(f"unknown CARLA case keys: {', '.join(sorted(unknown))}")
        case_id = spec.get("id")
        if not isinstance(case_id, str) or not re.fullmatch(
            r"[\w-]+(?:\.[\w-]+)*", case_id, re.ASCII
        ):
            raise ValueError(f"invalid case id {case_id!r}")
        if case_id in seen:
            raise ValueError(f"duplicate case id {case_id!r}")
        seen.add(case_id)
        overrides = _strings(spec.get("overrides"), f"{case_id} overrides")
        if not any(option.startswith("scenario=") for option in overrides):
            raise ValueError(f"{case_id}: specify a concrete scenario= override")
        for option in overrides:
            key, sep, value = option.partition("=")
            if not sep or key.startswith("-"):
                raise ValueError(f"{case_id}: expected a Hydra key=value override, got {option!r}")
            key = key.lstrip("+~").strip()
            # Keep config groups such as server=mini_carla, but reject inline replacements.
            replaces_group = value.lstrip().startswith("{") and (
                key == "driver" or (control and key == "server")
            )
            if key in managed or replaces_group:
                raise ValueError(f"{case_id}: {key} is managed by the CARLA job")
        cases.append(Case(case_id, overrides, normalize_tags(spec.get("tags", ()))))
    return cases


def _control_period(requested: float | None, period_ns: int | None) -> float:
    """Use the follower clock when fixed and reject conflicting overrides before launch."""
    if period_ns is None:
        return CONTROL_STEP_S if requested is None else requested
    if requested is not None and interval_to_ns(requested) != period_ns:
        raise ValueError("control_step_s does not match controller.period_ns")
    return ns_to_s(period_ns)


def run_job(config: Mapping[str, Any], output: Path, *, device: str) -> dict[str, Any]:
    """Run one case at a time and keep scenario failures separate from execution errors."""
    if unknown := config.keys() - {
        "driver",
        "control_step_s",
        "simulation_step_s",
        "warmup_s",
        "scenario_command",
        "record_planning_inputs",
        "cases",
        "timeout_s",
    }:
        raise ValueError(f"unknown CARLA job keys: {', '.join(sorted(unknown))}")
    spec = require_mapping(config.get("driver"), "driver")
    controller_spec = (
        require_mapping(spec["controller"], "driver.controller") if "controller" in spec else None
    )

    def timing(key: str) -> float | None:
        if key not in config:
            return None
        if controller_spec is None:
            raise ValueError(f"CARLA {key} requires a controller")
        return require_float(config[key], f"CARLA {key}", minimum=0.0, inclusive=False)

    requested = timing("control_step_s")
    physics_step_s = timing("simulation_step_s")
    warmup_s = timing("warmup_s")
    control_step_s = _control_period(requested, None)
    cases = _cases(config.get("cases"), control=controller_spec is not None)
    command = _strings(config.get("scenario_command", ["scenario"]), "scenario_command")
    if not command:
        raise ValueError("scenario_command must name the ACS executable")
    timeout = require_float(config.get("timeout_s", 300.0), "timeout_s", minimum=0, inclusive=False)
    identity = inference_identity(spec)
    controller_identity = (
        inference_identity(controller_spec) if controller_spec is not None else None
    )
    output = output.resolve()
    capture = require_bool(config.get("record_planning_inputs", False), "record_planning_inputs")
    if capture and any("t4scene.enabled=true" not in case.overrides for case in cases):
        raise ValueError("record_planning_inputs requires t4scene.enabled=true on every case")
    writer = EvaluationRunWriter(output)
    try:
        driver = build_driver(spec, device=device, control=True)
    except BaseException:
        with suppress(OSError):
            output.rmdir()
        raise
    counts: Counter[str] = Counter()
    with driver_cleanup() as on_exit:
        if isinstance(driver, Closes):
            on_exit(driver.close)
        for case in cases:
            case_dir = output / "cases" / case.id
            observations: list[dict[str, str]] = []

            def record_plan(scene, *, files=observations, key=case.id):
                """Retain exact Driver inputs, discarding a retried rollout's index."""
                files.append(writer.write_scene(scene, f"cases/{key}/observations/{len(files)}.pb"))

            row: dict[str, Any] = {"id": case.id, "overrides": list(case.overrides)}
            if case.tags:
                row["tags"] = list(case.tags)
            try:
                if driver.controller_info is not None:
                    row["controller"] = driver.controller_info.name
                    control_step_s = _control_period(requested, driver.controller_info.period_ns)
                outcome = run_case(
                    command,
                    case.overrides,
                    driver,
                    case_dir,
                    timeout_s=timeout,
                    on_attempt_start=observations.clear if capture else None,
                    on_plan=record_plan if capture else None,
                    control_step_s=control_step_s,
                    physics_step_s=physics_step_s,
                    warmup_s=warmup_s,
                )
            except (
                ImportError,
                OSError,
                TypeError,
                ValueError,
                RuntimeError,
                TimeoutExpired,
            ) as exc:
                logger.error("CARLA case %s: %s", case.id, exc)
                row["status"] = "error"
                if isinstance(exc, TimeoutExpired):
                    code = "timeout"
                elif isinstance(exc, ScenarioInfrastructureError):
                    code = "infrastructure"
                else:
                    code = type(exc).__name__
                context = SimulationContext(
                    simulator="carla", error_code=code, error_message=str(exc)
                )
                # ACS can finish exporting before the policy reports a teardown error.
                result = None
                with suppress(OSError, RuntimeError):
                    result = result_file(case_dir)
            else:
                context = SimulationContext(simulator="carla")
                result = outcome.result_path
                if outcome.warmup_s is not None:
                    row["warmup_s"] = outcome.warmup_s
                row.update(status="passed" if outcome.passed else "failed", message=outcome.message)
            files: dict[str, Any] = {}
            if result is not None:
                row["result"] = str(result.relative_to(output))
                files.update(recording(result, output))
                if "t4scene.enabled=true" in case.overrides and "scene" not in files:
                    logger.warning("CARLA case %s: ACS did not export the executed Scene", case.id)
            if observations:
                files["observations"] = observations
            if files:
                row["recording"] = files
            row["simulation_context"] = context.metadata()
            writer.append_recording(row)
            counts[row["status"]] += 1
            write_json_atomic(case_dir / "case.json", row)

        report: dict[str, Any] = dict(
            backend="autoware_carla_scenario",
            output_mode="control" if controller_identity is not None else "trajectory",
            # ACS waits for the RPC without advancing the simulated world.
            planner_latency_ns=0,
            t4scene_version=version("t4scene"),
            driver=driver.name,
            identity=identity,
            scenario_command=command,
            num_cases=len(cases),
            **{f"num_{status}": counts[status] for status in ("passed", "failed", "error")},
        )
        if controller_identity is not None:
            report.update(
                planning_step_s=PLANNING_STEP_S,
                control_step_s=control_step_s,
                controller_identity=controller_identity,
            )
            if counts["error"] < len(cases):
                report["simulation_step_s"] = simulation_step_s(control_step_s, physics_step_s)
        writer.finish(metadata=report)
        return writer.index
