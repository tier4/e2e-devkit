"""Building what an evaluation job runs: the Driver every job builds from its spec (open loop,
closed loop, latency), the evaluators' field needs, and the open-loop job's Scene driver.

Configuration is trusted Python application configuration: explicit module:callable
factories support external models and any Source without importing them in runners.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from pkgutil import resolve_name
from typing import Any

from t4scene import PlanningOutput, SceneMetadata

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.validation import require_mapping, require_text
from e2e_devkit.data.contract import OsmResourceSource
from e2e_devkit.drivers.contract import BindsMapResources, BindsRank, Closes, Driver, DriverOutput
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    PlanningRecordRequirements,
)
from e2e_devkit.evaluation.base.evaluator import Evaluator, EvaluatorRequirements
from e2e_devkit.evaluation.runtime.inference_identity import inference_identity


def resolve_factory(spec):
    """Resolve a configured callable before invoking it so lookup errors identify the factory."""
    path = require_text(spec.get("factory"), "factory")
    if ":" not in path:
        raise ValueError(f"expected a module:callable factory, got {path!r}")
    try:
        target = resolve_name(path)
    except (ImportError, AttributeError, ValueError) as error:
        raise ValueError(f"cannot resolve factory {path!r}: {error}") from error
    if not callable(target):
        raise TypeError(f"factory {path!r} must be callable")
    return target


def factory(spec: Mapping[str, Any], **overrides: Any) -> Any:
    """Build a configured object with explicit runtime overrides."""
    target = resolve_factory(spec)
    return target(**{**spec.get("kwargs", {}), **overrides})


def build_driver(spec: Mapping[str, Any], *, device: str, control: bool = False) -> Driver:
    """The Driver a ``driver:`` specification names, on ``device``; one that cannot drive a batch is
    closed and refused."""
    options = {}
    if control and "controller" in spec:
        controller = require_mapping(spec["controller"], "driver.controller")
        options["controller_factory"] = partial(build_controller, controller, device=device)
    driver = factory(spec, device=device, **options)
    # A runtime-checkable Protocol only checks that the members exist; its methods must be callable.
    methods = ("drive_batch", "start_session", "close_session")
    try:
        if not isinstance(driver, Driver) or not all(callable(getattr(driver, m)) for m in methods):
            raise TypeError(
                "the driver factory must return a Driver (drivers.contract.Driver): name,"
                " requirements, sensors, runs_torch, controller_info, drive_batch, start_session and close_session"
            )
        if (driver.controller_info is not None) != bool(options):
            raise TypeError("the driver must use the configured controller_factory")
        # A driver offers a capability (PreparesInputs, PreparesMaps, BindsRank, BindsMapResources,
        # Closes) by defining its method; a member set to anything not callable, None included, is
        # broken.
        for name in ("prepare_batch", "prepare_map", "bind_rank", "bind_map_resources", "close"):
            if hasattr(driver, name) and not callable(getattr(driver, name)):
                raise TypeError(f"the driver's {name} must be callable")
    except TypeError:
        if isinstance(driver, Closes) and callable(driver.close):
            driver.close()
        raise
    return driver


def build_controller(spec, *, device):
    """Build a case's configured Controller and require its public methods and Scene requirements."""
    from t4scene.requirements import SceneRequirements

    from e2e_devkit.drivers.controllers.contract import Controller

    controller = factory(spec, device=device)
    if not (
        isinstance(controller, Controller)
        and isinstance(controller.name, str)
        and controller.name
        and isinstance(controller.requirements, SceneRequirements)
        and (
            controller.period_ns is None
            or (type(controller.period_ns) is int and controller.period_ns > 0)
        )
        and callable(controller.control)
    ):
        if isinstance(controller, Closes):
            controller.close()
        raise TypeError(
            "the controller factory must return a Controller with name, requirements, period_ns and control"
        )
    return controller


def build_scene_driver(config: Any, source: Any) -> tuple[Driver, dict[str, Any]]:
    """Build the rank's Driver and add its requested fields before reading Scenes."""
    identity = inference_identity(config.driver, source=config.source)
    driver = build_driver(config.driver, device=str(resolve_device(config.device)))
    try:
        # Coverage and validated-cache policies remain owned by the strategy.
        source.driver_fields = driver.requirements.requested_fields
        if isinstance(driver, BindsRank):
            driver.bind_rank(config.rank)
        if isinstance(driver, BindsMapResources) and isinstance(source.source, OsmResourceSource):
            driver.bind_map_resources(source.source.osm_resource)
    except BaseException:
        if isinstance(driver, Closes):
            driver.close()
        raise
    return driver, identity


def planning_outputs(outputs: Sequence[DriverOutput], expected_count: int) -> list[PlanningOutput]:
    """Extract the plan from each planning-only Driver response."""
    plans = [
        o.planning
        for o in outputs
        if isinstance(o, DriverOutput)
        and isinstance(o.planning, PlanningOutput)
        and o.control is None
    ]
    if len(plans) != len(outputs) or len(plans) != expected_count:
        raise ValueError(
            "drive_batch must return one DriverOutput per Scene with a PlanningOutput and no control"
        )
    return plans


def metadata(value: SceneMetadata) -> dict[str, Any]:
    return {"case_id": value.scene_id, "recording_id": value.recording_id, "tags": list(value.tags)}


def scene_error_message(error: Exception) -> str:
    """Explain how to fix insufficient Scene coverage reported by a consumer."""
    message = str(error)
    if isinstance(error, ValueError) and message.startswith(
        "Scene does not cover required history/future frames:"
    ):
        return f"{message}; configure the Source window accordingly"
    return message


def planning_requirements(
    evaluator: Evaluator | EpisodeEvaluator,
) -> EvaluatorRequirements | PlanningRecordRequirements:
    """Evidence modes implemented by the shared Scene open-loop job."""
    if isinstance(evaluator, EpisodeEvaluator):
        episode = evaluator.episode_requirements
        if (
            episode.reference_keys
            or episode.simulation_context is not None
            or episode.executed_scene is not None
            or episode.planning_records is None
        ):
            raise ValueError("open loop requires a plan or a sequence of planning decisions")
        return episode.planning_records
    required = evaluator.requirements
    if required is None or required.executed_scene is not None:
        raise ValueError("open loop cannot supply executed evidence")
    return required
