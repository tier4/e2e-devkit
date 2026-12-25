"""Building what an evaluation job runs: the Driver every job builds from its spec (open loop,
closed loop, latency), the evaluators' field needs, and the open-loop job's Scene driver.

Configuration is trusted Python application configuration: explicit module:callable
factories support external models and any Source without importing them in runners.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

from t4scene import PlanningOutput, SceneMetadata

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import DevkitError, check_arguments
from e2e_devkit.data.contract import OsmResourceSource
from e2e_devkit.drivers.contract import BindsMapResources, BindsRank, Closes, Driver
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    PlanningRecordRequirements,
)
from e2e_devkit.evaluation.base.evaluator import Evaluator, EvaluatorRequirements
from e2e_devkit.evaluation.runtime.inference_identity import inference_identity


def factory(spec: Mapping[str, Any], **overrides: Any) -> Any:
    """What the `module:callable` that `spec` names returns for its `kwargs`.

    A name that does not exist or an argument the callable does not take is refused; an error raised
    inside the module or the callable propagates.
    """
    path = spec.get("factory")
    module, _, name = str(path).partition(":")
    if not module or not name:
        raise DevkitError(f"a factory is named module:callable, not {path!r}")
    try:
        target: Any = import_module(module)
    except ModuleNotFoundError as error:
        if not f"{module}.".startswith(f"{error.name}."):  # an import inside the module
            raise
        raise DevkitError(f"factory {path!r}: {error}") from error
    for attribute in name.split("."):
        if not hasattr(target, attribute):
            raise DevkitError(f"factory {path!r}: {module} has no {name}")
        target = getattr(target, attribute)
    arguments = {**spec.get("kwargs", {}), **overrides}
    check_arguments(target, arguments, f"factory {path!r}")
    return target(**arguments)


def build_driver(spec: Mapping[str, Any], *, device: str) -> Driver:
    """The Driver a ``driver:`` specification names, on ``device``; one that cannot drive a batch is
    closed and refused."""
    driver = factory(spec, device=device)
    # A runtime-checkable Protocol only checks that the members exist; its methods must be callable.
    methods = ("drive_batch", "start_session", "close_session")
    try:
        if not isinstance(driver, Driver) or not all(callable(getattr(driver, m)) for m in methods):
            raise TypeError(
                "the driver factory must return a Driver (drivers.contract.Driver): name,"
                " requirements, sensors, runs_torch, drive_batch, start_session and close_session"
            )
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


def planning_outputs(plans: Sequence[PlanningOutput], expected_count: int) -> list[PlanningOutput]:
    """Require one PlanningOutput for every input Scene."""
    if len(plans) != expected_count or any(not isinstance(plan, PlanningOutput) for plan in plans):
        raise ValueError("drive_batch must return one PlanningOutput per Scene")
    return list(plans)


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
