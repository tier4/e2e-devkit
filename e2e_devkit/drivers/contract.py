"""The driver contract: what every job calls a driver with, and the model driver most are.

SessionDriver owns planning and control decisions. ModelDriver supplies a Planner and data
adapter. A plan-only call needs no persistent session.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol, Union, runtime_checkable

import torch
from t4scene import ControlOutput, PlanningOutput, T4Scene
from t4scene.data.model_data import ModelData
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.t4.stored import NO_SENSORS, SensorRequest
from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.controllers.contract import (
    Controller,
    ControlReference,
    controls_at_tick,
)

ModelInput = dict[str, Any]
ModelBatch = dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class DecisionRequest:
    """The decisions due for one observation on the caller's clock."""

    plan: bool = True
    control: bool = False


@dataclass(frozen=True, eq=False)
class DriverOutput:
    """New decisions only. A held reference is private to the session."""

    planning: PlanningOutput | None = None
    control: ControlOutput | None = None


@dataclass(frozen=True)
class ControllerInfo:
    """Controller metadata needed before a simulator opens the first session."""

    name: str
    requirements: SceneRequirements
    period_ns: int | None


ControllerFactory = Callable[[], Controller]


@runtime_checkable
class Driver(Protocol):
    """One decision per input Scene. Omitting requests means planning only."""

    name: str
    controller_info: ControllerInfo | None

    @property
    def requirements(self) -> SceneRequirements: ...

    @property
    def sensors(self) -> SensorRequest: ...

    @property
    def runs_torch(self) -> bool: ...

    def drive_batch(
        self,
        scenes: Sequence[T4Scene],
        session_ids: Sequence[str | None] | None = None,
        *,
        requests: Sequence[DecisionRequest] | None = None,
    ) -> list[DriverOutput]: ...

    def start_session(self, session_id: str) -> DriverSession: ...

    def close_session(self, session_id: str) -> None: ...


@runtime_checkable
class PreparesInputs(Protocol):
    """A driver whose model inputs the open-loop job builds ahead, on its reader thread; its
    ``drive_batch`` then takes them as the keyword ``model_batch``."""

    def prepare_batch(self, scenes: Sequence[T4Scene]) -> ModelBatch: ...


@runtime_checkable
class PreparesMaps(Protocol):
    """A driver that prepares a Scene's map concurrently, ahead of planning on it."""

    def prepare_map(self, scene: T4Scene) -> None: ...


@runtime_checkable
class BindsRank(Protocol):
    """A driver that writes artifacts of its own, told which rank it runs as before it drives."""

    def bind_rank(self, rank: int) -> None: ...


@runtime_checkable
class Closes(Protocol):
    """A driver or controller closed by its owner on both success and failure."""

    def close(self) -> None: ...


@runtime_checkable
class BindsMapResources(Protocol):
    """A driver that takes a Source's stored-OSM lookup (``data.contract.OsmResourceSource``): the
    loader gives a Scene ID's stored OSM resource, or None, and the driver uses it with or
    without map warmup."""

    def bind_map_resources(self, loader: Callable[[str], pb.MapResource | None]) -> None: ...


def observation(
    scene: T4Scene,
    *,
    slice_model_data: Callable[[ModelData, int, int], ModelData | None] | None = None,
) -> T4Scene:
    """The rows of ``scene`` up to and including its current one, in its axes: all a driver may
    see. ``slice_model_data`` (a ``T4Scene.slice_time`` callback) keeps the part of the opaque
    ``model_data`` its model may read; by default none is carried. It checks nothing: rows
    where the ego is unavailable are cut as they are (the simulator's live Scene refuses an ego
    missing from its history rows itself).
    """
    history = scene.current_index + 1
    if history == len(scene.timestamps_ns) and not scene.model_data:
        return scene  # the window already ends at its current row and carries no model data
    return scene.slice_time(0, history, slice_model_data=slice_model_data or (lambda *_: None))


class PlannerDataAdapter(ABC):
    """Convert Scene inputs and model outputs independently of the execution engine.

    Inputs and batches are model-owned dictionaries: the implementation owns their keys, shapes,
    padding, normalization, output conversion and validation, and nothing else interprets them.
    Inputs may contain model-owned conversion context as well as features. Input construction must
    not require future ego/object targets; any deliberate use of recorded future signals must be
    an explicit model policy. A batch preserves sample order and multiplicity; it never silently
    drops an invalid sample.

    An adapter does no source IO or model execution: call ``build_input`` in CPU workers, then
    ``collate_inputs`` on their results. It may cache immutable map preprocessing, but must not
    mutate Scenes or carry model sessions into data workers.
    """

    sensors: SensorRequest = NO_SENSORS
    """The images and sweeps a closed-loop or replay job reads for this adapter's inputs.

    None by default.
    """

    @property
    @abstractmethod
    def requirements(self) -> SceneRequirements:
        """External Scene data required by this planning adapter; declare it even if empty."""

    def prepare_scene(self, scene: T4Scene) -> T4Scene:
        """Validate coverage and select history before feature construction.

        Override for an explicit recorded-signal or prepared-cache policy.
        Such policies must still exclude future ego/object targets.
        """
        self.requirements.validate(scene)
        return observation(scene, slice_model_data=self.slice_model_data)

    def build_input(self, scene: T4Scene) -> ModelInput:
        """Construct one input through the adapter's observation policy."""
        return self._build_input(self.prepare_scene(scene))

    @abstractmethod
    def _build_input(self, scene: T4Scene) -> ModelInput:
        """Build features from the observation selected by prepare_scene."""

    def validate_output(self, output: PlanningOutput) -> None:
        """Check decoded planning outputs; subclasses may check their own grid."""
        if not isinstance(output, PlanningOutput):
            raise TypeError("adapter must return PlanningOutput plans")
        output.validate()

    def validate_outputs(self, outputs: Sequence[PlanningOutput]) -> None:
        """Run the SDK batch check unless the adapter supplies per-plan constraints."""
        if type(self).validate_output is not PlannerDataAdapter.validate_output:
            for output in outputs:
                self.validate_output(output)
            return
        if not all(isinstance(output, PlanningOutput) for output in outputs):
            raise TypeError("adapter must return PlanningOutput plans")
        PlanningOutput.validate_batch(outputs)

    @abstractmethod
    def collate_inputs(self, inputs: Sequence[ModelInput]) -> ModelBatch:
        """Combine nonempty inputs in order, using this model's collation rules."""

    @abstractmethod
    def convert_output(self, model_output: Any, batch: ModelBatch) -> list[PlanningOutput]:
        """Convert model-owned output to one ego plan per batch input.

        Set each plan's ``timestamp_ns`` to its input's anchor time, which the adapter
        carries in its batch (``data.window_id.plan_key``), preserving order and multiplicity.
        The output's concrete type, device transfer and coordinate/unit conversion
        belong to the model integration. Map turn decisions to TurnIndicator;
        model-private values stay out.
        This method performs no model execution.
        """

    def slice_model_data(self, data: ModelData, start: int, stop: int) -> ModelData | None:
        """Keep the part of ``model_data`` this model may read after a time cut.

        A ``T4Scene.slice_time`` callback: public fields are cut by the Scene,
        but ``model_data`` is opaque to the library and only the model knows
        which of its keys hold rows after the current one. The default drops
        the payload, so nothing passes a history cut unless the model opts in.
        Must not mutate ``data``.
        """
        del data, start, stop
        return None

    def build_input_batch(self, scenes: Sequence[T4Scene]) -> ModelBatch:
        """Serial convenience path; parallel scheduling belongs to the caller."""
        if not scenes:
            raise ValueError("cannot build an empty model batch")
        return self.collate_inputs([self.build_input(scene) for scene in scenes])


class Planner(ABC):
    """Execute a prepared batch on any runtime, returning model-owned raw output.

    Own weights/runtime/device state, never an adapter or Source. The corresponding
    adapter defines the batch and output layouts. Batch order and multiplicity
    must be preserved. This contract does not prescribe Torch or training APIs.
    """

    runs_torch = True
    """Whether `plan_batch` runs a torch model.

    A planner on another runtime (ONNX Runtime) sets it False. GPU scoring captures CUDA graphs,
    which cannot overlap another thread's torch work, so it may then run beside the planner.
    """

    @abstractmethod
    def plan_batch(self, batch: ModelBatch) -> Any:
        """Run inference; Driver asks its adapter to decode the result."""


class TorchPlanner(Planner):
    """Owns one PyTorch model in the execution process.

    The model is loaded on the first :meth:`plan_batch`, never in ``__init__``, so
    a planner can be built independently of CPU data workers without
    paying for a checkpoint, and a batch that fails to build never loads one.
    """

    def __init__(self, device: Union[str, torch.device] = "cpu") -> None:
        self.device = torch.device(device)
        self._model: Any = None

    @abstractmethod
    def load_model(self) -> Any:
        """Build the model and load its weights; a ``torch.nn.Module`` is moved
        to :attr:`device` and put in eval mode."""

    @abstractmethod
    def run(self, model: Any, batch: ModelBatch) -> Any:
        """Execute ``model`` under ``torch.inference_mode``.

        The adapter can include output-conversion context alongside features.
        Select the model's feature keys before forwarding keyword arguments; the
        adapter's conversion context in the batch, such as each input's plan key, is not a feature.
        """

    @property
    def model(self) -> Any:
        """The loaded model; loads it on first access."""
        if self._model is None:
            model = self.load_model()
            if model is None:
                raise ValueError(f"{type(self).__name__}.load_model returned None")
            if isinstance(model, torch.nn.Module):
                model = model.to(self.device).eval()
            self._model = model
        return self._model

    def prepare_batch(self, batch: ModelBatch) -> ModelBatch:
        """Last step before the model: device placement by default.

        Override to add what the model consumes but no scene provides, such as
        a diffusion model's initial noise; call ``super()`` to keep the move.
        """
        return _move_to_device(batch, self.device)

    def plan_batch(self, batch: ModelBatch) -> Any:
        model = self.model
        prepared = self.prepare_batch(batch)
        with torch.inference_mode():
            return self.run(model, prepared)


def _move_to_device(value: Any, device: torch.device) -> Any:
    """Move every tensor inside nested dicts, lists and tuples to ``device``."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


@dataclass
class DriverSession:
    """One rollout's planner state, anchored reference and optional controller."""

    session_id: str | None
    state: dict[str, Any] = field(default_factory=dict)
    reference: ControlReference | None = None
    controller: Controller | None = None


@contextmanager
def driver_cleanup() -> Iterator[Callable[..., None]]:
    """Defer ordinary close errors so they cannot mask a job failure or cancellation."""
    failures: list[Exception] = []

    def close(callback: Callable[..., None], *args: object) -> None:
        """Let ExitStack propagate cancellation even when another close hook fails."""
        try:
            callback(*args)
        except Exception as error:
            failures.append(error)

    def on_exit(callback: Callable[..., None], *args: object) -> None:
        """Register a Driver or session close hook for reverse-order teardown."""
        callbacks.callback(close, callback, *args)

    try:
        with ExitStack() as callbacks:
            yield on_exit
    except BaseException as primary:
        for failure in failures:
            primary.add_note(f"Driver cleanup also failed: {failure}")
        if failures and primary.__cause__ is None:
            raise primary from failures[0]
        raise
    if failures:
        raise RuntimeError(f"Driver cleanup failed: {failures[0]}") from failures[0]


def _close_controller(controller: object) -> None:
    if isinstance(controller, Closes):
        controller.close()


class SessionDriver:
    """Implement plan_batch for the subset due for planning.

    Unnamed observations have temporary planning state. A named session owns its
    controller until close_session or retry. Calls on one worker are serialized.
    """

    name = "driver"
    # A stateful planner (e.g. a warm-started solver) cannot roll back a failed batch.
    planning_advances_session = False
    controller_info: ControllerInfo | None = None

    @property
    def requirements(self) -> SceneRequirements:
        return SceneRequirements()

    @property
    def sensors(self) -> SensorRequest:
        return NO_SENSORS

    @property
    def runs_torch(self) -> bool:
        return False

    def __init__(self, *, controller_factory: ControllerFactory | None = None) -> None:
        self._sessions: dict[str, DriverSession] = {}
        self._controller_factory = controller_factory
        # The native clock may only be known after loading controller parameters.
        # Reserve the instance used for preflight for the first session.
        self._ready = controller_factory() if controller_factory is not None else None
        if self._ready is not None:
            self.controller_info = ControllerInfo(
                self._ready.name, self._ready.requirements, self._ready.period_ns
            )

    def plan_batch(
        self,
        scenes: Sequence[T4Scene],
        sessions: Sequence[DriverSession],
        *,
        model_batch: ModelBatch | None = None,
    ) -> list[PlanningOutput]:
        """Plan the selected rows in order, optionally using their prepared inputs."""
        raise NotImplementedError

    def start_session(self, session_id: str) -> DriverSession:
        """Open a rollout with independent model and controller state."""
        self.close_session(session_id)
        session = DriverSession(session_id)
        if self._controller_factory is not None:
            controller = self._ready if self._ready is not None else self._controller_factory()
            self._ready = None
            if any(s.controller is controller for s in self._sessions.values()):
                raise ValueError("controller factory must create a distinct controller per session")
            session.controller = controller
        try:
            if session.controller is not None:
                c = session.controller
                if ControllerInfo(c.name, c.requirements, c.period_ns) != self.controller_info:
                    raise ValueError("controller metadata changed between sessions")
            self.on_session_start(session)
        except BaseException:
            with driver_cleanup() as on_exit:
                on_exit(_close_controller, session.controller)
                raise
        self._sessions[session_id] = session
        return session

    def close_session(self, session_id: str) -> None:
        """Release a session even if its planner's cleanup fails."""
        session = self._sessions.pop(session_id, None)
        if session is not None:
            with driver_cleanup() as on_exit:
                on_exit(_close_controller, session.controller)
                self.on_session_end(session)

    def close(self) -> None:
        """Close unclaimed controllers and sessions left by an interrupted rollout."""
        with driver_cleanup() as on_exit:
            on_exit(_close_controller, self._ready)
            self._ready = None
            for sid in self._sessions:
                on_exit(self.close_session, sid)

    def get_session(self, session_id: str) -> DriverSession:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"no open session {session_id!r}; call start_session first") from None

    def on_session_start(self, session: DriverSession) -> None:
        """Hook: initialise per-session state."""

    def on_session_end(self, session: DriverSession) -> None:
        """Hook: release per-session state."""

    def validate_session_scene(self, scene: T4Scene, session: DriverSession) -> None:
        """Optional session-specific checks on the supplied Scene before adaptation.

        :raises ValueError: when a declared requirement is missing.
        """
        del scene, session

    def finish(
        self, plan: PlanningOutput, scene: T4Scene, session: DriverSession
    ) -> PlanningOutput:
        """Postprocess a plan.

        scene is the complete caller-supplied Scene, including any recorded
        future rows and opaque model_data. Model visibility belongs to the
        adapter; this hook does not receive the adapter's selected observation.

        A final plan cannot be anchored after this tick. Only planning-only sessions may
        reuse a cached plan with its original time and coordinates. Control requires a fresh
        reference.

        May fail, but must not change ``session``: it runs before the batch is
        known to succeed. Record per-session state in :meth:`on_tick`.
        """
        del scene, session
        return plan

    def validate_plans(self, results: Sequence[PlanningOutput]) -> None:
        """Validate postprocessed plans before any session advances."""
        PlanningOutput.validate_batch(results)

    def on_tick(self, session: DriverSession, plan: PlanningOutput, scene: T4Scene) -> None:
        """Hook: update per-session state from one accepted plan.

        scene is the complete caller-supplied Scene, as passed to finish.
        It can include recorded future rows and opaque model_data. A hook that
        builds model inputs must use the adapter's observation policy.
        Called for each new plan after the whole batch has produced its outputs.
        Keep it to state updates that cannot fail.
        """

    def drive(
        self,
        scene: T4Scene,
        session_id: str | None = None,
        *,
        request: DecisionRequest = DecisionRequest(),
    ) -> DriverOutput:
        """Decide for one Scene with the same contract as drive_batch."""
        return self.drive_batch([scene], [session_id], requests=[request])[0]

    def drive_batch(
        self,
        scenes: Sequence[T4Scene],
        session_ids: Sequence[str | None] | None = None,
        *,
        requests: Sequence[DecisionRequest] | None = None,
        model_batch: ModelBatch | None = None,
    ) -> list[DriverOutput]:
        """Batch due plans once, then track their references with current feedback."""
        ids = [None] * len(scenes) if session_ids is None else session_ids
        due = [DecisionRequest()] * len(scenes) if requests is None else requests
        if len(ids) != len(scenes) or len(due) != len(scenes):
            raise ValueError("drive_batch needs one session id and request per scene")
        named = [sid for sid in ids if sid is not None]
        if len(set(named)) != len(named):
            raise ValueError("drive_batch got one session twice")
        if model_batch is not None and not all(r.plan for r in due):
            raise ValueError("prepared inputs require a planning request for every row")
        sessions: list[DriverSession] = []
        advanced: list[str] = []
        try:
            with driver_cleanup() as on_exit:
                for sid, request in zip(ids, due, strict=True):
                    if sid is None:
                        if request.control:
                            raise ValueError("control requires a named session")
                        session = DriverSession(None)
                        self.on_session_start(session)
                        on_exit(self.on_session_end, session)
                    else:
                        session = self.get_session(sid)
                    if request.control and session.controller is None:
                        raise ValueError("control requested without a controller")
                    sessions.append(session)
                outputs, references = self._decide(scenes, sessions, due, model_batch, advanced)
        except BaseException:
            with driver_cleanup() as on_exit:
                for sid in dict.fromkeys(advanced):
                    on_exit(self.close_session, sid)
                raise
        for i, reference in references.items():
            sessions[i].reference = reference
        return outputs

    def _decide(
        self,
        scenes: Sequence[T4Scene],
        sessions: Sequence[DriverSession],
        due: Sequence[DecisionRequest],
        model_batch: ModelBatch | None,
        advanced: list[str],
    ) -> tuple[list[DriverOutput], dict[int, ControlReference]]:
        """Run the decisions and hooks, staging new references until cleanup succeeds."""
        rows = [i for i, request in enumerate(due) if request.plan]
        plans: list[PlanningOutput | None] = [None] * len(scenes)
        references: dict[int, ControlReference] = {}
        if rows:
            for i in rows:
                self.validate_session_scene(scenes[i], sessions[i])
            if self.planning_advances_session:
                advanced.extend(sid for i in rows if (sid := sessions[i].session_id) is not None)
            planned = self.plan_batch(
                [scenes[i] for i in rows], [sessions[i] for i in rows], model_batch=model_batch
            )
            if len(planned) != len(rows):
                raise ValueError("plan_batch must return one PlanningOutput per Scene")
            finished = [
                self.finish(raw, scenes[i], sessions[i])
                for i, raw in zip(rows, planned, strict=True)
            ]
            if not all(isinstance(result, PlanningOutput) for result in finished):
                raise TypeError("plan_batch must return one PlanningOutput per Scene")
            self.validate_plans(finished)
            for i, result in zip(rows, finished, strict=True):
                scene, session = scenes[i], sessions[i]
                if session.controller is not None:
                    references[i] = ControlReference.from_scene(scene, result)
                elif result.timestamp_ns > int(scene.timestamps_ns[scene.current_index]):
                    raise ValueError("final plan timestamp cannot be after its Scene tick")
                plans[i] = result
        pending = {}
        for i, (session, request) in enumerate(zip(sessions, due, strict=True)):
            reference = references.get(i, session.reference)
            if (
                request.control
                and session.session_id is not None
                and session.controller is not None
                and reference is not None
            ):
                # A failed grouped call may have advanced any of its native clocks.
                advanced.append(session.session_id)
                pending[i] = (session.controller, observation(scenes[i]), reference)
        commands = dict(zip(pending, controls_at_tick(list(pending.values())), strict=True))
        outputs = [DriverOutput(plan, commands.get(i)) for i, plan in enumerate(plans)]
        for i, (session, output) in enumerate(zip(sessions, outputs, strict=True)):
            if output.planning is not None:
                self.on_tick(session, output.planning, scenes[i])
        return outputs, references


class ModelDriver(SessionDriver):
    """A :class:`Driver` made of a Planner and its data adapter, for independent Scenes and rollouts.

    The adapter owns input selection, validation and output decoding. The planner runs the model.
    """

    def __init__(
        self,
        planner: Planner,
        adapter: PlannerDataAdapter,
        name: str = "driver",
        *,
        controller_factory: ControllerFactory | None = None,
    ) -> None:
        super().__init__(controller_factory=controller_factory)
        self.planner = planner
        self.adapter = adapter
        self.name = name

    @property
    def runs_torch(self) -> bool:
        """Whether the planner runs a torch model (`Planner.runs_torch`)."""
        return self.planner.runs_torch

    @property
    def requirements(self) -> SceneRequirements:
        return self.adapter.requirements

    @property
    def sensors(self) -> SensorRequest:
        """The images and sweeps a closed-loop or replay job reads: the adapter's."""
        return self.adapter.sensors

    def plan_batch(
        self,
        scenes: Sequence[T4Scene],
        sessions: Sequence[DriverSession],
        *,
        model_batch: ModelBatch | None = None,
    ) -> list[PlanningOutput]:
        """Run the planner once on the rows due for planning."""
        batch = self.adapter.build_input_batch(scenes) if model_batch is None else model_batch
        # A plain driver validates once after finish. Custom predictors can
        # also export their checked plans or feed them to a postprocessor.
        if getattr(self.predict_batch, "__func__", None) is ModelDriver.predict_batch:
            plans = self._decode_batch(batch)
        else:
            plans = self.predict_batch(batch)
        if len(plans) != len(scenes):
            raise ValueError(
                f"{type(self.planner).__name__} returned {len(plans)} plans for {len(scenes)} scenes"
            )
        for plan, scene in zip(plans, scenes, strict=True):
            if not isinstance(plan, PlanningOutput):
                raise TypeError("adapter must return PlanningOutput plans")
            if int(plan.timestamp_ns) != plan_key(scene)[1]:
                raise ValueError("a fresh plan must be anchored at its Scene's decision time")
        return plans

    def validate_plans(self, results: Sequence[PlanningOutput]) -> None:
        """Check final plans against the model adapter's output contract."""
        self.adapter.validate_outputs(results)

    def _decode_batch(self, batch: ModelBatch) -> list[PlanningOutput]:
        """Run the model and decode its output for validation by the caller."""
        return self.adapter.convert_output(self.planner.plan_batch(batch), batch)

    def predict_batch(self, batch: ModelBatch) -> list[PlanningOutput]:
        """Execute prepared inputs and return checked plans.

        CPU workers must use adapter.build_input before collation. Prepared inputs
        carry the adapter's conversion context; this method cannot validate Scene
        coverage or compare batch size to an independent Scene count.
        """
        plans = self._decode_batch(batch)
        self.adapter.validate_outputs(plans)
        return plans
