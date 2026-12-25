"""The driver contract: what every job calls a driver with, and the model driver most are.

A job (open loop, closed loop, latency) holds a :class:`Driver`: a name, its Scene requirements,
the sensors it reads, whether it runs torch, ``drive_batch`` and the session hooks. Optional
capabilities let the open-loop job prepare work ahead (:class:`PreparesInputs`,
:class:`PreparesMaps`), tell a driver its rank (:class:`BindsRank`), hand it the Source's
stored-OSM lookup (:class:`BindsMapResources`) and close it (:class:`Closes`). A Source's
capabilities are in ``data.contract``.

:class:`ModelDriver` is the Driver a model integration builds: a :class:`Planner` that runs the
model and a :class:`PlannerDataAdapter` that converts between the Scene and the model.
:class:`SessionDriver` adds per-rollout state, and :class:`StatelessDriver` gives a driver without
a model the members it does not use. :func:`observation` is the part of a Scene a driver may see.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Union, runtime_checkable

import torch
from t4scene import PlanningOutput, T4Scene
from t4scene.data.model_data import ModelData
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.data.t4.stored import NO_SENSORS, SensorRequest
from e2e_devkit.data.window_id import plan_key

ModelInput = dict[str, Any]
ModelBatch = dict[str, Any]


@runtime_checkable
class Driver(Protocol):
    """What every job calls a driver with.

    ``name`` labels its results; ``requirements`` are the Scene fields and frames it reads;
    ``sensors`` the images and sweeps a closed-loop or replay job decodes for it; ``runs_torch``
    whether it runs a torch model (GPU scoring, which captures CUDA graphs, does not overlap
    one). ``drive_batch`` returns one plan per Scene, anchored at its decision time, and
    ``session_ids`` names each Scene's open rollout, or ``None``; a stateless driver keeps no
    session and ignores them.
    """

    name: str
    requirements: SceneRequirements
    sensors: SensorRequest
    runs_torch: bool

    def drive_batch(
        self, scenes: Sequence[T4Scene], session_ids: Sequence[str | None] | None = None
    ) -> list[PlanningOutput]: ...

    def start_session(self, session_id: str) -> Any: ...

    def close_session(self, session_id: str) -> None: ...


class StatelessDriver:
    """The Driver members a driver without a model or sessions need not write itself: no Scene
    requirements, no sensors, no torch model and no sessions. Subclass it, set ``name`` and
    override what differs, and implement ``drive_batch``."""

    name = "driver"
    requirements = SceneRequirements()
    sensors = NO_SENSORS
    runs_torch = False

    def start_session(self, session_id: str) -> None:
        """It keeps no session."""

    def close_session(self, session_id: str) -> None:
        """It keeps no session."""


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
    """A driver that holds resources, closed once by the job that built it, also when the job
    fails."""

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

    def __init__(self, device: Union[str, torch.device] = "auto") -> None:
        self.device = resolve_device(device)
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


class ModelDriver:
    """A :class:`Driver` made of a Planner and its data adapter, for independent Scene calls.

    The adapter owns input selection, validation and output decoding; the planner runs the
    model. Use :class:`SessionDriver` for rollouts that keep state.
    """

    def __init__(self, planner: Planner, adapter: PlannerDataAdapter, name: str = "driver") -> None:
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

    def drive(self, scene: T4Scene) -> PlanningOutput:
        return self.drive_batch([scene])[0]

    def start_session(self, session_id: str) -> Any:
        """Open the session of one rollout; a stateless driver keeps none."""

    def close_session(self, session_id: str) -> None:
        """Close the session of one rollout; a stateless driver keeps none."""

    def drive_batch(
        self,
        scenes: Sequence[T4Scene],
        session_ids: Sequence[str | None] | None = None,
        *,
        model_batch: ModelBatch | None = None,
    ) -> list[PlanningOutput]:
        """Plan every Scene, one plan each, in order.

        ``model_batch`` is optional adapter input prepared for these same Scenes. A stateless
        driver ignores ``session_ids``, the open session of each Scene.
        """
        del session_ids
        return self._plan_scenes(scenes, model_batch) if scenes else []

    def _plan_scenes(
        self, scenes: Sequence[T4Scene], model_batch: ModelBatch | None = None
    ) -> list[PlanningOutput]:
        batch = self.adapter.build_input_batch(scenes) if model_batch is None else model_batch
        plans = self.predict_batch(batch)
        if len(plans) != len(scenes):
            raise ValueError(
                f"{type(self.planner).__name__} returned {len(plans)} plans for {len(scenes)} scenes"
            )
        for plan, scene in zip(plans, scenes, strict=True):
            if int(plan.timestamp_ns) != plan_key(scene)[1]:
                raise ValueError("a fresh plan must be anchored at its Scene's decision time")
        return plans

    def predict_batch(self, batch: ModelBatch) -> list[PlanningOutput]:
        """Execute prepared inputs and return checked plans.

        CPU workers must use adapter.build_input before collation. Prepared inputs
        carry the adapter's conversion context; this method cannot validate Scene
        coverage or compare batch size to an independent Scene count.
        """
        plans = self.adapter.convert_output(self.planner.plan_batch(batch), batch)
        for plan in plans:
            self.adapter.validate_output(plan)
        return plans


@dataclass
class DriverSession:
    """State a driver keeps across the ticks of one rollout.

    alpasim keys its sessions by ``session_uuid``; here a session is opened per
    recording or rollout with :meth:`SessionDriver.start_session`.  A stateless call
    to :meth:`SessionDriver.drive` gets a throwaway session.
    """

    #: ``None`` for the throwaway session of a stateless call.
    session_id: Optional[str]
    #: Number of completed :meth:`SessionDriver.drive` calls in this session.
    tick: int = 0
    #: Free-form per-session state owned by the driver (feature caches, RNGs, ...).
    state: Dict[str, Any] = field(default_factory=dict)


class SessionDriver(ModelDriver):
    """Add per-rollout state and lifecycle hooks to the shared planning path.

    Use one instance per worker. Hooks must not mutate sessions until on_tick,
    and on_tick must not fail; arbitrary hook side effects cannot be rolled back.

    The runner or service opens and closes sessions. Hooks receive policy state;
    it is not automatically passed to the Planner or adapter. The inherited
    predict_batch executes prepared inputs without session hooks or tick updates.
    """

    def __init__(self, planner: Planner, adapter: PlannerDataAdapter, name: str = "driver") -> None:
        super().__init__(planner, adapter, name)
        self._sessions: Dict[str, DriverSession] = {}

    def start_session(self, session_id: str) -> DriverSession:
        """Open (or reset) the session for one rollout."""
        if session_id in self._sessions:
            self.close_session(session_id)
        session = DriverSession(session_id=session_id)
        # Registered only once initialised: a failed hook leaves no session behind.
        self.on_session_start(session)
        self._sessions[session_id] = session
        return session

    def close_session(self, session_id: str) -> None:
        """Drop a session; closing an unknown one is a no-op."""
        session = self._sessions.pop(session_id, None)
        if session is not None:
            self.on_session_end(session)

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

        A final plan cannot be anchored after this tick. An older cached plan keeps its
        original time and coordinates, which the strategy must account for when reusing it.

        May fail, but must not change ``session``: it runs before the batch is
        known to succeed. Record per-session state in :meth:`on_tick`.
        """
        del scene, session
        return plan

    def on_tick(self, session: DriverSession, plan: PlanningOutput, scene: T4Scene) -> None:
        """Hook: update per-session state from one accepted plan.

        scene is the complete caller-supplied Scene, as passed to finish.
        It can include recorded future rows and opaque model_data. A hook that
        builds model inputs must use the adapter's observation policy.
        Called for every scene once the whole batch has produced its outputs,
        just before ``session.tick`` advances.  Keep it to state updates that
        cannot fail.
        """

    def drive(self, scene: T4Scene, session_id: Optional[str] = None) -> PlanningOutput:
        """Plan from one scene.

        :param scene: an assembled window; rows after its current index are
            selected by the adapter before model input construction.
        :param session_id: an open session, or ``None`` for a stateless call.
        """
        return self.drive_batch([scene], None if session_id is None else [session_id])[0]

    def drive_batch(
        self,
        scenes: Sequence[T4Scene],
        session_ids: Optional[Sequence[Optional[str]]] = None,
        *,
        model_batch: ModelBatch | None = None,
    ) -> List[PlanningOutput]:
        """Plan from several scenes in one forward pass.

        :param scenes: assembled windows.
        :param session_ids: one open session (or ``None``) per scene.
        :param model_batch: optional adapter inputs prepared for these same Scenes.
        :return: one plan per Scene, in input order.
        """
        if not scenes:
            return []
        if session_ids is None:
            session_ids = [None] * len(scenes)
        if len(session_ids) != len(scenes):
            raise ValueError("drive_batch needs one session id per scene")
        named = [sid for sid in session_ids if sid is not None]
        if len(set(named)) != len(named):
            raise ValueError(
                "drive_batch got one session twice; a session advances one tick per call"
            )
        sessions: List[DriverSession] = []
        throwaway: List[DriverSession] = []
        batch_error: BaseException | None = None
        try:
            for sid in session_ids:
                if sid is None:
                    # A stateless call still gets a session whose hooks ran,
                    # so a driver that sets up state there need not special-case it.
                    session = DriverSession(session_id=None)
                    self.on_session_start(session)
                    throwaway.append(session)
                else:
                    session = self.get_session(sid)
                sessions.append(session)

            for scene, session in zip(scenes, sessions, strict=True):
                self.validate_session_scene(scene, session)
            plans = self._plan_scenes(scenes, model_batch)
            # Validate all plans before on_tick commits session state.
            results = []
            for plan, scene, session in zip(plans, scenes, sessions, strict=True):
                result = self.finish(plan, scene, session)
                if not isinstance(result, PlanningOutput):
                    raise TypeError(
                        f"{type(self).__name__}.finish must return a PlanningOutput, "
                        f"got {type(result).__name__}"
                    )
                self.adapter.validate_output(result)
                if result.timestamp_ns > int(scene.timestamps_ns[scene.current_index]):
                    raise ValueError("final plan timestamp cannot be after its Scene tick")
                results.append(result)
            for result, scene, session in zip(results, scenes, sessions, strict=True):
                self.on_tick(session, result, scene)
                session.tick += 1
            return results
        except BaseException as error:
            batch_error = error
            raise
        finally:
            # Cleanup is part of batch success: attempt every temporary session.
            cleanup_error = None
            for session in throwaway:
                try:
                    self.on_session_end(session)
                except Exception as error:
                    if cleanup_error is None:
                        cleanup_error = error
            if cleanup_error is not None:
                if batch_error is not None:
                    raise batch_error from cleanup_error
                raise cleanup_error
