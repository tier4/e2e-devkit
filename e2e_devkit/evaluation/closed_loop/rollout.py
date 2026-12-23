"""The closed-loop rollout: a Driver over the episodes of a T4 data list on the batched simulator.

``SceneInput`` (a ``ClosedLoopInput``) resolves a rank's episodes, groups them by map and rolls
each batch out (``roll_out_scenes``), the Driver planning from the live Scene of every row; a
``Perturbation`` says how a rollout departs from its recorded drive. ``job`` builds the input from
the job config, judges the batches and writes the rank's files.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import torch
from t4scene import (
    ControlOutput,
    ControlOutputMetadata,
    ControlOutputs,
    PlanningOutput,
    PlanningOutputMetadata,
    PlanningOutputs,
    T4Scene,
)
from t4scene.data.array_ops import to_numpy
from t4scene.data.ego import TurnIndicator
from t4scene.data.timestamps import scene_interval_ns
from t4scene.protobuf import MapResourceStore
from torch.nn.utils.rnn import pad_sequence

from e2e_devkit.common.artifact_io import fingerprint
from e2e_devkit.common.launch import input_record
from e2e_devkit.common.timestamps import grid_steps, s_to_ns
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.common.validation import require_float, require_mapping
from e2e_devkit.data.plans import published_predictions
from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList, list_snapshot
from e2e_devkit.data.t4.stored import NO_SENSORS, SensorRequest, StoredScene
from e2e_devkit.drivers.contract import Closes, ControllerFactory, Driver, driver_cleanup
from e2e_devkit.evaluation.closed_loop.judging import RowScene, judge_rollout
from e2e_devkit.evaluation.closed_loop.label_repair import repair_labels
from e2e_devkit.evaluation.closed_loop.mining import LabelRules, MiningRules, mined_records
from e2e_devkit.evaluation.closed_loop.summary import Route
from e2e_devkit.evaluation.recording import EvaluationCase, host_plans
from e2e_devkit.evaluation.runtime.bisect import split_on_failure
from e2e_devkit.evaluation.runtime.construction import planning_outputs
from e2e_devkit.geometry.polylines import interpolate_at_frames
from e2e_devkit.maps.batch_borders import SAME_LEVEL_GRADE, SAME_LEVEL_M, BatchBorders
from e2e_devkit.sim.batched.control import BatchedControl, VehicleModel
from e2e_devkit.sim.batched.metrics import NEAR_MISS_M, Clearances, ServedAgents
from e2e_devkit.sim.batched.scene_episodes import (
    SceneEpisode,
    build_scene_episode,
    scene_dt,
    scene_episodes,
)
from e2e_devkit.sim.batched.simulator import (
    EGO_HISTORY_RECORD,
    BatchedReplaySimulator,
    SimulatorConfig,
)
from e2e_devkit.sim.batched.tracking import PlacedTracking, PurePursuitTracking
from e2e_devkit.sim.observations import LiveEgo, executed_scene, live_scenes

from .episodes import EpisodeRow, episode_rows

logger = logging.getLogger(__name__)

SCENE_GROUP = "driver"
"""The group of every Driver rollout: the output key and the pass-rule group."""


@dataclass(frozen=True)
class Batch:
    """The routes rolled out together.

    ``jobs`` holds each route's key, group and entry (the route id, perception mode and extra row
    fields). ``results`` are the simulator's per-tick records, ``dt`` the tick in seconds and
    ``settings`` the rollout settings its traces record (goal radius, unstick and divergence ticks).
    When the job mines, ``mined`` holds each route's mining record in job order
    (``mining.mined_records``). When its rules have label settings, those records carry the label
    decision of every credited frame and ``scenes`` the training Scenes of the kept frames
    (``label_repair.repair_labels``).
    """

    jobs: list
    results: dict[str, torch.Tensor]
    dt: float
    settings: dict[str, Any]
    mined: list[dict[str, Any]] = field(default_factory=list)
    scenes: list[T4Scene] = field(default_factory=list)
    cases: dict[str, EvaluationCase] | None = None


class ClosedLoopInput(Protocol):
    """Recorded episodes a rank rolls out, and what identifies the rollout."""

    scope: Mapping[str, Any]
    """What the rollout is, for the rank record: the same on every rank of one run."""

    mining: MiningRules | None
    """The mining rules every batch's records follow, None when the job does not mine."""

    @property
    def frame_interval_ns(self) -> int:
        """The frame interval of the recorded input, the grid of the mined training Scenes."""
        ...

    def input_record(self) -> dict[str, Any]:
        """The whole input's identity and number of routes (`common.launch.input_record`).

        It opens no recording."""
        ...

    def assigned(self, rank: int, world_size: int) -> list[tuple[str, str]]:
        """The `(group key, route)` of every route of this rank."""
        ...

    def batches(
        self,
        rank: int,
        world_size: int,
        failures: list[tuple[str, str]],
        timer: StageTimer,
    ) -> Iterator[Batch]:
        """Roll this rank's routes out batch by batch.

        A route that cannot be rolled out is added to `failures` with its error."""
        ...


# ---- the Scene input -------------------------------------------------------------------------


@dataclass(frozen=True)
class Perturbation:
    """How a rollout differs from the recorded drive it starts on.

    The ego starts ``start_lateral_m`` to the left of its recorded pose. The Driver reads its
    steering angle ``steering_bias_rad`` off and its speed and acceleration ``observed_speed_lag_s``
    and ``observed_accel_lag_s`` late. The bias and the lags reach a Driver through the observed ego
    only: a Driver that does not read those (a model that overwrites them) is not perturbed by them.
    """

    start_lateral_m: float = 0.0
    steering_bias_rad: float = 0.0
    observed_speed_lag_s: float = 0.0
    observed_accel_lag_s: float = 0.0


def _batches(
    rows: Sequence[EpisodeRow], keys: Mapping[str, str | None], size: int
) -> list[list[EpisodeRow]]:
    """The rows grouped by map, in list order within a map, in batches of at most ``size``.

    A batch may span maps but never perception modes, since it runs under one simulator.
    """
    by_mode: dict[str | None, dict[str, list[EpisodeRow]]] = {}
    for row in rows:
        by_map = by_mode.setdefault(row.perception_mode, {})
        by_map.setdefault(keys[row.scene] or f"recording:{row.scene}", []).append(row)
    batches = []
    for by_map in by_mode.values():
        ordered = [row for group in by_map.values() for row in group]
        batches += [ordered[i : i + size] for i in range(0, len(ordered), size)]
    return batches


@dataclass(frozen=True)
class ReplaySettings:
    """Planner-only playback or an independently configured controller and plant."""

    controller: ControllerFactory | None = None
    vehicle_model: Callable[..., VehicleModel] | None = None
    latency_ns: int = 0
    stepped: bool = False
    tracking: str = "placed"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Enforce the same exclusive choices for Python callers and configured jobs."""
        if (self.controller is None) != (self.vehicle_model is None):
            raise ValueError("controller and vehicle_model must be configured together")
        if self.controller is not None and (self.tracking != "placed" or self.params):
            raise ValueError("controller and direct tracking settings are mutually exclusive")
        if self.tracking not in ("placed", "pure_pursuit"):
            raise ValueError("tracking must be placed or pure_pursuit")
        if self.latency_ns < 0 or (self.controller is None and (self.latency_ns or self.stepped)):
            raise ValueError("control settings require a controller and nonnegative latency")

    @property
    def history_frames(self) -> int:
        """Every plant needs two measurements to initialize acceleration."""
        if self.controller is None and self.tracking == "placed":
            return max(2, self.params.get("half_window", PlacedTracking.half_window))
        return 2

    def start(self, vehicle, commands):
        """Create fresh tracking state for each batch, including retries."""
        if self.controller is not None and self.vehicle_model is not None:
            return BatchedControl(
                self.vehicle_model(vehicle=vehicle),
                self.controller,
                len(vehicle),
                self.latency_ns,
                stepped=self.stepped,
                commands=commands,
            )
        if self.tracking == "pure_pursuit":
            return PurePursuitTracking(vehicle, **self.params)
        return PlacedTracking(**self.params)


@dataclass
class SceneInput:
    """The rows of a T4 data list, rolled out with a Driver planning from each row's live Scene.

    The live Scene is the recorded window at the served frame around the simulated ego. A row runs
    to the exclusive stop in its data list, or for a fixed ``episode_s``, in batches grouped by map,
    each under one perception mode.

    A row runs under the perception mode its data-list entry names, or ``perception_mode`` when it
    names none (None when every entry names one), with that mode's simulator in ``configs``.
    """

    driver: Driver
    data_list: AnchorDataList | RangeDataList
    device: torch.device
    configs: Mapping[str, SimulatorConfig]
    perception_mode: str | None
    episode_s: float | None
    sensors: SensorRequest = NO_SENSORS
    replay: ReplaySettings = ReplaySettings()
    perturbations: Sequence[Perturbation] = (Perturbation(),)
    batch_size: int = 32
    recording: str = "none"
    scope: Mapping[str, Any] = field(default_factory=dict)
    mining: MiningRules | None = None
    rolling_start_mps: float | None = None

    def __post_init__(self) -> None:
        """Fix the run scope: the data list, simulator settings, mining rules and driver identity.

        The identity is what the caller says the driver is."""
        if self.rolling_start_mps is not None:
            require_float(self.rolling_start_mps, "rolling_start_mps", minimum=0.0, inclusive=False)
        extent: dict[str, Any]
        if isinstance(self.data_list, RangeDataList):
            extent = {"spans": fingerprint([asdict(ref) for ref in self.data_list])}
        else:
            extent = {"episode_s": self.episode_s}
        self.scope = {
            "data_list": str(self.data_list.path) if self.data_list.path else None,
            "perception_mode": self.perception_mode,
            "rolling_start_mps": self.rolling_start_mps,
            "simulators": {
                mode: {
                    "replan_steps": config.replan_steps,
                    "max_steps_per_frame": config.max_steps_per_frame,
                    "goal_reach_m": config.goal_reach_m,
                }
                for mode, config in sorted(self.configs.items())
            },
            "required_fields": sorted(self.driver.requirements.fields),
            **extent,
            "sensors": self.sensors.__dict__,
            "perturbations": [asdict(p) for p in self.perturbations],
            **({"recording": self.recording} if self.recording != "none" else {}),
            "mining": None if self.mining is None else asdict(self.mining),
            "components": fingerprint(require_mapping(self.scope, "scope")),
            **({"build": self.scope["build"]} if self.scope.get("build") else {}),
        }
        if self.mining is not None and self.mining.label is not None:
            self.label_steps(self.mining.label)

    @property
    def frame_interval_ns(self) -> int:
        """The frame interval of the indexed range dataset the data list reads."""
        index = (
            self.data_list.range_index
            if isinstance(self.data_list, RangeDataList)
            else self.data_list.dataset
        )
        return index.interval_ns

    def label_steps(self, label: LabelRules) -> int:
        """The frames of a label of ``label``: its horizon on the input's frame grid, else ValueError."""
        return grid_steps(
            s_to_ns(label.horizon_s),
            self.frame_interval_ns,
            "mining.label.horizon_s",
        )

    @property
    def history_frames(self) -> int:
        """The rows, current one included, that every plan sees and the simulator keeps.

        It is the Driver's required history frames (those before the current row) and the current
        row, or what the simulator and its tracking mode read when that is more.
        """
        return max(self.driver.requirements.history_frames + 1, self.replay.history_frames)

    def rows(self, rank: int, world_size: int) -> list[EpisodeRow]:
        """The rows of `rank`: its contiguous share of the list, once under each perturbation."""
        return episode_rows(self.data_list, rank, world_size, len(self.perturbations))

    def input_record(self) -> dict[str, Any]:
        """The data list's snapshot and its routes: every row once under each perturbation.

        These are the rows the ranks' `rows` make together."""
        return input_record(
            list_snapshot(self.data_list), len(self.data_list.rows) * len(self.perturbations)
        )

    def assigned(self, rank: int, world_size: int) -> list[tuple[str, str]]:
        """The `(group key, route)` of every row of `rank`."""
        return [(SCENE_GROUP, row.token) for row in self.rows(rank, world_size)]

    def batches(
        self,
        rank: int,
        world_size: int,
        failures: list[tuple[str, str]],
        timer: StageTimer,
    ) -> Iterator[Batch]:
        """Roll this rank's rows out batch by batch.

        The rank holds one map store with as many maps as one batch uses. A map is decoded once
        while consecutive batches (grouped by map) use it, and the map caches keyed on it hold
        across them. A row alone that cannot be read, rolled out or judged is a failure; a failing
        batch is split in halves to find them.
        """
        rows = self.rows(rank, world_size)
        keys = {scene: self.data_list.map_key(scene) for scene in {row.scene for row in rows}}
        batches = _batches(rows, keys, self.batch_size)
        maps = MapResourceStore(
            max_maps=max([1, *(len({keys[row.scene] for row in batch}) for batch in batches)])
        )
        opened: dict[str, StoredScene] = {}
        with driver_cleanup() as on_exit:
            if isinstance(self.driver, Closes):
                on_exit(self.driver.close)

            def close_recordings():
                """Release recordings still in use by the last batch before closing the Driver."""
                for store in opened.values():
                    store.close()

            on_exit(close_recordings)
            for batch in batches:
                found: list[Batch] = []

                def roll_out(part: Sequence[EpisodeRow], found: list[Batch] = found) -> None:
                    found.append(self._roll_out(part, maps, timer, opened))

                def fail(row: EpisodeRow, error: Exception) -> None:
                    logger.warning("closed-loop row %s failed: %s", row.token, error)
                    failures.append((row.token, repr(error)))

                # A recording spans consecutive batches: keep the ones this batch reads, close
                # the rest before it runs, so only one batch's recordings are ever open.
                for scene in opened.keys() - {row.scene for row in batch}:
                    opened.pop(scene).close()
                split_on_failure(batch, roll_out, fail)
                yield from found

    def _start_row(self, store: StoredScene, start: int, stop: int) -> int:
        """Hand over at the first requested row meeting both the speed and observation requirements."""
        eligible = None
        if self.rolling_start_mps is not None:
            ego = store.read(start, stop, start, fields={"ego"}).ego
            if ego is None or ego.velocities is None:
                raise ValueError("rolling_start_mps requires recorded ego velocities")
            speed = np.linalg.norm(np.ma.filled(ego.velocities, np.nan), axis=1)
            eligible = start + np.flatnonzero(
                np.isfinite(speed) & (speed >= self.rolling_start_mps)
            )
            if not len(eligible):
                raise ValueError(
                    f"no rolling start at {self.rolling_start_mps} m/s in rows [{start}, {stop})"
                )
        if "annotations" in self.driver.requirements.fields:
            first = store.first_object_observation(start, stop, eligible=eligible)
            if first is None:
                raise ValueError(
                    f"no tracked-object observation on an eligible row in [{start}, {stop})"
                )
        else:
            first = start if eligible is None else int(eligible[0])
        if first + 1 >= stop:
            raise ValueError(
                f"first eligible row {first} leaves fewer than two rows in [{start}, {stop})"
            )
        return first

    def _roll_out(
        self,
        batch: Sequence[EpisodeRow],
        maps: MapResourceStore,
        timer: StageTimer,
        opened: dict[str, StoredScene],
    ) -> Batch:
        """Roll out one batch of rows of the same map(s).

        Each recording is taken from ``opened`` or opened into it; the caller closes them. Their
        stored Scenes resolve maps through ``maps`` and ``timer`` times the stages. A row that
        cannot be read, or a rollout or judging that raises, propagates for ``split_on_failure`` to
        isolate.
        """
        with timer.stage("read"):
            episodes = self._read_episodes(batch, maps, opened)
        mode = batch[0].perception_mode or self.perception_mode  # `_batches` keeps one per batch
        if mode is None:
            raise ValueError(
                f"{batch[0].token}: neither the data list nor the job names a perception mode"
            )
        config = replace(
            self.configs[mode],
            dt=scene_dt(episodes),
            record_ego_history=self.recording == "full"
            or (self.mining is not None and self.mining.label is not None),
        )
        decisions: list[list[tuple[T4Scene, PlanningOutput]]] | None = (
            [[] for _ in batch] if self.recording == "full" else None
        )
        commands: list[list[ControlOutput]] | None = (
            [[] for _ in batch]
            if decisions is not None and self.replay.controller is not None
            else None
        )
        results = roll_out_scenes(
            self.driver,
            episodes,
            config,
            self.device,
            settings=self.replay,
            commands=commands,
            decisions=decisions,
            sensors=self.sensors,
            sensor_windows=[opened[r.scene].window for r in batch]
            if self.sensors != NO_SENSORS
            else None,
            history_frames=self.history_frames,
            perturbations=[self.perturbations[row.perturbation] for row in batch],
            timer=timer,
        )
        with timer.stage("judge"):
            results.update(judge_rollout(results, config.dt, [_row_scene(e) for e in episodes]))
        cases = None
        if decisions is not None:
            with timer.stage("record_scenes"):
                cases = _record_cases(batch, episodes, decisions, results, config.dt, commands)
            if self.mining is None or self.mining.label is None:
                for name in EGO_HISTORY_RECORD:
                    del results[name]
        jobs = self._route_jobs(batch, episodes, mode, opened)
        settings = {
            "goal_reach_m": config.goal_reach_m,
            "unstick_after": config.unstick_after,
            "diverge_after": config.diverge_after,
        }
        if self.mining is None:
            return Batch(jobs, results, config.dt, settings, cases=cases)
        with timer.stage("mine"):
            mined = self._mined(batch, episodes, results, config, self.mining)
        if self.mining.label is None:
            return Batch(jobs, results, config.dt, settings, mined, [], cases)
        with timer.stage("repair"):
            mined, scenes = repair_labels(
                mined,
                results,
                episodes,
                [opened[row.scene] for row in batch],
                [self.perturbations[row.perturbation] for row in batch],
                self.mining,
                self.mining.label,
                self.history_frames,
                self.label_steps(self.mining.label),
                config.dt,
                self.device,
            )
        shown = {key: value for key, value in results.items() if key not in EGO_HISTORY_RECORD}
        return Batch(jobs, shown, config.dt, settings, mined, scenes, cases)

    def _row_span(self, row: EpisodeRow, store: StoredScene) -> tuple[int, int]:
        """The recorded rows ``[start, stop)`` a row rolls out, from its first tracked object on."""
        if row.end_row is not None:
            if store.digest != row.digest:
                raise ValueError(f"{row.scene}: recording changed after the episode was selected")
            frames = row.end_row - row.start_row
        else:
            if self.episode_s is None:
                raise ValueError(f"{row.scene} row {row.start_row}: missing episode end")
            step_ns = scene_interval_ns(store.times_ns)
            frames = min(
                round(s_to_ns(self.episode_s) / step_ns),  # type: ignore[operator]
                store.rows - row.start_row,
            )
        start, stop = row.start_row, row.start_row + frames
        return self._start_row(store, start, stop), stop

    def _read_episodes(
        self,
        batch: Sequence[EpisodeRow],
        maps: MapResourceStore,
        opened: dict[str, StoredScene],
    ) -> list[SceneEpisode]:
        """Open each row's recording into ``opened`` and read the batch's episodes in row order."""
        spans: dict[str, list[tuple[int, int, int]]] = {}
        for index, row in enumerate(batch):
            if row.scene not in opened:
                opened[row.scene] = self.data_list.open_scene(row.scene, maps)
            start, stop = self._row_span(row, opened[row.scene])
            spans.setdefault(row.scene, []).append((index, start, stop - start))
        read: dict[int, SceneEpisode] = {}
        for scene, rows in spans.items():
            indices, starts, counts = zip(*rows, strict=True)
            ranges = opened[scene].read_ranges(starts, counts, self.history_frames)
            found = [
                build_scene_episode(
                    value, start, self.history_frames, is_recording=opened[scene].is_recording
                )
                for value, start in zip(ranges, starts, strict=True)
            ]
            read.update(zip(indices, found, strict=True))
        return [read[index] for index in range(len(batch))]

    def _route_jobs(
        self,
        batch: Sequence[EpisodeRow],
        episodes: Sequence[SceneEpisode],
        mode: str,
        opened: dict[str, StoredScene],
    ) -> list[SimpleNamespace]:
        """The job of each route of the batch: its key, group and entry."""
        return [
            SimpleNamespace(
                key=SCENE_GROUP,
                group=SCENE_GROUP,
                entry=Route(
                    route_id=row.token,
                    perception_mode=mode,
                    extra={
                        "perturbation": asdict(self.perturbations[row.perturbation]),
                        "start_row": row.start_row,
                        "model_start_row": episode.first_row,
                        "stop_row_exclusive": episode.first_row + episode.frames,
                    },
                    frame_start=int(opened[row.scene].frame_indices[episode.first_row]),
                ),
            )
            for row, episode in zip(batch, episodes, strict=True)
        ]

    def _mined(
        self,
        batch: Sequence[EpisodeRow],
        episodes: Sequence[SceneEpisode],
        results: dict[str, torch.Tensor],
        config: SimulatorConfig,
        mining: MiningRules,
    ) -> list[dict[str, Any]]:
        """The mining record of each route of the batch."""
        return mined_records(
            [
                {
                    "route": row.token,
                    "scene": row.scene,
                    "start_row": row.start_row,
                    "model_start_row": episode.first_row,
                }
                for row, episode in zip(batch, episodes, strict=True)
            ],
            results,
            config.replan_steps,
            mining,
        )


def _record_cases(rows, episodes, decisions, results, dt, commands=None):
    """Pack the observed ticks on the execution clock and the original range on its own clock."""
    lead = episodes[0].history.shape[1] - 1
    grounds = pad_sequence(
        [torch.as_tensor(episode.ground) for episode in episodes],
        batch_first=True,
        padding_value=float("nan"),
    )
    ground = interpolate_at_frames(
        grounds,
        results["ego_history_ground"][:, :, -1].cpu().to(grounds.dtype) + lead,
        lead + results["frame_counts"].cpu(),
    ).numpy()
    motion = {
        key: results["ego_history" + suffix][:, :, -1].cpu().numpy()
        for key, suffix in (
            ("pose", ""),
            ("speed", "_speed"),
            ("yaw_rate", "_yaw_rate"),
            ("steering", "_steering"),
            ("turns", "_turns"),
        )
    }
    served = results["frame"].cpu().numpy()
    snapped = results["teleported"].cpu().numpy()
    cases = {}
    for i, (row, episode, steps, count) in enumerate(
        zip(rows, episodes, decisions, results["ticks"].tolist(), strict=True)
    ):
        reference = episode.rows(0, 1, episode.frames - 1)
        if not count:
            # A route may already be at its goal when the rest of its batch starts.
            cases[row.token] = EvaluationCase(case_id=row.token, reference_scene=reference)
            continue
        meta = replace(reference.scene_metadata, scene_id=row.token)
        live = LiveEgo(
            **{key: values[i : i + 1, :count] for key, values in motion.items()},
            dt=dt,
            height=ground[i : i + 1, :count, 0],
            up=ground[i : i + 1, :count, 1:],
            speed_lag_s=np.zeros(1),
            accel_lag_s=np.zeros(1),
            steering_bias_rad=np.zeros(1),
        )
        execution = executed_scene(
            replace(reference, scene_metadata=meta), served[i, :count], live, snapped[i, :count]
        )
        cases[row.token] = EvaluationCase(
            case_id=row.token,
            reference_scene=reference,
            executed_scene=execution,
            control_outputs=ControlOutputs(ControlOutputMetadata(row.token), commands[i])
            if commands is not None and commands[i]
            else None,
            planning_scenes=tuple(replace(scene, scene_metadata=meta) for scene, _ in steps),
            planning_outputs=PlanningOutputs(
                PlanningOutputMetadata(row.token), [plan for _, plan in steps]
            ),
        )
    return cases


def _row_scene(episode: SceneEpisode) -> RowScene:
    """Judge exactly the simulated rows, excluding the driver's initial history."""
    scene = episode.scene.slice_time(episode.scene.current_index, len(episode.scene.timestamps_ns))
    return RowScene(scene, episode.origin)


def roll_out_scenes(
    driver: Driver,
    episodes: Sequence[SceneEpisode],
    config: SimulatorConfig,
    device: torch.device,
    *,
    settings: ReplaySettings = ReplaySettings(),
    commands: list[list[ControlOutput]] | None = None,
    sensors: SensorRequest = NO_SENSORS,
    sensor_windows: Sequence[Callable] | None = None,
    history_frames: int,
    decisions: list[list[tuple[T4Scene, PlanningOutput]]] | None = None,
    perturbations: Sequence[Perturbation] | None = None,
    timer: StageTimer = NO_TIMING,
) -> dict[str, torch.Tensor]:
    """Run ``episodes`` together and return the simulator's results `(B, K, ...)`.

    Each episode runs for at most ``config.max_steps_per_frame`` ticks per recorded frame, with
    ``driver`` planning for the rows that ask. The results include the end state of every row;
    ``timer`` times the stages.

    Plans use the episode's decoded rows. When external sensors are requested,
    each reader supplies only the images and sweeps for its served frame.
    """
    if driver.controller_info is not None:
        raise ValueError(
            "pass the controller factory in ReplaySettings and omit driver.controller on the planner instance"
        )
    with timer.stage("episodes"):
        replay, _ = scene_episodes(episodes, config, device)
        grounds = pad_sequence(
            [torch.as_tensor(episode.ground) for episode in episodes],
            batch_first=True,
            padding_value=float("nan"),
        ).to(device)
        borders = BatchBorders(
            [episode.borders.to(device) for episode in episodes],
            [episode.poses[:, :2].to(device) for episode in episodes],
            [
                (
                    episode.border_heights.to(device),
                    torch.as_tensor(episode.ground[history_frames - 1 :, 0], device=device),
                )
                for episode in episodes
            ],
            (SAME_LEVEL_M, SAME_LEVEL_GRADE),
        )
    with driver_cleanup() as on_exit:
        tracking = settings.start(replay.vehicle, commands)
        if isinstance(tracking, BatchedControl):
            on_exit(tracking.close)
        sim = BatchedReplaySimulator(
            replay,
            tracking,
            config,
            [
                Clearances(borders=borders, border_margin_m=NEAR_MISS_M),
                ServedAgents(),
            ],
            None
            if perturbations is None
            else torch.tensor([p.start_lateral_m for p in perturbations], dtype=torch.float64),
            first_recorded_rows=(
                torch.tensor([ep.first_row for ep in episodes], device=device)
                if any(ep.first_row + 1 < history_frames for ep in episodes)
                else None
            ),
        )
        on_exit(sim.close)
        sessions = [
            f"replay:{episode.scene.scene_metadata.scene_id}:{episode.first_row}:{i}"
            for i, episode in enumerate(episodes)
        ]
        for session in sessions:
            driver.start_session(session)
            on_exit(driver.close_session, session)
        with timer.stage("reset"):
            step = sim.reset()
        while bool(step.active.any()):
            rows = torch.nonzero(step.replan).flatten().tolist()
            plans, turns = _plan(
                driver,
                sim,
                episodes,
                grounds,
                rows,
                sessions,
                sensors,
                sensor_windows,
                history_frames,
                device,
                decisions,
                perturbations,
                timer,
            )
            with timer.stage("step"):
                step = sim.step(plans, turns)
        return sim.results()


def _plan(
    driver: Driver,
    sim: BatchedReplaySimulator,
    episodes: Sequence[SceneEpisode],
    grounds: torch.Tensor,
    rows: list[int],
    sessions: list[str],
    sensors: SensorRequest,
    sensor_windows: Sequence[Callable] | None,
    history_frames: int,
    device: torch.device,
    decisions: list[list[tuple[T4Scene, PlanningOutput]]] | None = None,
    perturbations: Sequence[Perturbation] | None = None,
    timer: StageTimer = NO_TIMING,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The plans for ``rows`` `(R, P, 7)` and the turn indicator codes they command `(R,)`.

    The plans are the published ones (``published_predictions``) on the tick grid the driver makes, each
    from the recorded frame its row is served, around its simulated ego. A plan without a turn
    indicator commands disabled. Returns None without rows. ``grounds`` `(B, H - 1 + F, 4)` are the
    episodes' recorded grounds (``SceneEpisode.ground``; NaN where unknown or past an episode's
    frames). Every history row of an ego stands on the ground of its own ground match
    (``history_ground``), interpolated along its segment. ``timer`` times the observation, the
    driving and the publishing.
    """
    if not rows:
        return None, None
    with timer.stage("observe"):
        counters = [sim.index, sim.ticks]
        if sim.ego_history_rows is not None:
            counters.append(sim.ego_history_rows)
        served, ticks, *startup = torch.stack(counters)[:, rows].tolist()
        shifts = [Perturbation() if perturbations is None else perturbations[row] for row in rows]
        picked = torch.as_tensor(rows, device=grounds.device)
        lead = history_frames - 1
        ground = (
            interpolate_at_frames(
                grounds[picked],
                sim.history_ground[picked].to(grounds.dtype) + lead,
                lead + sim.episodes.frame_counts[picked],
            )
            .cpu()
            .numpy()
        )
        live = LiveEgo(
            pose=sim.history[rows].cpu().numpy(),
            speed=sim.history_speed[rows].cpu().numpy(),
            yaw_rate=sim.history_yaw_rate[rows].cpu().numpy(),
            steering=sim.history_steering[rows].cpu().numpy(),
            turns=sim.turns[rows].cpu().numpy(),
            dt=sim.config.dt,
            speed_lag_s=np.array([shift.observed_speed_lag_s for shift in shifts]),
            accel_lag_s=np.array([shift.observed_accel_lag_s for shift in shifts]),
            steering_bias_rad=np.array([shift.steering_bias_rad for shift in shifts]),
            height=ground[..., 0],
            up=ground[..., 1:],
        )
        windows, stamps = [], []
        for i, row in enumerate(rows):
            episode = episodes[row]
            current = episode.first_row + served[i]
            recorded_rows = min(history_frames, current + 1)
            if sensors == NO_SENSORS:
                # `live_scenes` reanchors each window at its simulated ego, from whichever axes it
                # is in.
                window = episode.rows(served[i], history_frames)
            else:
                request = sensors
                if recorded_rows < history_frames:
                    request = replace(
                        sensors,
                        lidar=tuple(s for s in sensors.lidar if s > -recorded_rows),
                        cameras={
                            k: tuple(s for s in steps if s > -recorded_rows)
                            for k, steps in sensors.cameras.items()
                        },
                    )
                if sensor_windows is None:
                    raise ValueError("sensor requests require a window reader per episode")
                window = sensor_windows[row](current, recorded_rows, 0, sensors=request)
            windows.append(window)
            stamps.append(int(episode.times_ns[0]) + ticks[i] * s_to_ns(sim.config.dt))
        observations = live_scenes(
            windows,
            live,
            known_ego_rows=startup[0] if startup else None,
            decision_times_ns=stamps,
        )
    with timer.stage("drive"):
        outputs = driver.drive_batch(observations, [sessions[row] for row in rows])
    with timer.stage("publish"):
        plans = planning_outputs(outputs, len(stamps))
        # Custom drivers may supply plans without using the session driver.
        PlanningOutput.validate_batch(plans)
        turns = []
        for output, stamp in zip(plans, stamps, strict=True):
            if output.timestamp_ns != stamp:
                raise ValueError("a recorded replay needs a fresh plan at the current Scene anchor")
            turns.append(output.turn_indicator or TurnIndicator.DISABLED)
        published = published_predictions(plans, s_to_ns(sim.config.dt), device)
    tracking = sim.tracking
    if decisions is not None or (isinstance(tracking, BatchedControl) and tracking.fused is None):
        with timer.stage("host_plans"):
            for row, scene, host_plan in zip(rows, observations, host_plans(plans), strict=True):
                # A planner may reuse host buffers on the next inference.
                frozen = to_numpy(host_plan, detach=True, copy_arrays=True)
                if isinstance(tracking, BatchedControl) and tracking.fused is None:
                    tracking.publish(row, scene, frozen)
                if decisions is not None:
                    decisions[row].append((scene, frozen))
    return published, torch.tensor(turns, dtype=torch.long, device=device)
