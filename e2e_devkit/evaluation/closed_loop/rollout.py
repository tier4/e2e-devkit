"""The closed-loop rollout: a Driver over the episodes of a T4 data list on the batched simulator.

``SceneInput`` (a ``ClosedLoopInput``) resolves a rank's episodes, groups them by map and rolls
each batch out (``roll_out_scenes``), the Driver planning from the live Scene of every row; a
``Perturbation`` says how a rollout departs from its recorded drive. ``job`` builds the input from
the job config, judges the batches and writes the rank's files.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
import torch
from t4scene import PlanningOutput, T4Scene
from t4scene.data.ego import TurnIndicator
from t4scene.data.timestamps import scene_interval_ns
from t4scene.protobuf import MapResourceStore
from torch.nn.utils.rnn import pad_sequence

from e2e_devkit.common.artifact_io import fingerprint
from e2e_devkit.common.launch import input_record
from e2e_devkit.common.timestamps import grid_steps, s_to_ns
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.common.validation import require_mapping
from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList, list_snapshot
from e2e_devkit.data.t4.index import RangeIndex
from e2e_devkit.data.t4.stored import NO_SENSORS, SensorRequest, StoredScene
from e2e_devkit.drivers.contract import Closes, Driver
from e2e_devkit.evaluation.closed_loop.judging import RowScene, judge_rollout
from e2e_devkit.evaluation.closed_loop.label_repair import repair_labels
from e2e_devkit.evaluation.closed_loop.mining import (
    LabelRules,
    MiningRules,
    mined_records,
    offending,
)
from e2e_devkit.evaluation.closed_loop.summary import Route
from e2e_devkit.evaluation.runtime.bisect import split_on_failure
from e2e_devkit.geometry.angles import unwrap_yaws, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_frames
from e2e_devkit.maps.batch_borders import SAME_LEVEL_GRADE, SAME_LEVEL_M, BatchBorders
from e2e_devkit.sim.batched.executors import ExecutorFactory, ExecutorSpec
from e2e_devkit.sim.batched.metrics import NEAR_MISS_M, Clearances, ServedAgents
from e2e_devkit.sim.batched.plans import published_plans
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
from e2e_devkit.sim.observations import LiveEgo, live_scenes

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
    (``label_repair.repair_labels``). When its rules restart routes
    (``MiningRules.restart_gap_s``), ``restarts`` holds the rows its routes start again from.
    """

    jobs: list
    results: dict[str, torch.Tensor]
    dt: float
    settings: dict[str, Any]
    mined: list[dict[str, Any]] = field(default_factory=list)
    scenes: list[T4Scene] = field(default_factory=list)
    restarts: list[EpisodeRow] = field(default_factory=list)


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
    executor: ExecutorSpec = ExecutorSpec()
    perturbations: Sequence[Perturbation] = (Perturbation(),)
    batch_size: int = 32
    scope: Mapping[str, Any] = field(default_factory=dict)
    mining: MiningRules | None = None

    def __post_init__(self) -> None:
        """Fix the run scope: the data list, simulator settings, mining rules and driver identity.

        The identity is what the caller says the driver is."""
        extent: dict[str, Any]
        if isinstance(self.data_list, RangeDataList):
            extent = {"spans": fingerprint([asdict(ref) for ref in self.data_list])}
        else:
            extent = {"episode_s": self.episode_s}
        self.scope = {
            "data_list": str(self.data_list.path) if self.data_list.path else None,
            "perception_mode": self.perception_mode,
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
            "mining": None if self.mining is None else asdict(self.mining),
            "components": fingerprint(require_mapping(self.scope, "scope")),
        }
        if self.mining is not None and self.mining.label is not None:
            self.label_steps(self.mining.label)
        if self._restarts_routes:
            if not isinstance(self.data_list, RangeDataList):
                raise ValueError(
                    "routes restart only from a range data list, which gives their ends"
                )
            self._restart_gap_rows()

    @property
    def _restarts_routes(self) -> bool:
        """Whether a rollout ends on its first offence and its route starts again (`MiningRules.restart_gap_s`)."""
        return self.mining is not None and self.mining.restart_gap_s is not None

    def _restart_gap_rows(self) -> int:
        """The rows between the frame a rollout ended on and the row its route starts again from: `MiningRules.restart_gap_s` on the input's frame grid, refused off the grid."""
        if self.mining is None or self.mining.restart_gap_s is None:
            raise ValueError("the job's mining rules restart no route")
        return grid_steps(
            s_to_ns(self.mining.restart_gap_s), self.frame_interval_ns, "mining.restart_gap_s"
        )

    @property
    def dataset(self) -> RangeIndex:
        """The indexed range dataset the data list reads."""
        if isinstance(self.data_list, RangeDataList):
            return self.data_list.range_index
        return self.data_list.dataset

    @property
    def frame_interval_ns(self) -> int:
        """The frame interval of the data list's dataset."""
        return self.dataset.interval_ns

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
        row, or what the simulator and its executor read when that is more.
        """
        return max(self.driver.requirements.history_frames + 1, self.executor.history_frames)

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

        The rank holds one map store with as many maps as one batch uses (every map of the rank
        when routes restart). A map is decoded once while consecutive batches (grouped by map) use
        it, and the map caches keyed on it hold across them. A row alone that cannot be read,
        rolled out or judged is a failure; a failing batch is split in halves to find them. When
        routes restart (``MiningRules.restart_gap_s``), the rows they start again from are rolled
        out in a round after the rows before them, until no route restarts.
        """
        rows = self.rows(rank, world_size)
        keys = {scene: self.data_list.map_key(scene) for scene in {row.scene for row in rows}}
        batches = _batches(rows, keys, self.batch_size)
        maps = MapResourceStore(
            max_maps=max(1, len(set(keys.values())))
            if self._restarts_routes
            else max([1, *(len({keys[row.scene] for row in batch}) for batch in batches)])
        )
        opened: dict[str, StoredScene] = {}
        try:
            while batches:
                restarts: list[EpisodeRow] = []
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
                    for done in found:
                        restarts += done.restarts
                    yield from found
                batches = _batches(restarts, keys, self.batch_size)
        finally:
            for store in opened.values():
                store.close()
            if isinstance(self.driver, Closes):
                self.driver.close()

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
            record_ego_history=self.mining is not None and self.mining.label is not None,
        )
        results = roll_out_scenes(
            self.driver,
            episodes,
            config,
            self.device,
            executor=self.executor,
            sensors=self.sensors,
            sensor_windows=[opened[r.scene].window for r in batch]
            if self.sensors != NO_SENSORS
            else None,
            history_frames=self.history_frames,
            perturbations=[self.perturbations[row.perturbation] for row in batch],
            end_on_offence=self.mining if self._restarts_routes else None,
            timer=timer,
        )
        with timer.stage("judge"):
            results.update(judge_rollout(results, config.dt, [_row_scene(e) for e in episodes]))
        jobs = self._route_jobs(batch, episodes, mode, opened)
        settings = {
            "goal_reach_m": config.goal_reach_m,
            "unstick_after": config.unstick_after,
            "diverge_after": config.diverge_after,
        }
        if self.mining is None:
            return Batch(jobs, results, config.dt, settings)
        with timer.stage("mine"):
            mined = self._mined(batch, episodes, results, config, self.mining)
        restarts = self._restarts(batch, episodes, results, config)
        if self.mining.label is None:
            return Batch(jobs, results, config.dt, settings, mined, [], restarts)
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
        return Batch(jobs, shown, config.dt, settings, mined, scenes, restarts)

    def _restarts(
        self,
        batch: Sequence[EpisodeRow],
        episodes: Sequence[SceneEpisode],
        results: Mapping[str, torch.Tensor],
        config: SimulatorConfig,
    ) -> list[EpisodeRow]:
        """The rows the routes of `batch` start again from (none unless routes restart): for each rollout that ended before its route's end, the row `_restart_gap_rows` after the recorded row of the frame served on its last tick or, when its ego had driven further along the recorded route, after the first frame at or past the ego's ground match on that tick, while at least two rows are left before the route's end and, with `goal_on_arrival`, while that row lies `goal_reach_m` or more of recorded route before the goal."""
        if not self._restarts_routes:
            return []
        active = results["active"]
        last = (active.sum(-1) - 1).clamp(min=0)[:, None]
        served = results["frame"].to(last.device).gather(1, last)[:, 0]
        ground = results["ground"].to(last.device).gather(1, last)[:, 0].ceil().long()
        gap = self._restart_gap_rows()
        frame = torch.maximum(served, ground)
        poses = results["route_poses"].to(last.device)
        goal = (results["frame_counts"].to(last.device) - 1)[:, None]
        arc = arc_lengths(poses[..., :2])
        left = (
            arc.gather(1, goal)[:, 0]
            - arc.gather(1, torch.minimum(frame[:, None] + gap, goal))[:, 0]
        )
        open_route = (left >= config.goal_reach_m) | (not config.goal_on_arrival)
        restarts = []
        for row, episode, frame_, open_ in zip(
            batch, episodes, frame.cpu().tolist(), open_route.cpu().tolist(), strict=True
        ):
            if row.end_row is None:
                raise ValueError(f"{row.token}: a restarting route needs its end row")
            start = episode.first_row + frame_ + gap
            if start + 1 < row.end_row and open_:
                restarts.append(replace(row, start_row=start, restart=row.restart + 1))
        return restarts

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
        if "annotations" in self.driver.requirements.fields:
            first = store.first_object_observation(start, stop)
            if first is None:
                raise ValueError(
                    f"no tracked-object observation in requested rows [{start}, {stop})"
                )
            if first + 1 >= stop:
                raise ValueError(
                    f"first tracked-object observation at row {first} leaves fewer than two rows in [{start}, {stop})"
                )
            start = first
        return start, stop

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
    executor: ExecutorFactory = ExecutorSpec(),
    sensors: SensorRequest = NO_SENSORS,
    sensor_windows: Sequence[Callable] | None = None,
    history_frames: int,
    perturbations: Sequence[Perturbation] | None = None,
    end_on_offence: MiningRules | None = None,
    timer: StageTimer = NO_TIMING,
) -> dict[str, torch.Tensor]:
    """Run ``episodes`` together and return the simulator's results `(B, K, ...)`.

    Each episode runs for at most ``config.max_steps_per_frame`` ticks per recorded frame, with
    ``driver`` planning for the rows that ask. The results include the end state of every row;
    ``timer`` times the stages. With ``end_on_offence``, a row ends on the first tick from
    ``config.replan_steps`` on that offends under those mining rules (``mining.offending``), the
    tick mining finds as its first offence, or on which its ego lags its served frame by more than
    their ``max_lag_m`` or leads it by more than their ``max_lead_m``.

    Plans use the episode's decoded rows. When external sensors are requested,
    each reader supplies only the images and sweeps for its served frame.
    """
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
    clearances = Clearances(borders=borders, border_margin_m=NEAR_MISS_M)
    sim = BatchedReplaySimulator(
        replay,
        executor(replay.vehicle),
        config,
        [clearances, ServedAgents()],
        None
        if perturbations is None
        else torch.tensor([p.start_lateral_m for p in perturbations], dtype=torch.float64),
        first_recorded_rows=(
            torch.tensor([ep.first_row for ep in episodes], device=device)
            if any(ep.first_row + 1 < history_frames for ep in episodes)
            else None
        ),
    )
    sessions = [
        f"replay:{episode.scene.scene_metadata.scene_id}:{episode.first_row}:{i}"
        for i, episode in enumerate(episodes)
    ]
    for session in sessions:
        driver.start_session(session)
    try:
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
                perturbations,
                timer,
            )
            with timer.stage("step"):
                step = sim.step(plans, turns)
                if end_on_offence is not None and len(sim.record["active"]) > config.replan_steps:
                    step = sim.end(_ends(sim, clearances, end_on_offence))
        return sim.results()
    finally:
        for session in sessions:
            driver.close_session(session)


def _ends(sim: BatchedReplaySimulator, clearances: Clearances, rules: MiningRules) -> torch.Tensor:
    """The rows `(B,)` whose last recorded tick offends under `rules` (`mining.offending`) or whose ego lags its served frame by more than `rules.max_lag_m` or leads it by more than `rules.max_lead_m`."""
    offends = offending(
        sim.record["active"][-1],
        clearances.record["clearance_m"][-1],
        sim.record["speed"][-1],
        clearances.record["border_m"][-1],
        rules,
    ).any(0)
    if rules.max_lag_m is None and rules.max_lead_m is None:
        return offends
    lag = sim.lag_m()
    behind = math.inf if rules.max_lag_m is None else rules.max_lag_m
    ahead = math.inf if rules.max_lead_m is None else rules.max_lead_m
    return offends | (lag > behind) | (-lag > ahead)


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
    perturbations: Sequence[Perturbation] | None = None,
    timer: StageTimer = NO_TIMING,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The plans for ``rows`` `(R, P, 7)` and the turn indicator codes they command `(R,)`.

    The plans are the published ones (``published_plans``) on the tick grid the driver makes, each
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
        plans, turns = [], []
        for output, stamp in zip(outputs, stamps, strict=True):
            # The contract's own check: a Driver implementing the protocol directly skips the
            # adapter's, and a non-finite pose would otherwise reach the simulator.
            output.validate()
            if output.timestamp_ns != stamp:
                raise ValueError("a recorded replay needs a fresh plan at the current Scene anchor")
            plans.append(_on_ticks(output, s_to_ns(sim.config.dt)))
            turns.append(output.turn_indicator or TurnIndicator.DISABLED)
        published = published_plans(torch.stack(plans).to(device), sim.config.dt)
    return published, torch.tensor(turns, dtype=torch.long, device=device)


def _on_ticks(plan: PlanningOutput, tick_ns: int) -> torch.Tensor:
    """Candidate 0 of ``plan`` on the simulator's tick grid, as poses `(M, 4)` `[x, y, cos, sin]`.

    It keeps its own poses when its interval is the tick. Otherwise it is interpolated linearly
    (the heading unwrapped) from the anchor pose, the origin, out to its last pose.
    """
    poses = np.asarray(plan.poses[0], dtype=np.float64)
    if plan.interval_ns != tick_ns:
        source = np.arange(len(poses) + 1) * plan.interval_ns
        target = np.arange(tick_ns, source[-1] + 1, tick_ns)
        full = np.vstack((np.zeros((1, 3)), poses))
        full[:, 2] = unwrap_yaws(torch.as_tensor(full[:, 2])).numpy()
        poses = np.stack([np.interp(target, source, full[:, k]) for k in range(3)], -1)
    return xy_yaw_to_xy_cos_sin(torch.as_tensor(poses))
