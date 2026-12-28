"""Label repair of closed-loop mining: credited frames become training Scenes.

Every credited frame gets the ego future that joins the simulated ego back onto the recording
(`data.augmentation.frenet_join.FrenetJoin`). Each frame whose repaired future keeps clear of the
recorded agents and the road border becomes a training Scene.

A training Scene is the recorded window of the credited frame (its history and the label's horizon
of future rows), placed around the simulated ego. The ego's history is the one the driver was shown
on that tick, read through the route's sensor lags and steering bias. Its future is the repaired
label in physical units with the recorded turn indicators. The agents are the recording's, except
the tracks a controller drove, which stand where it drove them on every row the rollout simulated.
The map, signals and route are the recording's. It carries no sensor payloads: the recording's
images and sweeps stay reachable through its recording id and row times.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from t4scene import T4Scene
from t4scene.data.ego import TurnIndicator

from e2e_devkit.data.augmentation.frenet_join import FrenetJoin
from e2e_devkit.data.t4.stored import StoredScene
from e2e_devkit.evaluation.closed_loop.mining import LabelRules, MiningRules
from e2e_devkit.geometry.boxes import (
    box_border_distance,
    box_corners,
    ego_box_reach,
    grouped_box_clearance,
)
from e2e_devkit.geometry.polylines import interpolate_at_frames
from e2e_devkit.geometry.segments import nearest_segment
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world
from e2e_devkit.maps.batch_borders import SAME_LEVEL_GRADE, SAME_LEVEL_M, BatchBorders
from e2e_devkit.sim.batched.agents import CONTROLLED_RECORD, with_controlled
from e2e_devkit.sim.batched.metrics import agent_boxes, ego_frame_box
from e2e_devkit.sim.batched.poses import EGO_YAW_RATE_INDEX
from e2e_devkit.sim.batched.scene_episodes import SceneEpisode, build_scene_episode
from e2e_devkit.sim.kinematics import steering_angle
from e2e_devkit.sim.observations import LiveEgo, labelled_scenes

if TYPE_CHECKING:
    from e2e_devkit.evaluation.closed_loop.rollout import Perturbation

logger = logging.getLogger(__name__)

LABEL_DECISIONS = (
    "kept",
    "no_recorded_history",
    "no_recorded_future",
    "unreadable_recording",
    "unobserved_agents",
    "no_feasible_join",
    "label_near_agent",
    "label_near_border",
    "no_recorded_ground",
)
"""What became of a credited frame: kept as a training Scene, or the first reason that applies.

The reasons, in order:

- ``no_recorded_history``: the recording has fewer history rows than the driver is shown.
- ``no_recorded_future``: it has no consecutive frames over the label's horizon.
- ``unreadable_recording``: it cannot give the rows of the label (a missing ego pose or velocity,
  logged).
- ``unobserved_agents``: a future row of the label has no object observation.
- ``no_feasible_join``: no join is feasible.
- ``label_near_agent``: the repaired label comes within the label's agent clearance.
- ``label_near_border``: it comes within the mining border margin.
- ``no_recorded_ground``: a step of the label has no recorded ground under it (``_label_ground``).
"""

REPAIR_CHUNK = 64
"""Credited frames joined and judged together."""

BORDER_STEPS = 5
"""Label steps whose boxes are measured against one query of the nearest road borders.

A short stretch of road, so its nearby borders fit `BatchBorders.near`'s segment budget wherever a
rollout tick's do."""

MINED_TAG = "mined"

MINED_SCENES = "mined_scenes"
"""The Scene dataset of the training Scenes, in a closed-loop job's output directory."""


def mined_profile(interval_ns: int) -> dict[str, Any]:
    """The dataset profile of the training Scenes: windows on the frame grid ``interval_ns``."""
    return {"mode": "window", "grid": {"interval_ns": interval_ns}}


def _with_decisions(
    mined: Sequence[Mapping[str, Any]],
    picks: Sequence[tuple[int, int, int, int]],
    decision: torch.Tensor,
    names: Mapping[int, str],
) -> list[dict[str, Any]]:
    """The records ``mined`` with each credited entry's label decision and, if kept, its Scene id."""
    out = [dict(record) for record in mined]
    credited: dict[int, list[dict[str, Any]]] = {}
    for at, (index, place, _, _) in enumerate(picks):
        entry = dict(mined[index]["credited"][place]) | {
            "label": LABEL_DECISIONS[int(decision[at])]
        }
        if at in names:
            entry["scene_id"] = names[at]
        credited.setdefault(index, []).append(entry)
    for index, entries in credited.items():
        out[index]["credited"] = entries
    return out


def repair_labels(
    mined: Sequence[Mapping[str, Any]],
    results: Mapping[str, torch.Tensor],
    episodes: Sequence[SceneEpisode],
    stored: Sequence[StoredScene],
    perturbations: Sequence[Perturbation],
    rules: MiningRules,
    label_rules: LabelRules,
    history_frames: int,
    steps: int,
    dt: float,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[T4Scene]]:
    """The records ``mined`` of a rollout with each credited frame's label decision, and the Scenes.

    ``results`` are the rollout of ``episodes`` (with the ego history records) under
    ``perturbations``; each episode is read from its recording in ``stored``. Each credited entry
    gets ``label``, one of ``LABEL_DECISIONS``, decided under ``rules`` and ``label_rules`` for a
    label of ``steps`` frames. The second value is the training Scenes of the kept frames in
    record order; each kept entry names its own as ``scene_id``.
    """
    picks = [
        (index, slot, entry["tick"], entry["frame"])
        for index, record in enumerate(mined)
        for slot, entry in enumerate(record.get("credited", ()))
    ]
    if not picks:
        return [dict(record) for record in mined], []
    row, _, tick, frame = (torch.tensor(column) for column in zip(*picks, strict=True))
    first = torch.tensor([episode.first_row for episode in episodes])[row] + frame
    decision = torch.zeros(len(picks), dtype=torch.long)
    known = results["ego_history_rows"][row.to(device), tick.to(device)].cpu()
    decision[(first < history_frames - 1) | (known < history_frames)] = LABEL_DECISIONS.index(
        "no_recorded_history"
    )
    decision[(decision == 0) & ~_has_future(stored, row, first, steps)] = LABEL_DECISIONS.index(
        "no_recorded_future"
    )
    repaired = torch.nonzero(decision == 0).flatten()
    scenes: list[T4Scene] = []
    names: dict[int, str] = {}
    if len(repaired):
        sources, (source, offset), unread = _label_sources(
            stored, row[repaired], first[repaired], steps, history_frames
        )
        decision[repaired[unread]] = LABEL_DECISIONS.index("unreadable_recording")
        repaired, offsets = repaired[~unread], (source[~unread], offset[~unread])
    if len(repaired):
        recorded = _recorded(sources, offsets, steps, history_frames, device)
        picked = row[repaired].to(device), tick[repaired].to(device)
        live = results["pose"][picked].double()
        label, verdict = _judged(
            recorded,
            live,
            results["speed"][picked].double(),
            rules,
            label_rules,
            dt,
            sources,
            offsets[0],
        )
        decision[repaired] = verdict.cpu()
        kept = torch.nonzero(verdict == 0).flatten()
        if len(kept):
            under, known = _label_ground(
                pose_to_world(label[kept][..., :4], live[kept][:, None]),
                recorded["route"][kept],
                recorded["route_ground"][kept],
                history_frames - 1,
            )
            unknown = repaired[kept.cpu()][~known.cpu()]
            decision[unknown] = LABEL_DECISIONS.index("no_recorded_ground")
            kept, under = kept[known], under[known]
        if len(kept):
            mine = repaired[kept.cpu()]
            windows = [
                replace(
                    sources[source].rows(offset, history_frames, steps), cameras=None, lidar=None
                )
                for source, offset in zip(
                    offsets[0][kept.cpu()].tolist(), offsets[1][kept.cpu()].tolist(), strict=True
                )
            ]
            if "controlled_track" in results:
                driven = row[mine].to(device)
                last = (results["active"].sum(-1)[driven] - 1).cpu()
                span = (
                    tick[mine][:, None]
                    - (history_frames - 1)
                    + torch.arange(history_frames + steps)
                )
                windows = with_controlled(
                    windows,
                    {
                        f"controlled_{name}": results[f"controlled_{name}"][driven]
                        for name in CONTROLLED_RECORD
                    },
                    torch.where((span >= 0) & (span <= last[:, None]), span, -1),
                    torch.stack([sources[s].origin for s in offsets[0][kept.cpu()].tolist()]),
                    [episodes[e].track_ids for e in row[mine].tolist()],
                )
            turns = _future_turns(windows, history_frames)
            shifts = [perturbations[e] for e in row[mine].tolist()]
            scenes = _scenes(
                windows,
                _live(
                    results,
                    episodes,
                    picked,
                    kept,
                    label,
                    recorded,
                    under,
                    np.ma.filled(turns, TurnIndicator.DISABLED),
                    shifts,
                    history_frames,
                    dt,
                ),
                turns,
                [mined[e] for e in row[mine].tolist()],
                tick[mine].tolist(),
            )
            names = dict(
                zip(mine.tolist(), (s.scene_metadata.scene_id for s in scenes), strict=True)
            )
    return _with_decisions(mined, picks, decision, names), scenes


def _has_future(
    stored: Sequence[StoredScene], row: torch.Tensor, first: torch.Tensor, steps: int
) -> torch.Tensor:
    """Whether the recording of each credited frame's episode has ``steps`` frames after it.

    ``row`` `(C,)` is each frame's episode, whose recording is in ``stored``; ``first`` is the
    frame's recording row.
    """
    found = torch.zeros(len(row), dtype=torch.bool)
    for owner in torch.unique(row).tolist():
        mine = row == owner
        indices = np.asarray(stored[owner].frame_indices)
        rows = first[mine].numpy()
        last = rows + steps
        found[mine] = torch.from_numpy(
            (last < len(indices))
            & (indices[np.minimum(last, len(indices) - 1)] - indices[rows] == steps)
        )
    return found


def _label_sources(
    stored: Sequence[StoredScene],
    row: torch.Tensor,
    first: torch.Tensor,
    steps: int,
    history_frames: int,
) -> tuple[list[SceneEpisode], tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """The recorded rows the labels of the credited frames come from, read once per recording.

    ``row`` is each frame's episode, whose recording is in ``stored``, and ``first`` its recording
    row. Returns one source per rolled-out episode with credited frames, read from the earliest of
    its ``first`` rows over the latest one's ``steps`` future frames. Also returns each frame's
    source index (-1 for none) and row offset in it `(C,)`, and which frames' rows cannot be read
    `(C,)`. A recording whose episodes cannot be read together is read episode by episode, so only
    an episode whose own rows the recording cannot give (``ValueError``) loses its frames.
    """
    owners, source = torch.unique(row, return_inverse=True)
    low = torch.full((len(owners),), int(first.max())).scatter_reduce(0, source, first, "amin")
    high = torch.zeros(len(owners), dtype=torch.long).scatter_reduce(0, source, first, "amax")
    spans: dict[int, list[int]] = {}
    for index, owner in enumerate(owners.tolist()):
        spans.setdefault(id(stored[owner]), []).append(index)
    read: dict[int, SceneEpisode] = {}
    for indices in spans.values():
        store = stored[int(owners[indices[0]])]
        counts = high - low + steps + 1
        try:
            found = _read(store, low[indices], counts[indices], history_frames)
            read.update(zip(indices, found, strict=True))
        except ValueError:
            for index in indices:
                try:
                    read[index] = _read(store, low[[index]], counts[[index]], history_frames)[0]
                except ValueError as error:
                    logger.warning(
                        "label repair cannot read %s rows from %d: %s",
                        store.recording_id,
                        int(low[index]),
                        error,
                    )
    kept = sorted(read)
    position = torch.full((len(owners),), -1, dtype=torch.long)
    position[kept] = torch.arange(len(kept))
    at = position[source]
    return [read[index] for index in kept], (at, first - low[source]), at < 0


def _read(
    store: StoredScene, starts: torch.Tensor, counts: torch.Tensor, history_frames: int
) -> list[SceneEpisode]:
    """The episodes of ``store`` from each row of ``starts`` over ``counts`` rows.

    Each has ``history_frames`` rows up to its start.
    """
    ranges = store.read_ranges(starts.tolist(), counts.tolist(), history_frames)
    return [
        build_scene_episode(
            value,
            start,
            history_frames,
            is_recording=store.is_recording,
            map_sha256=store.map_sha256,
        )
        for value, start in zip(ranges, starts.tolist(), strict=True)
    ]


def _recorded(
    sources: Sequence[SceneEpisode],
    offsets: tuple[torch.Tensor, torch.Tensor],
    steps: int,
    history_frames: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """The recording at each credited frame and over its ``steps`` future frames.

    Returns tensors of shape `(C, 1 + steps, ...)` unless noted:

    - the ego's world ``pose``, ``speed`` and ``yaw_rate``;
    - the recorded ego's world ``route`` `(C, H + steps, 4)`, from the frame's ``history_frames``
      (H) history rows on, and the ``route_ground`` under it;
    - the ``agents`` `(C, steps, A, 4)` in the world frame, their ``agent_shape`` and which are
      ``absent``;
    - ``observed`` `(C, steps)`: whether each future row has an object observation at all;
    - the ``ego_shape`` `(C, 5)`.
    """
    source, offset = offsets
    rows = offset[:, None] + torch.arange(steps + 1)
    width = max(episode.agents.shape[1] for episode in sources)
    parts: dict[str, list[torch.Tensor]] = {}
    order = []
    for index, episode in enumerate(sources):
        mine = torch.nonzero(source == index).flatten()
        at = rows[mine]
        state = episode.history[at, -1]
        pad = (0, 0, 0, width - episode.agents.shape[1])
        annotations = episode.scene.annotations
        available = torch.as_tensor(
            np.zeros(len(episode.scene.timestamps_ns), dtype=bool)
            if annotations is None
            else np.ma.filled(np.ma.asarray(annotations.available), False).astype(bool)
        )
        lead = len(episode.scene.timestamps_ns) - episode.frames
        now = at[:, 0]
        behind = pose_to_world(episode.history[now, :-1, :4], episode.poses[now][:, None])
        values = {
            "route": torch.cat((behind.to(episode.poses.dtype), episode.poses[at]), dim=1),
            "route_ground": torch.as_tensor(episode.ground)[
                now[:, None] + torch.arange(history_frames + steps)
            ],
            "pose": episode.poses[at],
            "speed": episode.speeds[at],
            "yaw_rate": state[..., EGO_YAW_RATE_INDEX],
            "agents": torch.nn.functional.pad(episode.agents[at[:, 1:], :, :4], pad),
            "agent_shape": torch.nn.functional.pad(episode.agent_shape[at[:, 1:]], pad),
            "observed": available[lead + at[:, 1:]],
            "ego_shape": episode.ego_shape.expand(len(mine), -1),
        }
        for key, value in values.items():
            parts.setdefault(key, []).append(value)
        order.append(mine)
    back = torch.argsort(torch.cat(order))
    out = {key: torch.cat(value)[back].to(device) for key, value in parts.items()}
    out["absent"] = out["agents"].abs().sum(-1) == 0
    out["agents"] = pose_to_world(out["agents"], out["pose"][:, 1:, None])
    return out


def _judged(
    recorded: Mapping[str, torch.Tensor],
    live: torch.Tensor,
    speed: torch.Tensor,
    rules: MiningRules,
    label_rules: LabelRules,
    dt: float,
    sources: Sequence[SceneEpisode],
    source: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The repaired labels `(C, T, 6)` `[x, y, cos, sin, speed, yaw_rate]`

    A label is in the frame of the simulated ego at world pose ``live`` `(C, 4)` driving at
    ``speed`` `(C,)`. Each decision is an index into ``LABEL_DECISIONS``. The join runs on the tick
    ``dt``; its boxes are measured against the recorded agents of every step and the road borders of
    its source's map, ``REPAIR_CHUNK`` credited frames at a time.
    """
    device = live.device
    borders = BatchBorders(
        [episode.borders.to(device) for episode in sources],
        [episode.poses[:, :2].to(device) for episode in sources],
        [
            (
                episode.border_heights.to(device),
                torch.as_tensor(episode.ground[-len(episode.poses) :, 0], device=device),
            )
            for episode in sources
        ],
        (SAME_LEVEL_M, SAME_LEVEL_GRADE),
    )
    join = FrenetJoin(dt)
    parts = [
        _judged_chunk(
            {key: value[chunk] for key, value in recorded.items()},
            live[chunk],
            speed[chunk],
            source[chunk].to(device),
            rules,
            label_rules,
            join,
            borders,
        )
        for chunk in (
            slice(start, start + REPAIR_CHUNK) for start in range(0, len(live), REPAIR_CHUNK)
        )
    ]
    label, decision = (torch.cat(values) for values in zip(*parts, strict=True))
    return label, decision


def _judged_chunk(
    recorded: Mapping[str, torch.Tensor],
    live: torch.Tensor,
    speed: torch.Tensor,
    source: torch.Tensor,
    rules: MiningRules,
    label_rules: LabelRules,
    join: FrenetJoin,
    borders: BatchBorders,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_judged`` for one chunk of credited frames.

    The border distance is taken over portions of ``BORDER_STEPS`` label steps, each against the
    road borders nearest that portion.
    """
    poses, speeds, yaw_rates, feasible = join(
        pose_to_local(recorded["pose"], live[:, None]),
        recorded["speed"],
        recorded["yaw_rate"],
        speed,
    )
    label = torch.cat((poses, speeds[..., None], yaw_rates[..., None]), dim=-1)
    _, _, offset, length, width, _ = ego_frame_box(recorded["ego_shape"])
    corners = box_corners(label[..., :4], offset, length, width)
    agents = pose_to_local(recorded["agents"], live[:, None, None])
    boxes = agent_boxes(agents.flatten(0, 1), recorded["agent_shape"].flatten(0, 1)).unflatten(
        0, agents.shape[:2]
    )
    frame, step, slot = torch.nonzero(~recorded["absent"], as_tuple=True)
    row = frame * boxes.shape[1] + step
    clearance = grouped_box_clearance(
        corners.flatten(0, 1),
        boxes.flatten(0, 2),
        row,
        row * boxes.shape[2] + slot,
        frame,
        len(label),
    )
    world = pose_to_world(label[..., :4], live[:, None])
    reach = ego_box_reach(recorded["ego_shape"]) + rules.border_margin_m
    border = torch.full((len(label),), torch.inf, dtype=label.dtype, device=label.device)
    for first in range(0, label.shape[1], BORDER_STEPS):
        portion = world[:, first : first + BORDER_STEPS]
        polylines, valid = borders.near(source, portion[:, 0], portion[..., :2], reach)
        local = pose_to_local(portion, portion[:, :1])
        distance = box_border_distance(
            local, offset, length, width, polylines.to(label.dtype), valid
        )
        border = torch.minimum(border, distance.amin(1))
    decision = torch.zeros(len(label), dtype=torch.long, device=label.device)
    for name, failed in (
        ("label_near_border", border <= rules.border_margin_m),
        ("label_near_agent", clearance < label_rules.agent_clearance_m),
        ("no_feasible_join", ~feasible),
        ("unobserved_agents", ~recorded["observed"].all(1)),
    ):
        decision[failed] = LABEL_DECISIONS.index(name)
    return label, decision


def _live(
    results: Mapping[str, torch.Tensor],
    episodes: Sequence[SceneEpisode],
    picked: tuple[torch.Tensor, torch.Tensor],
    kept: torch.Tensor,
    label: torch.Tensor,
    recorded: Mapping[str, torch.Tensor],
    future_ground: torch.Tensor,
    future_turns: np.ndarray,
    perturbations: Sequence[Perturbation],
    history_frames: int,
    dt: float,
) -> LiveEgo:
    """The egos of the kept frames ``kept`` of the credited ``picked`` (episode, tick).

    One entry per row of their training Scenes: the history the driver was shown on that tick, read
    through the sensors of each one's ``perturbations``, then the label. The label stands on
    ``future_ground`` `(K, T, 4)` (``_label_ground``), with the turn indicator codes
    ``future_turns`` `(K, T)` and the steering angle of its speed and yaw rate.
    """
    row, tick = picked[0][kept], picked[1][kept]
    at = (row, tick)
    live = results["ego_history"][at].double()
    label, device = label[kept], live.device
    grounds = torch.nn.utils.rnn.pad_sequence(
        [torch.as_tensor(episode.ground) for episode in episodes],
        batch_first=True,
        padding_value=float("nan"),
    ).to(device)
    lead = history_frames - 1
    counts = torch.tensor([episode.frames for episode in episodes], device=device)
    ground = torch.cat(
        (
            interpolate_at_frames(
                grounds[row],
                results["ego_history_ground"][at].to(grounds.dtype) + lead,
                lead + counts[row],
            ),
            future_ground.to(grounds.dtype),
        ),
        dim=1,
    )
    steering = steering_angle(
        label[..., 4],
        label[..., 5],
        recorded["ego_shape"][kept, 3],
        results["ego_history_steering"][at][:, -1].to(label.dtype),
    )
    columns = {
        "pose": (live, pose_to_world(label[..., :4], live[:, -1:])),
        "speed": (results["ego_history_speed"][at], label[..., 4]),
        "yaw_rate": (results["ego_history_yaw_rate"][at], label[..., 5]),
        "steering": (results["ego_history_steering"][at], steering),
        "turns": (
            results["ego_history_turns"][at],
            torch.as_tensor(future_turns, device=device),
        ),
    }
    host = {
        key: torch.cat([part.to(first.dtype) for part in (first, second)], dim=1).cpu().numpy()
        for key, (first, second) in columns.items()
    }
    ground_rows = ground.cpu().numpy()
    return LiveEgo(
        **host,
        dt=dt,
        speed_lag_s=np.array([shift.observed_speed_lag_s for shift in perturbations]),
        accel_lag_s=np.array([shift.observed_accel_lag_s for shift in perturbations]),
        steering_bias_rad=np.array([shift.steering_bias_rad for shift in perturbations]),
        height=ground_rows[..., 0],
        up=ground_rows[..., 1:],
    )


def _label_ground(
    label: torch.Tensor, route: torch.Tensor, ground: torch.Tensor, lead: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ground `(K, T, 4)` under each label step's world pose ``label`` `(K, T, 4)`, and whether
    every step of a label found one `(K,)`.

    The ground is read on the recorded ``route`` `(K, lead + 1 + T, 4)`: ``lead`` rows before the
    credited frame, the frame and its future. A step is matched to its nearest recorded segment
    among those with a known ground within ``lead`` rows of the recorded step at its own time, so a
    route that passes the same place twice is matched on the pass the label drives. A step with no
    such segment has none.
    """
    steps = torch.arange(route.shape[1] - 1, device=route.device)
    own = lead + 1 + torch.arange(label.shape[1], device=route.device)
    known = torch.isfinite(ground).all(-1)
    window = ((steps[None] - own[:, None]).abs() <= lead)[None] & (known[:, :-1] & known[:, 1:])[
        :, None
    ]
    frame, along, distance = nearest_segment(
        label[..., None, :2], route[:, None, :-1, :2], route[:, None, 1:, :2], valid=window
    )
    places = (frame + along.clamp(0.0, 1.0)).to(ground.dtype)[..., 0]
    counts = torch.full((len(route),), route.shape[1], device=route.device)
    found = torch.isfinite(distance[..., 0]).all(-1)
    return interpolate_at_frames(ground, places, counts), found


def _future_turns(windows: Sequence[T4Scene], history_frames: int) -> np.ma.MaskedArray:
    """The recorded turn indicators `(K, T)` of the future rows of ``windows``.

    The future rows come after the ``history_frames`` history rows; the result is masked where the
    recording has none.
    """
    rows = []
    for window in windows:
        values = None if window.ego is None else window.ego.turn_indicators
        count = len(window.timestamps_ns) - history_frames
        rows.append(
            np.ma.masked_all(count, dtype=np.int64)
            if values is None
            else np.ma.asarray(values, dtype=np.int64)[history_frames:]
        )
    return np.ma.stack(rows)


def _scenes(
    windows: Sequence[T4Scene],
    live: LiveEgo,
    future_turns: np.ma.MaskedArray,
    records: Sequence[Mapping[str, Any]],
    ticks: Sequence[int],
) -> list[T4Scene]:
    """The training Scenes of the kept frames.

    Each is its recorded ``windows`` entry around its ego of ``live``, with the recorded turn
    indicators ``future_turns`` `(K, T)` and their availability on its future rows. It is tagged
    ``mined:<offence>`` and identified by its recorded window, route and tick.
    """
    scenes = []
    labelled = labelled_scenes(windows, live)
    for i, (scene, record, tick) in enumerate(zip(labelled, records, ticks, strict=True)):
        metadata = scene.scene_metadata
        if scene.ego is None:
            raise ValueError(f"{metadata.scene_id}: a labelled Scene has no ego")
        history = scene.current_index + 1
        scenes.append(
            replace(
                scene,
                ego=replace(
                    scene.ego,
                    turn_indicators=np.ma.concatenate(
                        (
                            np.ma.asarray(live.turns[i, :history], dtype=np.int64),
                            future_turns[i],
                        )
                    ),
                ),
                scene_metadata=replace(
                    metadata,
                    scene_id=f"{metadata.scene_id}/{MINED_TAG}/{record['route']}/{tick}",
                    tags=(*metadata.tags, f"{MINED_TAG}:{record['offence']}"),
                ),
            )
        )
    return scenes
