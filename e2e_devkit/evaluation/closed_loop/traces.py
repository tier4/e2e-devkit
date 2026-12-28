"""The closed-loop jobs' per-route `rollout.jsonl` traces."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from t4scene.data.objects import BoxObjects

from e2e_devkit.common.artifact_io import write_text_atomic
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.evaluation.closed_loop.segments import (
    gt_speed_ticks,
)
from e2e_devkit.evaluation.closed_loop.summary import Route
from e2e_devkit.geometry.angles import cos_sin_to_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.sim.batched.agents import controlled_boxes
from e2e_devkit.sim.batched.simulator import TERMINATIONS

TRACE_FORMAT = 5


def route_stem(route_id: str, frames: int) -> str:
    """The file stem of a route's trace: its identity over ``frames`` frames.

    A Scene row's identity has its scene id's slashes replaced.
    """
    return f"{route_id.replace('/', '__')}_0_{frames}"


def _rounded(value: float, digits: int) -> float | None:
    """`value` rounded to `digits`, None when it is not finite."""
    return round(float(value), digits) if math.isfinite(value) else None


def _finite(value: float) -> float | None:
    """`value` at full precision, None when it is not finite."""
    return float(value) if math.isfinite(value) else None


def _start_line(
    entry: Route, frames: int, max_steps: int, goal: np.ndarray, settings: dict
) -> dict:
    """The trace's first line.

    It holds the format, the fingerprint of the run configuration that wrote it, the recorded span,
    the goal and the step limits. ``max_steps`` is the simulator's step limit in ticks.
    """
    return {
        "event": "start",
        "trace_format": TRACE_FORMAT,
        "run": settings["run"],
        "start_frame_id": entry.frame_start,
        **{
            key: entry.extra[key]
            for key in ("start_row", "model_start_row", "stop_row_exclusive")
            if key in entry.extra
        },
        "frames": frames,
        "goal": [float(goal[0]), float(goal[1])],
        "goal_reach_m": settings["goal_reach_m"],
        "max_steps": max_steps,
        "unstick_after": settings["unstick_after"],
    }


def _stalls(reached: np.ndarray, frame: np.ndarray, teleported: np.ndarray) -> list[int]:
    """Per tick, the ticks since the furthest served frame last advanced (restarted after a teleport)."""
    furthest, stalled, out = 0, 0, []
    for k in range(len(reached)):
        if k and teleported[k - 1]:
            furthest, stalled = int(frame[k]), 0
        if reached[k] > furthest:
            furthest, stalled = int(reached[k]), 0
        else:
            stalled += 1
        out.append(stalled)
    return out


def _step_lines(
    host: dict, index: int, entry: Route, goal: np.ndarray, gt: tuple, dt: float
) -> list[dict]:
    """One trace line per live tick of episode `index`."""
    ticks = int(host["ticks"][index])
    row = {
        key: value[index]
        for key, value in host.items()
        if value.ndim > 1 and value.shape[1] >= ticks
    }
    pose, speed, frame = row["pose"], row["speed"], row["frame"]
    yaw = cos_sin_to_yaw(float64(pose[:, 2:4])).numpy()
    following = np.append(speed[1:ticks], host["final_speed"][index])
    stalls = _stalls(row["reached_so_far"], frame, row["teleported"])
    speed_diff, accel_diff, recorded_accel = gt
    lines, state, run = [], "normal", 0
    for k in range(ticks):
        name = "repeat" if row["repeated"][k] else "normal"
        run, state = (run + 1 if name == state else 1), name
        reseeded = k == 0 or bool(row["teleported"][k - 1])
        lines.append(
            {
                "k": k,
                "ego": [round(float(pose[k, 0]), 3), round(float(pose[k, 1]), 3)],
                "yaw": round(float(yaw[k]), 4),
                "dist_goal": round(float(np.linalg.norm(pose[k, :2] - goal)), 3),
                "speed": round(float(speed[k]), 3),
                "rec_frame_id": entry.frame_start + int(frame[k]),
                "rec_idx": int(frame[k]),
                "max_idx_reached": int(row["reached_so_far"][k]),
                "stuck": stalls[k],
                "ego_stuck": int(row["stuck"][k]),
                "state": state,
                "state_run_steps": run,
                "expand_count": int(row["expands_so_far"][k]),
                "snap_count": int(row["teleported"][:k].sum()),
                "clearance_m": _finite(row["clearance_m"][k]),
                "contact": bool(row["contact"][k]),
                "collision": bool(row["at_fault"][k]),
                "rb_dist_m": _finite(row["border_m"][k]),
                "red_light_violation": bool(row["red_light_violation"][k]),
                "gt_deviation_m": round(float(row["deviation_m"][k]), 3),
                "gt_speed_diff_mps": _rounded(speed_diff[k], 3),
                "gt_accel_diff_mps2": _rounded(accel_diff[k], 3),
                "gt_accel_mps2": _rounded(recorded_accel[k], 3),
                "turn_indicator_pred": int(
                    row["recorded_turn"][k] if reseeded else row["turn"][k - 1]
                ),
                "turn_indicator_gt": int(row["recorded_turn"][k]),
                "brake_accel_mps2": None
                if row["teleported"][k]
                else float((following[k] - speed[k]) / dt),
                **({"agents": _controlled(row, k)} if "controlled_track" in row else {}),
            }
        )
    return lines


def _controlled(row: dict, k: int) -> list[list[float]]:
    """The agents a controller served on tick `k`, each `[track number, category, x, y, yaw, vx, vy, width, length, height, z]`: its episode track number, its category (`PerceptionLabelV1` + 1), its box centre, heading and velocity in the world frame, its size and the height of its centre in the stored Scene axes."""
    present = row["controlled_track"][k] > 0
    pose = row["controlled_pose"][k][present]
    yaw = cos_sin_to_yaw(float64(pose[:, 2:4])).numpy()
    velocity = row["controlled_velocity"][k][present]
    size, z = row["controlled_size"][k][present], row["controlled_z"][k][present]
    values = np.column_stack((pose[:, :2], yaw, velocity, size, z)).round(4).tolist()
    return [
        [int(number), int(category), *value]
        for number, category, value in zip(
            row["controlled_track"][k][present].tolist(),
            row["controlled_category"][k][present].tolist(),
            values,
            strict=True,
        )
    ]


def _end_line(host: dict, index: int, goal: np.ndarray, settings: dict) -> dict:
    """The trace's last line: the divergence, or the termination with the final pose."""
    ticks = int(host["ticks"][index])
    teleports = int(host["teleports"][index])
    reason = TERMINATIONS[int(host["termination"][index])]
    if reason == "diverged":
        deviation = float(host["final_deviation"][index])
        return {
            "event": "diverged",
            "k": ticks,
            "gt_deviation_m": round(deviation, 3) if math.isfinite(deviation) else None,
            "deviation_streak": settings["diverge_after"],
            "snap_count": teleports,
        }
    final = host["final_pose"][index, :2]
    return {
        "event": "terminated",
        "k": ticks,
        "reason": reason,
        "ego": [float(final[0]), float(final[1])],
        "dist_goal": float(np.linalg.norm(final - goal)),
        "max_idx_reached": int(host["reached"][index]),
        "snap_count": teleports,
    }


@dataclass(frozen=True)
class RolloutTrace:
    """A route's ``rollout.jsonl`` trace read back.

    It holds the recorded start row, the data list's row it was selected by, that start row's frame
    id and the episode's recorded frames. Per live tick it holds the ego pose ``poses`` `(K, 4)`
    `[x, y, cos, sin]` in the recording's axes, its speed ``speeds`` `(K,)`, the served recorded row
    counted from the start row (``served``), whether the ego was in an at-fault collision
    (``collisions``), and the agents a controller served (``agents``:
    `[track number, category, x, y, yaw, vx, vy, width, length, height, z]` each; None for a route
    without a controller).
    """

    start_row: int
    list_row: int
    start_frame_id: int
    frames: int
    poses: torch.Tensor
    speeds: torch.Tensor
    served: list[int]
    collisions: list[bool]
    agents: list[list[list[float]]] | None

    def served_boxes(self, tick: int, track_ids: Sequence[str], origin: np.ndarray) -> BoxObjects:
        """The boxes of the agents a controller served on `tick`, in the axes of a Scene posed at `origin` `(4,)` `[x, y, cos, sin]` in the world frame (`scene_center_pose`), named by the episode's `track_ids` (`track_numbering`)."""
        if self.agents is None:
            raise ValueError("this route's agents were replayed: its trace holds no served agents")
        entries = np.asarray(self.agents[tick], dtype=np.float64).reshape(-1, 11)
        return controlled_boxes(
            xy_yaw_to_xy_cos_sin(float64(entries[:, 2:5])).numpy(),
            entries[:, 5:7],
            entries[:, 7:10],
            entries[:, 10],
            entries[:, 1].astype(np.int64),
            [track_ids[int(number) - 1] for number in entries[:, 0]],
            origin,
        )


def read_trace(path: Path) -> RolloutTrace:
    """The trace ``write_traces`` wrote at ``path``.

    It starts at its episode's Scene row (``model_start_row``), which is not the frame id.

    :raises ValueError: when the file is not a trace of this format, or names no Scene row.
    """
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    start = lines[0] if lines else {}
    if start.get("event") != "start" or start.get("trace_format") != TRACE_FORMAT:
        raise ValueError(f"{path} is not a rollout trace of format {TRACE_FORMAT}")
    if "model_start_row" not in start:
        raise ValueError(f"{path} names no model_start_row: it is not a Scene job's trace")
    steps = [line for line in lines[1:] if "event" not in line]
    return RolloutTrace(
        start_row=int(start["model_start_row"]),
        list_row=int(start["start_row"]),
        start_frame_id=int(start["start_frame_id"]),
        frames=int(start["frames"]),
        poses=xy_yaw_to_xy_cos_sin(float64([[*step["ego"], step["yaw"]] for step in steps])),
        speeds=float64([step["speed"] for step in steps]),
        served=[int(step["rec_idx"]) for step in steps],
        collisions=[bool(step["collision"]) for step in steps],
        agents=[step["agents"] for step in steps] if steps and "agents" in steps[0] else None,
    )


def write_traces(
    jobs: list,
    results: dict[str, torch.Tensor],
    dt: float,
    out_dirs: list[Path],
    settings: dict,
    timer: StageTimer = NO_TIMING,
) -> list[Path]:
    """Write each job's ``rollout.jsonl`` trace into its ``out_dirs`` entry; return the paths.

    A trace is a start line, one line per tick and the line that ends it. ``settings`` holds the
    goal radius, unstick and divergence ticks, and ``results`` each route's step limit. ``timer``
    times the traces.
    """
    paths = []
    host = {key: value.detach().cpu().numpy() for key, value in results.items()}
    gt = gt_speed_ticks(results, dt)
    for index, (job, out_dir) in enumerate(zip(jobs, out_dirs, strict=True)):
        entry: Route = job.entry
        frames = int(host["frame_counts"][index])
        goal = host["route_poses"][index, frames - 1, :2]
        stem = route_stem(entry.route_id, frames)
        with timer.stage("traces"):
            lines = [
                _start_line(entry, frames, int(host["max_steps"][index]), goal, settings),
                *_step_lines(host, index, entry, goal, gt[index], dt),
                _end_line(host, index, goal, settings),
            ]
            write_text_atomic(
                out_dir / f"{stem}.rollout.jsonl",
                "".join(json.dumps(line, default=float) + "\n" for line in lines),
            )
        paths.append(out_dir / f"{stem}.rollout.jsonl")
    return paths
