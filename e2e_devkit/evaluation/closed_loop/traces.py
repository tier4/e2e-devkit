"""The closed-loop jobs' per-route `rollout.jsonl` traces."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from e2e_devkit.common.artifact_io import write_text_atomic
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.evaluation.closed_loop.segments import (
    gt_speed_ticks,
)
from e2e_devkit.evaluation.closed_loop.summary import Route
from e2e_devkit.geometry.angles import cos_sin_to_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.sim.batched.simulator import TERMINATIONS
from e2e_devkit.sim.traffic_lights import TrafficLightSpec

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
    entry: Route, frames: int, max_steps: int, goal: np.ndarray, settings: dict, dt: float
) -> dict:
    """The trace's first line.

    It holds the format, the fingerprint of the run configuration that wrote it, the recorded span,
    the goal, the step limits, the tick and the traffic lights. ``max_steps`` is the simulator's step limit in ticks.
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
        "tick_s": dt,
        "traffic_lights": settings["traffic_lights"],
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
            }
        )
    return lines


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
    id, the episode's recorded frames, the tick and the job's traffic lights. Per live tick it holds the ego pose ``poses`` `(K, 4)`
    `[x, y, cos, sin]` in the recording's axes, its speed ``speeds`` `(K,)`, the served recorded row
    counted from the start row (``served``) and whether the ego was in an at-fault collision
    (``collisions``).
    """

    start_row: int
    list_row: int
    start_frame_id: int
    frames: int
    tick_s: float
    traffic_lights: TrafficLightSpec
    poses: torch.Tensor
    speeds: torch.Tensor
    served: list[int]
    collisions: list[bool]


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
        tick_s=float(start["tick_s"]),
        traffic_lights=TrafficLightSpec(**start["traffic_lights"]),
        poses=xy_yaw_to_xy_cos_sin(float64([[*step["ego"], step["yaw"]] for step in steps])),
        speeds=float64([step["speed"] for step in steps]),
        served=[int(step["rec_idx"]) for step in steps],
        collisions=[bool(step["collision"]) for step in steps],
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
    goal radius, unstick and divergence ticks and the traffic lights, and ``results`` each route's step limit. ``timer``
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
                _start_line(entry, frames, int(host["max_steps"][index]), goal, settings, dt),
                *_step_lines(host, index, entry, goal, gt[index], dt),
                _end_line(host, index, goal, settings),
            ]
            write_text_atomic(
                out_dir / f"{stem}.rollout.jsonl",
                "".join(json.dumps(line, default=float) + "\n" for line in lines),
            )
        paths.append(out_dir / f"{stem}.rollout.jsonl")
    return paths
