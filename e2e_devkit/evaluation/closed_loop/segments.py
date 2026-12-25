"""Per-segment summaries of the batched simulator's per-tick records, as closed-loop segment rows."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from e2e_devkit.common.timestamps import covering_steps, s_to_ns
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.closed_loop.turn_interval import (
    IntervalRow,
    episode_rows,
    min_interval_frames,
)
from e2e_devkit.evaluation.contacts.collisions import ContactKind
from e2e_devkit.geometry.angles import cos_sin_to_yaw, wrap_angle
from e2e_devkit.geometry.polylines import arc_at_projection, arc_lengths
from e2e_devkit.sim.batched.metrics import NEAR_MISS_M

CLEAR_S = 0.3
STRONG_BRAKE_MPS2 = -2.5
STRONG_BRAKE_WINDOW_S = 0.5
GT_ACCEL_REACH_S = 0.2
GT_DIFF_BIN = 0.05
GT_DIFF_CAP = 20.0


def event_onsets(flags: torch.Tensor, dt: float) -> torch.Tensor:
    """The ticks `(B, K)`, ``dt`` seconds apart, where an event starts.

    A flagged tick starts an event after unflagged ticks that last at least ``CLEAR_S``, or after
    the start, so shorter gaps continue the event.
    """
    clear_ticks = covering_steps(s_to_ns(CLEAR_S), s_to_ns(dt))
    padded = F.pad(flags.float(), (clear_ticks, 0))
    before = F.max_pool1d(padded[:, None, :-1], clear_ticks, stride=1)[:, 0]
    return flags & (before == 0)


def clearance_block(
    clearance: torch.Tensor,
    live: torch.Tensor,
    dt: float,
    miss_m: float = NEAR_MISS_M,
    touching: bool = False,
) -> dict[str, torch.Tensor]:
    """Summarize signed clearances `(B, K)` over the ``live`` ticks `(B, K)`, ``dt`` seconds apart.

    It counts collision steps and events (clearance below zero, or at most zero when ``touching``:
    the ego box meets a border) and near-miss steps and events (at most ``miss_m``). It also gives
    the minimum, mean and 5th percentile of the finite clearances (infinite without any, and zero
    finite steps).
    """
    finite = live & torch.isfinite(clearance)
    collision = finite & ((clearance <= 0.0) if touching else (clearance < 0.0))
    miss = finite & (clearance <= miss_m)
    values = clearance.masked_fill(~finite, math.nan)
    steps = finite.sum(1)
    has = steps > 0
    return {
        "miss_thresh_m": torch.full_like(steps, miss_m, dtype=clearance.dtype),
        "collision_steps": collision.sum(1),
        "collision_count": event_onsets(collision, dt).sum(1),
        "miss_steps": miss.sum(1),
        "miss_count": event_onsets(miss, dt).sum(1),
        "clearance_min_m": torch.where(has, values.nan_to_num(math.inf).amin(1), math.inf),
        "clearance_mean_m": torch.where(has, values.nanmean(1), math.inf),
        "clearance_p5_m": torch.where(has, values.nanquantile(0.05, dim=1), math.inf),
        "clearance_finite_steps": steps,
    }


def road_border_block(
    border: torch.Tensor,
    live: torch.Tensor,
    dt: float,
    miss_m: float = NEAR_MISS_M,
) -> dict[str, torch.Tensor]:
    """Summarize signed ego-to-border distances `(B, K)` like agent clearances.

    Touching a border (distance at most zero) is hitting it.
    """
    return clearance_block(border, live, dt, miss_m, touching=True)


def red_light_block(
    violation: torch.Tensor, live: torch.Tensor, dt: float
) -> dict[str, torch.Tensor]:
    """Count the live ticks `(B, K)` with a red-light violation and the events they start."""
    flagged = violation & live
    return {"steps": flagged.sum(1), "count": event_onsets(flagged, dt).sum(1)}


def executed_acceleration(
    speed: torch.Tensor,
    final_speed: torch.Tensor,
    ticks: torch.Tensor,
    teleported: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Each tick's executed acceleration `(B, K)`: the speed change to the next tick over ``dt``.

    On an episode's last of ``ticks`` `(B,)` the change is to the final speed ``final_speed``
    `(B,)`. It is NaN across a teleport and after the episode.
    """
    following = F.pad(speed[:, 1:], (0, 1), value=math.nan)
    last = (ticks - 1).clamp_min(0)[:, None]
    following = following.scatter(1, last, final_speed[:, None].to(speed.dtype))
    acceleration = (following - speed) / dt
    after = torch.arange(speed.shape[1], device=speed.device)[None] >= ticks[:, None]
    return acceleration.masked_fill(teleported | after, math.nan)


def strong_brake_steps(
    acceleration: torch.Tensor,
    live: torch.Tensor,
    dt: float,
    threshold_mps2: float = STRONG_BRAKE_MPS2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The live strong-brake ticks `(B, K)` of executed accelerations `(B, K)`, and their averages.

    A tick is strong braking when its acceleration averaged with the following ones over
    ``STRONG_BRAKE_WINDOW_S``, rounded up to whole ticks of ``dt`` (NaN when one of them is), is at
    or below ``threshold_mps2``. The second value is those averages.
    """
    window_ticks = covering_steps(s_to_ns(STRONG_BRAKE_WINDOW_S), s_to_ns(dt))
    padded = F.pad(acceleration[:, None], (0, window_ticks - 1), value=math.nan)
    averaged = F.avg_pool1d(padded, window_ticks, stride=1)[:, 0]
    return live & torch.isfinite(averaged) & (averaged <= threshold_mps2), averaged


def strong_brake_block(
    acceleration: torch.Tensor,
    live: torch.Tensor,
    dt: float,
    threshold_mps2: float = STRONG_BRAKE_MPS2,
) -> dict[str, torch.Tensor]:
    """Summarize executed accelerations `(B, K)` over the live ticks.

    It gives strong-brake steps (``strong_brake_steps``), the events they start and the strongest of
    them (infinite without any).
    """
    braking, acceleration = strong_brake_steps(acceleration, live, dt, threshold_mps2)
    return {
        "thresh_mps2": torch.full_like(acceleration[:, 0], threshold_mps2),
        "steps": braking.sum(1),
        "count": event_onsets(braking, dt).sum(1),
        "strongest_mps2": acceleration.masked_fill(~braking, math.inf).amin(1),
    }


def turn_indicator_block(
    recorded: torch.Tensor,
    predicted: torch.Tensor,
    scored: torch.Tensor,
    teleported: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Score the turn indicators in force on the ``scored`` ticks `(B, K)` against the recording.

    The indicator in force is the held one between re-plans. A tick whose recorded indicator changed
    since the previous scored tick is a transition, correct when already predicted. Any other tick
    is a false positive when the prediction changed. The first tick and the tick after a teleport
    reset both references to the recorded indicator.
    """
    ticks = torch.arange(recorded.shape[1], device=recorded.device).expand_as(recorded)
    seed = F.pad(teleported[:, :-1], (1, 0), value=True)
    last_seed = torch.where(seed, ticks, -1).cummax(1).values
    last_scored = F.pad(torch.where(scored, ticks, -1)[:, :-1], (1, 0), value=-1).cummax(1).values
    from_seed = last_seed > last_scored
    reference = torch.where(from_seed, last_seed, last_scored)
    previous_recorded = recorded.gather(1, reference)
    previous_predicted = torch.where(from_seed, previous_recorded, predicted.gather(1, reference))
    transition = scored & (recorded != previous_recorded)
    steady = scored & ~transition
    return {
        "transition_correct": (transition & (predicted == recorded)).sum(1),
        "transition_total": transition.sum(1),
        "fp_count": (steady & (predicted != previous_predicted)).sum(1),
        "fp_total": steady.sum(1),
    }


def turn_interval_rows(results: dict[str, torch.Tensor], dt: float) -> list[list[IntervalRow]]:
    """Per episode, the interval rows of its live ticks' turn indicators.

    They are scored against the recorded indicator of every frame, cut at the episode's teleports
    and smoothed over ``MIN_INTERVAL_S``, with ``dt`` seconds per tick.
    """
    host = {
        key: results[key].cpu().numpy()
        for key in (
            "ticks",
            "frame_counts",
            "frame_interval_s",
            "route_turns",
            "frame",
            "turn",
            "teleported",
        )
    }
    out = []
    for row in range(len(host["ticks"])):
        ticks, frames = int(host["ticks"][row]), int(host["frame_counts"][row])
        out.append(
            episode_rows(
                host["frame"][row, :ticks],
                host["turn"][row, :ticks],
                host["teleported"][row, :ticks],
                host["route_turns"][row, :frames],
                min_interval_frames(s_to_ns(float(host["frame_interval_s"][row]))),
                dt,
            )
        )
    return out


def recorded_accelerations(speeds: np.ndarray, dt: float) -> np.ndarray:
    """The recorded acceleration `(F,)` of each frame.

    It is the gradient over frames ``dt`` apart of the recorded speeds `(F,)`, each averaged over
    the frames within ``GT_ACCEL_REACH_S`` of it (edges repeated).
    """
    if len(speeds) < 2:
        return np.zeros(len(speeds))
    reach = s_to_ns(GT_ACCEL_REACH_S) // s_to_ns(dt)
    padded = np.pad(speeds.astype(np.float64), (reach, reach), mode="edge")
    smooth = np.convolve(padded, np.ones(2 * reach + 1) / (2 * reach + 1), mode="valid")
    return np.gradient(smooth, np.arange(len(speeds), dtype=np.float64) * dt)


def sparse_histogram(values: np.ndarray) -> dict[str, int]:
    """Counts of the positive ``values`` in ``GT_DIFF_BIN`` bins up to ``GT_DIFF_CAP``, keyed by bin."""
    positive = np.clip(values[values > 0.0], 0.0, GT_DIFF_CAP - GT_DIFF_BIN)
    bins, counts = np.unique((positive / GT_DIFF_BIN).astype(np.int64), return_counts=True)
    return {str(int(b)): int(c) for b, c in zip(bins, counts, strict=True)}


def gt_speed_block(
    speed_diff: np.ndarray, accel_diff: np.ndarray, recorded_accel: np.ndarray
) -> dict:
    """Summarize the live minus recorded speeds and accelerations `(K,)` over the ticks with both.

    It gives the positive parts of slowing and speeding against the recording, and of the live
    acceleration's magnitude over (``harsh_*``) or under (``gentle_*``) the recorded one, whatever
    either's sign, per live acceleration sign (``*_accel`` speeding up, ``*_brake`` slowing down).
    """
    measured = np.isfinite(speed_diff) & np.isfinite(accel_diff)
    dv, da = speed_diff[measured].astype(np.float64), accel_diff[measured].astype(np.float64)
    recorded = recorded_accel.astype(np.float64)[measured]
    live = recorded + da
    harsher = np.abs(live) - np.abs(recorded)
    speeding_up = live >= 0.0
    block: dict = {"n": int(measured.sum())}
    for name, values in (
        ("slow", -dv),
        ("fast", dv),
        ("harsh_accel", np.where(speeding_up, harsher, 0.0)),
        ("harsh_brake", np.where(speeding_up, 0.0, harsher)),
        ("gentle_accel", np.where(speeding_up, -harsher, 0.0)),
        ("gentle_brake", np.where(speeding_up, 0.0, -harsher)),
    ):
        positive = np.maximum(values, 0.0)
        block[f"{name}_sum"] = float(positive.sum())
        block[f"{name}_max"] = float(positive.max()) if positive.size else 0.0
        block[f"{name}_hist"] = sparse_histogram(positive)
    return block


def gt_speed_ticks(
    results: dict[str, torch.Tensor], dt: float
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per episode, each tick's live minus recorded speed and acceleration, and the recorded one.

    The live values are those since the previous tick (``dt`` apart; zero acceleration on the first
    tick and after a teleport). The recorded ones are those of the nearest recorded segment (over
    the recording's frame interval). Each array is `(K,)`, NaN without a nearest segment.
    """
    host = {
        key: results[key].cpu().numpy()
        for key in (
            "ticks",
            "frame_counts",
            "frame_interval_s",
            "route_speeds",
            "speed",
            "teleported",
            "deviation_frame",
        )
    }
    out = []
    for row in range(len(host["ticks"])):
        ticks, frames = int(host["ticks"][row]), int(host["frame_counts"][row])
        speeds = host["route_speeds"][row, :frames]
        accels = recorded_accelerations(speeds, float(host["frame_interval_s"][row]))
        nearest = host["deviation_frame"][row, :ticks]
        found = nearest >= 0
        segment = np.where(found, nearest, 0)
        speed = host["speed"][row, :ticks].astype(np.float64)
        accel = np.zeros(ticks)
        if ticks > 1:
            accel[1:] = np.where(host["teleported"][row, : ticks - 1], 0.0, np.diff(speed) / dt)
        recorded_accel = np.where(found, accels[segment], np.nan).astype(np.float32)
        speed_diff = np.where(found, speed - speeds[segment], np.nan).astype(np.float32)
        accel_diff = np.where(found, accel - accels[segment], np.nan).astype(np.float32)
        out.append((speed_diff, accel_diff, recorded_accel))
    return out


def route_completion(
    pose: torch.Tensor,
    nearest: torch.Tensor,
    live: torch.Tensor,
    route_poses: torch.Tensor,
    frame_counts: torch.Tensor,
) -> torch.Tensor:
    """The furthest fraction `(B,)` of each recorded path that a live tick reaches, in 0 to 1.

    ``route_poses`` `(B, F, 4)` holds the recorded paths of ``frame_counts`` `(B,)` frames. A live
    tick's pose `(B, K, 4)` projects to its nearest recorded segment, given by its first frame
    ``nearest`` `(B, K)` (-1 without one). The result is the furthest arc length so projected over
    the path's length; zero without a projected tick or a path.
    """
    arc = arc_lengths(route_poses[..., :2])
    total = arc.gather(1, (frame_counts - 1).clamp_min(0)[:, None])[:, 0]
    first = nearest.clamp(0, route_poses.shape[1] - 2)
    projected = arc_at_projection(pose[..., :2], route_poses, first)
    furthest = projected.masked_fill(~(live & (nearest >= 0)), 0.0).amax(1)
    return torch.where(total > 0, furthest / total.clamp_min(1e-9), 0.0).clamp(0.0, 1.0)


def driven_distance(
    pose: torch.Tensor, live: torch.Tensor, teleported: torch.Tensor
) -> torch.Tensor:
    """The arc length `(B,)` each ego drove over the poses it is judged at.

    It sums the steps from each live tick's pose `(B, K, 4)` to the next live tick's, without the
    steps across a teleport `(B, K)`. The step after the last live tick ends on a pose no tick
    records or judges, so it is not counted.
    """
    step = torch.linalg.vector_norm(pose[:, 1:, :2] - pose[:, :-1, :2], dim=-1)
    judged = live[:, :-1] & live[:, 1:] & ~teleported[:, :-1]
    return step.masked_fill(~judged, 0.0).sum(1)


def segment_rows(
    results: dict[str, torch.Tensor],
    terminations: tuple[str, ...],
    dt: float,
) -> list[dict]:
    """Build one closed-loop segment row per episode from the simulator's results.

    The results come with the ``Clearances`` observer attached and ``judging.judge_rollout``'s
    verdicts merged in. The rows have the blocks of the closed-loop evaluation's segment rows;
    ``terminations`` names the termination codes.
    """
    live = results["active"]
    clearance = results["clearance_m"]
    measured, ticks = results["deviation_measured"], results["deviation_ticks"]
    blocks = {
        "object": {
            key: value
            for key, value in clearance_block(clearance, live, dt).items()
            if not key.startswith("collision")
        },
        "contact": {
            "count": (results["contact"] & live).sum(1),
            "at_fault_count": (results["at_fault"] & live).sum(1),
            **{
                f"{kind.name.lower()}_count": ((results["contact_kind"] == kind) & live).sum(1)
                for kind in ContactKind
                if kind != ContactKind.NONE
            },
            "ttc_violation": results["ttc_violation"].long(),
        },
        "road_border": road_border_block(results["border_m"], live, dt),
        "red_light_violation": red_light_block(results["red_light_violation"], live, dt),
        "strong_brake": strong_brake_block(
            executed_acceleration(
                results["speed"],
                results["final_speed"],
                results["ticks"],
                results["teleported"],
                dt,
            ),
            live,
            dt,
        ),
        "turn_indicator": turn_indicator_block(
            results["recorded_turn"],
            results["turn"],
            live,
            results["teleported"],
        ),
        "reproducer": {
            "expand_count": results["expands"],
            "snap_count": results["teleports"],
            "normal_steps": results["normal_steps"],
            "repeat_steps": results["repeat_steps"],
        },
    }
    flat = {
        "n_steps_run": results["ticks"],
        "route_completion": route_completion(
            results["pose"],
            results["deviation_frame"],
            live,
            results["route_poses"],
            results["frame_counts"],
        ),
        "progress_m": driven_distance(results["pose"], live, results["teleported"]),
        "mean_gt_deviation_m": torch.where(
            measured > 0, results["deviation_sum"] / measured.clamp_min(1), math.inf
        ),
        "gt_deviation_unmeasured_rate": torch.where(
            ticks > 0, 1.0 - measured / ticks.clamp_min(1), 0.0
        ),
    }
    host = {key: value.tolist() for key, value in flat.items()}
    host_blocks = {
        name: {key: value.tolist() for key, value in block.items()}
        for name, block in blocks.items()
    }
    codes = results["termination"].tolist()
    gt_speed = [gt_speed_block(*ticks) for ticks in gt_speed_ticks(results, dt)]
    intervals = turn_interval_rows(results, dt)
    return [
        {
            **{key: values[row] for key, values in host.items()},
            "terminated": terminations[codes[row]],
            **{
                name: {key: values[row] for key, values in block.items()}
                for name, block in host_blocks.items()
            },
            "gt_speed": gt_speed[row],
            "turn_indicator": {
                **{key: values[row] for key, values in host_blocks["turn_indicator"].items()},
                "intervals": intervals[row],
            },
        }
        for row in range(len(codes))
    ]


COMFORT_STUCK_S = 2.0
COMFORT_STUCK_M = 1.0


def comfort_block(
    results: dict[str, torch.Tensor], dt: float, standstill_mps: float = STANDSTILL_MPS
) -> dict[str, torch.Tensor]:
    """Per episode `(B,)`: the top speed, acceleration and yaw rate, and whether it ended stuck.

    It gives the top speed, the mean and top absolute executed acceleration (across a teleport
    excluded), the top absolute yaw rate, and whether the episode ended stuck (it moved at most
    ``COMFORT_STUCK_M`` at at most ``standstill_mps`` over its last ``COMFORT_STUCK_S``). It covers
    every executed step, the last one to the final pose included: the executed motion is known
    there, though no tick judges that pose.
    """
    ticks = results["ticks"]
    steps = results["pose"].shape[1] + 1
    index = torch.arange(steps, device=ticks.device)[None]
    valid = index <= ticks[:, None]
    pose = torch.cat((results["pose"], results["final_pose"][:, None]), 1)
    speed = torch.cat((results["speed"], results["final_speed"][:, None]), 1)
    # The final record is the pose after the last tick; ticks past the episode repeat nothing.
    pose = torch.where(valid[..., None], pose, pose[:, :1])
    top = speed.masked_fill(~valid, -math.inf).amax(1)
    acceleration = executed_acceleration(
        results["speed"], results["final_speed"], ticks, results["teleported"], dt
    ).abs()
    known = torch.isfinite(acceleration)
    heading = cos_sin_to_yaw(pose[..., 2:4])
    turn = wrap_angle(heading[:, 1:] - heading[:, :-1])
    rate = (turn / dt).abs().masked_fill(~valid[:, 1:] | results["teleported"], 0.0)
    window = math.ceil(COMFORT_STUCK_S / dt)
    recent = valid & (index >= (ticks - window).clamp_min(0)[:, None])
    moved = torch.linalg.vector_norm(pose[:, 1:, :2] - pose[:, :-1, :2], dim=-1)
    distance = moved.masked_fill(~(recent[:, :-1] & recent[:, 1:]), 0.0).sum(1)
    slow = speed.masked_fill(~recent, -math.inf).amax(1) <= standstill_mps
    return {
        "max_speed_mps": top,
        "mean_abs_acceleration_mps2": torch.where(known, acceleration, 0.0).sum(1)
        / known.sum(1).clamp_min(1),
        "max_abs_acceleration_mps2": torch.where(known, acceleration, 0.0).amax(1),
        "max_abs_yaw_rate_radps": rate.amax(1),
        "stuck": ((distance <= COMFORT_STUCK_M) & slow).long(),
    }
