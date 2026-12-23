"""The simulator's ground match, the recorded frame whose height the ego drives at, on a route that passes the same place twice."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from e2e_devkit.geometry.polylines import arc_lengths
from e2e_devkit.geometry.transforms import pose_to_local
from e2e_devkit.sim.batched.executors import PlacedTrackingExecutor
from e2e_devkit.sim.batched.plans import published_plans
from e2e_devkit.sim.batched.poses import recorded_ground_match, recorded_path_deviation
from e2e_devkit.sim.batched.simulator import (
    GROUND_REACH_MPS,
    PERCEPTION,
    BatchedReplaySimulator,
)
from e2e_devkit.sim.batched.storage import FrameStore
from tests.fixtures.closed_loop import (
    SLOT_GROUPS,
    route_poses,
    sim_episodes,
    sim_forward_plans,
    sim_frames,
)

CLOCK = replace(PERCEPTION["replayer"], replan_steps=1, goal_reach_m=0.0, diverge_m=None)
PASS_M, SECOND_PASS_Y = 20.0, 0.3
REACH_M = GROUND_REACH_MPS * CLOCK.dt


def _arc(center, radius, start, end, count):
    angles = np.linspace(start, end, count, endpoint=False)
    x, y = center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)
    return np.stack((x, y, angles + math.pi / 2), -1)


def _loop(stop_frames: int = 0) -> tuple[np.ndarray, int]:
    """A route `(F, 3)` `[x, y, yaw]` 0.5 m a frame along +x, standing `stop_frames` frames halfway, round a loop and along +x again over the same 20 m 0.3 m to the left (a ramp that passes its own start on another level), and the first frame of the second pass."""
    line = np.arange(0.0, PASS_M, 0.5)
    first = np.stack((line, np.zeros_like(line), np.zeros_like(line)), -1)
    first = np.concatenate((first[:20], np.repeat(first[20:21], stop_frames, 0), first[20:]))
    up = _arc((PASS_M, 10.0), 10.0, -math.pi / 2, math.pi / 2, 63)
    back = np.stack((PASS_M - line, np.full_like(line, 20.0), np.full_like(line, math.pi)), -1)
    radius = (20.0 - SECOND_PASS_Y) / 2
    down = _arc((0.0, SECOND_PASS_Y + radius), radius, math.pi / 2, 3 * math.pi / 2, 62)
    second = np.stack((line, np.full_like(line, SECOND_PASS_Y), np.zeros_like(line)), -1)
    route = np.concatenate((first, up, back, down, second))
    return route, len(route) - len(second)


def _sim(route: np.ndarray, start_lateral_m: float = 0.0) -> BatchedReplaySimulator:
    frames = {key: torch.as_tensor(value)[None] for key, value in sim_frames(route).items()}
    return BatchedReplaySimulator(
        sim_episodes(FrameStore(frames, slot_groups=SLOT_GROUPS), route, len(route), max_steps=800),
        PlacedTrackingExecutor(),
        CLOCK,
        start_lateral_m=torch.tensor([start_lateral_m], dtype=torch.float64),
    )


def _follow(route: np.ndarray, lateral_m: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll out an ego that follows the recording frame by frame `lateral_m` to its left, and return its ground match frame `(K,)` and position `(K, 2)` each tick."""
    poses = route_poses(np.concatenate((route, np.repeat(route[-1:], 81, 0))))
    poses[:, :2] += lateral_m * torch.stack((-poses[:, 3], poses[:, 2]), -1)
    sim, ticks = _sim(route, lateral_m), 0
    step = sim.reset()
    matched, positions = [sim.ground_frame[0].clone()], [sim.pose[0, :2].clone()]
    while bool(step.active.any()) and ticks < len(route) - 1:
        ahead = pose_to_local(poses[ticks + 1 : ticks + 81], sim.pose[0])
        step = sim.step(published_plans(ahead[None].float(), 0.1), None)
        matched.append(sim.ground_frame[0].clone())
        positions.append(sim.pose[0, :2].clone())
        ticks += 1
    return torch.stack(matched), torch.stack(positions)


def test_an_ego_driving_the_route_matches_each_pass_where_it_is() -> None:
    """An ego following the recording round the loop matches first-pass frames on the first pass and second-pass frames on the second, though both pass the same place."""
    route, second = _loop()
    matched, _ = _follow(route)
    assert bool((matched[:39] < 40).all())
    assert bool((matched[second + 1 :] >= second).all())


def test_an_ego_leaving_a_long_recorded_stop_beside_its_recording_keeps_its_match() -> None:
    """The recording stands 40 s halfway along its first pass, where every stopped frame is equally near an ego 0.5 m beside it; the ego's match follows it off the stop and round the loop to the second pass."""
    route, second = _loop(stop_frames=400)
    matched, ego = _follow(route, lateral_m=0.5)
    recorded = route_poses(route)[matched, :2]
    assert float(torch.linalg.vector_norm(ego - recorded, dim=-1).max()) < 1.0
    assert bool((matched[-30:] >= second).all())


def test_an_ego_stalled_on_the_first_pass_keeps_its_match_beyond_a_minute() -> None:
    """An ego standing 0.2 m left of the first pass for 65 s keeps its first-pass match, while the frames served on the clock move past the second pass, which is nearer to it."""
    route, second = _loop()
    sim = _sim(route, start_lateral_m=0.2)
    step = sim.reset()
    matched = [int(sim.ground_frame[0])]
    for _ in range(650):
        rows = torch.nonzero(step.replan).flatten()
        step = sim.step(sim_forward_plans(rows, 0.0) if len(rows) else None, None)
        matched.append(int(sim.ground_frame[0]))
    out = sim.results()
    assert int(out["reached_so_far"][0, -1]) >= len(route) - 1
    assert max(matched) <= 1
    assert bool((out["deviation_frame"][0] >= second - 1).any())


def test_an_ego_turned_round_on_its_route_keeps_its_match() -> None:
    """An ego standing on the first pass facing back along it keeps its ground match there, where the heading-matched path search finds only the loop's return leg 20 m away: a spin or a U-turn is scored at its own ground."""
    route, _ = _loop()
    poses = route_poses(route)[None]
    turned = poses[:, 10].clone()
    turned[:, 2:4] = -turned[:, 2:4]
    counts = torch.tensor([len(route)])
    frame, _ = recorded_ground_match(
        turned, poses, counts, arc_lengths(poses[..., :2]), torch.tensor([10]), REACH_M
    )
    assert int(frame[0]) in (9, 10)
    assert int(recorded_path_deviation(turned, poses, counts, torch.tensor([10]), 150)[1][0]) >= 40
