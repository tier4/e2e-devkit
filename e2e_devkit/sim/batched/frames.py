"""Choice of the recorded frame to replay for each simulated ego.

Frames are chosen by the ego's pose (`PoseKeyedFrameSelector`, after Autoware's perception
reproducer) or by the simulation clock (`TimeKeyedFrameSelector`, after its perception replayer).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from e2e_devkit.common.timestamps import GRID_TOLERANCE_S
from e2e_devkit.geometry.angles import turn


@dataclass(frozen=True)
class FrameSelectorConfig:
    """Search radius, cool-down, speed-gap guard and heading gate of the frame selector, and the recording's frame interval.

    A frame is taken from the queue at most once per `frame_interval_s`, so a recording sampled more
    sparsely than the simulator ticks replays in real time (0 takes one per tick).
    """

    search_radius_m: float = 1.5
    cool_down_s: float = 80.0
    speed_gap_ratio: float = 2.0
    speed_gap_min_mps: float = 3.0
    heading_gate_rad: float = math.pi / 4.0
    frame_interval_s: float = 0.0


class PoseKeyedFrameSelector:
    """Per episode, a queue of recorded frames near the ego, never rewinding, holding the frame while the ego lags far behind a fast recording."""

    def __init__(
        self,
        route_poses: torch.Tensor,
        route_speeds: torch.Tensor,
        frame_counts: torch.Tensor,
        config: FrameSelectorConfig,
    ) -> None:
        """Start every episode `(B, F, 3)` / `(B, F)` at its first recorded frame; frames from each episode's count `(B,)` on are padding and never served."""
        self.route_poses = route_poses
        self.route_speeds = route_speeds
        self.config = config
        size, frames = route_speeds.shape
        device = route_speeds.device
        self.index = torch.arange(frames, device=device)[None]
        self.recorded = self.index < frame_counts[:, None]
        self.queue = torch.zeros(size, frames, dtype=torch.bool, device=device)
        self.served_at = torch.full(
            (size, frames), -math.inf, dtype=route_poses.dtype, device=device
        )
        self.queue_xy = torch.full((size, 2), math.inf, dtype=route_poses.dtype, device=device)
        self.last = torch.zeros(size, dtype=torch.long, device=device)
        self.reached = torch.zeros(size, dtype=torch.long, device=device)
        self.radius = torch.full(
            (size,), config.search_radius_m, dtype=route_poses.dtype, device=device
        )
        self.repeated = torch.zeros(size, dtype=torch.bool, device=device)
        self.taken = torch.zeros(size, dtype=torch.bool, device=device)
        self.taken_at = torch.full((size,), -math.inf, dtype=route_poses.dtype, device=device)

    def scale_radius(self, rows: torch.Tensor, multiplier: float) -> None:
        """Set the search radius of the episodes flagged in `rows` `(B,)` to `multiplier` times the configured one, dropping their queues where it changes."""
        radius = torch.where(rows, self.config.search_radius_m * multiplier, self.radius)
        changed = radius != self.radius
        self.queue = self.queue & ~changed[:, None]
        self.queue_xy = torch.where(changed[:, None], math.inf, self.queue_xy)
        self.radius = radius

    def restart(self, rows: torch.Tensor, index: torch.Tensor) -> None:
        """Restart the episodes flagged in `rows` `(B,)` at frame `index` `(B,)` with an empty queue, no cool-downs and the configured radius."""
        self.queue = self.queue & ~rows[:, None]
        self.served_at = torch.where(rows[:, None], -math.inf, self.served_at)
        self.queue_xy = torch.where(rows[:, None], math.inf, self.queue_xy)
        self.last = torch.where(rows, index, self.last)
        self.reached = torch.where(rows, index, self.reached)
        self.radius = torch.where(rows, self.config.search_radius_m, self.radius)
        self.repeated = self.repeated & ~rows
        self.taken = self.taken & ~rows
        self.taken_at = torch.where(rows, -math.inf, self.taken_at)

    def step(
        self, pose: torch.Tensor, speed: torch.Tensor, time_s: torch.Tensor, active: torch.Tensor
    ) -> torch.Tensor:
        """Return the frame `(B,)` to replay for egos at `pose` `(B, 4)` `[x, y, cos, sin]` moving at `speed` `(B,)` at `time_s` `(B,)`.

        Only `active` rows change state. A row repeats when it could take a frame but takes nothing
        from its queue, as in the perception reproducer, so a frame taken from the queue again after
        its cool-down counts as new; a row waiting out the frame interval does not repeat. `taken`
        flags the rows that took a frame from their queue this tick.
        """
        radius = self.radius
        distance = torch.linalg.vector_norm(
            self.route_poses[..., :2] - pose[:, None, :2], dim=-1
        ).masked_fill(~self.recorded, math.inf)
        rebuild = active & (
            (torch.linalg.vector_norm(pose[:, :2] - self.queue_xy, dim=-1) > radius)
            | ~self.queue.any(-1)
        )
        near = distance <= radius[:, None]
        fallback = torch.maximum(distance.argmin(-1), self.reached)
        near = torch.where(near.any(-1, keepdim=True), near, self.index == fallback[:, None])
        cooling = (time_s[:, None] - self.served_at) <= self.config.cool_down_s
        facing = (
            turn(pose[:, None, 2:4], self.route_poses[..., 2:4]).abs()
            <= self.config.heading_gate_rad
        )
        rebuilt = near & (self.index >= self.reached[:, None]) & ~cooling & facing
        self.queue = torch.where(rebuild[:, None], rebuilt, self.queue)
        self.queue_xy = torch.where(rebuild[:, None], pose[:, :2], self.queue_xy)

        has_front = self.queue.any(-1)
        front = (
            torch.where(self.queue, self.index, self.index.shape[-1])
            .amin(-1)
            .clamp(max=self.index.shape[-1] - 1)
        )
        front_speed = self.route_speeds.gather(1, front[:, None])[:, 0]
        front_gap = distance.gather(1, front[:, None])[:, 0]
        lagging = (
            (front_speed > speed * self.config.speed_gap_ratio)
            & (front_speed > self.config.speed_gap_min_mps)
            & (front_gap > radius)
        )
        ready = time_s - self.taken_at >= self.config.frame_interval_s - GRID_TOLERANCE_S
        advance = active & has_front & ~lagging & ready
        chosen = torch.where(advance, front, self.last)
        popped = advance[:, None] & (self.index == front[:, None])
        self.queue = self.queue & ~popped
        self.served_at = torch.where(popped, time_s[:, None], self.served_at)
        self.taken_at = torch.where(advance, time_s, self.taken_at)
        self.last = chosen
        self.reached = torch.where(active, torch.maximum(self.reached, chosen), self.reached)
        self.repeated = torch.where(active, ready & ~advance, self.repeated)
        self.taken = torch.where(active, advance, self.taken)
        return chosen


class TimeKeyedFrameSelector:
    """Per episode, the recorded frame of the simulation time whatever the ego's pose, after Autoware's perception replayer.

    The whole recorded scene, agents and traffic lights included, plays on the clock and only the
    ego is simulated. Past the recording's end its last frame stays.
    """

    def __init__(
        self, frame_times_s: torch.Tensor, frame_counts: torch.Tensor, tick_s: float
    ) -> None:
        """Serve each episode the last frame due by the simulation time, from its increasing frame times `(B, F)` in seconds since its first frame.

        Frames from each episode's count `(B,)` on are padding and never served. A frame is due from
        the tick of `tick_s` seconds nearest its time, since recorded times jitter around their
        sampling grid: a frame stamped a few microseconds after a tick is that tick's frame, not the
        next one's.
        """
        frames = frame_times_s.shape[-1]
        recorded = torch.arange(frames, device=frame_counts.device)[None] < frame_counts[:, None]
        # Double precision keeps the frame search exact over long recordings.
        frame_times_s = frame_times_s.to(torch.float64)
        if not bool(frame_times_s.isfinite()[recorded].all()):
            raise ValueError("recorded frame times must be finite")
        steps = recorded[:, 1:] & recorded[:, :-1]
        if bool((frame_times_s.diff(dim=-1) <= 0)[steps].any()):
            raise ValueError("recorded frame times must increase")
        # Padding sorts after every recorded time, so it is never the last frame recorded by then.
        self.frame_times_s = frame_times_s.masked_fill(~recorded, math.inf).contiguous()
        self.half_tick_s = tick_s / 2
        self.last_frame = frame_counts - 1
        self.last = torch.zeros_like(frame_counts)
        self.reached = torch.zeros_like(frame_counts)
        self.started = torch.zeros_like(frame_counts, dtype=torch.bool)
        self.repeated = torch.zeros_like(self.started)
        self.taken = torch.zeros_like(self.started)

    def step(
        self, pose: torch.Tensor, speed: torch.Tensor, time_s: torch.Tensor, active: torch.Tensor
    ) -> torch.Tensor:
        """Return the frame `(B,)` last due by `time_s` `(B,)`, ignoring `pose` and `speed`.

        Only `active` rows change state. A row takes a frame when the clock reaches a new one and
        repeats only once the recording has ended, as the replayer then has nothing new to publish; a
        row between two frames of a sparse recording does not repeat.
        """
        now = (time_s.to(torch.float64) + self.half_tick_s)[:, None]
        frame = torch.searchsorted(self.frame_times_s, now, right=True)[:, 0] - 1
        frame = torch.minimum(frame.clamp(min=0), self.last_frame)
        taken = active & (~self.started | (frame != self.last))
        chosen = torch.where(active, frame, self.last)
        self.repeated = torch.where(active, ~taken & (frame == self.last_frame), self.repeated)
        self.taken = torch.where(active, taken, self.taken)
        self.started = self.started | active
        self.last = chosen
        self.reached = torch.where(active, torch.maximum(self.reached, chosen), self.reached)
        return chosen
