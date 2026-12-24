"""Rules of the batched replay simulator: padding is never served, plans must match the rows that asked, goals count only once reached along the route, agents replay along their futures, and both frame sources serve the same frames."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from e2e_devkit.geometry.transforms import pose_to_local
from e2e_devkit.sim.batched.executors import Executed, PlacedTrackingExecutor
from e2e_devkit.sim.batched.frames import FrameSelectorConfig, PoseKeyedFrameSelector
from e2e_devkit.sim.batched.metrics import NEAR_MISS_M, Clearances, ObservedTick, ServedAgents
from e2e_devkit.sim.batched.plans import published_plans
from e2e_devkit.sim.batched.poses import recenter, recorded_path_deviation
from e2e_devkit.sim.batched.simulator import (
    DIVERGED,
    GOAL,
    MAX_STEPS,
    RUNNING,
    BatchedReplaySimulator,
    Episode,
    SimulatorConfig,
)
from e2e_devkit.sim.batched.storage import FrameStore
from e2e_devkit.sim.kinematics import steering_angle
from tests.fixtures.borders import no_borders, polyline_borders
from tests.fixtures.closed_loop import (
    SLOT_GROUPS,
    STEPS,
    route_poses,
    sim_episodes,
    sim_forward_plans,
    sim_frames,
    sim_route,
)


def _store(route: np.ndarray) -> FrameStore:
    """Return the frames of `route` in a frame store."""
    frames = {key: torch.as_tensor(value)[None] for key, value in sim_frames(route).items()}
    return FrameStore(frames, slot_groups=SLOT_GROUPS)


def _run(sim: BatchedReplaySimulator, speed: float = 5.0) -> list[int]:
    """Run `sim` with straight plans until every episode ends and return the frame served each tick."""
    step, served = sim.reset(), []
    while bool(step.active.any()):
        served.append(int(sim.index[0]))
        rows = torch.nonzero(step.replan).flatten()
        step = sim.step(sim_forward_plans(rows, speed) if len(rows) else None, None)
    return served


def test_padded_frames_are_never_served() -> None:
    """An ego standing at the origin of zero-padded frames is served recorded frames only."""
    route = sim_route(40, 20)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40), PlacedTrackingExecutor(), SimulatorConfig()
    )
    served = _run(sim, speed=0.0)[:100]
    assert max(served) < 40


def test_rows_that_ask_for_a_plan_must_get_one_each() -> None:
    """Stepping without plans, or with a different number of plans, raises."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40), PlacedTrackingExecutor(), SimulatorConfig()
    )
    sim.reset()
    with pytest.raises(ValueError, match="asked for a plan"):
        sim.step(None, None)
    with pytest.raises(ValueError, match="asked for a plan"):
        sim.step(sim_forward_plans(torch.arange(2)), None)


def test_a_simulator_runs_once() -> None:
    """A second reset raises instead of mixing two rollouts in the observers' records."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40), PlacedTrackingExecutor(), SimulatorConfig()
    )
    sim.reset()
    with pytest.raises(RuntimeError, match="already ran"):
        sim.reset()


def test_recentering_moves_whole_polylines_and_keeps_empty_ones_zero() -> None:
    """Every point of a polyline with data moves, a point at the origin included, and an all-zero polyline stays zero."""
    stop_lines = torch.zeros(1, 2, 2, 2)
    stop_lines[0, 0, 1, 1] = 2.0
    lanes = torch.zeros(1, 2, 2, 6)
    lanes[0, 0, 1, 0] = 2.0
    lanes[0, 0, :, 3] = 1.75
    batch = {"stop_lines": stop_lines, "lanes": lanes}
    recenter(batch, torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]))
    np.testing.assert_allclose(batch["stop_lines"][0, 0].numpy(), [[-1.0, 0.0], [-1.0, 2.0]])
    np.testing.assert_allclose(batch["lanes"][0, 0, :, 0].numpy(), [-1.0, 1.0])
    assert not batch["stop_lines"][0, 1].any()
    assert not batch["lanes"][0, 1].any()


def test_tensors_outside_the_model_input_schema_are_rejected() -> None:
    """Lanes stored as absolute boundary points (8 channels) are refused instead of being misread as boundary offsets."""
    route = sim_route(40, 0)
    frames = sim_frames(route)
    frames["route_lanes"] = np.concatenate(
        (frames["route_lanes"], frames["route_lanes"][..., :2]), -1
    )
    store = FrameStore(
        {key: torch.as_tensor(value)[None] for key, value in frames.items()},
        slot_groups=SLOT_GROUPS,
    )
    sim = BatchedReplaySimulator(
        sim_episodes(store, route, 40), PlacedTrackingExecutor(), SimulatorConfig()
    )
    with pytest.raises(ValueError, match="model-input lanes"):
        sim.reset()


def test_a_declined_plan_keeps_the_current_one_and_asks_again_next_tick() -> None:
    """A row that declines its new plan keeps driving its old one and asks for a plan every tick until it adopts one; a row without a plan cannot decline."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40),
        PlacedTrackingExecutor(),
        SimulatorConfig(replan_steps=4),
    )
    step = sim.reset()
    with pytest.raises(ValueError, match="without a plan"):
        sim.step(sim_forward_plans(torch.arange(1)), None, torch.tensor([False]))
    step = sim.step(sim_forward_plans(torch.arange(1)), None)
    for _ in range(3):
        assert not bool(step.replan[0])
        step = sim.step(None, None)
    asked = []
    for _ in range(3):
        asked.append(bool(step.replan[0]))
        before = sim.pose[0, 0].item()
        step = sim.step(sim_forward_plans(torch.arange(1), speed=1.0), None, torch.tensor([False]))
        assert sim.pose[0, 0].item() - before == pytest.approx(0.5, abs=0.05)
    assert asked == [True, True, True]
    step = sim.step(sim_forward_plans(torch.arange(1), speed=1.0), None)
    assert not bool(step.replan[0])
    assert int(sim.plan_step[0]) == 1


def test_the_path_deviation_of_a_waiting_recording_follows_its_recorded_heading() -> None:
    """A recording standing still facing west: an ego on its pose and heading is on the path, first at the window's first segment, and one facing the other way finds no path segment."""
    route = route_poses(np.tile([0.0, 0.0, math.pi], (6, 1)))[None]
    deviation, frame = recorded_path_deviation(
        route_poses([[0.0, 0.0, math.pi], [0.0, 0.0, 0.0]]),
        route.repeat(2, 1, 1),
        torch.tensor([6, 6]),
        torch.tensor([2, 2]),
        3,
    )
    assert float(deviation[0]) == pytest.approx(0.0)
    assert math.isinf(float(deviation[1]))
    assert frame.tolist() == [0, -1]


def test_a_frame_store_without_slot_groups_serves_dense_frames() -> None:
    """A store of frame-indexed tensors only gathers them."""
    store = FrameStore({"ego_shape": torch.arange(6.0).reshape(2, 3, 1)}, slot_groups={})
    out = store.gather(torch.tensor([0, 1]), torch.tensor([2, 1]))
    np.testing.assert_allclose(out["ego_shape"][:, 0].numpy(), [2.0, 4.0])


def test_a_widened_search_lasts_while_the_ego_stays_stopped() -> None:
    """As in the reproducer, an ego that stands still past `unstick_after` searches with the widened radius on every following tick until it moves, not for one tick only."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40, max_steps=30),
        PlacedTrackingExecutor(),
        SimulatorConfig(unstick_after=5, unstick_radius_mult=3.0, unstick_teleport_after=100),
    )
    nominal = SimulatorConfig().frames.search_radius_m
    step, radii = sim.reset(), []
    while bool(step.active.any()):
        rows = torch.nonzero(step.replan).flatten()
        step = sim.step(sim_forward_plans(rows, speed=0.0) if len(rows) else None, None)
        radii.append(float(sim.selector.radius[0]))
    widened = radii.index(nominal * 3.0)
    assert radii[widened:] == [nominal * 3.0] * (len(radii) - widened)
    assert len(radii) - widened > 10


def test_a_goal_just_behind_the_start_ends_the_episode_only_after_the_lap() -> None:
    """A lap whose goal lies 10 m behind its start runs to the goal instead of ending as passed at once."""
    count = 400
    angle = np.linspace(0.0, 2.0 * math.pi * 0.95, count)
    radius = 30.0
    route = np.stack((radius * np.sin(angle), radius * (1.0 - np.cos(angle)), angle), axis=-1)
    frames = {key: torch.as_tensor(value)[None] for key, value in sim_frames(route).items()}
    for key in ("neighbor_agents_past", "neighbor_agents_future", "agent_shape"):
        frames[key].zero_()
    store = FrameStore(frames, slot_groups=SLOT_GROUPS)
    sim = BatchedReplaySimulator(
        sim_episodes(store, route, count, max_steps=1000),
        PlacedTrackingExecutor(),
        SimulatorConfig(),
    )
    step = sim.reset()
    assert int(sim.termination[0]) == RUNNING
    ticks = 0
    while bool(step.active.any()) and ticks < 2000:
        rows = torch.nonzero(step.replan).flatten()
        plans = torch.zeros(len(rows), 80, 4)
        if len(rows):
            local = route[int(sim.index[0]) :]
            ahead = np.concatenate((local, np.repeat(local[-1:], 81, axis=0)))[1:81]
            plans[0] = pose_to_local(route_poses(ahead), sim.pose[0]).to(plans.dtype)
        step = sim.step(published_plans(plans, 0.1) if len(rows) else None, None)
        ticks += 1
    assert int(sim.termination[0]) == GOAL
    assert int(sim.ticks[0]) > 300


def _car_alongside(route: np.ndarray) -> FrameStore:
    """Return the frames of `route` with the recorded car driving 10 m ahead in the next lane at the ego's recorded speed."""
    frames = sim_frames(route)
    frames["neighbor_agents_past"][..., 0] = 10.0 - 0.5 * np.arange(STEPS - 1, -1, -1)
    frames["neighbor_agents_past"][..., 1] = 3.5
    frames["neighbor_agents_future"][..., 0] = 10.0 + 0.5 * np.arange(1, 9)
    frames["neighbor_agents_future"][..., 1] = 3.5
    frames["neighbor_agents_future"][..., 2] = 1.0
    tensors = {key: torch.as_tensor(value)[None] for key, value in frames.items()}
    return FrameStore(tensors, slot_groups=SLOT_GROUPS)


def _on_clock(episodes: Episode, interval_s: float = 0.1) -> Episode:
    """Return `episodes` with frame times `interval_s` apart, as frames on the clock replay by."""
    frames = episodes.route_poses.shape[1]
    times = (torch.arange(frames, dtype=torch.float64) * interval_s)[None]
    return replace(episodes, frame_times_s=times)


def _waiting_run(sim: BatchedReplaySimulator) -> tuple[list[int], list[float]]:
    """Run `sim` with an ego standing still until every episode ends and return the frame served and the first recorded car's distance ahead each tick."""
    step, served, ahead = sim.reset(), [], []
    while bool(step.active.any()):
        served.append(int(sim.index[0]))
        ahead.append(float(step.scene["neighbor_agents_past"][0, 0, -1, 0]))
        rows = torch.nonzero(step.replan).flatten()
        step = sim.step(sim_forward_plans(rows, speed=0.0) if len(rows) else None, None)
    return served, ahead


def test_frames_on_the_clock_play_on_while_the_ego_waits() -> None:
    """With the ego standing still, frames on the clock serve one recorded frame per tick, the recorded car with them, and hold the last frame once the recording has ended."""
    route = sim_route(12, 0)
    sim = BatchedReplaySimulator(
        _on_clock(sim_episodes(_car_alongside(route), route, 12, max_steps=16)),
        PlacedTrackingExecutor(),
        SimulatorConfig(
            frames_on_clock=True,
        ),
    )
    served, ahead = _waiting_run(sim)
    frames = np.minimum(np.arange(16), 11)
    assert served == frames.tolist()
    np.testing.assert_allclose(ahead, 10.0 + 0.5 * frames, atol=1e-4)
    repeated = sim.results()["repeated"][0].tolist()
    assert repeated == [False] * 12 + [True] * 4


def test_frames_on_the_clock_end_at_the_goal_only_once_the_goal_frame_is_served() -> None:
    """A stopped recording starts within reach of its goal: frames on the clock play it to the goal frame before the route ends as `goal`, where pose-keyed frames end it at reset."""
    route = np.zeros((12, 3))
    episodes = _on_clock(sim_episodes(_car_alongside(route), route, 12, max_steps=30))
    config = SimulatorConfig()
    on_clock = BatchedReplaySimulator(
        episodes, PlacedTrackingExecutor(), replace(config, frames_on_clock=True)
    )
    served, _ = _waiting_run(on_clock)
    assert served == list(range(12))
    assert int(on_clock.termination[0]) == GOAL
    by_pose = BatchedReplaySimulator(episodes, PlacedTrackingExecutor(), config)
    assert _waiting_run(by_pose)[0] == []
    assert int(by_pose.termination[0]) == GOAL


def test_frames_on_the_clock_keep_the_recording_cadence() -> None:
    """A recording 0.5 s per frame under a 0.1 s tick serves each frame for five ticks, which are not repeats."""
    route = np.zeros((4, 3))
    route[:, 0] = np.arange(4) * 2.5
    sim = BatchedReplaySimulator(
        _on_clock(sim_episodes(_car_alongside(route), route, 4, max_steps=22), 0.5),
        PlacedTrackingExecutor(),
        SimulatorConfig(
            frames_on_clock=True,
            frames=FrameSelectorConfig(frame_interval_s=0.5),
        ),
    )
    served, _ = _waiting_run(sim)
    assert served == np.minimum(np.arange(22) // 5, 3).tolist()
    repeated = sim.results()["repeated"][0].tolist()
    assert repeated == [False] * 16 + [True] * 6


def test_frames_on_the_clock_follow_the_recorded_frame_times() -> None:
    """Frames on the clock are served by their recorded times, so a recording that skips 0.3 s holds the frame before the gap until the clock reaches the one after it."""
    route = np.zeros((6, 3))
    route[:, 0] = np.arange(6) * 5.0
    times = torch.tensor([[0.0, 0.1, 0.2, 0.5, 0.6, 0.7]], dtype=torch.float64)
    sim = BatchedReplaySimulator(
        replace(sim_episodes(_store(route), route, 6, max_steps=9), frame_times_s=times),
        PlacedTrackingExecutor(),
        SimulatorConfig(
            frames_on_clock=True,
        ),
    )
    served, _ = _waiting_run(sim)
    assert served == [0, 1, 2, 2, 2, 3, 4, 5, 5]


def test_frames_on_the_clock_keep_time_with_single_precision_poses() -> None:
    """The clock of frames on the clock counts ticks, so single-precision poses, whose accumulated time drifts, serve each frame on its tick."""
    route = sim_route(130, 0)
    episodes = _on_clock(sim_episodes(_store(route), route, 130, max_steps=130))
    episodes = replace(
        episodes,
        route_poses=episodes.route_poses.float(),
        route_speeds=episodes.route_speeds.float(),
    )
    sim = BatchedReplaySimulator(
        episodes,
        PlacedTrackingExecutor(),
        SimulatorConfig(
            frames_on_clock=True,
        ),
    )
    served, _ = _waiting_run(sim)
    assert served == list(range(130))


def test_frames_on_the_clock_serve_each_frame_on_the_tick_nearest_its_time() -> None:
    """Recorded frame times jitter around their grid, so frames on the clock serve each frame from the tick nearest its time: one stamped 20 us late is served on its tick, not a tick later, and one stamped 60 ms after a tick waits for the next."""
    route = np.zeros((8, 3))
    route[:, 0] = np.arange(8) * 5.0
    times = torch.arange(8, dtype=torch.float64)[None] * 0.1
    times[0, 1:7:2] += 20e-6
    times[0, 2:7:2] -= 20e-6
    times[0, 7] = 0.66
    sim = BatchedReplaySimulator(
        replace(sim_episodes(_store(route), route, 8, max_steps=9), frame_times_s=times),
        PlacedTrackingExecutor(),
        SimulatorConfig(
            frames_on_clock=True,
        ),
    )
    served, _ = _waiting_run(sim)
    assert served == [0, 1, 2, 3, 4, 5, 6, 7, 7]


@pytest.mark.parametrize(
    ("times", "message"),
    [
        ([0.0, 0.1, 0.1, 0.2], "must increase"),
        ([0.0, 0.1, float("nan"), 0.3], "must be finite"),
        ([0.0, 0.1, 0.2, float("inf")], "must be finite"),
        ([0.0, 0.1, 0.2, 0.3], None),
    ],
)
def test_frames_on_the_clock_need_finite_increasing_recorded_frame_times(
    times: list[float], message: str | None
) -> None:
    """Frames on the clock need finite recorded frame times that increase over the recorded frames; the padding after them is ignored."""
    route = sim_route(6, 0)
    episodes = sim_episodes(_store(route), route, 4)
    padded = torch.tensor([[*times, 0.0, 0.0]], dtype=torch.float64)
    episodes = replace(episodes, frame_times_s=padded)
    sim = BatchedReplaySimulator(
        episodes, PlacedTrackingExecutor(), SimulatorConfig(frames_on_clock=True)
    )
    if message is None:
        sim.reset()
        return
    with pytest.raises(ValueError, match=message):
        sim.reset()


def test_an_ego_waiting_far_behind_frames_on_the_clock_has_not_diverged() -> None:
    """The deviation of frames on the clock is measured from the whole recorded path, so an ego standing at the start while the recording plays far ahead stays on its path."""
    route = sim_route(400, 0)
    sim = BatchedReplaySimulator(
        _on_clock(sim_episodes(_store(route), route, 400, max_steps=300)),
        PlacedTrackingExecutor(),
        SimulatorConfig(
            frames_on_clock=True,
            diverge_m=1.0,
            deviation_window=5,
        ),
    )
    served, _ = _waiting_run(sim)
    assert len(served) == 300
    assert int(sim.termination[0]) == MAX_STEPS
    assert float(sim.results()["deviation_m"].max()) < 1e-6


def _pair(frames, route: np.ndarray) -> BatchedReplaySimulator:
    """Return a simulator of two episodes over `route` that teleports an ego stuck for 40 ticks 60 m ahead, beyond the frames a window holds."""
    count = len(route)
    episodes = Episode(
        frames=frames,
        route_poses=route_poses(route)[None].repeat(2, 1, 1),
        route_speeds=torch.full((2, count), 5.0, dtype=torch.float64),
        route_turns=torch.zeros((2, count), dtype=torch.int64),
        frame_counts=torch.full((2,), count),
        max_steps=torch.full((2,), 200),
        frame_times_s=torch.arange(count, dtype=torch.float64)[None].repeat(2, 1) * 0.1,
        vehicle=torch.tensor([[3.8, 4.8, 1.9, 2.8, 0.0]], dtype=torch.float64).repeat(2, 1),
    )
    config = SimulatorConfig(unstick_after=20, unstick_teleport_after=20, unstick_advance_m=60.0)
    return BatchedReplaySimulator(
        episodes, PlacedTrackingExecutor(), config, [Clearances(no_borders(2), NEAR_MISS_M)]
    )


def _run_pair(sim: BatchedReplaySimulator) -> dict[str, torch.Tensor]:
    """Run the pair with the first ego standing still and the second driving at 5 m/s, and return the results."""
    step = sim.reset()
    while bool(step.active.any()):
        rows = torch.nonzero(step.replan).flatten()
        plans = None
        if len(rows):
            plans = sim_forward_plans(rows) * torch.where(rows == 0, 0.0, 1.0)[:, None, None]
            plans[..., 2] = 1.0
        step = sim.step(plans, None)
    return sim.results()


def test_an_ego_stuck_beyond_the_frames_is_teleported_ahead() -> None:
    """An ego stuck for 40 ticks is teleported 60 m ahead, and the one that drives on is not."""
    route = sim_route(300, 0)
    frames = {
        key: torch.as_tensor(value)[None].repeat(2, *[1] * value.ndim)
        for key, value in sim_frames(route).items()
    }
    results = _run_pair(_pair(FrameStore(frames, SLOT_GROUPS), route))
    assert int(results["teleports"][0]) > 0
    assert int(results["teleports"][1]) == 0


def test_clearances_match_the_box_geometry() -> None:
    """A car 10 m ahead of a 4.8 m ego whose front is 3.8 m ahead of its origin leaves 10 - 3.8 - 4.5/2 m, and a border 3 m to the left of the ego in its lane, 3 - 1.9/2 m."""
    scene = {
        "ego_shape": torch.tensor([[3.8, 4.8, 1.9]]),
        "neighbor_agents_past": torch.tensor([[[[10.0, 0.0, 1.0, 0.0]] * STEPS]]),
        "agent_shape": torch.tensor([[[1.8, 4.5]]]),
        "lanes": torch.from_numpy(sim_frames(np.zeros((1, 3)))["lanes"]),
        "road_borders": torch.zeros(1, 1, 2, 2),
    }
    observer = Clearances(
        polyline_borders(torch.tensor([[[[-20.0 + 2.0 * i, 3.0] for i in range(20)]]])), NEAR_MISS_M
    )
    observer.observe(
        ObservedTick(
            scene=scene,
            pose=torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
            previous_pose=torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
            speed=torch.zeros(1),
            frame=torch.zeros(1, dtype=torch.long),
            active=torch.ones(1, dtype=torch.bool),
        )
    )
    results = observer.results()
    assert results["clearance_m"][0, 0].item() == pytest.approx(10.0 - 3.8 - 2.25, abs=1e-5)
    assert results["border_m"][0, 0].item() == pytest.approx(3.0 - 0.95, abs=1e-5)


def test_a_mirror_over_a_border_is_no_border_contact_but_still_meets_a_car() -> None:
    """A border and a car's side both 0.9 m to the left lie under the mirrors of a 1.9 m wide ego whose body is 1.7 m wide: the border is 0.05 m from the body, and the car overlaps the whole box."""
    tick = ObservedTick(
        scene={
            "ego_shape": torch.tensor([[3.8, 4.8, 1.9]]),
            "neighbor_agents_past": torch.tensor([[[[1.4, 1.8, 1.0, 0.0]] * STEPS]]),
            "agent_shape": torch.tensor([[[1.8, 4.5]]]),
        },
        pose=torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
        previous_pose=torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
        speed=torch.zeros(1),
        frame=torch.zeros(1, dtype=torch.long),
        active=torch.ones(1, dtype=torch.bool),
    )
    line = torch.tensor([[[[-20.0 + 2.0 * i, 0.9] for i in range(20)]]])
    whole, body = (
        Clearances(polyline_borders(line), NEAR_MISS_M, width).measure(tick)
        for width in (None, 1.7)
    )
    assert whole["border_m"].item() < 0.0
    assert body["border_m"].item() == pytest.approx(0.05, abs=1e-5)
    assert body["clearance_m"].item() == whole["clearance_m"].item() < 0.0


def test_a_border_vertex_at_the_ego_origin_still_counts() -> None:
    """A border through the ego, one of whose vertices lies exactly at the ego origin, crosses the footprint instead of being dropped as padding."""
    scene = {
        "ego_shape": torch.tensor([[3.8, 4.8, 1.9]]),
        "neighbor_agents_past": torch.zeros(1, 1, STEPS, 4),
        "agent_shape": torch.zeros(1, 1, 2),
        "lanes": torch.from_numpy(sim_frames(np.zeros((1, 3)))["lanes"]),
        "road_borders": torch.zeros(1, 1, 2, 2),
    }
    observer = Clearances(
        polyline_borders(torch.tensor([[[[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]]]])), NEAR_MISS_M
    )
    observer.observe(
        ObservedTick(
            scene=scene,
            pose=torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
            previous_pose=torch.tensor([[0.0, 0.0, 1.0, 0.0]]),
            speed=torch.zeros(1),
            frame=torch.zeros(1, dtype=torch.long),
            active=torch.ones(1, dtype=torch.bool),
        )
    )
    assert observer.results()["border_m"][0, 0].item() <= 0.0


class _PlaceOnPlan:
    """A test executor that places every ego on its plan pose, sideways plans included, which the placed executor's forward-only ego would not follow."""

    def prepare(self, plan: torch.Tensor, dt: float) -> torch.Tensor:
        return plan

    concurrent = False

    def execute(
        self,
        pose,
        speed,
        plan,
        motion,
        plan_step,
        history,
        history_speed,
        history_steering,
        active,
        dt,
    ):
        index = plan_step.clamp(max=plan.shape[1] - 1)[:, None, None].expand(-1, 1, 4)
        placed = plan.gather(1, index)[:, 0]
        speed = torch.linalg.vector_norm(placed[:, :2] - pose[:, :2], dim=-1) / dt
        return Executed(placed, speed, None, None)

    def restart(self, rows: torch.Tensor, vehicle: torch.Tensor) -> None:
        pass


def test_an_ego_driving_away_from_the_recording_ends_as_diverged() -> None:
    """With only the goal, step-limit and divergence rules on, an ego driving sideways ends as diverged 30 ticks after it first lies more than 50 m off the recorded path, and every measured tick counts towards its deviation."""
    route = sim_route(300, 0)
    config = SimulatorConfig(
        diverge_m=50.0,
        diverge_after=30,
    )
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 300, max_steps=1000),
        _PlaceOnPlan(),
        config,
    )
    step = sim.reset()
    while bool(step.active.any()):
        rows = torch.nonzero(step.replan).flatten()
        plans = None
        if len(rows):
            plans = torch.zeros(len(rows), 80, 4)
            plans[..., 1] = torch.arange(1, 81) * 0.1 * 10.0
            plans[..., 2] = 1.0
            plans = published_plans(plans, 0.1)
        step = sim.step(plans, None)
    results = sim.results()
    deviation = results["deviation_m"][0]
    first_far = int(torch.nonzero(deviation > 50.0)[0])
    assert int(sim.termination[0]) == DIVERGED
    assert int(results["ticks"][0]) == first_far + 29
    assert int(results["deviation_ticks"][0]) == int(results["ticks"][0]) + 1
    assert int(results["normal_steps"][0] + results["repeat_steps"][0]) == int(
        results["deviation_ticks"][0]
    )


def test_the_deviation_is_unmeasured_once_the_ego_is_past_the_last_recorded_frame() -> None:
    """An ego that drives on past its recording's 40 frames (no goal to end it) is measured while the recording is served and not after: the ticks beyond count as unmeasured, and the measured ones, on the path, average under a metre (against the path's end they would grow with the distance driven)."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40, max_steps=200),
        _PlaceOnPlan(),
        SimulatorConfig(goal_reach_m=0.0),
    )
    step = sim.reset()
    while bool(step.active.any()):
        rows = torch.nonzero(step.replan).flatten()
        plans = None
        if len(rows):
            plans = torch.zeros(len(rows), 80, 4)
            plans[..., 0] = torch.arange(1, 81) * 0.1 * 10.0
            plans[..., 2] = 1.0
            plans = published_plans(plans, 0.1)
        step = sim.step(plans, None)
    results = sim.results()
    ticks, measured = int(results["deviation_ticks"][0]), int(results["deviation_measured"][0])
    assert 0 < measured < ticks
    assert float(results["deviation_sum"][0]) / measured < 1.0


@pytest.mark.parametrize("interval_s", [0.0, 0.5])
def test_a_waiting_ego_replays_a_waiting_recording_in_real_time(interval_s: float) -> None:
    """A recording that waits at one pose for 12 frames 0.5 s apart replays one frame per tick without a frame interval and one frame per 0.5 s with it, and holding out the interval is not a repeat."""
    poses = route_poses(np.zeros((12, 3)))[None]
    selector = PoseKeyedFrameSelector(
        poses,
        torch.zeros(1, 12, dtype=torch.float64),
        torch.tensor([12]),
        FrameSelectorConfig(frame_interval_s=interval_s),
    )
    active = torch.ones(1, dtype=torch.bool)
    served, repeats = [], 0
    for tick in range(20):
        served.append(
            int(
                selector.step(
                    poses[:, 0],
                    torch.zeros(1, dtype=torch.float64),
                    torch.tensor([0.1 * tick], dtype=torch.float64),
                    active,
                )
            )
        )
        repeats += int(selector.repeated)
    expected = (
        [min(tick, 11) for tick in range(20)]
        if interval_s == 0
        else [tick // 5 for tick in range(20)]
    )
    assert served == expected
    assert repeats == (8 if interval_s == 0 else 0)


def test_an_ego_starts_left_of_its_recorded_pose_with_its_history() -> None:
    """With `start_lateral_m` an ego starts that far to its left, its recorded history moved with it; a teleport puts it back on the recording."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40),
        PlacedTrackingExecutor(),
        SimulatorConfig(),
        start_lateral_m=torch.tensor([0.5], dtype=torch.float64),
    )
    sim.reset()
    assert sim.pose[0, 1].item() == pytest.approx(route[0, 1] + 0.5)
    assert sim.history[0, :, 1].tolist() == pytest.approx(
        [route[0, 1] + 0.5] * sim.history.shape[1]
    )


def test_served_agent_velocity_is_the_served_world_velocity_whatever_the_ego_heading():
    """A Scene's agent velocity channels are world velocities; an ego facing +y must not rotate them again."""
    agents = torch.zeros(1, 2, 1, 6, dtype=torch.float64)
    agents[0, 0, 0] = torch.tensor([5.0, 0.0, 1.0, 0.0, 3.0, 4.0])
    ego = torch.tensor([[10.0, 20.0, 0.0, 1.0]], dtype=torch.float64)
    scene = {
        "neighbor_agents_past": agents,
        "agent_shape": torch.ones(1, 2, 2, dtype=torch.float64),
    }
    served = ServedAgents()
    tick = ObservedTick(
        scene,
        ego,
        ego,
        torch.zeros(1),
        torch.zeros(1, dtype=torch.long),
        torch.ones(1, dtype=torch.bool),
    )
    served.observe(tick)
    velocity = served.results()["agent_velocity"]
    torch.testing.assert_close(velocity[0, 0, 0], torch.tensor([3.0, 4.0], dtype=torch.float64))
    assert not velocity[0, 0, 1].any()


@pytest.mark.parametrize("dt", [float("nan"), float("inf"), 0.0, -0.1])
def test_a_tick_that_is_not_a_positive_finite_time_is_refused(dt):
    with pytest.raises(ValueError, match="dt"):
        SimulatorConfig(dt=dt)


def test_simulated_steering_pairs_the_tick_speed_with_its_yaw_rate() -> None:
    """Departing along an arc, each tick's steering is the one of the speed and yaw rate stored with that tick, as in the recorded history."""
    route = sim_route(40, 0)
    sim = BatchedReplaySimulator(
        sim_episodes(_store(route), route, 40), PlacedTrackingExecutor(), SimulatorConfig()
    )
    step = sim.reset()
    arc = torch.arange(1, 81, dtype=torch.float32) * 0.5 / 50.0
    plans = torch.stack((50 * arc.sin(), 50 * (1 - arc.cos()), arc.cos(), arc.sin()), -1)[None]
    for _ in range(6):
        before = sim.history_steering[:, -1]
        step = sim.step(published_plans(plans, 0.1) if bool(step.replan[0]) else None, None)
        want = steering_angle(
            sim.history_speed[:, -1:], sim.history_yaw_rate[:, -1:], sim.wheel_base, before
        )
        torch.testing.assert_close(sim.history_steering[:, -1:], want)
    assert float(sim.history_steering[0, -1]) != 0.0
