"""Agents, Scenes, listings and batched-simulator inputs shared by closed-loop tests."""

import numpy as np
import torch
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.constant_velocity import (
    ConstantVelocityAdapter,
    ConstantVelocityPlanner,
)
from e2e_devkit.drivers.contract import ModelDriver, Planner, PlannerDataAdapter
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.transforms import pose_to_world
from e2e_devkit.sim.batched.agents import ControlledAgents
from e2e_devkit.sim.batched.plans import published_plans
from e2e_devkit.sim.batched.simulator import Episode
from tests.fixtures.datalist import identified
from tests.fixtures.plans import anchored, plan_of
from tests.fixtures.scene import make_scene, window_manifest


class _ForwardPlanner(Planner):
    runs_torch = False

    def __init__(self, interval_s):
        self.interval_s = interval_s

    def plan_batch(self, batch):
        times = np.arange(1, 9, dtype=np.float32) * self.interval_s
        poses = np.column_stack((times, np.zeros_like(times), np.zeros_like(times)))
        return [poses] * len(batch["keys"])


class _ForwardAdapter(PlannerDataAdapter):
    def __init__(self, interval_s, fields):
        self.interval_s = interval_s
        self.fields = fields
        self.seen = []

    @property
    def requirements(self):
        return SceneRequirements(fields=self.fields)

    def _build_input(self, scene):
        self.seen.append(scene)
        return {"key": plan_key(scene)}

    def collate_inputs(self, inputs):
        return {"keys": [item["key"] for item in inputs]}

    def convert_output(self, model_output, batch):
        return [
            anchored(plan_of(poses, self.interval_s), key[1])
            for poses, key in zip(model_output, batch["keys"], strict=True)
        ]


def forward_driver(
    interval_s: float = 0.1, fields: frozenset[str] = frozenset({"ego"})
) -> ModelDriver:
    """A Driver planning the same straight line at every anchor, reading `fields`; its adapter keeps every Scene it was shown (`seen`)."""
    return ModelDriver(
        _ForwardPlanner(interval_s), _ForwardAdapter(interval_s, fields), "test_forward"
    )


class PushedCar:
    """Agents that drive the fixture Scene's car (`make_scene`) forward at `speed` from where it is first recorded; with `reuse_buffer`, every tick's poses are written into one tensor."""

    def __init__(self, speed, reuse_buffer=False):
        self.speed, self.reuse_buffer = speed, reuse_buffer

    def start(self, episodes, dt, device):
        return _PushedCarRollout(self.speed, episodes, dt, device, self.reuse_buffer)


def pushed_car_agents(speed, device):
    """A job's `agents:` factory of `PushedCar`; the device is the rollout's."""
    return PushedCar(speed)


class _PushedCarRollout:
    def __init__(self, speed, episodes, dt, device, reuse_buffer):
        start = torch.tensor([[18.0, 4.0, 1.0, 0.0]], dtype=torch.float64)
        self.start = torch.stack([pose_to_world(start, e.origin)[0] for e in episodes]).to(device)
        self.track = torch.tensor([[e.track_ids.index("car") + 1] for e in episodes], device=device)
        self.speed, self.dt, self.ticks = speed, dt, 0
        self.buffer = torch.empty((len(episodes), 1, 4), dtype=torch.float64, device=device)
        self.reuse_buffer = reuse_buffer

    def reset(self):
        return self._at(0)

    def step(self, ego_pose, ego_speed, active):
        self.ticks += 1
        return self._at(self.ticks)

    def close(self):
        pass

    def _at(self, tick):
        heading = self.start[:, 2:4]
        pose = torch.cat((self.start[:, :2] + heading * self.speed * self.dt * tick, heading), -1)
        rows = len(pose)
        return ControlledAgents(
            pose=self.buffer.copy_(pose[:, None]) if self.reuse_buffer else pose[:, None],
            velocity=(heading * self.speed)[:, None],
            size=torch.tensor([1.8, 4.2, 1.5], dtype=torch.float64).expand(rows, 1, 3),
            z=torch.full((rows, 1), 0.5, dtype=torch.float64),
            track=self.track,
            category=torch.full((rows, 1), 3),
        )


class _DriftingPlanner(ConstantVelocityPlanner):
    def __init__(self, lateral_mps, forward_mps):
        self.lateral_mps = lateral_mps
        self.forward_mps = forward_mps

    def plan_batch(self, batch):
        velocity = batch["velocity"] + np.array([0.0, self.lateral_mps], dtype=np.float32)
        if self.forward_mps is not None:
            velocity[:, 0] = self.forward_mps
        return super().plan_batch(batch | {"velocity": velocity})


class _HistoryAdapter(ConstantVelocityAdapter):
    def __init__(self, history_frames):
        super().__init__()
        self.history_frames = history_frames

    @property
    def requirements(self):
        return SceneRequirements(fields=frozenset({"ego"}), history_frames=self.history_frames)


def drifting_driver(
    lateral_mps: float, forward_mps: float | None = None, history_frames: int = 0, device=None
) -> ModelDriver:
    """A Driver that drifts left at `lateral_mps`.

    It keeps its speed, or drives forward at `forward_mps` when given. It is shown
    `history_frames` ego rows before the current one.
    """
    return ModelDriver(
        _DriftingPlanner(lateral_mps, forward_mps), _HistoryAdapter(history_frames), "test_drifting"
    )


def closed_loop_listing(tmp_path, count):
    root = tmp_path / "root"
    scene = make_scene(root).relative_to(root).as_posix()
    return identified(
        root,
        [(scene, frame) for frame in range(31, 31 + count)],
        manifest=window_manifest(2, 1),
    )


STEPS = 31
SLOT_GROUPS = {
    "neighbor_agents_past": ("neighbor_agents_future", "agent_shape"),
    "route_lanes": (),
    "road_borders": (),
}


def sim_frames(route: np.ndarray) -> dict[str, np.ndarray]:
    """Return one frame per recorded pose `(F, 3)` of a straight road with one parked car.

    The car is 30 m ahead of the first pose. Each frame is in its own ego frame.
    """
    count = len(route)
    past = np.zeros((count, STEPS, 7), dtype=np.float32)
    past[..., 2] = 1.0
    lanes = np.zeros((count, 1, 20, 6), dtype=np.float32)
    lanes[..., 0] = np.linspace(-20.0, 80.0, 20)
    lanes[..., 3], lanes[..., 5] = 1.75, -1.75
    car = np.zeros((count, 1, STEPS, 4), dtype=np.float32)
    car[..., 0] = (30.0 - route[:, 0])[:, None, None]
    car[..., 2] = 1.0
    future = np.repeat(car[:, :, -1:], 8, axis=2)
    return {
        "ego_agent_past": past,
        "turn_indicators": np.ones((count, STEPS), dtype=np.float32),
        "neighbor_agents_past": car,
        "neighbor_agents_future": future,
        "agent_shape": np.tile(np.float32([1.8, 4.5]), (count, 1, 1)),
        "lanes": lanes,
        "route_lanes": lanes,
        "road_borders": np.zeros((count, 1, 20, 2), dtype=np.float32),
        "ego_shape": np.tile(np.float32([3.8, 4.8, 1.9, 2.8]), (count, 1)),
    }


def sim_route(count: int, padded: int) -> np.ndarray:
    """Return `count` recorded poses 0.5 m apart along +x, followed by `padded` zero poses."""
    route = np.zeros((count + padded, 3))
    route[:count, 0] = np.arange(count) * 0.5
    return route


def sim_episodes(frames, route: np.ndarray, count: int, max_steps: int = 200) -> Episode:
    """Return one episode over `route` `(F, 3)` `[x, y, yaw]` with `count` recorded frames.

    The step limit is `max_steps`. The route is written in yaw for readability; the simulator
    takes the poses as `[x, y, cos, sin]`.
    """
    return Episode(
        frames=frames,
        route_poses=route_poses(route)[None],
        route_speeds=torch.full((1, len(route)), 5.0, dtype=torch.float64),
        route_turns=torch.zeros((1, len(route)), dtype=torch.int64),
        frame_counts=torch.tensor([count]),
        max_steps=torch.tensor([max_steps]),
        frame_times_s=torch.arange(len(route), dtype=torch.float64)[None] * 0.1,
        vehicle=torch.tensor([[3.8, 4.8, 1.9, 2.8, 0.0]], dtype=torch.float64),
    )


def route_poses(route) -> torch.Tensor:
    """The simulator's `[x, y, cos, sin]` poses of test routes written as `[x, y, yaw]`."""
    return xy_yaw_to_xy_cos_sin(torch.as_tensor(np.asarray(route, dtype=np.float64)))


def step_executor(executor, pose, speed, plan, plan_step, history, dt):
    """The next pose and speed after one tick of `executor`.

    The motion columns and the speed and steering histories are zero, and every row is active.
    """
    rows = pose.shape[0]
    motion = torch.zeros(*plan.shape[:2], 3, dtype=plan.dtype)
    zeros = torch.zeros(rows, history.shape[1], dtype=plan.dtype)
    active = torch.ones(rows, dtype=torch.bool)
    return executor.execute(
        pose, speed, plan, motion, plan_step, history, zeros, zeros, active, dt
    )[:2]


def sim_forward_plans(rows: torch.Tensor, speed: float = 5.0) -> torch.Tensor:
    """Return published plans `(R, 80, 7)` driving straight ahead at `speed`."""
    plans = torch.zeros(len(rows), 80, 4)
    plans[..., 0] = torch.arange(1, 81) * 0.1 * speed
    plans[..., 2] = 1.0
    return published_plans(plans, 0.1)
