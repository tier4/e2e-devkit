"""Planner, adapter and Scene-source doubles shared by agent and driver tests."""

import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, TurnIndicator
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import Planner, PlannerDataAdapter
from tests.fixtures.plans import anchored, plan_of


class Adapter(PlannerDataAdapter):
    def __init__(self):
        self.seen = []

    @property
    def requirements(self):
        return SceneRequirements()

    def _build_input(self, scene):
        self.seen.append(scene)
        return {
            "anchor": int(scene.timestamps_ns[scene.current_index]),
            "key": plan_key(scene),
        }

    def collate_inputs(self, inputs):
        return {
            "anchors": [item["anchor"] for item in inputs],
            "keys": [item["key"] for item in inputs],
        }

    def convert_output(self, raw, batch):
        self.outputs = [
            anchored(
                plan_of(np.full((2, 3), value)),
                timestamp_ns,
                turn_indicator=TurnIndicator.LEFT,
            )
            for value, (_, timestamp_ns) in zip(raw, batch["keys"], strict=True)
        ]
        return self.outputs


class Model(Planner):
    def __init__(self):
        self.calls = 0

    def plan_batch(self, batch):
        self.calls += 1
        return np.asarray(batch["anchors"], dtype=float) / 100_000_000


class SensorAdapter(Adapter):
    def __init__(self, sensor, history, future=0, cached=False):
        super().__init__()
        self.required = SceneRequirements(
            fields=frozenset({"ego", sensor}),
            optional_fields=frozenset({"model_data"}) if cached else frozenset(),
            history_frames=history,
            future_frames=future,
        )
        self.cached = cached

    @property
    def requirements(self):
        return self.required

    def prepare_scene(self, scene):
        if self.cached:
            if scene.model_data != {"cache": "valid"}:
                raise ValueError("invalid prepared cache")
            return scene.slice_time(
                0, scene.current_index + 1, slice_model_data=lambda data, start, stop: None
            )
        return super().prepare_scene(scene)

    def _build_input(self, scene):
        assert len(scene.timestamps_ns) == scene.current_index + 1
        assert scene.model_data is None
        return super()._build_input(scene)


class Source:
    def __init__(self, history=8, future=4, omit=(), cached=False):
        self.history, self.future, self.omit, self.cached = history, future, omit, cached
        self.reads = []

    def __len__(self):
        return 1

    def sample_recording_id(self, index):
        return self.sample_metadata(index).recording_id

    def sample_metadata(self, index):
        return SceneMetadata("sample", "recording")

    def get_scene(self, index, *, fields):
        self.reads.append(fields)
        count = self.history + self.future + 1
        available = fields - set(self.omit)
        return T4Scene(
            self.sample_metadata(index),
            np.arange(count, dtype=np.int64) * 100_000_000,
            self.history,
            ego=EgoSequence.from_planar(poses=np.zeros((count, 3)))
            if "ego" in available and not self.cached
            else None,
            lidar=[None] * count if "lidar" in available and not self.cached else None,
            cameras=[{}] * count if "cameras" in available and not self.cached else None,
            goal_poses_3d=np.tile(np.eye(4), (count, 1, 1)) if "goal" in available else None,
            model_data={"cache": "valid"} if "model_data" in available else None,
        )

    def close(self):
        pass
