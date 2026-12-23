"""Scene source, adapter and model doubles for Scene open-loop job tests."""

import threading
from pathlib import Path

import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import Planner, PlannerDataAdapter
from tests.fixtures.plans import anchored, plan_of


def mark(path, action):
    if path is not None:
        with Path(path).open("a") as stream:
            stream.write(f"{action}:{threading.get_ident()}\n")


class Source:
    def __init__(self, count=5, bad_index=None, marker=None):
        self.count, self.bad_index, self.marker = count, bad_index, marker
        self.created = []
        mark(marker, "open")

    def __len__(self):
        return self.count

    def sample_recording_id(self, index):
        return self.sample_metadata(index).recording_id

    def sample_metadata(self, index):
        return SceneMetadata(f"case-{index}", f"recording-{index % 2}")

    def get_scene(self, index, *, fields):
        mark(self.marker, "read")
        if index == self.bad_index:
            raise ValueError("missing sample")
        item = T4Scene(
            self.sample_metadata(index),
            np.arange(6, dtype=np.int64) * 100_000_000,
            2,
            ego=EgoSequence.from_planar(poses=np.zeros((6, 3))) if "ego" in fields else None,
            model_data={"preprocessing_id": "fixture-v1", "future_truth": np.ones((3, 3))}
            if "model_data" in fields
            else None,
        )
        self.created.append(item)
        return item

    def close(self):
        for item in self.created:
            assert len(item.timestamps_ns) == 6 and item.current_index == 2
            if item.model_data is not None:
                assert "future_truth" in item.model_data
        mark(self.marker, "close")


class Adapter(PlannerDataAdapter):
    @property
    def requirements(self):
        return SceneRequirements(fields=frozenset({"ego"}), history_frames=2)

    def _build_input(self, scene):
        assert not scene.future_frames and scene.model_data is None
        return {"id": scene.scene_metadata.scene_id, "key": plan_key(scene)}

    def collate_inputs(self, inputs):
        return {
            "ids": [item["id"] for item in inputs],
            "keys": [item["key"] for item in inputs],
        }

    def convert_output(self, raw, batch):
        return [
            anchored(plan_of(poses), timestamp_ns)
            for poses, (_, timestamp_ns) in zip(raw, batch["keys"], strict=True)
        ]


class Model(Planner):
    def __init__(self, seed=0, bad=False):
        self.seed, self.bad = seed, bad

    def plan_batch(self, batch):
        poses = []
        for identity in batch["ids"]:
            rng = np.random.default_rng(self.seed + int(identity.removeprefix("case-")))
            poses.append(np.column_stack((rng.random((2, 2)), np.zeros(2))))
        return poses[:-1] if self.bad else poses
