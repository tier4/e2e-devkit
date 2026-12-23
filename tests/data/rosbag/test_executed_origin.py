"""A replayed Scene keeps the recorded Scene's identity and the generator's object origin."""

import json
import sys
import types
from dataclasses import replace

import numpy as np

from e2e_devkit.data.rosbag.execution import executed_scene
from tests.fixtures.margin import RIGHT, TICKS, ego_poses, road_user, scene


class _Recording:
    """Stands in for T4Scene's reader of a simulator recording: it generates ``scene``."""

    def __init__(self, scene):
        self.scene = scene

    def observation_timestamps_ns(self, _key):
        return np.asarray(self.scene.timestamps_ns, dtype=np.int64)

    def build_window(self, _time_ns, _scene_id):
        return self.scene


def test_the_executed_scene_keeps_the_origin_of_the_objects_the_generator_made(
    tmp_path, monkeypatch
):
    poses = ego_poses(lateral=lambda t: np.full_like(t, RIGHT))
    objects = [road_user("parked", 1, 30.0, -RIGHT)]
    generated = scene(poses, objects)
    times = 1_000_000_000 + np.arange(TICKS, dtype=np.int64) * 100_000_000
    generated = replace(
        generated,
        ego=replace(generated.ego, available=np.ones(TICKS, bool)),
        timestamps_ns=times,
        scene_metadata=replace(generated.scene_metadata, object_annotation_source="online"),
    )
    recorded = replace(
        generated,
        scene_metadata=replace(
            generated.scene_metadata, scene_id="drive-a", object_annotation_source="human"
        ),
    )
    stub = types.ModuleType("t4scene_generation")
    stub.LEGACY_VEHICLE_BOX_EXPANSION = None

    def open_bag(_bag, path, **_kwargs):
        rules = json.loads(path.read_text())["resampling"]
        assert rules["traffic_lights"] == {
            "method": "previous_per_group",
            "max_age_ns": 300_000_000,
        }
        assert rules["indicator"]["max_age_ns"] == rules["annotations"]["max_age_ns"] == 200_000_000
        return _Recording(generated)

    stub.SceneBuilder = types.SimpleNamespace(open_bag=open_bag)
    monkeypatch.setitem(sys.modules, "t4scene_generation", stub)

    run, _ = executed_scene(recorded, tmp_path, clock_offset_ns=0, max_gap_s=0.2)

    assert run.scene_metadata.scene_id == "drive-a"
    assert run.scene_metadata.object_annotation_source == "online"
