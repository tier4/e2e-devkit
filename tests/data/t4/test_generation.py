"""The export contract at the optional ROS generator boundary."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from t4scene import SceneMetadata
from t4scene.data.map import map_to_scene

from e2e_devkit.data.t4.generation import (
    Decision,
    Range,
    Recording,
    export_ranges,
    export_windows,
)
from e2e_devkit.data.t4.source import SceneSource
from tests.fixtures.maps import road
from tests.fixtures.scene import video_scene


@pytest.fixture
def recording(tmp_path, monkeypatch):
    import t4scene.autoware

    scene = video_scene(with_camera=False)
    scene = replace(
        scene,
        timestamps_ns=np.arange(len(scene.timestamps_ns), dtype=np.int64) * 10,
        global_origin_3d=None,
    )
    geometry = replace(road()[0], global_origin_3d=None)
    calls = []

    class Builder:
        @classmethod
        def open_bag(cls, bag, profile, *, box_expansion):
            cls.profile = yaml.safe_load(Path(profile).read_text())
            calls.append(("open", bag))
            return cls()

        def observation_timestamps_ns(self, name):
            return np.array([10, 20])

        def build_recorded_window(self, anchor, key):
            calls.append((key, anchor))
            return replace(scene, scene_metadata=SceneMetadata(key))

        def build_range(self, key, *, start_ns, end_ns):
            calls.append((key, start_ns, end_ns))
            return replace(scene, current_index=0, scene_metadata=SceneMetadata(key))

    monkeypatch.setitem(sys.modules, "t4scene_generation", SimpleNamespace(SceneBuilder=Builder))
    monkeypatch.setattr(t4scene.autoware, "load_autoware_map", lambda *args: geometry)
    path = tmp_path / "profile.yaml"
    path.write_text("{}")
    return Recording("drive", tmp_path, tmp_path, path, "vehicle", scene.ego.shape), calls


def profile(path, kind):
    path.write_text(
        yaml.safe_dump(
            {
                "mode": kind,
                "frames": {"scene": "map"},
                "grid": {"interval_ns": 10},
                "observations": {
                    "visibility": "decision_snapshot" if kind == "window" else "all_observations"
                },
            }
        )
    )
    return path


def test_decisions_use_recorded_receipt_and_keep_selection_order(tmp_path, recording):
    rec, calls = recording
    config = profile(rec.projection, "window")
    index = export_windows(
        [(rec, [Decision("later", 21), Decision("tie", 15, ("tag:a",))])],
        tmp_path / "windows",
        profile=config,
    )
    assert calls == [("open", rec.bag), ("later", 20), ("tie", 10)]
    with SceneSource(index) as source:
        assert [source.sample_metadata(i).scene_id for i in range(2)] == ["later", "tie"]
        assert source.sample_metadata(1).recording_id == "drive"
        assert source.sample_metadata(1).vehicle_id == "vehicle"
        assert tuple(source.sample_metadata(1).tags) == ("tag:a",)
        for i in range(2):
            scene = source.get_scene(i)
            np.testing.assert_array_equal(scene.global_origin_3d, np.eye(4))
            np.testing.assert_array_equal(map_to_scene(scene), np.eye(4))


def test_one_range_profile_for_segments_and_full_recordings(tmp_path, recording):
    rec, calls = recording
    config = profile(rec.projection, "range")
    path = export_ranges(
        [(rec, [Range("short", 10, 40), Range("full")])], tmp_path / "ranges", profile=config
    )
    assert calls == [("open", rec.bag), ("short", 10, 40), ("full", None, None)]
    with SceneSource(path) as source:
        assert source.get_scene(1).scene_metadata.scene_id == "full"
        for i in range(2):
            scene = source.get_scene(i)
            np.testing.assert_array_equal(scene.global_origin_3d, np.eye(4))
            np.testing.assert_array_equal(map_to_scene(scene), np.eye(4))
    with pytest.raises(FileExistsError):
        export_ranges([(rec, [Range("other")])], path.parent, profile=config)


def test_failed_selections_never_publish_partial_datasets(tmp_path, recording):
    rec, _ = recording
    output = tmp_path / "windows"
    with pytest.raises(ValueError, match="decision_snapshot"):
        export_windows(
            [(rec, [Decision("a", 10)])], output, profile=profile(rec.projection, "range")
        )
    with pytest.raises(ValueError, match="odometry"):
        export_windows(
            [(rec, [Decision("a", 10), Decision("missing", 50)])],
            output,
            profile=profile(rec.projection, "window"),
        )
    assert not output.exists()


@pytest.mark.parametrize("kind", ["window", "range"])
def test_export_uses_the_installed_or_explicit_light_age(tmp_path, recording, monkeypatch, kind):
    """Use the same traffic-light limit for generation and the published profile."""
    from t4scene_generation import SceneBuilder

    rec, _ = recording
    presets = tmp_path / "configs"
    presets.mkdir()
    preset = profile(presets / f"{kind}.yaml", kind)
    config = yaml.safe_load(preset.read_text())
    monkeypatch.setitem(
        sys.modules,
        "ament_index_python.packages",
        SimpleNamespace(get_package_share_directory=lambda _: tmp_path),
    )
    export, request = (
        (export_windows, Decision("a", 10)) if kind == "window" else (export_ranges, Range("a"))
    )
    replay = tmp_path / "replay.yaml"
    for provided, expected in [(None, 300_000_000), (None, 250_000_000), (replay, 200_000_000)]:
        config["resampling"] = {
            "traffic_lights": {"method": "previous_per_group", "max_age_ns": expected}
        }
        (provided or preset).write_text(yaml.safe_dump(config))
        index = export([(rec, [request])], tmp_path / str(expected), profile=provided)
        with SceneSource(index) as source:
            assert source.metadata["profile"] == SceneBuilder.profile
            lights = source.metadata["profile"]["resampling"]["traffic_lights"]
            assert lights == {"method": "previous_per_group", "max_age_ns": expected}
