"""One writer and resolver preserve original sensor frames across indexed crops."""

import hashlib
import json
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from t4scene import T4Scene
from t4scene.protobuf import t4_scene_pb2 as pb

from e2e_devkit.data.t4.recording import SensorResources, read_recording
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import SensorRequest, StoredScene
from e2e_devkit.data.t4.writer import SceneDatasetWriter, recording_entry, write_recording_index
from tests.fixtures.scene import make_scene


def test_recording_without_identity_does_not_infer_a_storage_root(tmp_path):
    recording = make_scene(tmp_path)
    path = recording / "t4scene/manifest.json"
    info = json.loads(path.read_bytes())
    del info["scene_id"]
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="scene_id"):
        read_recording(recording)


@pytest.mark.parametrize("offset", [0, 10])
def test_precomputed_window_reuses_recording_manifest_and_original_sensor_frames(tmp_path, offset):
    recording = make_scene(tmp_path)
    name = recording.relative_to(tmp_path).as_posix()
    header = recording / "t4scene/manifest.json"
    info = json.loads(header.read_bytes())
    info["lidar"]["frame_offset"] = offset
    header.write_text(json.dumps(info))
    images = recording / "data/CAM_FRONT"
    images.mkdir()
    Image.new("RGB", (32, 24), (7, 12, 34)).save(images / f"{32 + offset:05d}.jpg")
    sensors = SensorRequest(cameras={"CAM_FRONT": (0,)}, image_size_hw=(24, 32), lidar=(0,))
    with closing(StoredScene(recording, name)) as source:
        expected = source.window(32, 3, 2, sensors=sensors)
    recording_scene = T4Scene.from_proto(
        pb.T4Scene.FromString((recording / "t4scene/scene.pb").read_bytes())
    )
    crop = replace(recording_scene, current_index=32).slice_time(30, 35).reanchor()
    crop = replace(crop, scene_metadata=expected.scene_metadata)
    manifest = read_recording(recording, root=tmp_path)
    original = header.read_bytes()
    # Separate dataset indexes can share original assets through the same storage root.
    writer = SceneDatasetWriter(
        tmp_path / "window-index",
        storage_root=tmp_path,
        profile={"mode": "window", "grid": {"interval_ns": 100000000}},
    )
    writer.write(crop, path="windows/one.pb", sensor_resources=manifest)
    writer.finish()
    assert header.read_bytes() == original
    with SceneSource(writer.path / "index.json", sensors=sensors) as source:
        actual = source.get_scene(0)
    assert actual.scene_metadata == expected.scene_metadata
    np.testing.assert_array_equal(actual.frame_indices, expected.frame_indices)
    np.testing.assert_array_equal(actual.lidar[2].lidar_pc, expected.lidar[2].lidar_pc)
    np.testing.assert_array_equal(
        actual.cameras[2]["CAM_FRONT"].image, expected.cameras[2]["CAM_FRONT"].image
    )
    assert (
        actual.cameras[2]["CAM_FRONT"].timestamp_ns == expected.cameras[2]["CAM_FRONT"].timestamp_ns
    )


def test_new_recording_writer_emits_manifest_and_reads_it_through_the_index(tmp_path):
    original = make_scene(tmp_path)
    name = original.relative_to(tmp_path).as_posix()
    with closing(StoredScene(original, name)) as stored:
        scene = stored.read(0, stored.rows, 0)
    scene = replace(scene, model_data={"z": "last", "a": "first", "middle": "middle"})
    output = tmp_path / "new"
    writer = SceneDatasetWriter(
        output, profile={"mode": "range", "grid": {"interval_ns": 100000000}}
    )
    writer.write(
        scene,
        path="scenes/drive.pb",
        sensor_resources=SensorResources(
            "drive", None, len(scene.timestamps_ns), ("CAM_FRONT",), format_version=13
        ),
    )
    writer.finish()
    sample = json.loads((output / "index.json").read_bytes())["samples"][0]
    assert sample["scene_manifest"] == "drive/t4scene/manifest.json"
    assert not (output / "drive/t4scene/index.json").exists()
    manifest = read_recording(output / "drive")
    assert manifest.info["format_version"] == 13
    assert manifest.scene_file.resolve() == (output / "scenes/drive.pb").resolve()
    payload = manifest.scene_file.read_bytes()
    wire = pb.T4Scene.FromString(payload)
    assert payload == wire.SerializeToString(deterministic=True)
    assert wire == scene.to_proto()
    assert sample["sha256"] == manifest.info["scene_sha256"] == hashlib.sha256(payload).hexdigest()
    with SceneSource(output / "index.json") as source:
        actual = source.get_scene(0)
    np.testing.assert_array_equal(actual.timestamps_ns, scene.timestamps_ns)
    assert actual.scene_metadata == scene.scene_metadata
    # A duplicate manifest is rejected before a second payload is written.
    with pytest.raises(FileExistsError):
        writer.write(
            replace(scene, scene_metadata=replace(scene.scene_metadata, scene_id="other")),
            path="scenes/other.pb",
            sensor_resources=SensorResources("drive", None, 0),
        )
    assert not (output / "scenes/other.pb").exists()


def test_relocated_scene_can_be_registered_without_rewriting_it(tmp_path):
    original = make_scene(tmp_path)
    with closing(StoredScene(original, original.relative_to(tmp_path).as_posix())) as stored:
        scene = stored.read(0, stored.rows, 0)
    output = tmp_path / "copy"
    writer = SceneDatasetWriter(
        output, profile={"mode": "range", "grid": {"interval_ns": 100000000}}
    )
    writer.write(
        scene,
        path="scenes/drive.pb",
        sensor_resources=SensorResources("drive", None, len(scene.timestamps_ns)),
    )
    writer.finish()
    with closing(StoredScene(output / "drive", "drive")) as stored:
        entry = recording_entry(stored, scene.scene_metadata, output)
    index = write_recording_index(tmp_path / "registered/index.json", output, [entry])
    assert json.loads(index.read_bytes())["samples"][0]["path"] == "scenes/drive.pb"
    with SceneSource(index) as source:
        np.testing.assert_array_equal(source.get_scene(0).timestamps_ns, scene.timestamps_ns)
    # A changed offset must never silently reuse the old versioned window identity.
    header = output / "drive/t4scene/manifest.json"
    info = json.loads(header.read_bytes())
    info["lidar"]["frame_offset"] = 10
    header.write_text(json.dumps(info))
    with (
        SceneSource(index, validate=False) as source,
        pytest.raises(ValueError, match="differs from the indexed recording"),
    ):
        source.window("drive", 30)


def test_worker_samples_preserve_the_shared_storage_root(tmp_path):
    from t4scene import SceneMetadata

    root, indexes = tmp_path / "assets", tmp_path / "indexes"
    profile = {"mode": "window", "grid": {"interval_ns": 100000000}}
    coordinator = SceneDatasetWriter(indexes, storage_root=root, profile=profile)
    for i in range(2):
        worker = SceneDatasetWriter(indexes, storage_root=root, profile=profile)
        sample = worker.write(
            T4Scene(SceneMetadata(str(i)), np.array([0, 100000000]), current_index=0), name=str(i)
        )
        coordinator.include_written_sample(*sample)
    coordinator.finish()
    with SceneSource(indexes / "index.json") as source:
        assert [source.get_scene(i).scene_metadata.scene_id for i in range(2)] == ["0", "1"]
