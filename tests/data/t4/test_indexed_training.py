"""Existing training recordings and new exports share dataset-backed references."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from e2e_devkit.data.t4.constants import ANCHOR_LIST_FORMAT, RANGE_LIST_FORMAT
from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList, load_data_list
from e2e_devkit.data.t4.references import RangeRef
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import SensorRequest, StoredScene
from e2e_devkit.data.t4.writer import recording_entry, write_recording_index
from e2e_devkit.data.window_id import window_id
from tests.fixtures.datalist import identified
from tests.fixtures.scene import make_scene


def test_registered_recording_preserves_windows_sensors_identity_and_range_reads(tmp_path):
    root = tmp_path / "payloads"
    directory = make_scene(root)
    name = directory.relative_to(root).as_posix()
    original = (directory / "t4scene/scene.pb").read_bytes()
    sensors = SensorRequest(lidar=(0,))
    with closing(StoredScene(directory, name)) as stored:
        reference = stored.window(30, 31, 80, sensors=sensors)
        entry = recording_entry(
            stored, stored.read(0, stored.rows, 0, fields=()).scene_metadata, root
        )
    index = write_recording_index(tmp_path / "catalog/dataset/index.json", root, [entry])
    listing = AnchorDataList.from_dataset(
        index,
        [(name, 30)],
        manifest={"temporal": {"history_seconds": 3, "future_seconds": 8, "hz": 10}},
    )
    path = listing.write(tmp_path / "lists/train.json")
    spec = json.loads(path.read_text())
    assert spec["format"] == ANCHOR_LIST_FORMAT
    assert "root" not in spec and "scene_identity" not in spec
    loaded = load_data_list(path)
    assert loaded.map_key(name) == entry[0]["map_id"]
    with SceneSource(loaded, sensors=sensors) as source:
        actual = source.get_scene(0)
    assert actual.scene_metadata == reference.scene_metadata
    np.testing.assert_array_equal(actual.timestamps_ns, reference.timestamps_ns)
    np.testing.assert_array_equal(actual.ego.poses_3d, reference.ego.poses_3d)
    np.testing.assert_array_equal(actual.lidar[30].lidar_pc, reference.lidar[30].lidar_pc)
    with SceneSource(index) as source:
        whole = source.get_scene(0)
        assert len(whole.timestamps_ns) == entry[0]["rows"]
    ranges = RangeDataList(index, [RangeRef(name, 30, 81)])
    range_path = ranges.write(tmp_path / "lists/closed.json")
    assert json.loads(range_path.read_text())["format"] == RANGE_LIST_FORMAT
    assert (directory / "t4scene/scene.pb").read_bytes() == original
    # Replacing the underlying file makes both consumers reject it.
    dataset = json.loads(index.read_text())
    dataset["samples"][0]["sha256"] = "a" * 64
    index.write_text(json.dumps(dataset))
    for selection_path in (path, range_path):
        with pytest.raises(ValueError, match="index changed"):
            load_data_list(selection_path)


@pytest.mark.parametrize("kind", ["anchor", "range"])
def test_a_list_is_written_through_a_link_but_never_over_its_dataset_index(tmp_path, kind):
    index = identified(tmp_path, [("drive", 0)]).dataset.path
    listing = (
        AnchorDataList.from_dataset(index, [("drive", 0)])
        if kind == "anchor"
        else RangeDataList(index, [RangeRef("drive", 0, 1)])
    )
    original = index.read_bytes()
    link = tmp_path / "link.json"
    link.symlink_to(index)
    for path in (index, link):
        with pytest.raises(ValueError, match="cannot overwrite its dataset index"):
            listing.write(path)
    assert index.read_bytes() == original

    link.unlink()
    link.symlink_to(tmp_path / "lists/stored.json")
    listing.write(link)
    assert link.is_symlink() and len(load_data_list(link)) == 1


def test_catalog_publishes_the_dataset_used_by_new_training_lists(tmp_path):
    from e2e_devkit.database.catalog.build import build
    from e2e_devkit.database.catalog.datalist import build_catalog_data_list
    from e2e_devkit.database.catalog.selection import DataListBuildConfig

    root = tmp_path / "recordings"
    scene = make_scene(root)
    original = (scene / "t4scene/scene.pb").read_bytes()
    catalog = tmp_path / "catalog"
    build(root, catalog, boxes="none")
    listing = build_catalog_data_list(catalog, DataListBuildConfig(camera_names=["none"]))
    assert listing.dataset is not None
    assert listing.dataset.path == (catalog / "dataset/index.json").resolve()
    path = listing.write(tmp_path / "training.json")
    assert json.loads(path.read_text())["format"] == ANCHOR_LIST_FORMAT
    with SceneSource(path) as source:
        assert source.get_scene(0).current_index == 30
    assert (scene / "t4scene/scene.pb").read_bytes() == original


def test_index_and_lists_resolve_the_same_map_resources_without_scene_reads(tmp_path):
    from t4scene import SceneMetadata, T4Scene
    from t4scene.protobuf import t4_scene_pb2 as pb

    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    payloads = tmp_path / "payloads"
    writer = SceneDatasetWriter(
        tmp_path / "catalog",
        profile={"mode": "range", "grid": {"interval_ns": 10}},
        storage_root=payloads,
    )
    writer.write(T4Scene(SceneMetadata("drive", "bag"), np.array([10, 20, 30]), 0))
    writer.finish()
    index = writer.path / "index.json"
    spec = json.loads(index.read_text())
    snapshot, osm = "a" * 64, "b" * 64
    spec["samples"][0]["map_id"] = snapshot
    spec["maps"] = {snapshot: f"maps/{snapshot}.pb"}
    spec["osm_companions"] = {snapshot: osm}
    index.write_text(json.dumps(spec))
    resource = pb.MapResource(sha256=osm, encoding=pb.MapResource.LANELET2_OSM)
    (payloads / "maps").mkdir()
    (payloads / "maps" / f"{osm}.pb").write_bytes(resource.SerializeToString())
    (payloads / spec["samples"][0]["path"]).unlink()
    anchors = AnchorDataList.from_dataset(index, [("drive", 1)])
    anchor_path = anchors.write(tmp_path / "lists/anchors.json")
    ranges = RangeDataList(index, [RangeRef("drive", 1, 2)])
    range_path = ranges.write(tmp_path / "lists/ranges.json")
    generated_id = window_id("drive", 1, spec["samples"][0]["sha256"])

    for selection in (index, anchors, anchor_path, ranges, range_path):
        with SceneSource(
            selection, history=1, future=0, verify_scenes=False, validate=False
        ) as source:
            assert source.sample_map_key(0) == snapshot
            assert source.sample_map_resource_ids(0) == {snapshot, osm}
            assert source.osm_resource("drive") == resource
            if selection != index:
                assert source.osm_resource(generated_id) == resource
                assert source.osm_resource("unselected@1@0123456789ab") is None
                assert source.osm_resource("unknown") is None
    dataset = ranges.range_index
    for scene_id in ("drive", generated_id):
        assert dataset.osm_resource(scene_id) == resource
    assert dataset.osm_resource("unselected@1@0123456789ab") is None
    assert dataset.osm_resource("unknown") is None
    del dataset.osm_companions[snapshot]
    assert dataset.osm_resource("drive") is None
    dataset.by_id["drive"]["map_id"] = None
    assert dataset.osm_resource("drive") is None


@pytest.mark.parametrize("recording_id", ["physical-bag", None])
def test_flat_range_anchor_reads_match_advertised_identity_and_tags(tmp_path, recording_id):
    from dataclasses import replace

    from e2e_devkit.data.t4.references import AnchorRef
    from e2e_devkit.data.t4.tag_sets import TagInterval, TagSet
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    directory = make_scene(tmp_path / "original")
    with closing(StoredScene(directory, "drive")) as stored:
        scene = stored.read(0, stored.rows, 0)
    scene = replace(
        scene,
        scene_metadata=replace(
            scene.scene_metadata,
            scene_id="range-1",
            recording_id=recording_id,
            tags=("scenario:turn",),
        ),
    )
    writer = SceneDatasetWriter(
        tmp_path / "dataset",
        profile={"mode": "range", "grid": {"interval_ns": 100_000_000}},
    )
    writer.write(scene)
    writer.finish()
    recording = scene.scene_metadata.scene_id
    index = writer.path / "index.json"
    anchors = AnchorDataList.from_dataset(index, [(recording, 30)])
    now = int(scene.timestamps_ns[30])
    tags = [
        TagSet(
            "test",
            "1",
            scene.scene_metadata.vehicle_id,
            [TagInterval(now, now + 1, [("event", "stop")])],
        )
    ]
    with SceneSource(anchors, history=31, future=0, scene_tags=tags) as source:
        metadata = source.sample_metadata(0)
        assert not source.stored(recording).is_recording
        assert metadata.scene_id != recording
        assert metadata.tags == ("scenario:turn", "event:stop")
        assert metadata.recording_id == source.sample_recording_id(0) == recording_id
        assert source.get_scene(0).scene_metadata == metadata
        assert source.read(AnchorRef(recording, 30)).scene_metadata == metadata
    with SceneSource(index, history=31, future=0, scene_tags=tags) as source:
        assert source.read(AnchorRef(recording, 30)).scene_metadata == metadata
        assert source.get_scene(0).scene_metadata == scene.scene_metadata
        assert source.sample_recording_id(0) == recording_id
    with SceneSource(anchors, history=31, future=0) as source:
        assert source.get_scene(0).scene_metadata.tags == ("scenario:turn",)


@pytest.mark.parametrize("recording_id", ["physical-bag", None])
def test_manifest_backed_range_selection_keeps_the_indexed_identity(tmp_path, recording_id):
    from t4scene import SceneMetadata, T4Scene
    from t4scene.data.ego import EgoSequence, EgoShape

    from e2e_devkit.data.t4.datalists import RangeDataList
    from e2e_devkit.data.t4.recording import SensorResources
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.data.t4.writer import SceneDatasetWriter
    from e2e_devkit.sim.batched.scene_episodes import build_scene_episode

    metadata = SceneMetadata("stored-range", recording_id, tags=("scenario:turn",))
    scene = T4Scene(
        metadata,
        np.array([10, 20, 30]),
        current_index=2,
        global_origin_3d=np.eye(4),
        ego=EgoSequence(
            poses_3d=np.tile(np.eye(4), (3, 1, 1)),
            velocities_3d=np.zeros((3, 3)),
            shape=EgoShape(
                length=4, width=2, wheel_base=2.5, base_link_to_front=3, base_link_to_rear_axle=0
            ),
        ),
    )
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "range", "grid": {"interval_ns": 10}})
    writer.write(scene, sensor_resources=SensorResources("physical-bag", None, 3))
    writer.finish()
    ref = RangeRef("stored-range", 1, 2)
    selection = RangeDataList(writer.path / "index.json", [ref])
    for path in (writer.path / "index.json", selection):
        with SceneSource(path) as source:
            selected = source.read(ref)
            assert selected.scene_metadata == metadata
            assert selected.scene_metadata.recording_id == recording_id
            assert selected.current_index == 0
            np.testing.assert_array_equal(selected.timestamps_ns, [20, 30])
            assert source.sample_metadata(0) == metadata
            assert source.sample_recording_id(0) == recording_id
            actual = source.get_scene(0)
            assert actual.scene_metadata == metadata
            assert actual.current_index == (2 if isinstance(path, Path) else 0)
            (recorded,) = source.stored("stored-range").read_ranges([1], [2])
            assert recorded.scene_metadata.recording_id == recording_id
            episode = build_scene_episode(recorded, 1, 1, is_recording=True)
            assert episode.scene.scene_metadata.recording_id == recording_id
