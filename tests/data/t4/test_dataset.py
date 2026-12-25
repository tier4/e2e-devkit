"""Dataset publication and typed Scene reads preserve SDK fields, resources and identities."""

import hashlib
import json
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene

from e2e_devkit.data.t4.source import SceneSource, validate_scene_dataset
from e2e_devkit.data.t4.writer import SceneDatasetWriter


def test_dataset_profile_only_describes_the_same_stored_scene(tmp_path):
    scene = T4Scene(SceneMetadata("shared"), np.array([10, 20, 30]), 1)
    for kind in ("window", "range"):
        writer = SceneDatasetWriter(
            tmp_path / kind, profile={"mode": kind, "grid": {"interval_ns": 10}}
        )
        writer.write(scene)
        writer.finish()

    def read(kind):
        root = tmp_path / kind
        index = json.loads((root / "index.json").read_text())
        assert index["format"] == "t4_scene_dataset.v6"
        (sample,) = index["samples"]
        assert "kind" not in sample
        assert json.loads((root / "metadata.json").read_text())["profile"]["mode"] == kind
        assert sample["rows"] == 3
        assert sample["current_index"] == 1
        return sample, (root / sample["path"]).read_bytes()

    assert read("window") == read("range")


def test_retired_dataset_version_requires_reexport(tmp_path):
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(SceneMetadata("a"), np.array([10]), 0))
    writer.finish()
    path = tmp_path / "index.json"
    index = json.loads(path.read_text())
    index["format"] = "t4_scene_dataset.v5"
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="re-export"):
        SceneSource(path)


def test_v6_window_digest_and_row_count_are_checked(tmp_path):
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(SceneMetadata("a"), np.array([10]), 0))
    writer.finish()
    path = tmp_path / "index.json"
    original = path.read_text()
    for field, value in (("sha256", "0" * 64), ("rows", 2)):
        index = json.loads(original)
        index["samples"][0][field] = value
        path.write_text(json.dumps(index))
        with pytest.raises(ValueError, match="differs|interval_ns"), SceneSource(path) as source:
            source.get_scene(0)


def test_worker_samples_publish_the_single_writer_order(tmp_path):
    records = [("c", "z"), ("a", "y"), ("d", "b"), ("b", "a")]
    profile = {"mode": "window", "grid": {"interval_ns": 1}}
    single = SceneDatasetWriter(tmp_path / "single", profile=profile)
    for scene_id, name in records:
        single.write(T4Scene(SceneMetadata(scene_id), np.array([10]), 0), name=name)
    single.finish()

    root = tmp_path / "parallel"
    samples = {}
    for rank in range(2):
        worker = SceneDatasetWriter(root, profile=profile)
        for scene_id, name in records[rank::2]:
            samples[name] = worker.write(
                T4Scene(SceneMetadata(scene_id), np.array([10]), 0), name=name
            )
    assert not (root / "index.json").exists()
    assert not (root / "metadata.json").exists()
    coordinator = SceneDatasetWriter(root, profile=profile)
    for _, name in records:
        coordinator.include_written_sample(*samples[name])
    coordinator.finish(metadata={"run": 7})
    validate_scene_dataset(root)
    with SceneSource(root) as source:
        assert source.metadata["run"] == 7
        assert [source.get_scene(i).scene_metadata.scene_id for i in range(len(source))] == [
            scene_id for scene_id, _ in records
        ]
    assert (root / "index.json").read_bytes() == (single.path / "index.json").read_bytes()


def test_writer_requires_an_explicit_profile(tmp_path):
    with pytest.raises(TypeError, match="profile"):
        SceneDatasetWriter(tmp_path)
    with pytest.raises(ValueError, match="profile.mode"):
        SceneDatasetWriter(tmp_path, profile=None)


def test_dataset_metadata_cannot_override_its_profile(tmp_path):
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.finish(metadata={"run": "previous"})
    previous = (tmp_path / "index.json").read_bytes()
    with pytest.raises(ValueError, match="set profile"):
        writer.finish(metadata={"profile": {"mode": "range", "grid": {"interval_ns": 10}}})
    assert (tmp_path / "index.json").read_bytes() == previous
    assert json.loads((tmp_path / "metadata.json").read_text())["run"] == "previous"


def test_validate_dataset_rejects_missing_scene_file(tmp_path):
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(SceneMetadata("a"), np.array([10]), 0))
    writer.finish()
    (tmp_path / "scenes" / "0.pb").unlink()
    with pytest.raises(ValueError, match="indexed Scene file is missing"):
        validate_scene_dataset(tmp_path)


@pytest.mark.parametrize("shared_root", [False, True])
def test_a_snapshot_is_of_the_index_the_source_read(tmp_path, shared_root):
    """An index replaced after the source opened it does not change the source's snapshot, a
    source opened after does see it, and so does a Scene file that changed size."""
    index_root = tmp_path / "index"
    payload_root = tmp_path / "payloads" if shared_root else index_root
    writer = SceneDatasetWriter(
        index_root,
        storage_root=payload_root,
        profile={"mode": "window", "grid": {"interval_ns": 1}},
    )
    writer.write(T4Scene(SceneMetadata("a"), np.array([10]), 0))
    writer.finish()
    source = SceneSource(index_root)
    opened = source.snapshot()
    index = index_root / "index.json"
    index.write_text(json.dumps(json.loads(index.read_text())))  # same entries, other bytes
    assert source.snapshot() == opened
    assert SceneSource(index_root).snapshot() != opened
    scene_file = payload_root / "scenes" / "0.pb"
    scene_file.write_bytes(scene_file.read_bytes() + b"\0")
    assert source.snapshot() != opened


def test_a_copy_of_a_dataset_has_the_same_snapshot(tmp_path):
    writer = SceneDatasetWriter(
        tmp_path / "a", profile={"mode": "window", "grid": {"interval_ns": 1}}
    )
    writer.write(T4Scene(SceneMetadata("a"), np.array([10]), 0))
    writer.finish()
    shutil.copytree(tmp_path / "a", tmp_path / "b", copy_function=shutil.copyfile)
    os.utime(tmp_path / "b" / "scenes" / "0.pb", ns=(0, 0))  # the same bytes, another file time
    assert SceneSource(tmp_path / "b").snapshot() == SceneSource(tmp_path / "a").snapshot()


def test_dataset_selection_and_stored_start_poses(tmp_path):
    scene = T4Scene(
        SceneMetadata("a", "bag", ("category:test",)),
        np.array([10, 20, 30]),
        1,
        model_data={"tensor": np.arange(6).reshape(2, 3)},
    )
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 10}})
    writer.write(scene)
    writer.finish(metadata={"source": {"type": "test"}})
    source = SceneSource(tmp_path)
    assert source.metadata["source"] == {"type": "test"}
    restored = source.get_scene(0)
    np.testing.assert_array_equal(restored.model_data["tensor"], scene.model_data["tensor"])
    assert source.osm_resource("a") is None
    assert not source.sample_map_resource_ids(0)
    partial = source.get_scene(0, fields=())
    assert partial.model_data is None
    with pytest.raises(ValueError, match="duplicate"):
        writer.write(scene)
    starts = np.tile(np.eye(4), (3, 1, 1))
    starts[:, 0, 3] = [1, 2, 3]
    with_starts = replace(scene, scene_metadata=SceneMetadata("b", "bag"), start_poses_3d=starts)
    writer.write(with_starts)
    writer.finish()
    source = SceneSource(tmp_path)
    assert source.get_scene(1, fields={"goal"}).start_poses_3d is None
    np.testing.assert_array_equal(source.get_scene(1).start_poses_3d, starts)


def test_dataset_rejects_partially_masked_goal_transforms(tmp_path):
    goals = np.ma.array([np.eye(4)], mask=False)
    goals[0, 0, 3] = np.ma.masked
    scene = T4Scene(SceneMetadata("a"), np.array([10]), 0, goal_poses_3d=goals)
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    with pytest.raises(ValueError, match="fully known finite rigid transform"):
        writer.write(scene)


def test_recording_and_scene_writers_share_map_resources(tmp_path):
    from t4scene.data.map import MapData
    from t4scene.protobuf import t4_scene_pb2 as pb

    from tests.fixtures.maps import native_road

    geometry = MapData(native_road(), scope="full", has_elevation=False, map_id="site")
    scene = T4Scene(SceneMetadata("a"), np.array([10]), 0, map=geometry)
    reference, snapshot_path, osm_path = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}}
    ).write_map(geometry)
    assert not (tmp_path / "index.json").exists()
    assert reference.map_id == geometry.map_id
    assert reference.scope == geometry.scope
    assert reference.has_elevation is False
    recorded_wire = replace(scene, map=reference).to_proto()
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    sample, primary, companion = writer.write(scene)
    stored_wire = pb.T4Scene.FromString((tmp_path / sample["path"]).read_bytes())
    assert stored_wire.map == recorded_wire.map
    assert snapshot_path == primary == f"maps/{reference.sha256}.pb"
    assert osm_path == f"maps/{companion}.pb"
    assert sorted(p.name for p in (tmp_path / "maps").iterdir()) == sorted(
        [f"{reference.sha256}.pb", f"{companion}.pb"]
    )


def test_failed_scene_does_not_publish_an_unused_map(tmp_path):
    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    scene = T4Scene(
        SceneMetadata("a"),
        np.array([10, 10]),
        0,
        map=MapData(native_road(), scope="full", has_elevation=False),
    )
    with pytest.raises(ValueError, match="increase strictly"):
        writer.write(scene)
    writer.finish()
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["samples"] == [] and index["maps"] == {}
    assert not (tmp_path / "maps").exists()


@pytest.mark.parametrize("version", ["v2", "v4"])
def test_earlier_dataset_index_requires_regeneration(tmp_path, version):
    (tmp_path / "index.json").write_text(json.dumps({"format": f"t4_scene_dataset.{version}"}))

    with pytest.raises(ValueError, match="re-export"):
        SceneSource(tmp_path)


def test_index_metadata_mismatch_rejected(tmp_path):
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(SceneMetadata("a"), np.array([10]), 0))
    writer.finish()
    path = tmp_path / "index.json"
    index = json.loads(path.read_text())
    index["samples"][0]["tags"] = ["category:edited"]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="metadata differs"):
        SceneSource(tmp_path).get_scene(0)


def test_workers_share_the_primary_snapshot_and_osm_companion(tmp_path):
    from t4scene.data.map import MapData
    from t4scene.protobuf import t4_scene_pb2 as pb

    from tests.fixtures.maps import native_road

    profile = {"mode": "window", "grid": {"interval_ns": 1}}
    coordinator = SceneDatasetWriter(tmp_path, profile=profile)
    samples = []
    for i in range(2):
        worker = SceneDatasetWriter(tmp_path, profile=profile)
        samples.append(
            worker.write(
                T4Scene(
                    SceneMetadata(str(i)),
                    np.array([10]),
                    0,
                    map=MapData(native_road(), scope="full", has_elevation=False),
                ),
                name=str(i),
            )
        )
    for sample in samples:
        coordinator.include_written_sample(*sample)
    coordinator.finish()
    validate_scene_dataset(tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    ((snapshot_id, snapshot_path),) = index["maps"].items()
    (osm_id,) = index["osm_companions"].values()
    assert index["osm_companions"] == {snapshot_id: osm_id}
    assert snapshot_path == f"maps/{snapshot_id}.pb"
    assert {file.name for file in (tmp_path / "maps").iterdir()} == {
        f"{snapshot_id}.pb",
        f"{osm_id}.pb",
    }
    snapshot = pb.MapResource.FromString((tmp_path / snapshot_path).read_bytes())
    assert snapshot.encoding == pb.MapResource.SIMPLE_LANELET2_SNAPSHOT
    with SceneSource(tmp_path) as source:
        assert source.get_scene(0).map.lanelet_map is source.get_scene(1).map.lanelet_map
        osm = source.osm_resource("0")
        assert osm.encoding == pb.MapResource.LANELET2_OSM
        assert osm == source.osm_resource("1")
        assert osm.sha256 == osm_id
        assert source.sample_map_resource_ids(0) == {snapshot_id, osm_id}

    previous = (tmp_path / "index.json").read_bytes()
    incomplete = SceneDatasetWriter(tmp_path, profile=profile)
    sample, snapshot, _ = samples[0]
    with pytest.raises(ValueError, match="requires both a map snapshot and its OSM companion"):
        incomplete.include_written_sample(sample, snapshot, None)
    assert (tmp_path / "index.json").read_bytes() == previous


def test_dataset_rejects_an_osm_companion_for_a_different_map(tmp_path):
    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    for i in range(2):
        native = native_road()
        for point in native.pointLayer:
            point.x += i * 20
        writer.write(
            T4Scene(
                SceneMetadata(str(i)),
                np.array([10]),
                0,
                map=MapData(native, scope="full", has_elevation=False),
            )
        )
    writer.finish()
    index_path = tmp_path / "index.json"
    index = json.loads(index_path.read_text())
    first, second = index["osm_companions"]
    index["osm_companions"][first] = index["osm_companions"][second]
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="OSM companion differs from the paired snapshot"):
        validate_scene_dataset(tmp_path)


def test_a_map_resource_that_is_not_the_one_named_is_rejected(tmp_path):
    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    shifted = native_road()
    for point in shifted.pointLayer:
        point.x += 20
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    for name, native in (("original", native_road()), ("shifted", shifted)):
        data = MapData(native, scope="full", has_elevation=False)
        writer.write(T4Scene(SceneMetadata(name), np.array([10]), 0, map=data))
    writer.finish()
    first, other = (tmp_path / path for path in writer.map_paths.values())
    first.write_bytes(other.read_bytes())
    with pytest.raises(ValueError, match="is not"):
        SceneSource(tmp_path).get_scene(0)


def test_a_conflicting_published_map_resource_is_refused(tmp_path):
    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    data = MapData(native_road(), scope="full", has_elevation=False)
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(SceneMetadata("first"), np.array([10]), 0, map=data))
    path = tmp_path / next(iter(writer.map_paths.values()))
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="conflicting map resource"):
        SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}}).write(
            T4Scene(SceneMetadata("retry"), np.array([10]), 0, map=data), name="retry"
        )
    assert not (tmp_path / "scenes/retry.pb").exists()


def test_unrequested_map_is_not_loaded(tmp_path):
    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(
        T4Scene(
            SceneMetadata("a"),
            np.array([10]),
            0,
            map=MapData(native_road(), scope="full", has_elevation=False),
        )
    )
    writer.finish()
    for path in (tmp_path / "maps").glob("*.pb"):
        path.unlink()
    source = SceneSource(tmp_path)
    assert source.get_scene(0, fields=()).map is None
    with pytest.raises(FileNotFoundError):
        source.get_scene(0, fields={"map"})


def _read_in_spawned_worker(source):
    empty_cache = not source._resources._resources
    scene = source.get_scene(0)
    return empty_cache, scene.scene_metadata.scene_id, scene.map is not None


@pytest.mark.parametrize("with_map", [False, True])
def test_source_can_be_sent_to_spawn_worker(tmp_path, with_map):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(
        T4Scene(
            SceneMetadata("spawn"),
            np.array([10]),
            0,
            map=MapData(native_road(), scope="full", has_elevation=False) if with_map else None,
        )
    )
    writer.finish()
    source = SceneSource(tmp_path)
    source.get_scene(0)  # A populated parent cache must also be excluded.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_read_in_spawned_worker, source).result(timeout=30) == (
            True,
            "spawn",
            with_map,
        )
    assert source.get_scene(0).scene_metadata.scene_id == "spawn"


@pytest.mark.parametrize("mask,expected", [(0o022, 0o644), (0o002, 0o664)])
def test_dataset_files_follow_publication_permissions(tmp_path, mask, expected):
    import os
    import stat

    from t4scene.data.map import MapData

    from tests.fixtures.maps import native_road

    previous = os.umask(mask)
    try:
        writer = SceneDatasetWriter(
            tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}}
        )
        writer.write(
            T4Scene(
                SceneMetadata("permissions"),
                np.array([10]),
                0,
                map=MapData(native_road(), scope="full", has_elevation=False),
            )
        )
        writer.finish(metadata={"source": "test"})
    finally:
        os.umask(previous)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) == 5
    assert all(stat.S_IMODE(p.stat().st_mode) == expected for p in files)


@pytest.mark.parametrize("block", ["route", "traffic_lights"])
def test_invalid_map_association_is_rejected_when_the_map_is_loaded_with_the_block(tmp_path, block):
    """Validate stored IDs even if the Scene is first read without its map."""
    from t4scene.data.route import RouteData, RouteSegment
    from t4scene.data.traffic_light import TrafficLightSequence

    from tests.fixtures.maps import lights, scene_with_native_map

    scene = scene_with_native_map()
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    if block == "route":
        invalid = replace(
            scene,
            routes=replace(scene.routes, rows=[RouteData([RouteSegment([9000])], timestamp_ns=0)]),
        )
        error = "route lane ID 9000"
    else:
        frames = [scene.traffic_lights.at(i) for i in range(len(scene.timestamps_ns))]
        frames[-1] = lights(9000)
        invalid = replace(scene, traffic_lights=TrafficLightSequence.from_frames(frames))
        error = "traffic-light group ID 9000"
    with pytest.raises(ValueError, match=error):
        writer.write(invalid)

    writer.write(scene)
    writer.finish()
    damaged = invalid.to_proto(map_resources=writer._resources)
    # Keep the payload digest valid so this test reaches the association check.
    payload = damaged.SerializeToString()
    (tmp_path / "scenes/0.pb").write_bytes(payload)
    path = tmp_path / "index.json"
    index = json.loads(path.read_text())
    index["samples"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    path.write_text(json.dumps(index))
    source = SceneSource(tmp_path)
    with pytest.raises(ValueError, match=error):
        source.get_scene(0)
    partial = source.get_scene(0, fields={block})
    assert partial.map is None
    unchecked = SceneSource(tmp_path, validate=False)
    assert unchecked.get_scene(0).map is not None


def test_signal_association_requires_the_traffic_light_regulatory_subtype(tmp_path):
    """A matching numeric ID from another regulatory type cannot resolve a light."""
    from tests.fixtures.maps import scene_with_native_map

    scene = scene_with_native_map()
    group = int(scene.traffic_lights.values.group_ids[0])
    scene.map.lanelet_map.regulatoryElementLayer[group].attributes["subtype"] = "right_of_way"
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    with pytest.raises(ValueError, match=f"traffic-light group ID {group}"):
        writer.write(scene)


def test_signal_associations_release_maps_evicted_by_the_source(tmp_path):
    """The association index does not extend the lifetime of decoded native geometry."""
    import gc
    from weakref import ref

    from lanelet2.core import Point3d

    from tests.fixtures.maps import scene_with_native_map

    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    for index in range(4):
        scene = scene_with_native_map()
        scene.scene_metadata = SceneMetadata(str(index))
        scene.map.lanelet_map.add(Point3d(9000 + index, index, 0, 0))
        writer.write(scene, name=str(index))
    writer.finish()
    source = SceneSource(tmp_path, map_cache_size=1)
    maps = [ref(source.get_scene(index).map.lanelet_map) for index in range(4)]
    gc.collect()
    assert sum(native() is not None for native in maps) == 1
    source.close()
    gc.collect()
    assert all(native() is None for native in maps)


def test_index_row_carries_the_annotation_source_and_requires_it(tmp_path):
    meta = SceneMetadata("a", vehicle_id="v1", object_annotation_source="online")
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(meta, np.array([10]), 0))
    writer.finish()
    path = tmp_path / "index.json"
    index = json.loads(path.read_text())
    assert index["samples"][0]["object_annotation_source"] == "online"
    assert SceneSource(tmp_path).get_scene(0).scene_metadata.object_annotation_source == "online"
    del index["samples"][0]["object_annotation_source"]
    path.write_text(json.dumps(index))
    with pytest.raises(KeyError, match="object_annotation_source"):
        SceneSource(tmp_path).get_scene(0)


def test_windows_and_ranges_share_storage_but_not_visibility(tmp_path):
    from e2e_devkit.data.t4.datalists import load_data_list
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.evaluation.closed_loop.episodes import build_data_list

    root = tmp_path / "dataset"
    windows = SceneDatasetWriter(
        tmp_path / "windows", profile={"mode": "window", "grid": {"interval_ns": 1}}
    )
    window = T4Scene(SceneMetadata("decision", "bag"), np.arange(11, dtype=np.int64), 3)
    windows.write(window)
    windows.finish()
    writer = SceneDatasetWriter(root, profile={"mode": "range", "grid": {"interval_ns": 1}})
    for name, n in [("scenario", 12), ("lap", 100)]:
        scene = T4Scene(SceneMetadata(name, "bag"), np.arange(n, dtype=np.int64), 0)
        writer.write(scene, path=f"bag/{n}.pb")
    writer.finish()
    validate_scene_dataset(root)
    with SceneSource(tmp_path / "windows") as source:
        assert source.get_scene(0).current_index == 3
    with SceneSource(root) as source:
        assert len(source.get_scene(0).timestamps_ns) == 12
        assert len(source.get_scene(1).timestamps_ns) == 100
    index = root / "index.json"
    for spans in [
        [RangeRef("decision", 0, 3)],
        [RangeRef("lap", 99, 2)],
        [RangeRef("lap", 1, 3), RangeRef("lap", 1, 3)],
    ]:
        with pytest.raises(ValueError):
            build_data_list(index, spans)
    listing = build_data_list(
        index, [RangeRef("scenario", 0, 12), RangeRef("lap", 5, 10), RangeRef("lap", 40, 40)]
    )
    path = tmp_path / "routes.json"
    listing.write(path)
    with SceneSource(load_data_list(path), history=3) as source:
        assert len(source) == 3
        assert source.get_scene(0).current_index == 0
        segment = source.get_scene(1)
        assert source.sample_metadata(1) == segment.scene_metadata
        assert source.sample_recording_id(1) == "bag"
        assert segment.current_index == 2 and segment.scene_metadata.recording_id == "bag"
        np.testing.assert_array_equal(segment.timestamps_ns, np.arange(3, 15))
        np.testing.assert_array_equal(source.get_scene(2).timestamps_ns, np.arange(38, 80))
    (root / "bag/100.pb").write_bytes(b"changed")
    with SceneSource(path) as source, pytest.raises(ValueError, match="digest"):
        source.get_scene(1)


@pytest.mark.parametrize("path", ["/tmp/escape.pb", "../escape.pb", "maps/map.pb", "index.json"])
def test_scene_path_is_relative_and_cannot_overwrite_resources(tmp_path, path):
    with pytest.raises(ValueError, match="dataset-relative"):
        SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}}).write(
            T4Scene(SceneMetadata("s"), np.arange(2), 0), path=path
        )


@pytest.mark.parametrize("lengths", [(81, 81), (81, 161)])
def test_span_list_lengths_and_reference_reads(tmp_path, lengths):
    from e2e_devkit.data.t4.datalists import RangeDataList, T4DataList
    from e2e_devkit.data.t4.references import RangeRef, WindowRef
    from e2e_devkit.evaluation.closed_loop.episodes import episode_rows

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "range", "grid": {"interval_ns": 1}})
    writer.write(T4Scene(SceneMetadata("drive"), np.arange(300), 0))
    writer.finish()
    index = tmp_path / "index.json"
    refs = [
        RangeRef("drive", 30, lengths[0]),
        RangeRef("drive", 110 if lengths[0] == lengths[1] else 30, lengths[1]),
    ]
    path = RangeDataList(index, refs).write(tmp_path / "lists/rollout.json")
    spec = json.loads(path.read_text())
    if lengths[0] == lengths[1]:
        assert spec["num_rows"] == 81
        assert all("num_rows" not in item for item in spec["spans"])
    else:
        assert "num_rows" not in spec
        assert [item["num_rows"] for item in spec["spans"]] == list(lengths)
    listing = RangeDataList.load(path)
    assert isinstance(listing, T4DataList)
    assert list(listing) == refs
    rows = episode_rows(listing, 0, 1, 1)
    assert len({row.token for row in rows}) == 2
    assert [row.end_row for row in rows] == [ref.stop for ref in refs]
    with SceneSource(path, history=31) as source, SceneSource(index, history=31) as direct:
        with pytest.raises(ValueError, match="anchor_row"):
            direct.read(WindowRef("drive"))
        for i, ref in enumerate(refs):
            actual = source.get_scene(i)
            assert actual.current_index == 30
            np.testing.assert_array_equal(
                actual.timestamps_ns, np.arange(ref.start_row - 30, ref.stop)
            )
            np.testing.assert_array_equal(direct.read(ref).timestamps_ns, actual.timestamps_ns)
    spec["spans"][0]["num_rows"] = 3
    spec["num_rows"] = 81
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="once"):
        RangeDataList.load(path)
    listing.write(path)
    index.write_text(index.read_text() + " ")
    with pytest.raises(ValueError, match="index changed"):
        RangeDataList.load(path)


def test_window_profile_validates_every_sample_before_publication(tmp_path):
    profile = {"mode": "window", "grid": {"interval_ns": 10, "history_steps": 1, "future_steps": 1}}
    writer = SceneDatasetWriter(tmp_path, profile=profile)
    scene = T4Scene(SceneMetadata("a"), np.array([10, 20, 30]), 1)
    writer.write(scene)
    for times, current in [([10, 30, 50], 1), ([10, 20, 30], 0), ([10, 20, 30, 40], 1)]:
        with pytest.raises(ValueError, match="profile"):
            writer.write(T4Scene(SceneMetadata("b"), np.array(times), current))
    assert not (tmp_path / "scenes/1.pb").exists()
    writer.finish()
    with SceneSource(tmp_path) as source:
        assert source.metadata["profile"] == profile
        assert len(source) == 1


def test_range_profile_is_bound_to_the_index_and_required_for_time_lookup(tmp_path):
    from e2e_devkit.data.t4.index import RangeIndex

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "range", "grid": {"interval_ns": 10}})
    writer.write(T4Scene(SceneMetadata("lap"), np.array([100, 110, 120, 130]), 0))
    writer.finish()
    path = tmp_path / "index.json"
    assert RangeIndex(path).rows_for_interval("lap", 101, 131) == (1, 4)
    metadata = tmp_path / "metadata.json"
    for mode in ("window", "range"):
        metadata.write_text(json.dumps({"profile": {"mode": mode, "grid": {"interval_ns": 20}}}))
        for reader in (SceneSource, RangeIndex):
            with pytest.raises(ValueError, match="profile differs"):
                reader(path)
    metadata.unlink()
    with pytest.raises(ValueError, match="metadata.json"):
        SceneSource(path)


def test_a_published_dataset_cannot_change_its_profile(tmp_path):
    profile = {"mode": "window", "grid": {"interval_ns": 10}}
    writer = SceneDatasetWriter(tmp_path, profile=profile)
    writer.write(T4Scene(SceneMetadata("window"), np.array([10, 20]), 0))
    writer.finish()
    index = (tmp_path / "index.json").read_bytes()
    metadata = (tmp_path / "metadata.json").read_bytes()
    other = SceneDatasetWriter(tmp_path, profile={"mode": "range", "grid": {"interval_ns": 10}})
    with pytest.raises(ValueError, match="cannot change the profile"):
        other.finish()
    assert (tmp_path / "index.json").read_bytes() == index
    assert (tmp_path / "metadata.json").read_bytes() == metadata
