"""Windows and intervals cut from stored Scenes (e2e_devkit.data.t4.source / data.t4.stored)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from e2e_devkit.data.t4.datalists import SCENE_IDENTITY_KEY, AnchorDataList
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import SensorRequest, StoredScene, WindowError
from e2e_devkit.data.window_id import parse_window_id, window_id
from e2e_devkit.evaluation.open_loop.pipeline import _shard
from tests.fixtures.datalist import identified
from tests.fixtures.scene import N_FRAMES, edit_recording, make_scene, window_manifest


@pytest.fixture
def listing(tmp_path):
    scene = make_scene(tmp_path)
    other = make_scene(tmp_path, name="scene-001", with_gt=False)
    rows = [(p.relative_to(tmp_path).as_posix(), f) for p in (scene, other) for f in (20, 40)]
    return identified(root=tmp_path, rows=rows, manifest=window_manifest(4, 6))


def _window_id(listing, recording, frame):
    """The id of a window: the version is the digest the list recorded for its recording."""
    return f"{recording}@{frame}@{listing.manifest[SCENE_IDENTITY_KEY][recording][:12]}"


def _source(listing, **kwargs):
    return SceneSource(listing, verify_scenes=False, **kwargs)


@pytest.mark.parametrize("resource", ["maps/custom.pb", f"maps/{'a' * 64}.pb"])
def test_rank_assignment_reads_only_the_recording_indices(listing, resource):
    index = listing.dataset.path
    document = json.loads(index.read_text())
    digest = "a" * 64
    document["samples"][0]["map_id"] = digest
    document["maps"] = {digest: resource}
    index.write_text(json.dumps(document))
    for name in listing.scene_dirs:
        (listing.absolute_scene_dir(name) / "t4scene/scene.pb").unlink()
    listing = AnchorDataList.from_dataset(index, listing.rows, manifest=listing.manifest)
    with _source(listing) as source:
        assert [source.sample_map_key(i) for i in range(len(source))] == [
            digest,
            digest,
            None,
            None,
        ]
        assert sorted(_shard(source, i, 2) for i in range(2)) == [[0, 1], [2, 3]]


def test_mapless_and_invalid_indexed_map_id(listing):
    (listing.absolute_scene_dir(listing.scene_dirs[0]) / "t4scene/scene.pb").unlink()
    with _source(listing) as source:
        assert source.sample_map_key(0) is None
    index = listing.dataset.path
    document = json.loads(index.read_text())
    document["samples"][0]["map_id"] = "bad digest"
    index.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="map IDs must be SHA-256"):
        AnchorDataList.from_dataset(index, listing.rows)


def test_a_window_is_the_stored_rows_around_its_frame_in_current_ego_axes(listing):
    with _source(listing) as source:
        window = source.get_scene(0)
        assert source.osm_resource(window.scene_metadata.scene_id) is None
        window.validate()
        recording, frame = listing[0]
        assert window.scene_metadata.scene_id == _window_id(listing, recording, frame)
        assert window.scene_metadata.recording_id == recording
        assert len(window.timestamps_ns) == 4 + 6 and window.current_index == 3
        stored = source.stored(recording)
        row = stored.row(frame)
        np.testing.assert_array_equal(window.timestamps_ns, stored.times_ns[row - 3 : row + 7])
        poses = np.asarray(window.ego.poses_3d)
        np.testing.assert_allclose(poses[window.current_index], np.eye(4), atol=1e-9)
        # The fixture's ego drives +x: earlier rows lie behind the current ego.
        assert poses[0][0, 3] < 0 < poses[-1][0, 3]


def test_sensors_are_read_at_their_steps_only(listing):
    request = SensorRequest(lidar=(-1, 0))
    with _source(listing, sensors=request) as source:
        window = source.get_scene(0)
    carried = [i for i, sweep in enumerate(window.lidar) if sweep is not None]
    assert carried == [2, 3]
    assert all(window.lidar[i].lidar_pc.shape[1] == 5 for i in carried)


def test_fields_limit_what_is_decoded(listing):
    with _source(listing) as source:
        bare = source.get_scene(0, fields=("ego",))
    assert bare.annotations is None and bare.ego is not None


def test_a_window_past_the_recording_is_refused(listing):
    edge = identified(
        root=listing.root,
        rows=[(listing[0][0], N_FRAMES - 2)],
        manifest=listing.manifest,
    )
    with _source(edge) as source, pytest.raises(WindowError):
        source.get_scene(0)


@pytest.mark.parametrize(
    "start, stop, current, sensors",
    [
        # history 4: the step -5 is one row before the window
        (0, 12, 3, SensorRequest(lidar=(-5, 0))),
        (0, 12, 3, SensorRequest(lidar=(9,))),
        # the current row is the first row, as in a range read: step -1 would wrap
        (0, 12, 0, SensorRequest(lidar=(-1, 0))),
        (0, 12, 0, SensorRequest(cameras={"CAM_FRONT": (-1, 0)})),
    ],
)
def test_a_sensor_step_outside_the_window_is_refused(listing, start, stop, current, sensors):
    recording, _ = listing[0]
    stored = StoredScene(listing.root / recording, recording)
    with pytest.raises(WindowError, match="sensor steps"):
        stored.read(start, stop, current, sensors=sensors)
    stored.close()


def test_the_cache_is_bounded_and_does_not_cross_into_a_worker(listing):
    with _source(listing, scene_cache_size=1) as source:
        source.get_scene(0)
        source.get_scene(2)  # the other scene evicts the first
        assert list(source._stored) == [listing[2][0]]
        worker = pickle.loads(pickle.dumps(source))
        assert not worker._stored
        np.testing.assert_array_equal(
            worker.get_scene(1).timestamps_ns, source.get_scene(1).timestamps_ns
        )


def test_rebuilding_a_stored_scene_changes_the_id_of_its_windows(listing):
    from dataclasses import replace

    recording, frame = listing[0]
    with _source(listing) as source:
        before = source.get_scene(0).scene_metadata.scene_id
    assert before == _window_id(listing, recording, frame)

    edit_recording(
        listing.absolute_scene_dir(recording),
        lambda scene: replace(scene, scene_metadata=replace(scene.scene_metadata, tags=("a:b",))),
    )
    with _source(listing) as source, pytest.raises(ValueError, match="differs from the indexed"):
        source.get_scene(0)
    rebuilt = identified(root=listing.root, rows=listing.rows, manifest=listing.manifest)
    with _source(rebuilt) as source:
        after = source.get_scene(0).scene_metadata.scene_id
    # The same window of a different build: same recording and frame, another version.
    assert after != before and after.startswith(f"{recording}@{frame}@")
    assert after.split("@")[-1] != before.split("@")[-1]


def test_a_source_given_a_list_object_has_a_snapshot_of_its_rows(listing):
    """No index file of its own: the rows and the addressed dataset identify it."""
    with _source(listing) as source:
        same = source.snapshot()
    with _source(listing) as source:
        assert source.snapshot() == same
    fewer = identified(root=listing.root, rows=list(listing.rows)[:-1], manifest=listing.manifest)
    with _source(fewer) as source:
        assert source.snapshot() != same


def test_scene_groups_keep_each_scene_s_rows(listing):
    with _source(listing) as source:
        assert source.scene_groups() == ([0, 1], [2, 3])


def test_a_list_thinned_to_no_rows_has_no_scene_groups(tmp_path):
    """Thinning a stride-1 list can leave no centre and no recording: no group, not one empty."""
    scene = make_scene(tmp_path)
    rows = [(scene.relative_to(tmp_path).as_posix(), frame) for frame in (4, 5, 6, 7)]
    empty = identified(root=tmp_path, rows=rows, manifest=window_manifest(4, 6))
    empty = empty.with_center_stride(5)
    assert len(empty.rows) == 0
    with _source(empty) as source:
        assert source.scene_groups() == ()


def test_a_written_list_is_an_index_the_source_reads(listing, tmp_path):
    import json

    path = listing.write(tmp_path / "index.json")
    assert json.loads(path.read_text())["format"] == "t4_anchor_list.v1"
    with SceneSource(path, verify_scenes=False) as source:
        assert len(source) == len(listing)
        recording, frame = listing[1]
        assert source.get_scene(1).scene_metadata.scene_id == _window_id(listing, recording, frame)
        assert source.sample_metadata(1).scene_id == _window_id(listing, recording, frame)


def test_stored_window_retains_its_observations_and_anchor(listing, tmp_path):
    """Stored sensor-free windows retain their original Scene contents."""
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    with _source(listing) as source:
        cut = source.get_scene(0, fields=("ego", "annotations"))
    dataset = tmp_path / "dataset"
    writer = SceneDatasetWriter(
        dataset, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(cut)
    writer.finish()
    with SceneSource(dataset, verify_scenes=False) as source:
        assert len(source) == 1
        stored = source.get_scene(0)
        assert stored.scene_metadata == cut.scene_metadata
        np.testing.assert_array_equal(stored.timestamps_ns, cut.timestamps_ns)
        np.testing.assert_allclose(
            np.asarray(stored.ego.poses_3d), np.asarray(cut.ego.poses_3d), atol=1e-12
        )
        assert source.scene_groups() == ([0],)


def test_a_sensor_request_normalizes_cameras_and_steps():
    from e2e_devkit.data.t4.stored import SensorRequest

    request = SensorRequest(cameras={"cam_front": range(-3, 1), "CAM_BACK": [0]}, lidar=[-1, 0])
    assert request.cameras == {"CAM_FRONT": (-3, -2, -1, 0), "CAM_BACK": (0,)}
    assert request.lidar == (-1, 0)
    assert request.image_size_hw is None
    with pytest.raises(ValueError, match="unique"):
        SensorRequest(cameras={"cam_front": [0], "CAM_FRONT": [0]})


def test_an_anchor_carries_its_rows_tags_in_metadata(listing):
    from e2e_devkit.data.t4.tag_sets import TagInterval, TagSet

    with _source(listing) as plain:
        recording, frame = listing[0]
        stored = plain.stored(recording)
        now = int(stored.times_ns[stored.row(frame)])
        vehicle = stored.vehicle_id
    assert vehicle is not None
    stop = TagInterval(now, now + 1, [("event", "stop")])
    tag_sets = [
        TagSet("test", "1", vehicle, [stop]),
        TagSet("test", "1", "another-vehicle", [stop]),  # never reaches these scenes
    ]
    with _source(listing, scene_tags=tag_sets) as source:
        assert source.sample_metadata(0).tags == ("event:stop",)
        assert source.sample_metadata(0).vehicle_id == vehicle
        assert source.get_scene(0).scene_metadata.tags == source.sample_metadata(0).tags


DIGEST = "0123456789abcdef" * 4


def test_a_window_id_round_trips_and_keeps_twelve_digest_characters():
    value = window_id("fleet/car@a/2026-01-01", 40, DIGEST)
    assert value == "fleet/car@a/2026-01-01@40@0123456789ab"
    # A recording may contain the separator itself.
    assert parse_window_id(value) == ("fleet/car@a/2026-01-01", 40, "0123456789ab")


def test_two_builds_of_a_scene_give_two_ids_for_the_same_window():
    assert window_id("rec", 3, DIGEST) != window_id("rec", 3, "f" * 64)


@pytest.mark.parametrize(
    "value",
    ["rec@3", "rec@3@abc", "rec@x@0123456789ab", "@3@0123456789ab", "rec@3@0123456789AB", "rec"],
)
def test_anything_but_a_versioned_window_id_is_refused(value):
    with pytest.raises(ValueError, match="not a window id"):
        parse_window_id(value)


def test_a_version_must_come_from_a_hex_digest():
    with pytest.raises(ValueError, match="not a content digest"):
        window_id("rec", 3, "digest")
