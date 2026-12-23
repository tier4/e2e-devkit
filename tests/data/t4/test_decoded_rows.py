"""Overlapping indexed range windows share a decode without changing a Scene."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence
from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence
from t4scene.protobuf import t4_scene_pb2
from t4scene.protobuf.arrays import array_from_proto, array_to_proto, spec_for

from e2e_devkit.data.t4.datalists import AnchorDataList
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import StoredScene
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from tests.fixtures.scene import make_scene

_RANGE_ID = "test-range"
_INTERVAL_NS = 100_000_000
_FIELDS = frozenset({"ego", "annotations", "route", "goal", "traffic_lights"})


@pytest.fixture
def flat_range(tmp_path, request):
    count = getattr(request, "param", 18)
    timestamps = 1_700_000_000_000_000_000 + np.arange(count, dtype=np.int64) * _INTERVAL_NS
    poses = np.repeat(np.eye(4)[None, :, :], count, axis=0)
    angle = np.arange(count) / 5
    poses[:, 0, 0] = poses[:, 1, 1] = np.cos(angle)
    poses[:, 1, 0] = np.sin(angle)
    poses[:, 0, 1] = -np.sin(angle)
    poses[:, 0, 3] = np.arange(count) * 2
    poses[:, 1, 3] = np.arange(count)
    goal = np.ma.array(poses.copy(), mask=False)
    goal.mask[5] = True

    def observations(i):
        if i == 5:
            return None
        n = i % 3
        return Objects(
            boxes=BoxObjects(
                positions=np.tile([20.0, 9.0, 0.5], (n, 1)),
                dimensions=np.tile([1.8, 4.2, 1.5], (n, 1)),
                headings=np.zeros(n),
                labels=np.full(n, 2, dtype=np.int64),
                track_ids=tuple(f"track-{j}" for j in range(n)),
            ),
            timestamp_ns=int(timestamps[i]) - 7,
        )

    route_a = RouteData([RouteSegment([7, 8], 7)], timestamp_ns=int(timestamps[0]) - 11)
    route_b = RouteData([RouteSegment([9], 9)], timestamp_ns=int(timestamps[6]) - 13)
    scene = T4Scene(
        SceneMetadata(_RANGE_ID, "recording", object_annotation_source="online"),
        timestamps,
        0,
        frame_indices=np.arange(100, 100 + count, dtype=np.int64),
        ego=EgoSequence(
            poses_3d=poses,
            odometry_timestamps_ns=timestamps,
            shape=EgoShape(length=4.8, width=1.9),
        ),
        annotations=ObjectSequence.from_frames([observations(i) for i in range(count)]),
        routes=RouteSequence.from_samples([route_a] * 5 + [None] + [route_b] * (count - 6)),
        traffic_lights=TrafficLightSequence(
            values=TrafficLights(),
            group_offsets=np.zeros(count + 1, dtype=np.int64),
            available=np.zeros(count, dtype=np.bool_),
        ),
        goal_poses_3d=goal,
        global_origin_3d=np.eye(4),
    )
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "range", "grid": {"interval_ns": _INTERVAL_NS}}
    )
    writer.write(scene, path="range.pb")
    writer.finish()
    return tmp_path / "index.json", tmp_path / "range.pb"


def _bytes(scene):
    return scene.to_proto().SerializeToString(deterministic=True)


def test_anchor_windows_can_keep_stored_axes(flat_range):
    index, path = flat_range
    selected = AnchorDataList.from_dataset(index, [(_RANGE_ID, 6)])
    with (
        SceneSource(selected, history=3, future=3, reanchor=False) as stored_axes,
        SceneSource(selected, history=3, future=3) as anchor_axes,
        closing(StoredScene(path)) as direct,
    ):
        actual = stored_axes.get_scene(0, fields=_FIELDS)
        reference = direct.read(4, 10, 6, fields=_FIELDS)
        assert actual.scene_metadata == anchor_axes.sample_metadata(0)
        assert actual.current_index == 2
        np.testing.assert_array_equal(actual.timestamps_ns, reference.timestamps_ns)
        np.testing.assert_array_equal(actual.ego.poses_3d, reference.ego.poses_3d)
        np.testing.assert_array_equal(actual.global_origin_3d, reference.global_origin_3d)
        assert _bytes(actual.reanchor()) == _bytes(anchor_axes.get_scene(0, fields=_FIELDS))
        assert stored_axes.get_scene(0, fields={"goal"}).ego is None

    with pytest.raises(ValueError, match="reanchor"):
        SceneSource(selected, reanchor="false")


@pytest.mark.parametrize("validate", [False, True])
def test_overlapping_windows_share_one_decode_and_keep_original_bytes(
    flat_range, monkeypatch, validate
):
    index, path = flat_range
    calls = []
    from_proto = T4Scene.from_proto

    def count_decode(message, **kwargs):
        calls.append(kwargs["rows"])
        return from_proto(message, **kwargs)

    with (
        closing(StoredScene(path, validate=validate)) as direct,
        SceneSource(index, history=3, future=3, validate=validate) as source,
    ):
        expected = [_bytes(direct.window(i, 3, 3, fields=_FIELDS)) for i in (5, 6, 7)]
        expected_map_only = _bytes(direct.window(6, 3, 3, fields={"map"}))
        monkeypatch.setattr(T4Scene, "from_proto", staticmethod(count_decode))

        first = source.window(_RANGE_ID, 5, fields=_FIELDS)
        assert _bytes(source.window(_RANGE_ID, 6, fields={"map"})) == expected_map_only
        second = source.window(_RANGE_ID, 6, fields=_FIELDS)
        third = source.window(_RANGE_ID, 7, fields=_FIELDS)

    assert [_bytes(first), _bytes(second), _bytes(third)] == expected
    # One shared structural decode, plus the separate map prefetch projection.
    assert len(calls) == 2


@pytest.mark.parametrize("flat_range", [18, 1000], indirect=True)
def test_editing_returned_window_does_not_change_other_windows(flat_range):
    index, path = flat_range
    with (
        closing(StoredScene(path)) as direct,
        SceneSource(index, history=3, future=3) as source,
    ):
        expected = [_bytes(direct.read(i, i + 6, i + 2, fields=_FIELDS)) for i in (3, 4)]
        stored = source.stored(_RANGE_ID)
        edited = stored.read(3, 9, 5, fields=_FIELDS)
        neighbor = stored.read(4, 10, 6, fields=_FIELDS)
        fill = neighbor.goal_poses_3d.fill_value
        edited.goal_poses_3d.fill_value = -99
        assert neighbor.goal_poses_3d.fill_value == fill
        assert stored.read(4, 10, 6, fields=_FIELDS).goal_poses_3d.fill_value == fill
        edited.ego.shape.length = 99
        edited.routes.rows[0].timestamp_ns = 999
        edited.routes.rows[0].segments[0].preferred_lane_id = 8
        edited.routes.indices[:] = -1
        edited.annotations.box_offsets[2] = 0
        lights = edited.traffic_lights.values
        assert lights.group_ids is None
        lights.timestamp_ns = 999
        origin = edited.global_origin_3d
        with pytest.raises(ValueError, match="WRITEABLE"):
            origin.setflags(write=True)
        origin.shape = (16,)

        assert [_bytes(stored.read(i, i + 6, i + 2, fields=_FIELDS)) for i in (3, 4)] == expected


@pytest.mark.parametrize("corruption", ["timestamp", "packed_offset"])
def test_validation_checks_requested_rows_not_the_whole_range(flat_range, corruption):
    index, path = flat_range
    wire = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
    with closing(StoredScene(path)) as direct:
        rows = direct.rows
        expected = _bytes(direct.read(3, 9, 5, fields=_FIELDS))
    if corruption == "timestamp":
        spec = spec_for(wire, "timestamps_ns")
        timestamps = array_from_proto(wire.timestamps_ns, spec).copy()
        timestamps[-2] += 1
        wire.timestamps_ns.CopyFrom(array_to_proto(timestamps, spec))
        error = "timestamps must be equally spaced"
    else:
        spec = spec_for(wire.annotations, "box_offsets")
        offsets = array_from_proto(wire.annotations.box_offsets, spec).copy()
        offsets[-2] = offsets[-3] - 1
        wire.annotations.box_offsets.CopyFrom(array_to_proto(offsets, spec))
        error = "box offsets must be increasing boundaries"
    payload = wire.SerializeToString(deterministic=True)
    path.write_bytes(payload)
    doc = json.loads(index.read_bytes())
    doc["samples"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    index.write_text(json.dumps(doc))

    with SceneSource(index, validate=True) as source:
        stored = source.stored(_RANGE_ID)
        assert _bytes(stored.read(3, 9, 5, fields=_FIELDS)) == expected
        with pytest.raises(ValueError, match=error):
            stored.read(12, rows, 14, fields=_FIELDS)
        assert _bytes(stored.read(3, 9, 5, fields=_FIELDS)) == expected


@pytest.mark.parametrize("flat_range", [1000], indirect=True)
def test_sparse_windows_do_not_retain_a_previous_large_block(flat_range):
    index, path = flat_range
    with (
        closing(StoredScene(path)) as direct,
        SceneSource(index, history=3, future=3) as source,
    ):
        expected = [_bytes(direct.read(i, i + 5, i + 2, fields=_FIELDS)) for i in (3, 4)]
        stored = source.stored(_RANGE_ID)
        stored.read(0, 200, 10, fields=_FIELDS)
        windows = [stored.read(i, i + 5, i + 2, fields=_FIELDS) for i in (3, 4)]
    assert [_bytes(window) for window in windows] == expected

    # A window remains usable after the source cache closes but must not pin the recording.
    for column in (windows[0].ego.poses_3d, windows[0].goal_poses_3d.mask):
        limit = 4 * column.nbytes
        owner = column
        while isinstance(owner, np.ndarray) and owner.base is not None:
            owner = owner.base
        size = owner.nbytes if isinstance(owner, np.ndarray) else len(owner)
        assert size <= limit
        with pytest.raises(ValueError, match="WRITEABLE"):
            column.setflags(write=True)
        assert isinstance(owner, bytes)
        with pytest.raises(ValueError, match="WRITEABLE"):
            np.frombuffer(owner, dtype=column.dtype).setflags(write=True)


def test_warm_cache_does_not_turn_boolean_bounds_into_row_indices(flat_range):
    index, _ = flat_range
    with SceneSource(index) as source:
        stored = source.stored(_RANGE_ID)
        stored.read(0, 3, 0, fields=_FIELDS)
        with pytest.raises(ValueError, match="current_index must identify a timestamp"):
            stored.read(0, 3, False, fields=_FIELDS)
        for bounds in ((False, 3, 1), (0, np.bool_(True), 0)):
            with pytest.raises(TypeError, match="window rows must be integers"):
                stored.read(*bounds, fields=_FIELDS)


def test_a_block_is_validated_once_and_windows_equal_per_window_validation(flat_range, monkeypatch):
    index, path = flat_range
    with closing(StoredScene(path, validate=True)) as direct:
        expected = [_bytes(direct.window(i, 3, 3, fields=_FIELDS)) for i in (5, 6, 7)]
    calls = []
    validate = T4Scene.validate
    monkeypatch.setattr(
        T4Scene, "validate", lambda self: (calls.append(len(self.timestamps_ns)), validate(self))
    )
    with SceneSource(index, history=3, future=3, validate=True) as source:
        actual = [_bytes(source.window(_RANGE_ID, i, fields=_FIELDS)) for i in (5, 6, 7)]
    assert actual == expected
    # Windows are 6 rows; the one longer decode is the shared block. Reanchoring validates its own result.
    assert len([rows for rows in calls if rows > 6]) == 1


@pytest.mark.parametrize("validate", [False, True])
def test_a_recording_window_equals_the_unshared_read_and_shares_its_decode(tmp_path, validate):
    from e2e_devkit.data.t4.stored import StoredScene as Stored
    from tests.fixtures.datalist import identified

    directory = make_scene(tmp_path)
    name = directory.relative_to(tmp_path).as_posix()
    data_list = identified(tmp_path, [(name, 5)])
    with (
        closing(Stored(directory, name, validate=validate)) as direct,
        SceneSource(data_list, history=3, future=3, validate=validate) as source,
    ):
        stored = source.stored(name)
        assert stored.is_recording and stored._share_rows
        direct._share_rows = False
        for row in (5, 6, 7):
            assert _bytes(stored.window(row, 3, 3, fields=_FIELDS)) == _bytes(
                direct.window(row, 3, 3, fields=_FIELDS)
            )
        assert stored._row_cache is not None and stored._row_cache[3] is not None


def test_a_corrupt_row_fails_the_windows_that_contain_it_after_a_validated_block(flat_range):
    index, path = flat_range
    wire = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
    spec = spec_for(wire, "timestamps_ns")
    timestamps = array_from_proto(wire.timestamps_ns, spec).copy()
    timestamps[8] += 1
    wire.timestamps_ns.CopyFrom(array_to_proto(timestamps, spec))
    payload = wire.SerializeToString(deterministic=True)
    path.write_bytes(payload)
    doc = json.loads(index.read_bytes())
    doc["samples"][0]["sha256"] = hashlib.sha256(payload).hexdigest()
    index.write_text(json.dumps(doc))
    with SceneSource(index, validate=True) as source:
        stored = source.stored(_RANGE_ID)
        # The block containing row 8 fails to validate; windows without it still read.
        stored.read(2, 6, 4, fields=_FIELDS)
        stored.read(3, 7, 5, fields=_FIELDS)
        for start in (5, 7):
            with pytest.raises(ValueError, match="equally spaced"):
                stored.read(start, start + 4, start + 1, fields=_FIELDS)
