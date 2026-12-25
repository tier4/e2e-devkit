"""End-to-end checks for the official open-loop list source."""

import json
import os
import shutil

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene

from e2e_devkit.data.t4.datalists import T4DataList
from e2e_devkit.data.t4.references import AnchorRef, RangeRef, WindowRef
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.evaluation.open_loop.datalist import (
    OpenLoopCase,
    OpenLoopDataList,
    write_data_list,
)
from e2e_devkit.evaluation.runtime.construction import factory


def test_portable_selection_across_datasets_and_report_ids(tmp_path):
    root = tmp_path / "release"
    for name, stamp in [("a", 10), ("b", 20)]:
        writer = SceneDatasetWriter(
            root / name, profile={"mode": "window", "grid": {"interval_ns": 1}}
        )
        writer.write(
            T4Scene(
                SceneMetadata("same", name, tags=("category:turn",)), np.arange(stamp, stamp + 3), 1
            )
        )
        writer.finish()
    path = root / "lists/open_loop.json"
    write_data_list(
        path,
        {key: root / key / "index.json" for key in ("a", "b")},
        [
            OpenLoopCase("first", "b", WindowRef("same")),
            OpenLoopCase("second", "a", WindowRef("same")),
        ],
    )
    moved = tmp_path / "moved"
    shutil.move(root, moved)
    path = moved / "lists/open_loop.json"
    source = factory(
        {
            "factory": "e2e_devkit.evaluation.open_loop.datalist:OpenLoopDataList",
            "kwargs": {"path": path},
        }
    )
    try:
        assert len(source) == 2
        assert [source.sample_recording_id(i) for i in range(2)] == ["b", "a"]
        assert source.sample_map_key(0) is None
        assert source.osm_resource("second") is None
        for i, (case, stamp) in enumerate([("first", 21), ("second", 11)]):
            scene = source.get_scene(i, fields=())
            assert scene.scene_metadata == source.sample_metadata(i)
            assert scene.scene_metadata.scene_id == case
            assert scene.timestamps_ns[scene.current_index] == stamp
    finally:
        source.close()
    (moved / "a/index.json").write_text("{}")
    with pytest.raises(ValueError, match="index changed"):
        OpenLoopDataList(path)


def test_selection_rejects_wrong_units_and_ambiguous_identity(tmp_path):
    writer = SceneDatasetWriter(tmp_path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    for name in ("a", "b"):
        writer.write(
            T4Scene(SceneMetadata(name), np.arange(3), 1),
        )
    writer.finish()
    index = tmp_path / "index.json"
    path = tmp_path / "selection.json"
    with pytest.raises(ValueError, match="overwrite"):
        write_data_list(index, {"d": index}, [])
    for cases in [
        [],
        [("id", "d", "range")],
        [("id", "d", "missing")],
        [("id", "unknown", "a")],
        [("x", "d", "a"), ("x", "d", "b")],
        [("x", "d", "a"), ("y", "d", "a")],
    ]:
        with pytest.raises(ValueError):
            write_data_list(
                path, {"d": index}, [OpenLoopCase(i, d, WindowRef(scene)) for i, d, scene in cases]
            )
        assert not path.exists()
    write_data_list(path, {"d": index}, [OpenLoopCase("id", "d", WindowRef("a"))])
    data = json.loads(path.read_text())
    data["cases"][0]["anchor_row"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="already has an anchor"):
        OpenLoopDataList(path)


def test_mixed_windows_and_multiple_anchors_share_one_range(tmp_path):
    from dataclasses import replace

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.evaluation.closed_loop.episodes import build_data_list
    from tests.fixtures.scene import video_scene

    drive = replace(
        video_scene(with_camera=False),
        scene_metadata=SceneMetadata("drive", "bag", tags=("road:urban",)),
    )
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "range", "grid": {"interval_ns": 100000000}}
    )
    writer.write(drive)
    writer.finish()
    writer = SceneDatasetWriter(
        tmp_path / "windows", profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(replace(drive, scene_metadata=SceneMetadata("stored", "bag")))
    writer.finish()
    index = tmp_path / "index.json"
    path = tmp_path / "open.json"
    cases = [
        OpenLoopCase("a", "d", AnchorRef("drive", 2)),
        OpenLoopCase("stored", "w", WindowRef("stored")),
        OpenLoopCase("b", "d", AnchorRef("drive", 5)),
    ]
    datasets = {"d": index, "w": tmp_path / "windows/index.json"}
    write_data_list(path, datasets, cases, history=3, future=2)
    source = OpenLoopDataList.load(path)
    assert isinstance(source, T4DataList)
    assert list(source) == cases
    with pytest.raises(ValueError, match="cannot overwrite its dataset index"):
        source.write(index)
    moved = source.write(tmp_path / "elsewhere" / "same.json")
    copied = OpenLoopDataList.load(moved)
    assert list(copied) == cases
    copied.close()
    try:
        first = source.get_scene(0, fields={"map"})
        assert first.current_index == 2
        assert first.scene_metadata == source.sample_metadata(0)
        assert first.scene_metadata.scene_id == "a"
        assert tuple(first.scene_metadata.tags) == ("road:urban",)
        assert source.sample_recording_id(0) == "bag"
        assert source.osm_resource("a") is None
        np.testing.assert_array_equal(first.timestamps_ns, drive.timestamps_ns[:5])
        np.testing.assert_allclose(first.ego.poses[2], 0, atol=1e-6)
        original = source.get_scene(1)
        assert original.current_index == drive.current_index
        np.testing.assert_array_equal(original.timestamps_ns, drive.timestamps_ns)
        second = source.get_scene(2)
        assert second.scene_metadata.scene_id == "b"
        np.testing.assert_array_equal(second.timestamps_ns, drive.timestamps_ns[3:8])
        np.testing.assert_allclose(second.ego.poses[2], 0, atol=1e-6)
        again = source.get_scene(0)
        np.testing.assert_array_equal(again.ego.poses, first.ego.poses)
    finally:
        source.close()
    for key in ("history", "future"):
        with pytest.raises(ValueError, match=key):
            write_data_list(path, datasets, cases, **{key: None})
    selection = build_data_list(index, [RangeRef("drive", 5, 3)])
    with SceneSource(selection, history=3, future=2) as selected:
        np.testing.assert_array_equal(selected.get_scene(0).timestamps_ns, second.timestamps_ns)
    for invalid in [0, len(drive.timestamps_ns) - 2, True, 2]:
        with pytest.raises(ValueError):
            write_data_list(
                path,
                {"d": index},
                [cases[0], OpenLoopCase("other", "d", AnchorRef("drive", invalid))],
                history=3,
                future=2,
            )


def test_ranks_record_the_list_they_sharded_and_a_regenerated_list_changes_it(tmp_path):
    """Every rank records one snapshot of the list; a list regenerated at the same path records
    another.
    """
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
    from e2e_devkit.evaluation.open_loop.pipeline import ScenePrefetcher

    writer = SceneDatasetWriter(
        tmp_path / "data", profile={"mode": "window", "grid": {"interval_ns": 1}}
    )
    for name in ("one", "two"):
        writer.write(T4Scene(SceneMetadata(name, name), np.arange(3), 1))
    writer.finish()
    path = tmp_path / "list.json"
    indexes = {"d": tmp_path / "data/index.json"}

    def recorded(rank):
        config = SceneOpenLoopConfig(
            source={
                "factory": "e2e_devkit.evaluation.open_loop.datalist:OpenLoopDataList",
                "kwargs": {"path": str(path)},
            },
            driver={},
            output=str(tmp_path),
            rank=rank,
            world_size=2,
            evaluators={"departure": {"type": "departure"}},
        )
        with ScenePrefetcher(config, {}) as source:
            return source.input

    write_data_list(path, indexes, [OpenLoopCase("a", "d", WindowRef("one"))])
    before = recorded(0)
    assert recorded(1) == before and before["size"] == 1 and before["identity"]
    write_data_list(path, indexes, [OpenLoopCase("a", "d", WindowRef("two"))])
    after = recorded(0)
    assert after["size"] == 1 and after["identity"] != before["identity"]


def _two_windows(path):
    writer = SceneDatasetWriter(path, profile={"mode": "window", "grid": {"interval_ns": 1}})
    for name in ("one", "two"):
        writer.write(T4Scene(SceneMetadata(name, name), np.arange(3), 1))
    writer.finish()
    return path / "index.json"


def _rank_input(source, rank):
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
    from e2e_devkit.evaluation.open_loop.pipeline import ScenePrefetcher

    config = SceneOpenLoopConfig(
        source={"factory": source},
        driver={},
        output="unused",
        rank=rank,
        world_size=2,
        evaluators={"departure": {"type": "departure"}},
    )
    with ScenePrefetcher(config, {}) as prefetcher:
        return prefetcher.input, prefetcher.indices


def test_a_missing_window_of_another_rank_does_not_stop_a_rank(tmp_path, monkeypatch):
    """A direct SceneSource over stored windows: the window is a case that fails where it is read,
    and its snapshot records it as missing.
    """
    from e2e_devkit.data.t4.source import SceneSource

    index = _two_windows(tmp_path / "data")
    (second,) = [row["path"] for row in json.loads(index.read_text())["samples"][1:]]
    (index.parent / second).unlink()
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory", lambda *a, **k: SceneSource(index)
    )
    record, indices = _rank_input("unused", 0)
    assert record["size"] == 2 and record["identity"] and indices == [0]


def test_a_data_list_window_rewritten_at_the_same_path_is_another_input(tmp_path, monkeypatch):
    """`SceneSource(AnchorDataList.load(path))`: the same anchors and index with another future
    length are other windows.
    """
    from e2e_devkit.data.t4.datalists import AnchorDataList
    from e2e_devkit.data.t4.source import SceneSource
    from tests.fixtures.closed_loop import closed_loop_listing
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import window_manifest

    rows = closed_loop_listing(tmp_path, 3).rows
    listing = tmp_path / "list.json"
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda *a, **k: SceneSource(AnchorDataList.load(listing)),
    )
    recorded = []
    for future in (6, 1):
        identified(tmp_path / "root", rows, manifest=window_manifest(2, future)).write(listing)
        recorded.append(_rank_input("unused", 0)[0])
    assert recorded[0]["identity"] != recorded[1]["identity"]


def test_a_stored_window_replaced_under_an_unchanged_list_is_another_input(tmp_path):
    """`validate: false` does not check the payload against the index, so the snapshot has to see
    it.
    """
    data = tmp_path / "data"
    index = _two_windows(data)
    path = tmp_path / "list.json"
    write_data_list(path, {"d": index}, [OpenLoopCase("a", "d", WindowRef("two"))])
    with_snapshot = OpenLoopDataList(path, validate=False)
    before = with_snapshot.snapshot()
    with_snapshot.close()
    other = SceneDatasetWriter(
        tmp_path / "other", profile={"mode": "window", "grid": {"interval_ns": 1}}
    )
    other.write(T4Scene(SceneMetadata("two", "two"), np.arange(5), 1))
    other.finish()
    (replacement,) = (tmp_path / "other").glob("**/*.pb") or ()
    target = [
        row["path"] for row in json.loads(index.read_text())["samples"] if row["scene_id"] == "two"
    ][0]
    (data / target).write_bytes(replacement.read_bytes())
    after = OpenLoopDataList(path, validate=False)
    try:
        assert after.snapshot() != before
    finally:
        after.close()


def test_a_storage_root_repointed_between_two_opens_gives_two_snapshots(tmp_path):
    """Each Source stats the root it resolved when it opened, not the one the symlink names now."""
    import shutil

    from e2e_devkit.data.t4.source import SceneSource

    v1 = tmp_path / "v1"
    index = _two_windows(v1)
    v2 = tmp_path / "v2"
    shutil.copytree(v1, v2)
    for payload in v2.glob("**/*.pb"):
        # A rewrite can land on the same coarse clock tick as the copy; move the mtime itself.
        stat = payload.stat()
        os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    (tmp_path / "view").mkdir()
    spec = json.loads(index.read_text())
    spec["storage_root"] = "link"
    shutil.copy(v1 / "metadata.json", tmp_path / "view/metadata.json")
    (tmp_path / "view/index.json").write_text(json.dumps(spec))
    link = tmp_path / "view/link"
    link.symlink_to(v1)
    first = SceneSource(tmp_path / "view/index.json")
    link.unlink()
    link.symlink_to(v2)
    second = SceneSource(tmp_path / "view/index.json")
    try:
        assert first.snapshot() != second.snapshot()
    finally:
        first.close()
        second.close()


def test_touching_an_unselected_index_entry_keeps_the_snapshot(tmp_path):
    """Only the windows the cases select are stat-ed; one of them touched still changes it."""
    import os

    data = tmp_path / "data"
    writer = SceneDatasetWriter(data, profile={"mode": "window", "grid": {"interval_ns": 1}})
    for name in ("one", "two", "three"):
        writer.write(T4Scene(SceneMetadata(name, name), np.arange(3), 1))
    writer.finish()
    paths = {
        row["scene_id"]: data / row["path"]
        for row in json.loads((data / "index.json").read_text())["samples"]
    }
    path = tmp_path / "list.json"
    write_data_list(
        path,
        {"d": data / "index.json"},
        [OpenLoopCase("a", "d", WindowRef("one")), OpenLoopCase("b", "d", WindowRef("two"))],
    )

    def snapshot():
        selection = OpenLoopDataList(path, validate=False)
        try:
            return selection.snapshot()
        finally:
            selection.close()

    before = snapshot()
    os.utime(paths["three"], ns=(1, 1))
    assert snapshot() == before
    os.utime(paths["two"], ns=(1, 1))
    assert snapshot() != before
