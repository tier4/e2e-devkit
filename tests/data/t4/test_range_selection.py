"""Recording subsets retain the exact rollout references and dataset binding."""

from dataclasses import replace

import pytest
from t4scene import SceneMetadata

from e2e_devkit.data.t4.datalists import RangeDataList, list_snapshot
from e2e_devkit.data.t4.references import RangeRef
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from tests.fixtures.scene import video_scene


def test_range_recording_filter_preserves_intervals_and_roundtrips(tmp_path):
    writer = SceneDatasetWriter(
        tmp_path / "dataset", profile={"mode": "range", "grid": {"interval_ns": 100_000_000}}
    )
    for name in ("first", "second"):
        writer.write(replace(video_scene(with_camera=False), scene_metadata=SceneMetadata(name)))
    writer.finish()
    refs = [RangeRef("second", 4, 8), RangeRef("first", 3, 10), RangeRef("second", 13, 7)]
    listing = RangeDataList(writer.path / "index.json", refs)
    subset = listing.filtered(scene_dirs=["second"])
    assert tuple(listing) == tuple(refs)
    assert tuple(subset) == (refs[0], refs[2])
    assert subset.range_index is listing.range_index
    assert subset.digest == listing.digest
    restored = RangeDataList.load(subset.write(tmp_path / "lists/second.json"))
    assert tuple(restored) == tuple(subset)
    assert restored.index == listing.index
    with pytest.raises(ValueError, match="nonempty"):
        listing.filtered(scene_dirs=["missing"])


def test_a_span_perception_mode_roundtrips_and_does_not_make_a_span_distinct(tmp_path):
    writer = SceneDatasetWriter(
        tmp_path / "dataset", profile={"mode": "range", "grid": {"interval_ns": 100_000_000}}
    )
    writer.write(replace(video_scene(with_camera=False), scene_metadata=SceneMetadata("drive")))
    writer.finish()
    index = writer.path / "index.json"
    refs = [RangeRef("drive", 3, 10, "replayer"), RangeRef("drive", 13, 7, "reproducer")]
    path = RangeDataList(index, refs).write(tmp_path / "lists/moded.json")
    assert tuple(RangeDataList.load(path)) == tuple(refs)
    plain = RangeDataList.load(RangeDataList(index, [RangeRef("drive", 3, 10)]).write(path))
    assert plain[0].perception_mode is None
    with pytest.raises(ValueError, match="distinct"):
        RangeDataList(index, [RangeRef("drive", 3, 10, "replayer"), RangeRef("drive", 3, 10)])


def test_a_span_perception_mode_is_part_of_the_list_identity(tmp_path):
    """Two lists that differ only in one span's mode select different inputs (`list_snapshot`), so ranks sharded from each are not merged as one."""
    writer = SceneDatasetWriter(
        tmp_path / "dataset", profile={"mode": "range", "grid": {"interval_ns": 100_000_000}}
    )
    writer.write(replace(video_scene(with_camera=False), scene_metadata=SceneMetadata("drive")))
    writer.finish()
    index = writer.path / "index.json"

    def snapshot(mode):
        refs = [RangeRef("drive", 3, 10, mode), RangeRef("drive", 13, 7, "reproducer")]
        return list_snapshot(RangeDataList(index, refs))

    assert snapshot("replayer") == snapshot("replayer")
    assert snapshot("replayer") != snapshot("reproducer")
