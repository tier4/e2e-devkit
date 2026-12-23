"""Track joining changes the public Scene, before any evaluator reads it."""

import copy
import pickle
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.objects import (
    BoxObjects,
    CylinderObjects,
    Objects,
    ObjectSequence,
    PolygonObjects,
)
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.data.annotations import cylinder_box_extents
from e2e_devkit.evaluation.contacts.track_pieces import (
    JoinRules,
    PositionTolerance,
    StitchRules,
    _groups,
    _known,
    _read_tracks,
    _Tracks,
    drop_switch_rows,
    find_kept_track_joins,
    find_track_aliases,
    merge_scene_tracks,
)
from e2e_devkit.evaluation.object_kinds import ROAD_USER_TYPES
from tests.fixtures.objects import ragged_scene, stitch_scene_tracks


def scene(*pieces, ticks=40, interval_ns=100_000_000):
    """Pieces: (ID, first row, exclusive stop, lateral offset, category)."""
    frames = []
    for row in range(ticks):
        present = [p for p in pieces if p[1] <= row < p[2]]
        frames.append(
            Objects(
                boxes=BoxObjects(
                    positions=np.array(
                        [[row * interval_ns * 1e-9 * 10, p[3], 2.0] for p in present]
                    ).reshape(-1, 3),
                    headings=np.zeros(len(present)),
                    dimensions=np.tile([1.8, 4.5, 1.5], (len(present), 1)),
                    labels=np.array([p[4] for p in present], dtype=np.int64),
                    track_ids=tuple(p[0] for p in present),
                    velocities=np.tile([10.0, 0.0], (len(present), 1)),
                ),
                timestamp_ns=row * interval_ns,
            )
        )
    return T4Scene(
        SceneMetadata("tracks", recording_id="one-recording"),
        np.arange(ticks, dtype=np.int64) * interval_ns,
        0,
        ego=EgoSequence.from_planar(
            poses=np.column_stack([np.arange(ticks), np.full(ticks, -10.0), np.zeros(ticks)])
        ),
        annotations=ObjectSequence.from_frames(frames),
    )


CAR = PerceptionLabelV1.CAR
PED = PerceptionLabelV1.PEDESTRIAN


def ids(value, row):
    return value.annotations.at(row).boxes.track_ids


def test_joining_changes_the_public_scene_without_mutating_the_input():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    aliases = find_track_aliases(raw)
    assert aliases == {"later": "first"}
    joined = stitch_scene_tracks(raw)
    assert ids(joined, 15) == ("first",)
    assert ids(raw, 15) == ("later",)
    assert ids(joined, 10) == ()  # no observations invented in the gap
    assert joined.ego is raw.ego and joined.scene_metadata is raw.scene_metadata
    assert joined.timestamps_ns is raw.timestamps_ns
    np.testing.assert_array_equal(
        joined.annotations.values.boxes.positions,
        raw.annotations.values.boxes.positions,
    )
    np.testing.assert_array_equal(joined.annotations.timestamps_ns, raw.annotations.timestamps_ns)
    joined.validate()


@pytest.mark.parametrize("side", ["before", "after"])
def test_near_equal_matches_are_left_separate_on_both_sides(side):
    first = ("first", 0, 10, 0.0, CAR)
    after = ("after", 12, 30, 0.0, CAR)
    twin = ("twin", 0, 10, 0.05, CAR) if side == "before" else ("twin", 12, 30, 0.05, CAR)
    raw = scene(first, after, twin)
    assert find_track_aliases(raw) == {}
    assert find_track_aliases(raw, rules=StitchRules(unique=1.0)) == {"after": "first"}


def test_a_clear_match_wins_and_the_first_piece_names_the_chain():
    raw = scene(
        ("a", 0, 10, 0.0, CAR),
        ("b", 12, 20, 0.0, CAR),
        ("c", 22, 35, 0.0, CAR),
        ("other", 12, 20, 2.0, CAR),
    )
    assert find_track_aliases(raw) == {"b": "a", "c": "a"}


@pytest.mark.parametrize("ignored", [("first",), ("later",)])
def test_ignored_ids_are_neither_sources_nor_destinations(ignored):
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    assert find_track_aliases(raw, ignored_track_ids=ignored) == {}
    assert ids(stitch_scene_tracks(raw, ignored_track_ids=ignored), 15) == ("later",)


def test_ignored_twins_do_not_block_a_real_match():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR), ("bad", 12, 30, 0.05, CAR))
    assert find_track_aliases(raw, ignored_track_ids=("bad",)) == {"later": "first"}


def test_types_geometry_and_gap_limit_links():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, PED))
    assert find_track_aliases(raw) == {}
    far = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 20.0, CAR))
    assert find_track_aliases(far) == {}
    late = scene(("first", 0, 10, 0.0, CAR), ("later", 20, 30, 0.0, CAR))
    assert find_track_aliases(late) == {}
    assert find_track_aliases(late, rules=StitchRules(gap_s=1.2)) == {"later": "first"}
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    boxes = raw.annotations.values.boxes
    boxes.dimensions[10:, 1] = 7.0
    assert find_track_aliases(raw) == {}
    boxes.dimensions[10:, 1] = 4.5
    boxes.headings[10:] = np.pi / 2
    assert find_track_aliases(raw) == {}


def test_missing_geometry_and_unidentified_objects_are_preserved():
    raw = scene(("first", 0, 10, 0.0, CAR), (None, 12, 30, 0.0, CAR))
    assert find_track_aliases(raw) == {}
    assert ids(stitch_scene_tracks(raw), 15) == (None,)
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    boxes = raw.annotations.values.boxes
    boxes.headings = np.ma.array(boxes.headings, mask=np.arange(len(boxes)) >= 10)
    assert find_track_aliases(raw) == {}
    assert (
        np.ma.getmaskarray(stitch_scene_tracks(raw).annotations.values.boxes.headings).sum() == 18
    )


@pytest.mark.parametrize("aliases", [{"first": "later"}, {"later": "first"}])
def test_overlapping_aliases_are_refused_without_losing_observations(aliases):
    raw = scene(("first", 0, 20, 0.0, CAR), ("later", 10, 30, 5.0, CAR))
    with pytest.raises(ValueError, match="same Scene row"):
        merge_scene_tracks(raw, aliases)
    assert ids(raw, 15) == ("first", "later")
    np.testing.assert_array_equal(raw.annotations.at(15).boxes.positions[:, 1], [0.0, 5.0])
    assert len(raw.annotations.values.boxes) == 40
    raw.validate()


def test_merging_preserves_geometry_groups_masks_and_unrelated_rows():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    frames = [raw.annotations.at(i) for i in range(40)]
    frames[5].cylinders = CylinderObjects(
        positions=np.array([[2.0, 3.0, 0.0]]),
        track_ids=("cylinder",),
        labels=np.array([PED]),
        dimensions=np.array([[0.6, 0.6, 1.8]]),
    )
    frames[5].polygons = PolygonObjects(
        positions=np.ma.array([[1.0, 2.0, 0.0]], mask=[[0, 0, 1]]),
        track_ids=("polygon",),
        labels=np.array([PerceptionLabelV1.HAZARD]),
    )
    frames[11] = None
    raw = replace(raw, annotations=ObjectSequence.from_frames(frames))
    joined = merge_scene_tracks(raw, {"later": "first"})
    assert joined.annotations.at(11) is None
    frame = joined.annotations.at(5)
    assert frame.cylinders.track_ids == ("cylinder",)
    assert frame.polygons.track_ids == ("polygon",)
    np.testing.assert_array_equal(np.ma.getmaskarray(frame.polygons.positions), [[0, 0, 1]])
    joined.validate()


def test_aliases_are_checked_and_copied_before_use():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    aliases = {"later": "first"}
    joined = merge_scene_tracks(raw, aliases)
    aliases["later"] = "changed"
    assert ids(joined, 15) == ("first",)
    with pytest.raises(ValueError, match="renamed"):
        merge_scene_tracks(raw, {"later": "first", "first": "elsewhere"})
    with pytest.raises(ValueError, match="mapping"):
        merge_scene_tracks(raw, [("later", "first")])
    for clone in [pickle.loads(pickle.dumps(joined)), copy.deepcopy(joined)]:
        assert ids(clone, 15) == ("first",)


def test_empty_scenes_need_no_map_or_ego_shape():
    raw = scene()
    assert find_track_aliases(raw) == {}
    assert stitch_scene_tracks(raw) is raw
    assert merge_scene_tracks(raw, {}) is raw


@pytest.mark.parametrize(
    "interval_ns, first_stop, later_start",
    [
        (100_000_000, 10, 13),
        (200_000_000, 5, 6),
    ],
)
def test_times_are_converted_to_whole_rows(interval_ns, first_stop, later_start):
    raw = scene(
        ("first", 0, first_stop, 0.0, CAR),
        ("later", later_start, 30, 0.0, CAR),
        interval_ns=interval_ns,
    )
    assert find_track_aliases(raw) == {"later": "first"}
    with pytest.raises(ValueError, match="gap_s"):
        find_track_aliases(raw, rules=StitchRules(gap_s=0.01))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"unique": 0.5},
        {"unique_floor": -0.1},
        {"gap_s": -0.1},
        {"passes": 0},
        {"vehicle_turn_deg": 181.0},
    ],
)
def test_invalid_rules_are_refused(kwargs):
    with pytest.raises(ValueError):
        StitchRules(**kwargs)


def test_position_tolerance_terms_are_configurable():
    import torch

    tolerance = PositionTolerance(
        base_m=1.0, per_ego_m=0.03, per_s_m=0.5, per_s2_m=1.0, travel_fraction=0.15
    )
    assert tolerance.at(
        torch.tensor(10.0), torch.tensor(2.0), torch.tensor(4.0)
    ).item() == pytest.approx(7.5)


@pytest.mark.parametrize("field", ["headings", "labels", "velocities", "dimensions"])
def test_tensor_annotations_are_refused_including_inherited_fields(field):
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    boxes = raw.annotations.values.boxes
    setattr(boxes, field, torch.as_tensor(getattr(boxes, field)))
    with pytest.raises(ValueError, match="NumPy annotations"):
        find_track_aliases(raw)
    with pytest.raises(ValueError, match="NumPy annotations"):
        merge_scene_tracks(raw, {"later": "first"})


def test_nonempty_model_payload_must_be_built_after_track_preprocessing():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    raw.model_data = {"track_ids": np.array(["later"])}
    with pytest.raises(ValueError, match="model_data"):
        stitch_scene_tracks(raw)
    assert merge_scene_tracks(raw, {}) is raw
    raw.model_data = {}
    assert ids(stitch_scene_tracks(raw), 15) == ("first",)


def test_overlapping_aliases_to_an_absent_owner_are_refused_in_every_window():
    raw = scene(("a", 10, 30, 1.0, CAR), ("z", 0, 25, 0.0, CAR))
    aliases = {"a": "owner", "z": "owner"}
    window = replace(raw, current_index=15).slice_time(10, 30)
    for evidence in (raw, window):
        with pytest.raises(ValueError, match="same Scene row"):
            merge_scene_tracks(evidence, aliases)


def test_nonoverlapping_aliases_to_an_absent_owner_preserve_each_observation():
    raw = scene(("a", 0, 10, 1.0, CAR), ("z", 12, 30, 0.0, CAR))
    aliases = {"a": "owner", "z": "owner"}
    full = merge_scene_tracks(raw, aliases)
    window = replace(raw, current_index=15).slice_time(10, 30)
    short = merge_scene_tracks(window, aliases)
    assert ids(full, 5) == ("owner",)
    assert ids(full, 15) == ids(short, 5) == ("owner",)
    np.testing.assert_array_equal(
        full.annotations.values.boxes.positions,
        raw.annotations.values.boxes.positions,
    )
    np.testing.assert_array_equal(full.annotations.box_offsets, raw.annotations.box_offsets)
    full.validate()
    short.validate()


def test_ego_rows_marked_unavailable_cannot_supply_matching_positions():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    raw.ego.available = np.ones(40, dtype=bool)
    raw.ego.available[9] = False
    with pytest.raises(ValueError, match="ego XY"):
        find_track_aliases(raw)


def test_cylinders_match_and_masked_z_and_height_do_not_block_xy_matches():
    raw = scene(("first", 0, 10, 0.0, PED), ("later", 12, 30, 0.0, PED))
    frames = []
    for i in range(40):
        frame = raw.annotations.at(i)
        boxes = frame.boxes
        frame.boxes = None
        frame.cylinders = CylinderObjects(
            positions=np.ma.array(
                boxes.positions, mask=np.tile([False, False, True], (len(boxes), 1))
            ),
            headings=boxes.headings,
            labels=boxes.labels,
            track_ids=boxes.track_ids,
            dimensions=np.ma.array(
                np.tile([0.6, 0.6, 0.0], (len(boxes), 1)),
                mask=np.tile([False, False, True], (len(boxes), 1)),
            ),
        )
        frames.append(frame)
    raw.annotations = ObjectSequence.from_frames(frames)
    assert find_track_aliases(raw) == {"later": "first"}
    joined = stitch_scene_tracks(raw)
    assert joined.annotations.at(15).cylinders.track_ids == ("first",)
    assert np.ma.getmaskarray(joined.annotations.values.cylinders.positions)[:, 2].all()
    assert np.ma.getmaskarray(joined.annotations.values.cylinders.dimensions)[:, 2].all()
    joined.validate()
    dimensions = raw.annotations.values.cylinders.dimensions
    dimensions[10:, 0] = 2.0
    assert find_track_aliases(raw) == {}
    dimensions[10:, 0] = 0.0
    assert find_track_aliases(raw) == {"later": "first"}
    dimensions[10:, 0] = np.ma.masked
    assert find_track_aliases(raw) == {"later": "first"}


@pytest.mark.parametrize("geometry", ["cylinders", "polygons"])
def test_overlapping_aliases_are_refused_across_geometry_groups(geometry):
    raw = scene(("first", 0, 30, 0.0, CAR))
    frames = [raw.annotations.at(i) for i in range(40)]
    extra = (
        CylinderObjects(
            positions=np.array([[15.0, 2.0, 0.0]]),
            track_ids=("later",),
            dimensions=np.array([[0.6, 0.6, 1.8]]),
        )
        if geometry == "cylinders"
        else PolygonObjects(positions=np.array([[15.0, 2.0, 0.0]]), track_ids=("later",))
    )
    setattr(frames[15], geometry, extra)
    raw.annotations = ObjectSequence.from_frames(frames)
    with pytest.raises(ValueError, match="same Scene row"):
        merge_scene_tracks(raw, {"later": "first"})
    assert ids(raw, 15) == ("first",)
    assert getattr(raw.annotations.at(15), geometry).track_ids == ("later",)
    raw.validate()


def test_no_usable_tracks_and_single_row_scenes():
    raw = scene(("unknown", 0, 20, 0.0, PerceptionLabelV1.UNKNOWN))
    raw.ego = None
    assert find_track_aliases(raw) == {}
    raw = scene(("bad", 0, 20, 0.0, CAR))
    raw.annotations.values.boxes.positions[:] = np.nan
    assert find_track_aliases(raw) == {}
    with pytest.raises(ValueError, match="at least two"):
        find_track_aliases(scene(ticks=1))


@pytest.mark.parametrize("geometry", ["masked_box", "polygon"])
def test_matching_uses_the_full_public_id_extent_even_with_unusable_geometry(geometry):
    raw = scene(("a", 0, 20, 0.0, CAR), ("b", 12, 30, 0.05, CAR))
    frames = [raw.annotations.at(i) for i in range(40)]
    for tick in range(10, 20):
        boxes = frames[tick].boxes
        if geometry == "masked_box":
            boxes.headings = np.ma.array(
                boxes.headings, mask=[name == "a" for name in boxes.track_ids]
            )
        else:
            index = list(boxes.track_ids).index("a")
            frames[tick].polygons = PolygonObjects(
                positions=boxes.positions[index : index + 1], track_ids=("a",)
            )
            frames[tick].boxes = boxes.take(
                [i for i, name in enumerate(boxes.track_ids) if name != "a"]
            )
    raw.annotations = ObjectSequence.from_frames(frames)
    assert find_track_aliases(raw) == {}
    assert len(stitch_scene_tracks(raw).annotations.at(15)) == 2


@pytest.mark.parametrize("stream", ["annotations", "ego"])
def test_known_component_times_must_match_rows_but_unknown_times_keep_legacy_association(stream):
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    times = raw.timestamps_ns.copy()
    times[12:] += 100_000_000_000
    if stream == "annotations":
        raw.annotations.timestamps_ns = times
    else:
        raw.ego.odometry_timestamps_ns = times
    raw.validate()
    with pytest.raises(ValueError, match="aligned to Scene rows"):
        find_track_aliases(raw)
    unknown = np.ma.array(times, mask=np.arange(40) >= 12)
    if stream == "annotations":
        raw.annotations.timestamps_ns = unknown
    else:
        raw.ego.odometry_timestamps_ns = unknown
    assert find_track_aliases(raw) == {"later": "first"}


def test_numpy_string_id_sequences_are_supported():
    raw = scene(("first", 0, 10, 0.0, CAR), ("later", 12, 30, 0.0, CAR))
    raw.annotations.values.boxes.track_ids = np.array(raw.annotations.values.boxes.track_ids)
    raw.validate()
    joined = stitch_scene_tracks(raw)
    assert ids(joined, 15) == ("first",)


def test_empty_public_ids_remain_unchanged_and_do_not_automatically_match():
    raw = scene(("", 0, 10, 0.0, CAR), ("b", 12, 30, 0.0, CAR))
    raw.validate()
    assert find_track_aliases(raw) == {}
    assert ids(stitch_scene_tracks(raw), 5) == ("",)


def test_a_second_pass_fits_a_merged_blip_and_carries_all_prior_links():
    raw = scene(
        ("a", 0, 10, 0.0, CAR),
        ("b", 11, 12, 0.0, CAR),
        ("c", 15, 25, 0.0, CAR),
        ("d", 26, 35, 0.0, CAR),
    )
    assert find_track_aliases(raw, rules=StitchRules(passes=1)) == {"b": "a", "d": "c"}
    assert find_track_aliases(raw) == {"b": "a", "c": "a", "d": "a"}


def test_a_kept_road_user_is_joined_with_its_pieces_after_longer_gaps():
    raw = scene(("kept", 0, 10, 0.0, CAR), ("later", 20, 30, 0.0, CAR))
    assert find_track_aliases(raw) == {}  # 1 s: too long for stitching
    assert find_kept_track_joins(raw, ("kept",)) == {"later": "kept"}
    assert find_kept_track_joins(raw, ("kept",), join_rules=JoinRules(gap_s=0.5)) == {}
    assert find_kept_track_joins(raw, ()) == {}
    # A kept road user never joins another; a kept ID not in the Scene is never matched.
    assert find_kept_track_joins(raw, ("kept", "later")) == {}
    assert find_kept_track_joins(raw, ("kept", "not there")) == {"later": "kept"}
    # A piece before a kept road user joins it under the kept ID.
    assert find_kept_track_joins(raw, ("later",)) == {"kept": "later"}
    assert find_kept_track_joins(raw, ("kept",), ignored_track_ids=("later",)) == {}
    merged = merge_scene_tracks(raw, find_kept_track_joins(raw, ("kept",)))
    assert ids(merged, 25) == ("kept",) and ids(raw, 25) == ("later",)


def test_kept_joins_repeat_on_the_merged_road_user():
    raw = scene(
        ("kept", 0, 10, 0.0, CAR), ("p", 20, 30, 0.0, CAR), ("q", 40, 50, 0.0, CAR), ticks=60
    )
    # q is 3.1 s after the kept car ends: only after p joins it is q within reach.
    assert find_kept_track_joins(raw, ("kept",)) == {"p": "kept", "q": "kept"}


def test_kept_joins_leave_near_equal_pieces_apart():
    raw = scene(("kept", 0, 10, 0.0, CAR), ("p", 20, 30, 0.0, CAR), ("q", 20, 30, 0.3, CAR))
    assert find_kept_track_joins(raw, ("kept",)) == {}
    clearer = JoinRules(unique=1.2)
    assert find_kept_track_joins(raw, ("kept",), join_rules=clearer) == {"p": "kept"}


def test_kept_joins_check_their_rules_and_inputs():
    raw = scene(("kept", 0, 10, 0.0, CAR), ("later", 20, 30, 0.0, CAR))
    for kwargs in ({"gap_s": -1.0}, {"unique": 0.5}, {"vehicle": 1.0}, {"rank_m_per_s": -0.1}):
        with pytest.raises(ValueError):
            JoinRules(**kwargs)
    with pytest.raises(ValueError, match="join_rules"):
        find_kept_track_joins(raw, ("kept",), join_rules=StitchRules())
    with pytest.raises(ValueError, match="kept_track_ids"):
        find_kept_track_joins(raw, ("",))
    with pytest.raises(ValueError, match="rows"):
        find_kept_track_joins(raw, ("kept",), join_rules=JoinRules(gap_s=0.01))
    assert find_kept_track_joins(scene(ticks=5), ("kept",)) == {}


def test_a_tracker_switch_row_keeps_the_later_piece():
    # A tracker that switches a road user's ID reports both IDs on its switch frame: the
    # earlier piece's last row is the later piece's first. A run keeps that frame where its
    # recording (sampled less often) lost it, so the two pieces of one owner share a row.
    raw = scene(("old", 0, 11, 0.0, CAR), ("new", 10, 30, 2.0, CAR))
    trimmed, dropped = drop_switch_rows(raw, {"new": "old"})
    assert dropped == (("old", 10),)
    trimmed.validate()
    assert (
        ids(trimmed, 9) == ("old",)
        and ids(trimmed, 10) == ("new",)
        and ids(trimmed, 11) == ("new",)
    )
    np.testing.assert_array_equal(trimmed.annotations.at(10).boxes.positions[:, 1], [2.0])
    assert len(trimmed.annotations.values.boxes) == len(raw.annotations.values.boxes) - 1
    assert ids(merge_scene_tracks(trimmed, {"new": "old"}), 10) == ("old",)
    assert ids(raw, 10) == ("old", "new")  # the input is left as it was
    # Both pieces renamed to an owner outside the Scene: the same switch row.
    assert ids(drop_switch_rows(raw, {"old": "car", "new": "car"})[0], 10) == ("new",)


@pytest.mark.parametrize("rows_before_the_end", [1, 2])
def test_a_lone_early_first_row_of_the_later_piece_is_dropped(rows_before_the_end):
    # A run can show the later ID once, a row or two before the earlier piece's last row,
    # and then not again until after it: that lone observation is dropped, the earlier
    # piece's kept.
    last = 10 + rows_before_the_end
    raw = scene(
        ("old", 0, last + 1, 0.0, CAR), ("new", 10, 11, 2.0, CAR), ("new", 14, 30, 2.0, CAR)
    )
    trimmed, dropped = drop_switch_rows(raw, {"new": "old"})
    assert dropped == (("new", 10),)
    trimmed.validate()
    assert ids(trimmed, 10) == ("old",) and ids(trimmed, 14) == ("new",)
    np.testing.assert_array_equal(trimmed.annotations.at(10).boxes.positions[:, 1], [0.0])
    assert len(trimmed.annotations.values.boxes) == len(raw.annotations.values.boxes) - 1
    assert ids(merge_scene_tracks(trimmed, {"new": "old"}), 10) == ("old",)


def test_the_dropped_observations_come_by_row():
    # Owner a switches on row 12; owner b's later piece shows alone on row 10, a row before
    # b's earlier piece ends: both are dropped, reported by row.
    raw = scene(
        ("a_old", 0, 13, 0.0, CAR),
        ("a_new", 12, 30, 0.5, CAR),
        ("b_old", 0, 12, 5.0, CAR),
        ("b_new", 10, 11, 5.5, CAR),
        ("b_new", 14, 30, 5.5, CAR),
    )
    trimmed, dropped = drop_switch_rows(raw, {"a_new": "a_old", "b_new": "b_old"})
    assert dropped == (("b_new", 10), ("a_old", 12))
    assert len(trimmed.annotations.values.boxes) == len(raw.annotations.values.boxes) - 2


def test_a_lone_row_of_a_later_piece_seen_no_more_is_dropped_too():
    # The later ID seen once, a row before the earlier piece's last, and never again (the
    # run ends or the tracker drops it): that observation goes, the earlier piece stays.
    raw = scene(("old", 0, 12, 0.0, CAR), ("new", 10, 11, 2.0, CAR))
    trimmed, dropped = drop_switch_rows(raw, {"new": "old"})
    assert dropped == (("new", 10),)
    assert ids(trimmed, 10) == ("old",) and "new" not in trimmed.annotations.values.boxes.track_ids


@pytest.mark.parametrize(
    "pieces,aliases",
    [
        # the earlier piece goes on past the later one's first row
        ((("old", 0, 12, 0.0, CAR), ("new", 10, 30, 2.0, CAR)), {"new": "old"}),
        # a lone row three rows before the earlier piece's last: further ahead than a switch
        (
            (("old", 0, 14, 0.0, CAR), ("new", 10, 11, 2.0, CAR), ("new", 16, 30, 2.0, CAR)),
            {"new": "old"},
        ),
        # the later piece's next row comes before the earlier piece ends: not a lone row
        (
            (("old", 0, 13, 0.0, CAR), ("new", 10, 11, 2.0, CAR), ("new", 12, 30, 2.0, CAR)),
            {"new": "old"},
        ),
        # the earlier piece comes back after the later piece's first row
        (
            (("old", 0, 11, 0.0, CAR), ("new", 10, 30, 2.0, CAR), ("old", 34, 40, 0.0, CAR)),
            {"new": "old"},
        ),
        # both start on the shared row, the one-row piece first by name: no earlier piece
        ((("blip", 10, 11, 0.0, CAR), ("new", 10, 30, 2.0, CAR)), {"new": "blip"}),
        # three pieces of one owner on one row
        (
            (("old", 0, 11, 0.0, CAR), ("new", 10, 30, 2.0, CAR), ("third", 10, 20, 4.0, CAR)),
            {"new": "old", "third": "old"},
        ),
    ],
    ids=[
        "longer overlap",
        "lone row further ahead",
        "later piece goes on",
        "earlier piece comes back",
        "same first row",
        "three pieces",
    ],
)
def test_other_shared_rows_are_left_for_the_merge_to_refuse(pieces, aliases):
    raw = scene(*pieces)
    kept, dropped = drop_switch_rows(raw, aliases)
    assert dropped == ()
    assert len(kept.annotations.values.boxes) == len(raw.annotations.values.boxes)
    with pytest.raises(ValueError, match="same Scene row"):
        merge_scene_tracks(kept, aliases)


def test_switch_rows_without_aliases_change_nothing():
    raw = scene(("old", 0, 11, 0.0, CAR), ("new", 10, 30, 2.0, CAR))
    kept, dropped = drop_switch_rows(raw, {})
    assert kept is raw and dropped == ()
    assert len(drop_switch_rows(raw, {"other": "old"})[0].annotations.values.boxes) == len(
        raw.annotations.values.boxes
    )


def test_a_switch_across_geometry_groups_keeps_id_less_groups_whole():
    # The earlier piece a box, the later one a cylinder, beside a polygon group without IDs:
    # only the box on the switch row goes; the cylinder and every polygon stay.
    raw = scene(("old", 0, 11, 0.0, CAR))
    frames = [raw.annotations.at(i) for i in range(40)]
    for row in range(10, 30):
        frames[row].cylinders = CylinderObjects(
            positions=np.array([[float(row), 2.0, 0.0]]),
            track_ids=("new",),
            labels=np.array([PED]),
            dimensions=np.array([[0.6, 0.6, 1.8]]),
        )
        frames[row].polygons = PolygonObjects(
            positions=np.array([[1.0, 2.0, 0.0]]), labels=np.array([PerceptionLabelV1.HAZARD])
        )
    raw = replace(raw, annotations=ObjectSequence.from_frames(frames))
    trimmed, dropped = drop_switch_rows(raw, {"new": "old"})
    assert dropped == (("old", 10),)
    trimmed.validate()
    frame = trimmed.annotations.at(10)
    assert len(frame.boxes) == 0 and frame.cylinders.track_ids == ("new",)
    assert len(frame.polygons) == 1 and len(trimmed.annotations.values.polygons) == 20
    assert ids(trimmed, 9) == ("old",)
    assert merge_scene_tracks(trimmed, {"new": "old"}).annotations.at(10).cylinders.track_ids == (
        "old",
    )


def test_switch_rows_refuse_a_built_model_payload():
    raw = replace(
        scene(("old", 0, 11, 0.0, CAR), ("new", 10, 30, 2.0, CAR)), model_data={"x": np.zeros(1)}
    )
    with pytest.raises(ValueError, match="build model_data after track preprocessing"):
        drop_switch_rows(raw, {"new": "old"})


def test_a_switch_after_an_id_less_group_drops_the_right_observation():
    # Boxes without IDs come before the cylinders whose ID switches: the cylinders' keep
    # mask must start at their own first observation.
    frames = []
    for row in range(40):
        cylinders = [
            (t, y) for t, y, lo, hi in (("old", 0.0, 0, 11), ("new", 2.0, 10, 30)) if lo <= row < hi
        ]
        frames.append(
            Objects(
                boxes=BoxObjects(
                    positions=np.array([[float(row), -5.0, 0.0]]),
                    headings=np.zeros(1),
                    dimensions=np.array([[1.8, 4.5, 1.5]]),
                    labels=np.array([CAR], dtype=np.int64),
                ),
                cylinders=CylinderObjects(
                    positions=np.array([[float(row), y, 0.0] for _, y in cylinders]).reshape(-1, 3),
                    track_ids=tuple(t for t, _ in cylinders),
                    labels=np.array([PED] * len(cylinders), dtype=np.int64),
                    dimensions=np.tile([0.6, 0.6, 1.8], (len(cylinders), 1)),
                ),
                timestamp_ns=row * 100_000_000,
            )
        )
    raw = replace(scene(("unused", 0, 0, 0.0, CAR)), annotations=ObjectSequence.from_frames(frames))
    trimmed, dropped = drop_switch_rows(raw, {"new": "old"})
    assert dropped == (("old", 10),)
    trimmed.validate()
    assert len(trimmed.annotations.values.boxes) == 40
    frame = trimmed.annotations.at(10)
    assert frame.cylinders.track_ids == ("new",)
    np.testing.assert_array_equal(frame.cylinders.positions[:, 1], [2.0])
    assert trimmed.annotations.at(9).cylinders.track_ids == ("old",)


# The per-observation readers the vectorised ones replaced, kept to prove them identical.
def _reference_read_tracks(scene: T4Scene, ignored: set[str]):
    observed: dict[str, list[tuple]] = {}
    bounds: dict[str, tuple[int, int]] = {}
    for name, group, ticks in _groups(scene):
        for observed_row, track_id in enumerate(() if group.track_ids is None else group.track_ids):
            if track_id is not None:
                tick = int(ticks[observed_row])
                first, last = bounds.get(track_id, (tick, tick))
                bounds[track_id] = (min(first, tick), max(last, tick))
        if name == "polygons" or group.track_ids is None or not len(group):
            continue
        count = len(group)
        if group.headings is None or group.labels is None or group.dimensions is None:
            continue
        sizes = (
            cylinder_box_extents(group.dimensions)
            if name == "cylinders"
            else group.dimensions[:, :2]
        )
        known = (
            _known(group.positions[:, :2], count)
            & _known(group.headings, count)
            & _known(group.labels, count)
            & _known(sizes, count)
        )
        for row in np.flatnonzero(known):
            track_id = group.track_ids[row]
            if not track_id or track_id in ignored:
                continue
            label = int(group.labels[row])
            if label not in ROAD_USER_TYPES:
                continue
            width, length = map(float, sizes[row])
            if min(width, length) <= 0:
                continue
            observed.setdefault(track_id, []).append(
                (
                    int(ticks[row]),
                    float(group.positions[row, 0]),
                    float(group.positions[row, 1]),
                    float(group.headings[row]),
                    length,
                    width,
                    label,
                )
            )
    observed = dict(sorted(observed.items(), key=lambda pair: (bounds[pair[0]][0], pair[0])))
    ticks, count = len(scene.timestamps_ns), len(observed)
    xy = torch.zeros(ticks, count, 2, dtype=torch.float64)
    yaw = torch.zeros(ticks, count, dtype=torch.float64)
    lengths, widths = torch.zeros_like(yaw), torch.zeros_like(yaw)
    valid = torch.zeros(ticks, count, dtype=torch.bool)
    types = []
    for column, rows in enumerate(observed.values()):
        table = np.asarray(rows)
        positions = table[:, 0].astype(np.int64)
        xy[positions, column] = torch.from_numpy(table[:, 1:3])
        yaw[positions, column] = torch.from_numpy(table[:, 3])
        lengths[positions, column] = torch.from_numpy(table[:, 4])
        widths[positions, column] = torch.from_numpy(table[:, 5])
        valid[positions, column] = True
        votes = Counter(row[6] for row in rows)
        types.append(min(votes, key=lambda label: (-votes[label], label)))
    return _Tracks(
        tuple(observed),
        torch.tensor(types, dtype=torch.long),
        xy,
        yaw,
        lengths,
        widths,
        valid,
        torch.tensor([bounds[name][0] for name in observed], dtype=torch.long),
        torch.tensor([bounds[name][1] for name in observed], dtype=torch.long),
    )


def _same_tracks(new, old):
    assert new.track_ids == old.track_ids
    for field in ("types", "xy", "yaw", "length", "width", "valid", "first_seen", "last_seen"):
        a, b = getattr(new, field), getattr(old, field)
        assert a.dtype == b.dtype and a.shape == b.shape, field
        assert torch.equal(a, b), field


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("unavailable", [(), (0, 7, 8, 39)])
def test_read_tracks_matches_the_per_observation_reader(seed, unavailable):
    raw = ragged_scene(seed, unavailable=unavailable, anonymous=0.2, polygons=seed % 2 == 0)
    ignored = {"t3", "t8", "absent"} if seed % 3 else set()
    _same_tracks(_read_tracks(raw, ignored), _reference_read_tracks(raw, ignored))


def test_read_tracks_of_scenes_without_usable_observations_match():
    for raw in (
        ragged_scene(0, ticks=3, tracks=0),
        ragged_scene(1, ticks=12, anonymous=1.0),
        ragged_scene(2, unavailable=tuple(range(40))),
    ):
        tracks = _read_tracks(raw, set())
        assert tracks.valid.shape[0] == len(raw.timestamps_ns)
        _same_tracks(tracks, _reference_read_tracks(raw, set()))
    raw = ragged_scene(3)
    _same_tracks(
        _read_tracks(raw, {f"t{i}" for i in range(14)}),
        _reference_read_tracks(raw, {f"t{i}" for i in range(14)}),
    )


def test_read_tracks_matches_with_a_track_seen_twice_on_one_row():
    # A box and a cylinder of one track on one row: the later group's observation lands.
    raw = ragged_scene(4, ticks=10, tracks=3)
    cylinders = raw.annotations.values.cylinders
    boxes = raw.annotations.values.boxes
    cylinders.track_ids = tuple(boxes.track_ids[0] for _ in cylinders.track_ids)
    _same_tracks(_read_tracks(raw, set()), _reference_read_tracks(raw, set()))


@pytest.mark.parametrize("same_row", [True, False])
def test_read_tracks_keeps_ids_that_differ_only_in_a_trailing_nul(same_row):
    """`"car"` and `"car\\x00"` are two tracks, on one row or on different rows, and ignoring one leaves the other."""
    later = (0, 40) if same_row else (20, 40)
    raw = scene(("car", 0, 40 if same_row else 20, 0.0, CAR), ("car\x00", *later, 3.0, CAR))
    tracks = _read_tracks(raw, set())
    _same_tracks(tracks, _reference_read_tracks(raw, set()))
    assert sorted(tracks.track_ids) == ["car", "car\x00"]
    _same_tracks(_read_tracks(raw, {"car"}), _reference_read_tracks(raw, {"car"}))
    assert _read_tracks(raw, {"car"}).track_ids == ("car\x00",)
