"""Recording-level tag sets: rules, projection onto Scenes, and the JSON file."""

from __future__ import annotations

import json

import pytest
from t4scene.data.tags import normalize_tags

from e2e_devkit.data.t4.tag_sets import (
    TagIndex,
    TagInterval,
    TagSet,
    read_tag_set,
    read_tag_sets,
    write_tag_set,
)

S = 1_000_000_000


def drive():
    return TagSet(
        "auto_label",
        "0.1",
        "vehicle-1",
        [
            TagInterval(0, 10 * S, (("lateral", "follow_lane"), ("event", "cruising"))),
            TagInterval(10 * S, 18 * S, (("lateral", "turn_left"),), key_ns=10 * S),
            TagInterval(18 * S, 30 * S, (("lateral", "follow_lane"),)),
            TagInterval(25 * S, 25 * S, (("event", "stopped"),)),  # one instant
        ],
        producer="classifier 2.3",
    )


def test_the_anchor_rule_takes_only_the_sets_of_the_vehicle():
    sets = [drive(), TagSet("human", "1", "other", [TagInterval(0, 30 * S, (("event", "x"),))])]
    assert TagIndex(sets).anchor_tags("vehicle-1", 9 * S) == (
        "lateral:follow_lane",
        "event:cruising",
    )
    assert TagIndex(sets).anchor_tags("other", 9 * S) == ("event:x",)
    assert TagIndex(sets).anchor_tags(None, 9 * S) == ()


def test_the_anchor_rule_takes_half_open_intervals_and_instants():
    sets = [drive()]
    # 10 s belongs to the turn, not to the lane interval ending there.
    assert TagIndex(sets).anchor_tags("vehicle-1", 10 * S) == ("lateral:turn_left",)
    assert TagIndex(sets).anchor_tags("vehicle-1", 25 * S) == (
        "lateral:follow_lane",
        "event:stopped",
    )
    assert TagIndex(sets).anchor_tags("vehicle-1", 26 * S) == ("lateral:follow_lane",)
    assert TagIndex(sets).anchor_tags("vehicle-1", 31 * S) == ()


@pytest.mark.parametrize(
    ("interval", "message"),
    [
        (TagInterval(5, 4, (("k", "v"),)), "precede"),
        (TagInterval(0, 4, (("k", "v"),), key_ns=5), "within"),
        (TagInterval(0, 4, ()), "at least one tag"),
        (TagInterval(0, 4, (("k:x", "v"),)), "':'"),
        (TagInterval(0, 4, (("k", " v"),)), "surrounding spaces"),
        (TagInterval(0, 4, (("k", ""),)), "nonempty"),
        (TagInterval(0, 4, (("k", "v"), ("k", "v"))), "listed twice"),
        (TagInterval(0.5, 4, (("k", "v"),)), "integer"),
    ],
)
def test_an_invalid_interval_is_refused(interval, message):
    with pytest.raises(ValueError, match=message):
        TagSet("human", "1", "v", [interval]).validate()


def test_a_set_names_its_source_vocabulary_and_drive():
    for field in ("taxonomy_version", "vehicle_id"):
        tags = drive()
        setattr(tags, field, "")
        with pytest.raises(ValueError, match=field):
            tags.validate()
    for source in ("", "unspecified", "cod"):
        tags = drive()
        tags.source = source
        with pytest.raises(ValueError, match="source"):
            tags.validate()
    for source in ("human", "online", "auto_label"):
        TagSet(source, "1", "v").validate()


def test_a_tag_set_round_trips_as_its_json_file(tmp_path):
    tags = drive()
    write_tag_set(tmp_path / "a.json", tags)
    assert read_tag_set(tmp_path / "a.json") == tags
    plain = TagSet("human", "1", "v", [TagInterval(0, 1, (("k", "v"),))])
    write_tag_set(tmp_path / "b.json", plain)
    written = json.loads((tmp_path / "b.json").read_text())
    assert "producer" not in written and "key_ns" not in written["intervals"][0]
    assert read_tag_set(tmp_path / "b.json") == plain
    assert read_tag_sets(tmp_path) == [tags, plain]


def test_a_reader_refuses_another_format_version_or_content(tmp_path):
    good = drive().to_json()
    for change, message in [
        ({"format": "other"}, "not a"),
        ({"version": 2}, "version"),
        ({"vehicle_id": ""}, "vehicle_id"),
        ({"extra": 1}, "unknown keys"),
        ({"intervals": [{"start_ns": 0, "end_ns": 1}]}, "missing keys"),
        ({"intervals": [{"start_ns": 5, "end_ns": 4, "tags": [["k", "v"]]}]}, "precede"),
    ]:
        with pytest.raises(ValueError, match=message):
            TagSet.from_json({**good, **change})
    (tmp_path / "x.json").write_text("[]")
    with pytest.raises(ValueError, match="not a"):
        read_tag_sets(tmp_path)
    with pytest.raises(ValueError, match="holds no tag set"):
        read_tag_sets(tmp_path / "empty")
    # A protobuf TagSet file is no longer read.
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / "d.pb").write_bytes(b"")
    with pytest.raises(ValueError, match="holds no tag set"):
        read_tag_sets(tmp_path / "y")


def _scan_anchor_tags(tag_sets, vehicle_id, time_ns):
    """The index's predecessor: scan every interval of the vehicle's sets."""
    if vehicle_id is None:
        return ()
    return normalize_tags(
        [
            f"{key}:{value}"
            for tag_set in tag_sets
            if tag_set.vehicle_id == vehicle_id
            for interval in tag_set.intervals
            if interval.contains(time_ns)
            for key, value in interval.tags
        ]
    )


def test_the_index_answers_like_a_scan_of_every_interval():
    def one(start, end, name):
        return TagInterval(start, end, (("k", name), ("event", "shared")))

    sets = [
        TagSet(  # unsorted, overlapping, an instant, a very long interval
            "auto_label",
            "1",
            "v1",
            [one(50, 80, "a"), one(0, 10**15, "long"), one(20, 20, "instant"), one(10, 60, "b")],
        ),
        TagSet("human", "1", "v1", []),  # empty set
        TagSet(
            "human", "1", "v1", [one(20, 20, "instant2"), one(5, 6, "c"), one(0, 10**15, "long")]
        ),
        TagSet("human", "1", "v2", [one(7, 7, "other")]),
        TagSet("human", "1", "empty-only", []),
    ]
    times = sorted(
        {
            t + d
            for s in sets
            for i in s.intervals
            for t in (i.start_ns, i.end_ns)
            for d in (-1, 0, 1)
        }
    )
    times += [-(10**9), 10**16]
    index = TagIndex(sets)
    for vehicle in ("v1", "v2", "empty-only", "unknown", None):
        for time_ns in times:
            assert index.anchor_tags(vehicle, time_ns) == _scan_anchor_tags(sets, vehicle, time_ns)
    assert index.anchor_tags("v1", 20)[:2] == ("k:long", "event:shared")
    assert TagIndex([]).anchor_tags("v1", 0) == ()


def test_a_version_1_file_written_before_the_package_rename_reads(tmp_path):
    path = tmp_path / "v1.json"
    path.write_text(
        json.dumps(
            {
                "format": "t4_e2e_devkit.tag_set",
                "version": 1,
                "source": "auto_label",
                "taxonomy_version": "0.1",
                "vehicle_id": "vehicle-1",
                "intervals": [{"start_ns": 0, "end_ns": S, "tags": [["event", "cruising"]]}],
            }
        )
    )
    assert read_tag_set(path).vehicle_id == "vehicle-1"
