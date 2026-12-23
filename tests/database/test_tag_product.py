"""A catalog built with ``--tags`` lays tag sets on the scenes of their vehicle."""

from __future__ import annotations

import numpy as np
import pytest

from e2e_devkit.common.timestamps import ns_to_us
from e2e_devkit.data.t4.tag_sets import TagInterval, TagSet, write_tag_set
from e2e_devkit.data.t4.temporal import DEFAULT_TEMPORAL_SPEC
from e2e_devkit.database.catalog.build import _tag_links, build
from e2e_devkit.database.catalog.datalist import build_catalog_data_list
from e2e_devkit.database.catalog.query import open_catalog
from e2e_devkit.database.catalog.selection import DataListBuildConfig
from tests.fixtures.scene import N_FRAMES, SCENE_START_US, make_scene

NS = 1000  # per microsecond


def _interval(first_frame, last_frame, tags, key=True):
    start = (SCENE_START_US + first_frame * 100_000) * NS
    end = (SCENE_START_US + last_frame * 100_000) * NS
    return TagInterval(start_ns=start, end_ns=end, key_ns=start if key else None, tags=tags)


def _product(tmp_path, sets):
    """A directory of tag set files holding ``{vehicle: [intervals]}``, one set per vehicle."""
    version = tmp_path / "labels"
    for vehicle, intervals in sets.items():
        path = version / vehicle / "drive.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tag_set = TagSet("auto_label", "0.1.1", vehicle, intervals)
        write_tag_set(path, tag_set)
    return version


@pytest.fixture
def tagged(tmp_path):
    """One scene of vehicle ``v1``, and a product with a set for ``v1`` and one for
    another vehicle on the same day, whose interval covers the same times."""
    root = tmp_path / "root"
    scene = make_scene(root)
    from dataclasses import replace

    from tests.fixtures.scene import edit_recording

    edit_recording(
        scene,
        lambda stored: replace(
            stored, scene_metadata=replace(stored.scene_metadata, vehicle_id="v1")
        ),
    )
    version = _product(
        tmp_path,
        {
            "v1": [
                _interval(
                    2,
                    6,
                    [
                        ("curation_status", "whitelist"),
                        ("event", "stopped"),
                        ("lateral", "follow_lane"),
                        ("longitudinal", "standing_still"),
                    ],
                )
            ],
            "v2": [
                _interval(
                    0, N_FRAMES, [("curation_status", "whitelist"), ("event", "turning_start")]
                )
            ],
        },
    )
    out = tmp_path / "catalog"
    manifest = build(root, out, workers=1, globs=("fleet/*/*/*",), tags=(version,))
    return out, version, manifest


def test_the_intervals_link_the_scenes_of_their_own_vehicle(tagged):
    out, version, manifest = tagged
    assert manifest["tags"] == [str(version.resolve())]
    with open_catalog(out) as catalog:
        intervals = catalog.rows(
            "SELECT tag_id, vehicle_id, start_us, key_us FROM tag_interval ORDER BY tag_id"
        )
        assert [r["vehicle_id"] for r in intervals] == ["v1", "v2"]
        assert intervals[0]["start_us"] == intervals[0]["key_us"] == SCENE_START_US + 200_000
        values = catalog.rows("SELECT key, value FROM tag_value WHERE tag_id = 0 ORDER BY key")
        assert [(r["key"], r["value"]) for r in values] == [
            ("curation_status", "whitelist"),
            ("event", "stopped"),
            ("lateral", "follow_lane"),
            ("longitudinal", "standing_still"),
        ]
        # v2 drove at the same times, and links nothing of v1's: frames 2..5, [first, last).
        links = catalog.rows("SELECT tag_id, first_frame, last_frame FROM scene_tag")
        assert [(r["tag_id"], r["first_frame"], r["last_frame"]) for r in links] == [(0, 2, 6)]


def test_an_instant_covers_the_frame_stamped_exactly_then_and_a_miss_links_nothing(tmp_path):
    from dataclasses import replace

    from tests.fixtures.scene import edit_recording

    root = tmp_path / "root"
    scene = make_scene(root)
    edit_recording(
        scene,
        lambda stored: replace(
            stored, scene_metadata=replace(stored.scene_metadata, vehicle_id="v1")
        ),
    )
    exact = _interval(3, 3, [("event", "on_frame")])
    off_grid = _interval(3, 3, [("event", "between")])
    off_grid.start_ns = off_grid.end_ns = off_grid.key_ns = exact.start_ns + 1
    outside = _interval(N_FRAMES + 5, N_FRAMES + 9, [("event", "later")])
    version = _product(tmp_path, {"v1": [exact, off_grid, outside]})
    build(root, tmp_path / "catalog", tags=(version,))
    with open_catalog(tmp_path / "catalog") as catalog:
        assert catalog.sql("SELECT tag_id, first_frame, last_frame FROM scene_tag") == [(0, 3, 4)]


def test_a_tag_gate_reads_the_product_without_any_store(tagged):
    out, _, _ = tagged

    def rows(**gate):
        config = DataListBuildConfig(
            camera_names=["none"], temporal=DEFAULT_TEMPORAL_SPEC, tag_scope="window", **gate
        )
        return build_catalog_data_list(out, config).rows

    assert rows(include_tags=["event:stopped"])
    assert rows(include_tags=["lateral:follow_lane"])
    # The other vehicle's event never reaches this scene.
    assert rows(include_tags=["event:turning_start"]) == []


def _scan_tag_links(sets, scenes):
    """Reference for ``_tag_links``: every scene rebuilds each of its vehicle's sets' arrays."""
    intervals, values, links = [], [], []
    by_vehicle = {}
    for tag_set in sets:
        first_id = len(intervals)
        for interval in tag_set.intervals:
            tag_id = len(intervals)
            intervals.append(
                (
                    tag_id,
                    tag_set.source,
                    tag_set.taxonomy_version,
                    tag_set.vehicle_id,
                    ns_to_us(interval.start_ns),
                    ns_to_us(interval.end_ns),
                    None if interval.key_ns is None else ns_to_us(interval.key_ns),
                )
            )
            values.extend((tag_id, key, value) for key, value in interval.tags)
        by_vehicle.setdefault(tag_set.vehicle_id, []).append((first_id, tag_set.intervals))
    for scene in scenes:
        times = scene["sweep_times_ns"]
        if scene["vehicle_id"] is None or times is None or not len(times):
            continue
        for first_id, tag_intervals in by_vehicle.get(scene["vehicle_id"], ()):
            start = np.array([i.start_ns for i in tag_intervals], dtype=np.int64)
            end = np.array([i.end_ns for i in tag_intervals], dtype=np.int64)
            first = np.searchsorted(times, start, side="left")
            last = np.searchsorted(times, end, side="left")
            instant = end == start
            exact = times[np.minimum(first, len(times) - 1)] == start
            last = np.where(instant, first + exact, last)
            for k in np.flatnonzero(last > first):
                links.append((scene["scene_id"], first_id + int(k), int(first[k]), int(last[k])))
    return intervals, values, links


def test_tag_links_equal_the_scan_of_every_set_per_scene():
    def one(start, end):
        return TagInterval(start, end, (("event", "x"), ("lateral", "y")), None)

    sets = [
        TagSet(  # unsorted, overlapping, instants (on and off a sweep), a very long interval
            "unknown",
            "0",
            "a",
            [
                one(500, 500),
                one(450, 450),
                one(0, 10),
                one(400, 900),
                one(0, 10**13),
                one(300, 700),
            ],
        ),
        TagSet("unknown", "0", "a", []),  # empty set
        TagSet("unknown", "0", "a", [one(10**12, 10**12 + 5)]),  # span after every sweep
        TagSet("unknown", "0", "a", [one(-50, -1)]),  # span before every sweep
        TagSet("unknown", "0", "b", [one(0, 10**13), one(900, 900)]),
        TagSet("unknown", "0", "c", [one(100, 100)]),
    ]
    sweeps = np.arange(0, 1000, 100, dtype=np.int64)
    scenes = [
        {"scene_id": 0, "vehicle_id": "a", "sweep_times_ns": sweeps},
        {"scene_id": 1, "vehicle_id": None, "sweep_times_ns": sweeps},
        {"scene_id": 2, "vehicle_id": "b", "sweep_times_ns": sweeps},
        {"scene_id": 3, "vehicle_id": "a", "sweep_times_ns": None},
        {"scene_id": 4, "vehicle_id": "a", "sweep_times_ns": sweeps[:0]},
        {"scene_id": 5, "vehicle_id": "unlisted", "sweep_times_ns": sweeps},
        {"scene_id": 6, "vehicle_id": "a", "sweep_times_ns": sweeps + 10**12},
        {
            "scene_id": 7,
            "vehicle_id": "c",
            "sweep_times_ns": sweeps[2:3],
        },  # one sweep, on the instant
        {"scene_id": 8, "vehicle_id": "c", "sweep_times_ns": sweeps[3:]},  # after the instant
    ]
    new = _tag_links(sets, scenes)
    assert new == _scan_tag_links(sets, scenes)
    assert new[2]  # the fixture links something
