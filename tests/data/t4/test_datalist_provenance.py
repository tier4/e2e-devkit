"""Where a data list's rows came from, and whether the devkit can still say so.

Each stage that narrows a list records one named slot under ``runtime_filter``,
``{source, selection, passes: [...]}``, one pass per run of the stage.  Replacing the whole
block when narrowing would erase every stage that ran before; a report that printed a
slot's nested config as a ``dict`` repr would be unreadable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import pytest

from e2e_devkit.data.t4.constants import ANCHOR_LIST_FORMAT
from e2e_devkit.data.t4.datalists import (
    DEVKIT_RUNTIME_SLOT,
    AnchorDataList,
    load_data_list,
    record_filter_pass,
    runtime_filter_slots,
)
from e2e_devkit.data.t4.report import describe_data_list
from tests.fixtures.datalist import identified

CATALOG_PASS = {
    "where": "vehicle_id = 'a'",
    "rows_before": 428654,
    "rows_after": 268435,
    "scenes_before": 4612,
    "scenes_after": 3868,
}


def _listed(tmp_path: Path, rows: int = 6) -> AnchorDataList:
    """Six one-row scenes, recorded as built by a catalog query."""
    manifest = record_filter_pass(
        {
            "camera_names": ["CAM_FRONT_WIDE", "CAM_FRONT_LEFT_WIDE"],
            "center_stride": 5,
            "temporal": {"history_seconds": 3.0, "future_seconds": 8.0, "hz": 10},
            "filter": {
                "require_cameras": ["CAM_FRONT_WIDE"],
                "scene_unreadable": 134,
                "scene_without_cameras": 208,
                "rows_dropped_by_camera": 95,
            },
        },
        "catalog",
        "catalog-source",
        "catalog_query",
        CATALOG_PASS,
    )
    return identified(
        root=tmp_path,
        rows=[(f"fleet/vehicle-a/2025-12-24/scene-{index}", 30) for index in range(rows)],
        manifest=manifest,
    )


def _devkit(data_list: AnchorDataList) -> dict:
    return data_list.manifest["runtime_filter"][DEVKIT_RUNTIME_SLOT]


class TestSlotsCompose:
    def test_narrowing_keeps_the_stages_it_found(self, tmp_path):
        narrowed = _listed(tmp_path).filtered(max_rows=2)

        slots = runtime_filter_slots(narrowed.manifest)
        assert sorted(slots) == ["catalog", DEVKIT_RUNTIME_SLOT]
        assert slots["catalog"]["passes"][0]["rows_after"] == 268435

    def test_a_pass_says_which_stages_it_followed_and_what_it_cost(self, tmp_path):
        (only,) = _devkit(_listed(tmp_path).filtered(max_rows=2))["passes"]

        assert only["applied_after"] == ["catalog"]
        assert only["max_rows"] == 2
        assert (only["rows_before"], only["rows_after"]) == (6, 2)
        assert (only["scenes_before"], only["scenes_after"]) == (6, 2)

    def test_narrowing_twice_appends_a_pass(self, tmp_path):
        listed = _listed(tmp_path)
        first, second, third = listed.scene_dirs[:3]

        twice = listed.filtered(scene_dirs=[first, second]).filtered(scene_dirs=[second, third])

        assert {row[0] for row in twice.rows} == {second}
        passes = _devkit(twice)["passes"]
        assert [entry["scene_dirs"] for entry in passes] == [
            sorted([first, second]),
            sorted([second, third]),
        ]
        assert [(p["rows_before"], p["rows_after"]) for p in passes] == [(6, 2), (2, 1)]

    def test_max_rows_then_scene_filter_records_the_order(self, tmp_path):
        listed = _listed(tmp_path)
        _, second, third = listed.scene_dirs[:3]

        narrowed = listed.filtered(max_rows=2).filtered(scene_dirs=[second, third])

        assert narrowed.rows == [(second, 30)]
        first_pass, second_pass = _devkit(narrowed)["passes"]
        assert first_pass["max_rows"] == 2
        assert second_pass["scene_dirs"] == sorted([second, third])

    def test_interleaved_stride_and_filter_passes_record_what_they_followed(self, tmp_path):
        scene_a = "fleet/vehicle-a/2025-12-24/scene-a"
        scene_b = "fleet/vehicle-a/2025-12-24/scene-b"
        listed = _listed(tmp_path)
        listed = identified(
            root=tmp_path,
            rows=[(scene_a, center) for center in range(30, 35)]
            + [(scene_b, center) for center in range(30, 35)],
            manifest={**listed.manifest, "center_stride": 1},
        )

        narrowed = listed.with_center_stride(2).filtered(max_rows=2).with_center_stride(4)

        stride = narrowed.manifest["runtime_filter"]["center_stride"]
        assert [entry["applied_after"] for entry in stride["passes"]] == [
            ["catalog"],
            ["catalog", "devkit_runtime"],
        ]
        assert _devkit(narrowed)["passes"][0]["applied_after"] == ["catalog", "center_stride"]

    def test_narrowing_nothing_records_nothing(self, tmp_path):
        untouched = _listed(tmp_path).filtered()

        assert DEVKIT_RUNTIME_SLOT not in untouched.manifest["runtime_filter"]

    def test_recording_does_not_modify_its_input(self):
        manifest = {"runtime_filter": {"first": {"passes": [{"rows_after": 9}]}}}
        merged = record_filter_pass(manifest, "second", "src", "kind", {"rows_after": 4})

        assert merged["runtime_filter"]["first"] == {"passes": [{"rows_after": 9}]}
        assert merged["runtime_filter"]["second"]["passes"][0]["applied_after"] == ["first"]
        assert manifest["runtime_filter"] == {"first": {"passes": [{"rows_after": 9}]}}


class TestTheReportIsReadable:
    def test_it_names_every_stage_and_what_it_cost(self, tmp_path):
        report = describe_data_list(_listed(tmp_path).filtered(max_rows=2))

        assert "catalog (catalog-source / catalog_query)" in report
        assert "devkit_runtime (e2e-devkit / runtime_narrowing)" in report
        assert "after: catalog" in report
        assert "rows 428654 -> 268435" in report
        assert "scenes 4612 -> 3868" in report

    def test_it_shows_each_pass(self, tmp_path):
        listed = _listed(tmp_path)
        first, second, third = listed.scene_dirs[:3]
        twice = listed.filtered(scene_dirs=[first, second]).filtered(scene_dirs=[second, third])

        report = describe_data_list(twice)

        assert "pass 1" in report and "pass 2" in report
        assert "scenes 6 -> 2" in report and "scenes 2 -> 1" in report

    def test_it_summarizes_nested_values_by_size(self, tmp_path):
        manifest = record_filter_pass(
            {}, "stage", "example", "nested", {"conditions": {"mode": "first", "seed": 1}}
        )

        report = describe_data_list(identified(root=tmp_path, rows=[], manifest=manifest))

        assert "conditions                 (2 entries)" in report
        assert "{" not in report

    def test_it_states_the_window_in_the_unit_it_was_requested_in(self, tmp_path):
        report = describe_data_list(_listed(tmp_path))

        assert "temporal  : -3.0s .. +8.0s @ 10 Hz" in report
        assert "cameras   : CAM_FRONT_WIDE, CAM_FRONT_LEFT_WIDE" in report
        # Whole-scene losses are not comparable to row losses, so they are counted apart.
        assert "scenes lost" in report and "scene_without_cameras 208" in report


#: Data lists built by this devkit, as ``:``-separated paths.
SAMPLE_LISTS_ENV = "T4E2E_TEST_DATALISTS"

#: How many of the dataset's own exports to read when the env var names none.
#: Newest first, because a stale export is not evidence about today's writers.
SAMPLE_LIST_LIMIT = 3


def _sample_lists(t4_root: Path) -> List[Path]:
    declared = os.environ.get(SAMPLE_LISTS_ENV)
    if declared:
        return [Path(value) for value in declared.split(":") if Path(value).is_file()]
    # Two layouts, because the corpus uses the second and this test spent its
    # whole life skipping on the first: ``exports/`` holds curation and search
    # runs, not data lists, so ``exports/datalist_*.json`` matches nothing on
    # the real root while ``lists/<date>/`` holds all 13 of them.
    found = [*t4_root.glob("exports/datalist_*.json"), *t4_root.glob("lists/*/*.json")]
    # ``lists/`` also holds audit and label exports, which are JSON but not data
    # lists.  Select on the format marker rather than the filename, so a new
    # neighbour cannot turn this test red by being in the same directory.
    lists = [path for path in found if _is_data_list(path)]
    lists.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return lists[:SAMPLE_LIST_LIMIT]


def _is_data_list(path: Path) -> bool:
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(spec, dict)
        and spec.get("format") == ANCHOR_LIST_FORMAT
        and ("runs" in spec or "rows" in spec)
    )


def test_sample_lists_recognizes_exported_anchor_lists(tmp_path, monkeypatch):
    monkeypatch.delenv(SAMPLE_LISTS_ENV, raising=False)
    folder = tmp_path / "lists" / "day"
    folder.mkdir(parents=True)
    path = folder / "anchors.json"
    listed = _listed(tmp_path)
    listed.write(path)
    (folder / "ranges.json").write_text(json.dumps({"format": ANCHOR_LIST_FORMAT, "spans": []}))
    assert _sample_lists(tmp_path) == [path]
    assert len(load_data_list(path)) == len(listed)


@pytest.mark.data
def test_exported_lists_load_and_report_their_provenance(t4_root):
    """Every stage a real export records must survive the round trip."""

    lists = _sample_lists(Path(t4_root))
    if not lists:
        pytest.skip(f"no exported data list found; set {SAMPLE_LISTS_ENV} to name one")

    for path in lists:
        data_list = load_data_list(path)
        declared = json.loads(path.read_text(encoding="utf-8"))
        assert len(data_list.rows) == declared["n_rows"]

        report = describe_data_list(data_list)
        for name, slot in runtime_filter_slots(data_list.manifest).items():
            assert name in report, f"{path.name}: {name} is not in its own report"
            assert str(slot["passes"][-1].get("rows_after")) in report
