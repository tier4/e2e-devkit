"""Data-list validation, writing, and what a list records about the scenes it was built from.

What a list records about the scenes it was built *from*, and the check.

The bug these prevent: a list named centre 112 of a scene
that was regenerated a day later, and the training run found out hours in,
millions of rows deep.  A list records
its window shape, its stride and every gate it applied -- all of it about what
the list was built *for* -- and nothing about the scenes it was built from.

The incident scene was re-sliced 310 frames further into the recording with the same
frame counts, so the indices that survive name instants 31 seconds away from the ones the
list selected. A scene's identity is its ``content_digest``, which covers ``index.json``
and ``scene.pb``, so that and every other regeneration changes it."""

from __future__ import annotations

import json

import pytest

from e2e_devkit.data.t4.datalists import AnchorDataList, load_data_list, select_data_list
from e2e_devkit.data.t4.recording import root_relative_scene_dir
from tests.fixtures.datalist import identified
from tests.fixtures.scene import window_manifest


def test_an_already_relative_scene_key_does_not_depend_on_cwd(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    (root / "db_a").mkdir(parents=True)
    scene = "2026-01-01/scene_0"

    monkeypatch.chdir(root)
    first = root_relative_scene_dir(scene, root)
    monkeypatch.chdir(root / "db_a")
    second = root_relative_scene_dir(scene, root)

    assert first == second == scene


def test_absolute_and_traversal_rows_are_rejected(tmp_path):
    for scene in ("/tmp/pool/scene", "pool/../../outside"):
        path = tmp_path / "bad.json"
        path.write_text(
            json.dumps(
                {
                    "format": "t4_anchor_list.v1",
                    "version": 2,
                    "root": str(tmp_path),
                    "scenes": [scene],
                    "runs": [[0, 1, 2, 1]],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="relative"):
            load_data_list(path)


@pytest.mark.parametrize(
    ("scenes", "runs"),
    [
        (["fleet/scene"], [[0, "1", 2, 1]]),
        (["fleet/scene"], [[0, 1.0, 2, 1]]),
        ([1], [[0, 1, 2, 1]]),
    ],
    ids=["run-start-is-a-string", "run-start-is-a-float", "scene-is-not-text"],
)
def test_a_list_rejects_implicitly_typed_entries(tmp_path, scenes, runs):
    """JSON has one number type, so a float centre is a silent truncation.

    ``RowView.__getitem__`` hands back a Python ``int`` on purpose -- the
    evaluation digest serialises rows through ``json.dumps(..., default=str)``,
    where ``1.0`` and ``"1"`` both survive as something that is not ``1`` and
    changes every ``data_digest`` without anything noticing.
    """

    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "format": "t4_anchor_list.v1",
                "version": 2,
                "root": str(tmp_path),
                "scenes": scenes,
                "runs": runs,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid data-list (run|scene)"):
        load_data_list(path)


def test_negative_runtime_limit_is_rejected(tmp_path):
    data_list = identified(root=tmp_path, rows=[("fleet/a", 1)])
    with pytest.raises(ValueError, match="at least 0"):
        data_list.filtered(max_rows=-1)


def test_write_puts_each_scene_and_run_on_one_line(tmp_path):
    # Three scenes of one centre each, so no run can absorb a neighbour and the
    # file holds one line per scene and one per run.
    rows = [(f"fleet/vehicle-a/2025-12-24/scene-{i}", i) for i in range(3)]
    data_list = identified(root=tmp_path, rows=rows)
    out = data_list.write(tmp_path / "list.json")

    text = out.read_text(encoding="utf-8")
    scene_lines = [ln for ln in text.splitlines() if '"fleet/' in ln]
    assert len(scene_lines) == 3, "each scene must occupy exactly one line"

    reloaded = json.loads(text)
    assert reloaded["scenes"] == [s for s, _ in rows]
    assert reloaded["runs"] == [[i, i, i + 1, 1] for i in range(3)]
    assert reloaded["format"] and reloaded["n_rows"] == 3
    assert "rows" not in reloaded, "the cross product is what version 2 stops storing"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "data list has no rows"),
        ([("a", 1), ("a", 1)], r"repeat a \(scene, centre\) address"),
        ([("a", 5)], "centre 5 is outside the stored Scene's 5 rows"),
    ],
)
def test_a_list_that_cannot_be_loaded_is_not_written(tmp_path, rows, message):
    index = identified(tmp_path, [("a", 4)]).dataset.path
    data_list = AnchorDataList.from_dataset(index, rows)

    with pytest.raises(ValueError, match=message):
        data_list.write(tmp_path / "list.json")
    assert not (tmp_path / "list.json").exists()


@pytest.mark.parametrize("run", [[0, -1, 1, 1], [0, 4, 6, 1], [0, 0, 11, 5]])
def test_a_centre_outside_its_scene_is_refused_on_load(tmp_path, run):
    out = identified(tmp_path, [("a", 0), ("a", 4)]).write(tmp_path / "list.json")
    assert list(load_data_list(out)) == [("a", 0), ("a", 4)]
    spec = json.loads(out.read_text(encoding="utf-8"))
    spec["runs"], spec["n_rows"] = [run], len(range(*run[1:]))
    out.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ValueError, match="outside the stored Scene's 5 rows"):
        load_data_list(out)


def test_a_header_that_disagrees_with_its_runs_is_rejected(tmp_path):
    # A list sliced by hand keeps the original n_rows, and then every count the
    # manifest reports is about a different set of windows than the file holds.
    rows = [("fleet/vehicle-a/2025-12-24/scene-a", i) for i in range(3)]
    out = identified(root=tmp_path, rows=rows).write(tmp_path / "list.json")
    spec = json.loads(out.read_text(encoding="utf-8"))
    spec["runs"] = [[0, 0, 2, 1]]
    out.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ValueError, match="n_rows=3 but the file carries 2"):
        load_data_list(out)


def test_the_writer_round_trips_through_json_only(tmp_path):
    # The scenes and runs go in as placeholders and are substituted, so the
    # document is whatever json would have written -- nested manifest included.
    manifest = {"filter": {"require_cameras": ["CAM_FRONT_WIDE"], "nested": {"a": 1}}}
    rows = [("fleet/vehicle-a/2025-12-24/scene-a", 7)]
    out = identified(root=tmp_path, rows=rows, manifest=manifest).write(tmp_path / "n.json")
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    assert reloaded["filter"]["nested"] == {"a": 1}
    assert reloaded["scenes"] == ["fleet/vehicle-a/2025-12-24/scene-a"]
    assert reloaded["runs"] == [[0, 7, 8, 1]]
    assert reloaded["n_rows"] == 1


class TestDataListSelection:
    @pytest.mark.parametrize("as_string", (False, True))
    def test_loads_paths_with_the_same_selection_as_an_existing_list(self, tmp_path, as_string):
        source = identified(
            root=tmp_path,
            rows=[(scene, center) for scene in ("fleet/a", "fleet/b") for center in range(4)],
            manifest=window_manifest(31, 80, center_stride=1),
        )
        path = source.write(tmp_path / "list.json")
        loaded = load_data_list(path)

        selected = select_data_list(
            str(path) if as_string else path, max_scenes=1, center_stride=2, max_rows=1
        )
        expected = select_data_list(loaded, max_scenes=1, center_stride=2, max_rows=1)

        assert list(selected) == list(expected) == [("fleet/a", 0)]
        assert selected.manifest == expected.manifest
        assert selected.path == expected.path == path
        assert selected.root == expected.root == tmp_path

    def test_no_restrictions_returns_the_original_list(self, tmp_path):
        source = identified(root=tmp_path, rows=[("a", 0)])

        assert select_data_list(source) is source

    def test_zero_row_limit_produces_an_empty_selection(self, tmp_path):
        source = identified(root=tmp_path, rows=[("a", 0)])

        selected = select_data_list(source, max_rows=0)

        assert list(selected) == []
        assert list(source) == [("a", 0)]

    def test_applies_center_stride_before_max_rows(self, tmp_path):
        source = identified(
            root=tmp_path,
            rows=[("scene", center) for center in range(10, 20)],
            manifest=window_manifest(31, 80),
        )

        selected = select_data_list(source, center_stride=2, max_rows=3)

        assert list(selected) == [("scene", 10), ("scene", 12), ("scene", 14)]
        assert (
            selected.manifest["runtime_filter"]["center_stride"]["passes"][-1]["center_stride"] == 2
        )
        assert selected.manifest["runtime_filter"]["devkit_runtime"]["passes"][-1]["max_rows"] == 3

    def test_applies_scene_limit_before_stride(self, tmp_path):
        source = identified(
            root=tmp_path,
            rows=[(scene, center) for scene in ("a", "b") for center in range(4)],
            manifest=window_manifest(31, 80),
        )

        selected = select_data_list(source, max_scenes=1, center_stride=2)

        assert list(selected) == [("a", 0), ("a", 2)]

    @pytest.mark.parametrize(
        "field, limit",
        [
            (field, limit)
            for field in ("max_scenes", "center_stride", "max_rows")
            for limit in (-1, True, 1.5)
        ]
        + [("max_scenes", 0), ("center_stride", 0)],
    )
    def test_rejects_invalid_limits(self, tmp_path, field, limit):
        source = identified(root=tmp_path, rows=[("a", 0)])

        with pytest.raises(ValueError, match=field):
            select_data_list(source, **{field: limit})
