"""A verdict about the data, kept apart from the data.

The catalog reports what the annotation files say, defects included, because a
clamped coordinate is indistinguishable from a real one.  Whether a box is
*believable* needs a threshold, and a threshold is a decision, so it lands in
the authored store as a verdict with a tool and a date on it.  These tests pin
that separation: the audit must flag, must not repair, and must survive the
catalog being rebuilt underneath it.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from e2e_devkit.database.annotation_audits import (
    EXTENT_KIND,
    GEOMETRY_KIND,
    audit_annotation_extent,
    audit_annotation_geometry,
)
from e2e_devkit.database.audits.schema import apply_schema as apply_audits
from e2e_devkit.database.catalog.publish import publish, resolve
from e2e_devkit.database.catalog.query import open_catalog
from e2e_devkit.database.catalog.schema import TABLES


def _stage(staged: Path, name: str, columns: dict, partition: str | None = None) -> None:
    """Stage one table as the single Parquet file a build would write for it.

    The schema comes from the catalog, not from the values: a column this
    fixture has no opinion about is a typed NULL, so it reads back as the type
    the audit's SQL will meet in a real catalog.
    """

    schema = TABLES[name]
    n_rows = len(next(iter(columns.values())))
    table = pa.table(
        {
            field.name: pa.array(columns.get(field.name, [None] * n_rows), type=field.type)
            for field in schema
        },
        schema=schema,
    )
    directory = staged / name if partition is None else staged / name / partition
    directory.mkdir(parents=True)
    pq.write_table(table, directory / "00000.parquet")


def _catalog(path: Path, boxes, sizes=None, poses=None) -> Path:
    """A catalog with one scene and one box per frame at ``boxes[i]``.

    ``sizes`` gives ``(width, length, height)`` per box; the default is an
    ordinary car, so a distance test never trips the extent bounds and the two
    checks stay separable in the tests as they are in the data.  ``poses`` gives
    each frame's ego ``(x, y)``, None where it is unknown; the default is the origin.
    """

    sizes = [(2.0, 4.0, 2.0)] * len(boxes) if sizes is None else sizes
    frames = list(range(len(boxes)))
    staged = path.parent / f".{path.name}.staging"
    _stage(staged, "scene", {"scene_id": [1], "scene_dir": ["fleet/v/2026-01-01/a"]})
    _stage(
        staged,
        "frame",
        {
            "scene_id": [1] * len(frames),
            "frame_index": frames,
            "x": [None if p is None else p[0] for p in poses or [(0.0, 0.0)] * len(frames)],
            "y": [None if p is None else p[1] for p in poses or [(0.0, 0.0)] * len(frames)],
        },
    )
    _stage(
        staged,
        "agent_box",
        {
            "scene_id": [1] * len(frames),
            "frame_index": frames,
            "box_index": [0] * len(frames),
            "x": [x for x, _ in boxes],
            "y": [y for _, y in boxes],
            "width": [w for w, _, _ in sizes],
            "length": [length for _, length, _ in sizes],
            "height": [h for _, _, h in sizes],
            "source": ["ground_truth"] * len(frames),
        },
        # Which pool a box came from is a directory name as well as a column,
        # because that is how a reader asks for ground truth without opening
        # the pseudo-label files.
        partition="source=ground_truth",
    )
    # A reader refuses a catalog before it reads a row of it, on this alone.
    publish(staged, path, {})
    return path


def _published(catalog: Path) -> dict:
    """Every byte of the published version, keyed by file.

    The audit must measure and not repair.  A catalog is a directory of Parquet, so the
    whole tree is walked: a rewritten box would land in one of these files, and the pointer
    above them would look untouched either way.
    """

    version = resolve(catalog)
    files = sorted(path for path in version.rglob("*") if path.is_file())
    return {str(path.relative_to(version)): path.read_bytes() for path in files}


def _store(path: Path) -> Path:
    conn = sqlite3.connect(path)
    apply_audits(conn)
    conn.commit()
    conn.close()
    return path


class TestItFlagsWithoutRepairing:
    def test_a_far_box_is_flagged_and_the_catalog_is_untouched(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(10.0, 0.0), (8.2e15, -6.1e15)])
        store = _store(tmp_path / "m.sqlite")
        before = _published(cat)

        summary = audit_annotation_geometry(store, cat)

        assert summary["boxes_flagged"] == 1
        assert summary["scenes_flagged"] == 1
        # The point of the whole design: the box is still there, still wrong.
        assert _published(cat) == before

    def test_the_verdict_lands_in_the_authored_store(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(10.0, 0.0), (8.2e15, -6.1e15)])
        store = _store(tmp_path / "m.sqlite")
        audit_annotation_geometry(store, cat, created_by="a-test")

        conn = sqlite3.connect(store)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM scene_audit").fetchone()
        assert row["kind"] == GEOMETRY_KIND
        assert row["verdict"] == "implausible_geometry"
        assert row["score"] > 1e15, "score is the worst offender, so a reader can triage"
        assert json.loads(row["detail"])["n_implausible"] == 1
        # Keyed on the path, not scene_id, so a rebuild cannot re-target it.
        assert row["scene_dir"] == "fleet/v/2026-01-01/a"
        source = conn.execute("SELECT * FROM meta_source").fetchone()
        assert source["created_by"] == "a-test"
        assert source["tool"] == "t4e2e database audits geometry"

    def test_a_clean_catalog_records_nothing(self, tmp_path):
        # Absence already means "nothing flagged"; a clean row per scene would bury the
        # handful that matter.
        cat = _catalog(tmp_path / "c.sqlite", [(10.0, 0.0), (-25.0, 40.0)])
        store = _store(tmp_path / "m.sqlite")
        summary = audit_annotation_geometry(store, cat)
        assert summary == dict(summary, boxes_flagged=0, scenes_flagged=0)
        conn = sqlite3.connect(store)
        assert conn.execute("SELECT count(*) FROM scene_audit").fetchone()[0] == 0

    @pytest.mark.parametrize(("limit", "flagged"), [(300.0, 1), (1e9, 0), (5.0, 2)])
    def test_the_threshold_is_the_decision(self, tmp_path, limit, flagged):
        # 10 m and 400 m from the ego: which of those is "wrong" is a choice,
        # which is exactly why it is a verdict and not a catalog column.
        cat = _catalog(tmp_path / f"c{limit}.sqlite", [(10.0, 0.0), (400.0, 0.0)])
        store = _store(tmp_path / f"m{limit}.sqlite")
        summary = audit_annotation_geometry(store, cat, max_distance_m=limit)
        assert summary["boxes_flagged"] == flagged

    def test_re_running_makes_a_second_batch_rather_than_overwriting(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(8.2e15, -6.1e15)])
        store = _store(tmp_path / "m.sqlite")
        first = audit_annotation_geometry(store, cat)["source_id"]
        second = audit_annotation_geometry(store, cat)["source_id"]
        assert first != second
        conn = sqlite3.connect(store)
        assert conn.execute("SELECT count(*) FROM meta_source").fetchone()[0] == 2


class TestExtentIsItsOwnCheck:
    """The reason a second audit exists at all.

    A box the extent bound catches can be at a perfectly ordinary distance, and
    one the distance bound catches can be an ordinary size.  These tests pin that they stay
    independent, because the moment one subsumes the other the honest thing is
    to delete it rather than run both.
    """

    def test_a_box_no_object_could_be_is_flagged(self, tmp_path):
        cat = _catalog(
            tmp_path / "c.sqlite",
            [(10.0, 0.0), (12.0, 0.0)],
            sizes=[(2.0, 4.0, 2.0), (2.0, 4160.0, 2.0)],
        )
        store = _store(tmp_path / "m.sqlite")
        before = _published(cat)

        summary = audit_annotation_extent(store, cat)

        assert summary["boxes_flagged"] == 1
        assert summary["scenes_flagged"] == 1
        assert _published(cat) == before, "measured, never repaired"

    def test_the_distance_audit_does_not_see_it(self, tmp_path):
        # A 4 km long box 12 m from the ego: implausible, and invisible to a
        # check that only asks how far away it is.
        cat = _catalog(
            tmp_path / "c.sqlite",
            [(12.0, 0.0)],
            sizes=[(2.0, 4160.0, 2.0)],
        )
        store = _store(tmp_path / "m.sqlite")
        assert audit_annotation_geometry(store, cat)["boxes_flagged"] == 0
        assert audit_annotation_extent(store, cat)["boxes_flagged"] == 1

    def test_the_extent_audit_does_not_see_a_far_box(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(8.2e15, -6.1e15)])
        store = _store(tmp_path / "m.sqlite")
        assert audit_annotation_extent(store, cat)["boxes_flagged"] == 0
        assert audit_annotation_geometry(store, cat)["boxes_flagged"] == 1

    def test_both_bounds_bite(self, tmp_path):
        cat = _catalog(
            tmp_path / "c.sqlite",
            [(10.0, 0.0), (11.0, 0.0), (12.0, 0.0)],
            sizes=[(2.0, 4.0, 2.0), (2.0, 4160.0, 2.0), (0.001, 0.001, 0.001)],
        )
        store = _store(tmp_path / "m.sqlite")
        assert audit_annotation_extent(store, cat)["boxes_flagged"] == 2

    def test_the_verdict_is_filed_under_its_own_kind(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(10.0, 0.0)], sizes=[(2.0, 4160.0, 2.0)])
        store = _store(tmp_path / "m.sqlite")
        audit_annotation_extent(store, cat, created_by="a-test")

        conn = sqlite3.connect(store)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM scene_audit").fetchone()
        assert row["kind"] == EXTENT_KIND != GEOMETRY_KIND
        assert row["verdict"] == "implausible_extent"
        assert row["scene_dir"] == "fleet/v/2026-01-01/a"
        detail = json.loads(row["detail"])
        assert detail["n_implausible"] == 1
        assert detail["largest_m"] == pytest.approx(4160.0)
        source = conn.execute("SELECT * FROM meta_source").fetchone()
        assert source["tool"] == "t4e2e database audits extent"

    def test_the_extent_audit_stamps_produced_at(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(10.0, 0.0)], sizes=[(2.0, 4160.0, 2.0)])
        store = _store(tmp_path / "m.sqlite")
        audit_annotation_extent(store, cat)

        conn = sqlite3.connect(store)
        try:
            produced_at = conn.execute(
                "SELECT produced_at FROM scene_audit WHERE kind = ?", (EXTENT_KIND,)
            ).fetchone()[0]
        finally:
            conn.close()
        assert produced_at is not None

    def test_a_scene_flagged_only_for_tiny_boxes_scores_tiny(self, tmp_path):
        # Not "the largest side": that would score a scene full of specks as if
        # it held an ordinary car, and audit_by_kind sorts on score.
        cat = _catalog(
            tmp_path / "c.sqlite",
            [(10.0, 0.0), (11.0, 0.0)],
            sizes=[(2.0, 8.0, 2.0), (0.001, 0.001, 0.001)],
        )
        store = _store(tmp_path / "m.sqlite")
        audit_annotation_extent(store, cat)
        conn = sqlite3.connect(store)
        assert conn.execute("SELECT score FROM scene_audit").fetchone()[0] == pytest.approx(0.001)

    def test_a_clean_catalog_records_nothing(self, tmp_path):
        cat = _catalog(tmp_path / "c.sqlite", [(10.0, 0.0), (-25.0, 40.0)])
        store = _store(tmp_path / "m.sqlite")
        summary = audit_annotation_extent(store, cat)
        assert summary["boxes_flagged"] == 0
        conn = sqlite3.connect(store)
        assert conn.execute("SELECT count(*) FROM scene_audit").fetchone()[0] == 0

    @pytest.mark.parametrize(("hi", "flagged"), [(30.0, 1), (20.0, 2), (1e6, 0)])
    def test_the_threshold_is_the_decision(self, tmp_path, hi, flagged):
        cat = _catalog(
            tmp_path / f"c{hi}.sqlite",
            [(10.0, 0.0), (11.0, 0.0)],
            sizes=[(2.0, 25.0, 2.0), (2.0, 4160.0, 2.0)],
        )
        store = _store(tmp_path / f"m{hi}.sqlite")
        summary = audit_annotation_extent(store, cat, max_extent_m=hi)
        assert summary["boxes_flagged"] == flagged


@pytest.mark.parametrize("command", ["extent", "geometry"])
def test_the_audit_commands_print_every_flagged_scene_with_json(tmp_path, capsys, command):
    """`--json` is where the text listing sends a reader for every flagged scene, so the JSON
    summary carries them; the text run lists them and ends with the summary alone."""
    from e2e_devkit.cli import main

    cat = _catalog(
        tmp_path / "c.sqlite",
        [(10.0, 0.0), (8.2e15, -6.1e15)],
        sizes=[(2.0, 4.0, 2.0), (2.0, 4160.0, 2.0)],
    )
    store = _store(tmp_path / "m.sqlite")
    argv = ["database", "audits", command, "--db", str(store), "--catalog", str(cat)]
    assert main([*argv, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["scenes_flagged"] == 1 and len(summary["scenes"]) == 1
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "scenes" not in json.loads(text[text.index("{") :])


def _current_verdict(catalog, store, kind):
    """The verdict selections read: the store's ``verdict`` view, through the catalog."""
    with open_catalog(catalog) as opened:
        opened.attach_store(store)
        return opened.sql("SELECT verdict FROM verdict WHERE kind = ?", (kind,))[0][0]


@pytest.mark.parametrize(
    ("audit", "kind", "boxes", "sizes", "limit", "failing", "passing"),
    [
        (
            audit_annotation_geometry,
            GEOMETRY_KIND,
            [(10.0, 0.0), (500.0, 0.0)],
            None,
            "max_distance_m",
            300.0,
            900.0,
        ),
        (
            audit_annotation_extent,
            EXTENT_KIND,
            [(10.0, 0.0)],
            [(2.0, 40.0, 2.0)],
            "max_extent_m",
            30.0,
            50.0,
        ),
    ],
)
def test_a_re_run_clears_and_restores_the_flag_selections_read(
    tmp_path, audit, kind, boxes, sizes, limit, failing, passing
):
    """A scene an earlier run flagged and a re-run passes (a changed threshold here, fixed
    boxes in practice) reads clean; a run that fails it again reads flagged again."""
    cat = _catalog(tmp_path / "c.sqlite", boxes, sizes)
    store = _store(tmp_path / "m.sqlite")
    audit(store, cat, **{limit: failing})
    flagged = _current_verdict(cat, store, kind)
    assert flagged != "clean"
    summary = audit(store, cat, **{limit: passing})
    assert (summary["scenes_flagged"], summary["scenes_cleared"]) == (0, 1)
    assert _current_verdict(cat, store, kind) == "clean"
    # A scene already read clean gets no second clean row.
    assert audit(store, cat, **{limit: passing})["scenes_cleared"] == 0
    audit(store, cat, **{limit: failing})
    assert _current_verdict(cat, store, kind) == flagged


def test_a_scene_the_re_run_could_not_measure_keeps_its_flag(tmp_path):
    """A rebuilt catalog may list a scene it could not read, without frames or boxes: an
    empty input proves nothing, so the earlier flag stands."""
    store = _store(tmp_path / "m.sqlite")
    flagged = _catalog(tmp_path / "flagged.sqlite", [(500.0, 0.0)])
    audit_annotation_geometry(store, flagged, max_distance_m=300.0)
    unreadable = _catalog(tmp_path / "unreadable.sqlite", [])
    assert audit_annotation_geometry(store, unreadable, max_distance_m=900.0)["scenes_cleared"] == 0
    assert audit_annotation_extent(store, unreadable)["scenes_cleared"] == 0
    assert _current_verdict(unreadable, store, GEOMETRY_KIND) == "implausible_geometry"


def test_a_scene_that_lost_a_box_s_pose_keeps_its_flag(tmp_path):
    """Clearing needs every box measured: a rebuild that loses the far box's ego pose cannot
    clear the flag on the near box alone."""
    store = _store(tmp_path / "m.sqlite")
    audit_annotation_geometry(store, _catalog(tmp_path / "a.sqlite", [(10.0, 0.0), (500.0, 0.0)]))
    rebuilt = _catalog(tmp_path / "b.sqlite", [(10.0, 0.0), (500.0, 0.0)], poses=[(0.0, 0.0), None])
    summary = audit_annotation_geometry(store, rebuilt)
    assert (summary["scenes_flagged"], summary["scenes_cleared"]) == (0, 0)
    assert _current_verdict(rebuilt, store, GEOMETRY_KIND) == "implausible_geometry"


@pytest.mark.parametrize("size", [(2.0, None, 2.0), (None, None, None)])
def test_a_box_missing_a_side_does_not_clear_an_extent_flag(tmp_path, size):
    """An absent side is not a measured one: a 40 m length that comes back NULL proves nothing."""
    store = _store(tmp_path / "m.sqlite")
    audit_annotation_extent(
        store, _catalog(tmp_path / "a.sqlite", [(10.0, 0.0)], [(2.0, 40.0, 2.0)])
    )
    rebuilt = _catalog(tmp_path / "b.sqlite", [(10.0, 0.0)], [size])
    assert audit_annotation_extent(store, rebuilt)["scenes_cleared"] == 0
    assert _current_verdict(rebuilt, store, EXTENT_KIND) == "implausible_extent"


def test_a_known_offending_side_still_flags_beside_a_missing_one(tmp_path):
    store = _store(tmp_path / "m.sqlite")
    cat = _catalog(tmp_path / "a.sqlite", [(10.0, 0.0)], [(None, 40.0, 2.0)])
    assert audit_annotation_extent(store, cat)["scenes_flagged"] == 1
