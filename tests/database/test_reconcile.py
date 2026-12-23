"""What happens to verdicts when the tree moves underneath them.

The store keys on ``scene_dir`` because the catalog's ``scene_id`` is handed out by
position and renumbered by the next build. The cost of that choice is the failure
this module reports: a renamed or removed scene leaves its verdicts pointing at a
path nothing has, and every join that used to return them returns nothing -- which
reads as "never audited" rather than as an error.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Sequence, Tuple

import pytest

pytest.importorskip("pyarrow", reason="the catalog is Parquet")
pytest.importorskip("duckdb", reason="the catalog is read with DuckDB")

from e2e_devkit.cli import main
from e2e_devkit.database.audits.schema import apply_schema as apply_audits_schema
from e2e_devkit.database.catalog.publish import publish
from e2e_devkit.database.catalog.schema import SCENE
from e2e_devkit.database.reconcile import reconcile_audits

#: When the fabricated catalog says it was built.  The report quotes it back.
_BUILT_AT = "2026-09-06T00:00:00Z"
_ONE = "pool/v-one/2026-02-10/10_24_43-10_25_43"
_TWO = "pool/v-two/2026-02-10/10_25_43-10_26_43"


def _publish_catalog(out: Path, scenes: Sequence[str]) -> Path:
    """Publish a catalog holding only a ``scene`` table with exactly these scenes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    staged = out.parent / f".staged-{out.name}"
    (staged / "scene").mkdir(parents=True)
    rows = [
        dict.fromkeys(SCENE.names) | {"scene_id": index, "scene_dir": scene_dir}
        for index, scene_dir in enumerate(scenes)
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=SCENE), staged / "scene" / "00000.parquet")
    publish(
        staged,
        out,
        {"provenance": {"written_at": _BUILT_AT}},
    )
    return out


def _write_store(out: Path, audits: Sequence[Tuple[str, str]]) -> Path:
    """Write a store holding one ``clean`` verdict per ``(scene_dir, kind)``.

    Closed cleanly so no ``-wal`` survives: a reader attaches it ``mode=ro``.
    """
    conn = sqlite3.connect(out)
    try:
        apply_audits_schema(conn)
        conn.execute("INSERT INTO meta_source (source_id, tool) VALUES (1, 'hand')")
        conn.executemany(
            "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) "
            "VALUES (?, ?, 'clean', 1)",
            audits,
        )
        conn.commit()
    finally:
        conn.close()
    return out


@pytest.fixture
def pair(tmp_path: Path) -> Tuple[Path, Path]:
    """A store whose every verdict resolves, and the catalog it resolves in."""
    directory = tmp_path / "db"
    directory.mkdir()
    store = _write_store(
        directory / "audits.sqlite",
        [(_ONE, "route_integrity"), (_ONE, "derive"), (_TWO, "route_integrity")],
    )
    return store, _publish_catalog(directory / "catalog", [_ONE, _TWO])


def test_a_store_that_resolves_reports_no_orphans_and_how_much_resolved(pair):
    store, catalog = pair
    report = reconcile_audits(store, catalog)
    assert (report["rows"], report["resolved"], report["orphaned"]) == (3, 3, 0)
    assert report["orphans"] == []
    assert report["catalog_built_at"] == _BUILT_AT


def test_a_path_the_catalog_does_not_hold_is_an_orphan(tmp_path):
    catalog = _publish_catalog(tmp_path / "catalog", [_TWO])
    store = _write_store(
        tmp_path / "audits.sqlite",
        [(_ONE, "route_integrity"), (_ONE, "derive"), (_TWO, "derive")],
    )
    report = reconcile_audits(store, catalog)
    assert (report["rows"], report["resolved"], report["orphaned"]) == (3, 1, 2)
    assert report["orphans"] == [
        {"scene_dir": _ONE, "rows": 2, "kinds": ["derive", "route_integrity"]}
    ]


def test_a_store_that_is_not_there_names_the_command_that_makes_one(tmp_path, pair):
    _, catalog = pair
    with pytest.raises(FileNotFoundError, match="t4e2e database audits init"):
        reconcile_audits(tmp_path / "nowhere.sqlite", catalog)


def _run(arguments: list[str]) -> int:
    return main(["database", "audits", "reconcile", *arguments])


class TestCommand:
    def test_it_reports_and_exits_zero_by_default(self, pair, capsys):
        store, catalog = pair
        assert _run(["--db", str(store), "--catalog", str(catalog)]) == 0
        assert "every verdict's scene_dir resolves" in capsys.readouterr().out

    def test_strict_exits_one_when_anything_is_orphaned(self, tmp_path, capsys):
        catalog = _publish_catalog(tmp_path / "catalog", [_TWO])
        store = _write_store(tmp_path / "audits.sqlite", [(_ONE, "route_integrity")])
        argv = ["--db", str(store), "--catalog", str(catalog)]
        assert _run(argv) == 0
        assert _ONE in capsys.readouterr().out
        assert _run([*argv, "--strict"]) == 1

    def test_json_prints_one_parsable_object(self, pair, capsys):
        store, catalog = pair
        assert _run(["--db", str(store), "--catalog", str(catalog), "--json"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["orphaned"] == 0 and summary["catalog"] == str(catalog)

    def test_a_missing_store_is_a_sentence_rather_than_a_traceback(self, tmp_path, pair, capsys):
        _, catalog = pair
        code = _run(["--db", str(tmp_path / "nowhere.sqlite"), "--catalog", str(catalog)])
        assert code == 2
        assert "no audit store" in capsys.readouterr().err
