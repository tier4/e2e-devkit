"""The write side of the store that cannot be rebuilt.

``tests/database/test_audits_schema.py`` guards the shape of the file.  This guards
the four properties that make writing to it safe, each of which fails silently
rather than loudly if it regresses:

* the writer is transactional, so a half-finished import leaves nothing behind;
* ``foreign_keys`` is actually on, so ``source_id NOT NULL`` means a *real*
  source and not any integer;
* the file is really in WAL, checked against a real file because ``:memory:``
  answers ``"memory"`` to ``PRAGMA journal_mode`` whatever it was asked for;
* an online backup taken while another connection is writing is a consistent,
  ``integrity_check``-clean database -- the property the entire backup story,
  and therefore the entire store, rests on.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from e2e_devkit.database.audits.connection import (
    INIT_COMMAND,
    audits_writer,
    backup_audits,
    init_audits,
    open_audits,
)
from e2e_devkit.database.audits.read import audits_summary
from e2e_devkit.database.audits.write import add_scene_audits, new_source


class TestTheWriterIsTransactional:
    def test_a_clean_exit_commits(self, store):
        with audits_writer(store) as conn:
            source_id = new_source(conn, tool="hand", created_by="me")
            add_scene_audits(
                conn,
                source_id,
                [{"scene_dir": "pool/a/b", "kind": "derive", "verdict": "excluded"}],
            )
        conn = open_audits(store)
        try:
            assert conn.execute("SELECT COUNT(*) FROM scene_audit").fetchone()[0] == 1
        finally:
            conn.close()

    def test_an_exception_rolls_the_whole_batch_back(self, store):
        with pytest.raises(RuntimeError, match="halfway"), audits_writer(store) as conn:
            source_id = new_source(conn, tool="hand")
            add_scene_audits(
                conn,
                source_id,
                [{"scene_dir": "pool/a/b", "kind": "derive", "verdict": "excluded"}],
            )
            raise RuntimeError("died halfway")
        conn = open_audits(store)
        try:
            # The source row goes too: a batch that did not land did not happen.
            assert conn.execute("SELECT COUNT(*) FROM meta_source").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM scene_audit").fetchone()[0] == 0
        finally:
            conn.close()

    def test_it_is_in_wal_on_a_real_file(self, store):
        # Against a file on purpose: an in-memory database reports "memory" for
        # journal_mode no matter what was asked of it, so the same assertion on
        # ``:memory:`` would pass while proving nothing.
        with audits_writer(store) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
            new_source(conn, tool="hand")
            assert store.with_name(f"{store.name}-wal").exists()
        # WAL is a property of the file, not of the connection that asked for
        # it, which is what lets a reader hold the store while a writer commits.
        later = sqlite3.connect(store)
        try:
            assert later.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        finally:
            later.close()

    def test_it_refuses_a_store_that_is_not_there_and_names_the_fix(self, tmp_path):
        missing = tmp_path / "nowhere.sqlite"
        with pytest.raises(FileNotFoundError, match=INIT_COMMAND), audits_writer(missing):
            pass
        # Refused rather than created: an authoritative store made by a typo is
        # an empty database that looks like it is working.
        assert not missing.exists()

    def test_the_reader_says_the_same_thing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match=INIT_COMMAND):
            open_audits(tmp_path / "nowhere.sqlite")


class TestNothingIsWrittenWithoutASource:
    def test_the_api_has_no_way_to_omit_it(self, store):
        with audits_writer(store) as conn:
            with pytest.raises(TypeError):
                add_scene_audits(conn, audits=[])  # type: ignore[call-arg]
            with pytest.raises(TypeError):
                new_source(conn)  # type: ignore[call-arg]

    def test_foreign_keys_is_on_so_an_orphan_row_is_refused(self, store):
        # Without enforcement "declare your provenance" is satisfied by any
        # integer, which is the same as not declaring it.
        with audits_writer(store) as conn:
            with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
                add_scene_audits(
                    conn,
                    999,
                    [{"scene_dir": "pool/a/b", "kind": "derive", "verdict": "excluded"}],
                )
            conn.rollback()


class TestTheRoundTrip:
    def test_a_source_and_its_verdicts_keep_their_columns(self, store):
        with audits_writer(store) as conn:
            source_id = new_source(
                conn,
                tool="route-audit",
                tool_version="1.0",
                created_by="reviewer",
                created_at="2026-07-07T05:46:31Z",
                path="audits/route.json",
                raw={"threshold_m": 2.0},
            )
            written = add_scene_audits(
                conn,
                source_id,
                [
                    {"scene_dir": "a/b", "kind": "route_integrity", "verdict": "clean"},
                    {"scene_dir": "a/b", "kind": "route_integrity", "verdict": "clean"},
                    {
                        "scene_dir": "a/c",
                        "kind": "route_integrity",
                        "verdict": "wrong",
                        "score": 3.5,
                        "produced_at": "2026-07-07",
                        "detail": {"worst_m": 3.5},
                    },
                ],
            )
        # A repeat within one batch is dropped, not raised on.
        assert written == 2
        conn = open_audits(store)
        try:
            source = dict(conn.execute("SELECT * FROM meta_source").fetchone())
            audit = dict(
                conn.execute("SELECT * FROM scene_audit WHERE scene_dir = 'a/c'").fetchone()
            )
        finally:
            conn.close()
        assert source["tool"] == "route-audit" and source["created_by"] == "reviewer"
        assert json.loads(source["raw"]) == {"threshold_m": 2.0}
        assert audit["score"] == 3.5 and json.loads(audit["detail"]) == {"worst_m": 3.5}

    def test_the_summary_counts_batches_per_tool(self, store):
        with audits_writer(store) as conn:
            new_source(conn, tool="a")
            new_source(conn, tool="a")
            new_source(conn, tool="b")
        summary = audits_summary(store)
        assert {row["tool"]: row["n_sources"] for row in summary["sources"]} == {"a": 2, "b": 1}
        assert summary["tables"] == {"meta_source": 3, "metadata_meta": 1, "scene_audit": 0}


class TestTheBackupIsTheOnlyRestore:
    def test_a_snapshot_taken_under_a_live_writer_is_sound(self, store, tmp_path):
        # The property everything else depends on: this file cannot be rebuilt,
        # so a backup that needs the writers stopped is a backup nobody takes.
        writer = sqlite3.connect(store)
        try:
            writer.execute("PRAGMA journal_mode = WAL")
            writer.execute("PRAGMA foreign_keys = ON")
            writer.execute("INSERT INTO meta_source (tool) VALUES ('hand')")
            source_id = writer.execute("SELECT MAX(source_id) FROM meta_source").fetchone()[0]
            writer.executemany(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) "
                "VALUES (?, 'derive', 'excluded', ?)",
                [(f"pool/{index:05d}", source_id) for index in range(5437)],
            )
            writer.commit()
            # Now leave a transaction open on the same file: the backup must
            # take a consistent snapshot around it, not a torn one.
            writer.executemany(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) "
                "VALUES (?, 'route_integrity', 'clean', ?)",
                [(f"pool/{index:05d}", source_id) for index in range(100)],
            )
            out = backup_audits(store, tmp_path / "backups" / "audits.sqlite")
        finally:
            writer.close()

        copy = sqlite3.connect(out)
        try:
            assert [row[0] for row in copy.execute("PRAGMA integrity_check")] == ["ok"]
            assert copy.execute("PRAGMA foreign_key_check").fetchall() == []
            # The committed rows are there; the open transaction's are not.
            assert copy.execute("SELECT COUNT(*) FROM scene_audit").fetchone()[0] == 5437
        finally:
            copy.close()

    def test_it_leaves_no_temporary_beside_the_copy(self, store, tmp_path):
        out = backup_audits(store, tmp_path / "backups" / "audits.sqlite")
        assert sorted(path.name for path in out.parent.iterdir()) == ["audits.sqlite"]


class TestInitNeverWipes:
    def test_running_it_twice_keeps_the_rows(self, store):
        with audits_writer(store) as conn:
            new_source(conn, tool="hand", created_by="me")
        init_audits(store)
        conn = open_audits(store)
        try:
            assert conn.execute("SELECT COUNT(*) FROM meta_source").fetchone()[0] == 1
        finally:
            conn.close()

    def test_it_refuses_a_file_that_is_not_an_audit_store(self, tmp_path):
        # A Parquet catalog cannot be handed to this by mistake, but any other SQLite file
        # can: init must never adopt a database it did not write.
        other = tmp_path / "somebody_elses.sqlite"
        conn = sqlite3.connect(other)
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.commit()
        conn.close()
        with pytest.raises(RuntimeError, match="not a T4 audit store"):
            init_audits(other)


@pytest.mark.parametrize(
    ("statement", "digest"),
    [
        ("UPDATE metadata_meta SET value = json_quote('older') WHERE key = 'ddl_digest'", "older"),
        ("DELETE FROM metadata_meta WHERE key = 'ddl_digest'", None),
    ],
)
def test_inspect_and_back_up_supported_schema_with_a_different_digest(
    store, tmp_path, caplog, statement, digest
):
    with audits_writer(store) as conn:
        new_source(conn, tool="hand", created_by="reviewer")
    with closing(sqlite3.connect(store)) as conn, conn:
        conn.execute(statement)

    assert audits_summary(store)["ddl_digest"] == digest
    assert "audit store DDL digest" in caplog.text
    backup = backup_audits(store, tmp_path / "backup.sqlite")
    with closing(open_audits(backup)) as conn:
        assert conn.execute("SELECT created_by FROM meta_source").fetchone()[0] == "reviewer"
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    with pytest.raises(RuntimeError, match="audit store DDL digest"), audits_writer(store):
        pass
