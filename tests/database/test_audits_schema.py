"""The authored schema is a contract with no undo.

``tests/database/test_catalog.py`` guards a schema whose worst failure is a stale
cache and a slow rebuild.  This one guards the file that *cannot* be rebuilt:
every row in ``audits.sqlite`` was authored by a tool or a person, so a schema
that silently accepts a wrong row, or a key that a catalog rebuild re-points at
a different scene, loses work that is not recoverable from anywhere.

Hence the two tests here that have no catalog equivalent: nothing may key a
scene by ``scene_id``, and no authored row may exist without provenance.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from e2e_devkit.database.audits.schema import (
    APPLICATION_ID,
    DDL,
    DDL_DIGEST,
    MIN_SQLITE_VERSION,
    NO_MIGRATION_HINT,
    RESTORE_HINT,
    SCHEMA_VERSION,
    apply_schema,
    ddl_digest,
    verify_schema,
)

#: Bump SCHEMA_VERSION in the same commit that changes this. Spelled out
#: rather than recomputed: a test that recomputes the digest agrees with any
#: DDL and guards nothing.
EXPECTED_DDL_DIGEST = "398eb77134437cd0"

# This schema declares no FTS5/R-Tree/etc. virtual table, so there are no
# SQLite-internal shadow tables to exclude; if one is added, list its shadows here.
SHADOW_TABLES: frozenset[str] = frozenset()

EXPECTED_TABLES = {"meta_source", "metadata_meta", "scene_audit"}

#: Every table whose rows a tool or a person authored, and which therefore has
#: to say where it came from.
AUTHORED_TABLES = ("scene_audit",)


@pytest.fixture
def meta(tmp_path) -> sqlite3.Connection:
    # A file, not ``:memory:``: journal_mode is a property of the file, and an
    # in-memory database answers "memory" to it no matter what was asked.
    conn = sqlite3.connect(tmp_path / "audits.sqlite")
    apply_schema(conn)
    # apply_schema leaves the stamping INSERT in an open transaction, and
    # ``PRAGMA foreign_keys`` is silently a no-op inside one.
    conn.commit()
    conn.execute("PRAGMA foreign_keys = 1")
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    conn.execute("INSERT INTO meta_source (source_id, tool) VALUES (1, 'hand')")
    return conn


class TestTheDigestGuard:
    def test_the_digest_matches_the_recorded_constant(self):
        assert DDL_DIGEST == EXPECTED_DDL_DIGEST, (
            f"DDL changed (now {DDL_DIGEST}). Bump SCHEMA_VERSION from {SCHEMA_VERSION} "
            f"and update EXPECTED_DDL_DIGEST in this test."
        )

    def test_the_digest_is_derived_from_the_ddl_it_stamps(self):
        assert ddl_digest(DDL) == DDL_DIGEST

    def test_a_comment_only_edit_does_not_move_the_digest(self):
        edited = DDL + "\n-- comment-only edit\n"
        assert ddl_digest(edited) == ddl_digest(DDL)


class TestTheSchemaApplies:
    def test_every_declared_table_exists(self, meta):
        names = {
            row[0] for row in meta.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert names - SHADOW_TABLES == EXPECTED_TABLES

    def test_it_declares_no_view_and_no_trigger(self, meta):
        # The newest-verdict view lives in the catalog (attach_store), the only place
        # that sees both files at once.
        assert (
            meta.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('view', 'trigger')"
            ).fetchone()[0]
            == 0
        )

    def test_the_schema_declares_no_dangling_foreign_key(self, meta):
        """Every declared parent table and column actually exists.

        Deliberately not ``PRAGMA foreign_key_check``: that pragma checks *rows*, so on an
        empty schema it returns ``[]`` no matter what the declarations say, including for a
        key naming a table that does not exist at all. It could not fail.
        """

        tables = [
            row[0]
            for row in meta.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        columns = {
            name: {row[1] for row in meta.execute(f"PRAGMA table_info({name})")} for name in tables
        }
        dangling = []
        for name in tables:
            for key in meta.execute(f"PRAGMA foreign_key_list({name})"):
                parent, to_column = key[2], key[4]
                if parent not in columns:
                    dangling.append(f"{name} -> {parent} (no such table)")
                elif to_column is not None and to_column not in columns[parent]:
                    dangling.append(f"{name} -> {parent}.{to_column} (no such column)")
        assert dangling == []

    def test_it_stamps_its_identity(self, meta):
        assert meta.execute("PRAGMA application_id").fetchone()[0] == APPLICATION_ID
        assert meta.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        stored = dict(meta.execute("SELECT key, value FROM metadata_meta"))
        assert {key: json.loads(value) for key, value in stored.items()} == {
            "ddl_digest": DDL_DIGEST
        }

    def test_it_is_in_wal(self, meta):
        # The catalog is opened immutable with no locking at all; this file has
        # real writers, so a reader must not be blocked by one.
        assert meta.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    def test_the_wal_outlives_the_connection_that_set_it(self, tmp_path):
        path = tmp_path / "audits.sqlite"
        first = sqlite3.connect(path)
        apply_schema(first)
        first.commit()
        first.close()
        second = sqlite3.connect(path)
        assert second.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


class TestScenesAreKeyedByPathNotByRowid:
    """``scene_id`` is reassigned by every catalog build. Nothing here may hold one."""

    def test_no_table_carries_a_scene_id_column(self, meta):
        offenders = []
        for table in sorted(EXPECTED_TABLES):
            columns = [row[1] for row in meta.execute(f"PRAGMA table_info({table})")]
            offenders += [f"{table}.{name}" for name in columns if name == "scene_id"]
        assert offenders == [], (
            f"{offenders} would be re-pointed at a different scene by the next "
            f"catalog build: key rows by scene_dir."
        )

    def test_the_audit_key_is_the_scene_path(self, meta):
        key = [row[1] for row in meta.execute("PRAGMA table_info(scene_audit)") if row[5]]
        assert key == ["scene_dir", "kind", "source_id"]

    def test_two_runs_of_one_tool_over_one_scene_coexist(self, meta):
        meta.execute("INSERT INTO meta_source (source_id, tool) VALUES (2, 'route_audit')")
        meta.executemany(
            "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) VALUES (?, ?, ?, ?)",
            [
                ("x/0000", "route_integrity", "wrong_no_route", 1),
                ("x/0000", "route_integrity", "clean", 2),
            ],
        )
        assert meta.execute("SELECT COUNT(*) FROM scene_audit").fetchone()[0] == 2

    def test_the_same_run_over_one_scene_does_not_duplicate(self, meta):
        meta.execute(
            "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) VALUES (?,?,?,?)",
            ("x/0000", "route_integrity", "clean", 1),
        )
        with pytest.raises(sqlite3.IntegrityError):
            meta.execute(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) VALUES (?,?,?,?)",
                ("x/0000", "route_integrity", "wrong_no_route", 1),
            )


class TestNothingIsAuthoredWithoutProvenance:
    """ "Who wrote this, with which tool, when" is not optional in this file.

    The catalog could drop it because the source file was still on disk to
    re-read.  Here it is the difference between a verdict that can be re-derived
    and one that must simply be trusted.
    """

    @pytest.mark.parametrize("table", AUTHORED_TABLES)
    def test_the_source_is_mandatory(self, meta, table):
        notnull = {row[1] for row in meta.execute(f"PRAGMA table_info({table})") if row[3]}
        assert "source_id" in notnull

    def test_a_row_pointing_at_a_source_that_does_not_exist_is_refused(self, meta):
        # Otherwise "declare your provenance" is satisfied by any integer.
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            meta.execute(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) "
                "VALUES ('x/0000', 'derive', 'excluded', 999)"
            )

    def test_a_source_names_its_tool(self, meta):
        with pytest.raises(sqlite3.IntegrityError, match="NOT NULL"):
            meta.execute("INSERT INTO meta_source (created_by) VALUES ('me')")

    def test_the_source_carries_the_file_level_record_tools_hand_us(self, meta):
        meta.execute(
            "INSERT INTO meta_source (tool, tool_version, created_by, created_at, path, raw) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "derive",
                "1.0",
                "reviewer",
                "2024-10-28T00:00:00Z",
                "audits/derive.json",
                json.dumps({"generator": "derive", "threshold": 2}),
            ),
        )
        row = meta.execute(
            "SELECT created_by, tool_version, json_extract(raw, '$.threshold') "
            "FROM meta_source WHERE tool = 'derive'"
        ).fetchone()
        assert row == ("reviewer", "1.0", 2)

    def test_a_source_stamps_when_it_entered_the_store(self, meta):
        # The one fact the database itself knows, so it does not depend on the
        # importer remembering to pass it.
        stamped = meta.execute("SELECT imported_at FROM meta_source WHERE source_id = 1").fetchone()
        assert stamped[0].endswith("Z")

    def test_dropping_a_bad_import_takes_its_rows_with_it(self, meta):
        meta.execute(
            "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) VALUES (?,?,?,1)",
            ("x/0000", "derive", "excluded"),
        )
        meta.execute("DELETE FROM meta_source WHERE source_id = 1")
        assert meta.execute("SELECT COUNT(*) FROM scene_audit").fetchone()[0] == 0


class TestStrictnessIsRealNotDecorative:
    def test_it_refuses_text_in_a_real_column(self, meta):
        with pytest.raises(sqlite3.IntegrityError):
            meta.execute(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, score, source_id) "
                "VALUES ('x/0000', 'derive', 'excluded', 'lots', 1)"
            )

    def test_it_refuses_invalid_json(self, meta):
        with pytest.raises(sqlite3.IntegrityError):
            meta.execute("INSERT INTO metadata_meta (key, value) VALUES ('k', '{oops')")


class TestTheFloorIsRespected:
    def test_the_running_sqlite_satisfies_the_declared_floor(self):
        assert sqlite3.sqlite_version_info >= MIN_SQLITE_VERSION

    def test_the_ddl_avoids_the_json_arrow_operator(self):
        # ->> needs SQLite 3.38; the minimum is 3.37.  json_extract() only.
        assert "->>" not in DDL

    def test_apply_names_the_missing_feature_on_an_old_sqlite(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 36, 0))
        with pytest.raises(RuntimeError, match="STRICT"):
            apply_schema(sqlite3.connect(tmp_path / "old.sqlite"))


class TestVerifyRefusesWhatItCannotRead:
    def test_it_rejects_a_file_that_is_not_an_audit_store(self):
        with pytest.raises(RuntimeError, match="not a T4 audit store"):
            verify_schema(sqlite3.connect(":memory:"))

    def test_it_rejects_a_stale_schema_version(self, meta):
        meta.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        with pytest.raises(RuntimeError, match="schema is v"):
            verify_schema(meta)

    @pytest.mark.parametrize(
        "statement",
        [
            "UPDATE metadata_meta SET value = json_quote('beef') WHERE key = 'ddl_digest'",
            "DELETE FROM metadata_meta WHERE key = 'ddl_digest'",
        ],
    )
    def test_it_requires_the_current_ddl_digest(self, meta, statement):
        meta.execute(statement)
        with pytest.raises(RuntimeError, match="audit store DDL digest"):
            verify_schema(meta)

    @pytest.mark.parametrize(
        ("format_id", "version"),
        [
            ("t4_e2e_devkit.catalog", 2),
            ("t4-e2e-scene-index", 3),
            ("t4-e2e-scene-index", 4),
            ("t4-e2e-scene-index", 999),
        ],
    )
    def test_the_index_rejects_old_manifests(self, tmp_path, format_id, version):
        from e2e_devkit.common.errors import DevkitError
        from e2e_devkit.database.catalog.publish import MANIFEST_NAME
        from e2e_devkit.database.catalog.query import Catalog

        (tmp_path / MANIFEST_NAME).write_text(
            json.dumps({"format": format_id, "version": version}),
            encoding="utf-8",
        )
        with pytest.raises(DevkitError, match="rebuild it"):
            Catalog(tmp_path)

    @pytest.mark.parametrize(
        ("break_it", "hint"),
        [
            (lambda c: c.execute("PRAGMA application_id = 0"), RESTORE_HINT),
            (
                lambda c: c.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}"),
                NO_MIGRATION_HINT,
            ),
        ],
        ids=["application_id", "user_version"],
    )
    def test_every_rejection_explains_the_recovery_path(self, meta, break_it, hint):
        break_it(meta)
        with pytest.raises(RuntimeError) as raised:
            verify_schema(meta)
        message = str(raised.value)
        assert "rebuild it:" not in message
        assert hint in message
        if hint == NO_MIGRATION_HINT:
            assert RESTORE_HINT not in message
