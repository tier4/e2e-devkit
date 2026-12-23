"""The SQLite schema of the audit store: verdicts tools wrote about scenes.

Every verdict names the batch (``meta_source``) it came with: the tool that wrote
it, who ran it, and the tool's file-level record in ``raw``. A verdict keys on the
scene's ``scene_dir``, the root-relative POSIX path, because the catalog's
``scene_id`` is reassigned by every build.

The schema uses SQLite 3.37 features, including ``STRICT`` tables.
WAL supports concurrent readers and serialized writers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from typing import NoReturn

SCHEMA_VERSION: int = 3
APPLICATION_ID: int = 0x5434454D  # T4EM

# STRICT tables need SQLite 3.37.
MIN_SQLITE_VERSION: tuple[int, int] = (3, 37)

# The catalog's equivalent constant is a rebuild command. This file cannot be rebuilt: its rows
# are authored, so the only remedy is a backup.
RESTORE_HINT = "restore audits.sqlite from a backup; authored rows cannot be rebuilt"
NO_MIGRATION_HINT = "use a DevKit release that supports this store's schema"
logger = logging.getLogger(__name__)

DDL: str = """\
CREATE TABLE metadata_meta (         -- singletons; JSON-encoded values: ddl_digest
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL CHECK (json_valid(value))
) STRICT;

CREATE TABLE meta_source (           -- one row per batch a tool wrote
  source_id    INTEGER PRIMARY KEY,
  tool         TEXT NOT NULL,        -- what wrote the batch
  tool_version TEXT,
  created_by   TEXT,                 -- the person responsible
  created_at   TEXT,                 -- the source's own claim, not this import's
  path         TEXT,                 -- the file it was read from, when there was one
  imported_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  raw          TEXT CHECK (raw IS NULL OR json_valid(raw))  -- the tool's file-level record
) STRICT;
-- Not UNIQUE on (tool, path): a re-run is a new batch, so two runs of one tool
-- coexist, told apart by source_id and dated by produced_at.

CREATE TABLE scene_audit (
  scene_dir   TEXT NOT NULL,       -- root-relative POSIX path: the only stable scene key.
                                   -- No REFERENCES: the scene table is in the catalog.
  kind        TEXT NOT NULL,       -- what was judged: route_integrity, derive, ...
  verdict     TEXT NOT NULL,
  score       REAL,                -- the tool's headline number
  source_id   INTEGER NOT NULL REFERENCES meta_source(source_id) ON DELETE CASCADE,
  produced_at TEXT,
  detail      TEXT CHECK (detail IS NULL OR json_valid(detail)),  -- the tool's full record
  PRIMARY KEY (scene_dir, kind, source_id)  -- two runs of one tool coexist, dated
) WITHOUT ROWID, STRICT;

CREATE INDEX audit_by_kind ON scene_audit(kind, verdict, score);
-- scene_audit(scene_dir) needs no index: it leads the WITHOUT ROWID primary key.
"""


def ddl_digest(ddl: str) -> str:
    """Hash DDL while leaving comment-only edits compatible."""
    without_comments = re.sub(r"--[^\n]*", "", ddl)
    return hashlib.sha256(" ".join(without_comments.split()).encode()).hexdigest()[:16]


DDL_DIGEST: str = ddl_digest(DDL)

__all__ = [
    "APPLICATION_ID",
    "DDL",
    "DDL_DIGEST",
    "MIN_SQLITE_VERSION",
    "NO_MIGRATION_HINT",
    "RESTORE_HINT",
    "SCHEMA_VERSION",
    "apply_schema",
    "ddl_digest",
    "verify_schema",
]


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create the audit store's schema and stamp the new store's identity."""
    if sqlite3.sqlite_version_info < MIN_SQLITE_VERSION:
        floor = ".".join(str(part) for part in MIN_SQLITE_VERSION)
        raise RuntimeError(
            f"authored audits needs STRICT tables (SQLite >= {floor}, "
            f"this is {sqlite3.sqlite_version})"
        )
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(DDL)
    conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.executemany(
        "INSERT INTO metadata_meta (key, value) VALUES (?, ?)",
        [(key, json.dumps(value)) for key, value in (("ddl_digest", DDL_DIGEST),)],
    )


def store_ddl_digest(conn: sqlite3.Connection) -> str | None:
    """Read the recorded DDL fingerprint for this store."""
    row = conn.execute("SELECT value FROM metadata_meta WHERE key = 'ddl_digest'").fetchone()
    try:
        digest = json.loads(row[0]) if row is not None else None
    except (TypeError, ValueError):
        return None
    return digest if isinstance(digest, str) else None


def verify_schema(conn: sqlite3.Connection, *, read_only: bool = False) -> None:
    """Check the schema version and require the current DDL for writes."""
    application_id = conn.execute("PRAGMA application_id").fetchone()[0]
    if application_id != APPLICATION_ID:
        _reject(
            f"not a T4 audit store: application_id 0x{application_id:08x} "
            f"(expected 0x{APPLICATION_ID:08x})"
        )
    user_version = conn.execute("PRAGMA user_version").fetchone()[0]
    if user_version != SCHEMA_VERSION:
        _reject(
            f"audit store schema is v{user_version}, this DevKit supports v{SCHEMA_VERSION}",
            NO_MIGRATION_HINT,
        )
    digest = store_ddl_digest(conn)
    if digest != DDL_DIGEST:
        reason = f"audit store DDL digest is {digest}, expected {DDL_DIGEST}"
        if not read_only:
            _reject(reason, NO_MIGRATION_HINT)
        logger.warning("%s. Opening for read-only access.", reason)


def _reject(reason: str, hint: str = RESTORE_HINT) -> NoReturn:
    raise RuntimeError(f"{reason}; {hint}")
