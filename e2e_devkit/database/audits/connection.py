"""Open, write and back up the authored SQLite store.

WAL gives readers consistent snapshots and lets concurrent writers queue
while updating the same store. Publishing a replacement file would let
one writer overwrite another's additions.

The online backup API takes a consistent snapshot while other connections
write. :func:`backup_audits` checks the copy with ``integrity_check``.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from e2e_devkit.common.artifact_io import published_mode
from e2e_devkit.database.audits.schema import apply_schema, verify_schema

__all__ = [
    "INIT_COMMAND",
    "WRITER_TIMEOUT_S",
    "audits_writer",
    "backup_audits",
    "init_audits",
    "open_audits",
]

#: What to tell someone whose store is not there.  A first run legitimately has
#: no store yet, so the advice is to create one -- not to restore a backup,
#: which is :data:`~e2e_devkit.database.audits.schema.RESTORE_HINT`'s job and is
#: only right once a store existed and stopped existing.
INIT_COMMAND = "t4e2e database audits init"

#: How long a writer waits for another writer rather than failing.  SQLite's
#: default is five seconds; a long import holds one transaction for longer, so with
#: the default the second concurrent writer would get SQLITE_BUSY instead of queueing.
#: WAL lets a *reader* run throughout; this lets writers queue.
WRITER_TIMEOUT_S: float = 300.0

#: Write-side settings, in the order a fresh connection accepts them.
#: ``journal_mode`` first because it cannot be set inside a transaction;
#: ``synchronous = NORMAL`` because under WAL that is still crash-safe (a power
#: loss can cost the last commit, never the file); ``foreign_keys = ON`` because
#: ``source_id NOT NULL`` only means anything if the reference is enforced.
_WRITER_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode = WAL",
    "PRAGMA synchronous = NORMAL",
    "PRAGMA foreign_keys = ON",
)


def init_audits(path: Path) -> Path:
    """Create the store if it is not there, and leave an existing one untouched.

    Idempotent on purpose.  ``apply_schema`` is all ``CREATE TABLE``, so running
    it over a store that already exists would raise; and the one thing this
    command must never do is decide that the file in front of it looks wrong and
    start again.  An existing file is verified and returned as it is.

    :param path: where the store should live.
    :return: ``path``.
    :raises RuntimeError: if a file is already there and is not an audit
        store this devkit wrote.
    """
    if path.exists():
        connection = sqlite3.connect(path)
        try:
            verify_schema(connection)
        finally:
            connection.close()
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        apply_schema(connection)
        # apply_schema leaves its stamping INSERT in an open transaction. Commit
        # it here: a caller that opened this file next would otherwise find the
        # stamp missing, and PRAGMA foreign_keys is silently a no-op while a
        # transaction is open.
        connection.commit()
        verify_schema(connection)
    finally:
        connection.close()
    return path


def open_audits(path: Path) -> sqlite3.Connection:
    """Open the store read-only.

    A ``mode=ro`` connection takes a consistent WAL snapshot while another
    connection writes to the same store.

    :param path: the store to read.
    :return: a read-only connection with :class:`sqlite3.Row` rows.
    :raises FileNotFoundError: if ``path`` is not a file.
    :raises RuntimeError: if the file is not a store this devkit wrote.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no audit store at {path}; create one: {INIT_COMMAND}")
    # as_uri() percent-encodes, so a '?' in the path cannot become a parameter.
    connection = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=ro",
        uri=True,
        check_same_thread=False,
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = 1")
        verify_schema(connection, read_only=True)
    except BaseException:
        connection.close()
        raise
    return connection


@contextmanager
def audits_writer(path: Path) -> Iterator[sqlite3.Connection]:
    """Open the store for writing, committing on a clean exit.

    The whole ``with`` block is one transaction: an import that dies halfway
    leaves the store exactly as it was, rather than half a sidecar's rows and a
    ``meta_source`` claiming the whole file landed.

    A missing file is refused rather than created.  Creating an authoritative
    store as a side effect of a typo'd ``--db`` is a silent success that looks
    like a working empty database, so making one is :func:`init_audits`'s job
    and nobody else's.

    :param path: the store to write.
    :return: a writable connection with :class:`sqlite3.Row` rows.
    :raises FileNotFoundError: if ``path`` is not a file.
    :raises RuntimeError: if the file is not a store this devkit wrote, or if
        the write-side pragmas did not take.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no audit store at {path}; create one: {INIT_COMMAND}")
    connection = sqlite3.connect(path, timeout=WRITER_TIMEOUT_S)
    try:
        connection.row_factory = sqlite3.Row
        verify_schema(connection)
        for pragma in _WRITER_PRAGMAS:
            connection.execute(pragma)
        _require_writer_pragmas(connection)
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
    finally:
        connection.close()


def backup_audits(path: Path, out: Path) -> Path:
    """Copy a live store, without stopping whoever is writing to it.

    ``sqlite3.Connection.backup`` copies pages under a read transaction, so it
    produces a consistent snapshot of a store another connection is committing
    into.  A backup needs no downtime.

    The snapshot is written beside its destination and renamed, so a backup that
    dies halfway leaves no truncated file wearing a backup's name; and it is
    ``integrity_check``ed before the rename, so a corrupt copy is never published
    as a backup.

    :param path: the store to copy.
    :param out: where to write the copy.
    :return: ``out``.
    :raises FileNotFoundError: if ``path`` is not a file.
    :raises RuntimeError: if the copy does not pass ``integrity_check``.
    """
    if out.exists() and path.exists() and out.resolve() == path.resolve():
        # The rename at the end would put the snapshot back over its own source,
        # which is not a backup: it swaps the inode under any open writer.
        raise RuntimeError(
            f"backup destination {out} is the store itself; a backup has to be a "
            f"second file. Pass --output somewhere else."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=out.parent, prefix=f"{out.name}.", suffix=".tmp")
    os.close(handle)  # SQLite opens the path itself; mkstemp only reserves the name.
    temporary = Path(name)
    # mkstemp is 0600 and Path.replace keeps the mode, which would publish a
    # file only its builder can read -- the opposite of a shared read artifact.
    temporary.chmod(published_mode())
    source = open_audits(path)
    try:
        target = sqlite3.connect(temporary)
        try:
            source.backup(target)
            report = [str(row[0]) for row in target.execute("PRAGMA integrity_check")]
        finally:
            target.close()
        if report != ["ok"]:
            raise RuntimeError(f"backup of {path} failed integrity_check: {'; '.join(report)}")
        with temporary.open("rb") as written:  # durable before it is published
            os.fsync(written.fileno())
        temporary.replace(out)
    finally:
        source.close()
        # Present only if the rename did not happen, i.e. the backup failed.
        with suppress(FileNotFoundError):
            temporary.unlink()
    return out


def _require_writer_pragmas(connection: sqlite3.Connection) -> None:
    """Raise unless the two pragmas that matter actually took.

    Both fail quietly rather than loudly:
    ``PRAGMA foreign_keys`` is a silent no-op inside an open transaction, and
    ``journal_mode`` must be read back from a real file because ``:memory:``
    answers ``"memory"`` whatever it was asked for.

    :param connection: a fresh writer.
    :raises RuntimeError: naming the pragma that did not take.
    """
    journal = str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    if journal != "wal":
        raise RuntimeError(f"audit store is in journal_mode={journal}, not wal")
    if int(connection.execute("PRAGMA foreign_keys").fetchone()[0]) != 1:
        raise RuntimeError("foreign_keys did not take; authored rows would not be checked")
