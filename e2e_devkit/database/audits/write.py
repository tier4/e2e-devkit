"""The write API: the only supported way to put a row in the store.

Every verdict names the batch it came with, so every function that writes one takes
``source_id`` as a required positional argument, and a ``source_id`` comes from
exactly one place: :func:`new_source`.

``assert`` is not available for any of this (ruff ``S101``: ``python -O`` would
remove it), so validation goes through ``common/validation.py``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

from e2e_devkit.common.validation import require_int, require_mapping, require_text

__all__ = ["add_scene_audits", "new_source"]

_AUDIT_INSERT = (
    "INSERT INTO scene_audit (scene_dir, kind, verdict, score, source_id, produced_at, detail) "
    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING"
)


def new_source(
    conn: sqlite3.Connection,
    *,
    tool: str,
    tool_version: Optional[str] = None,
    created_by: Optional[str] = None,
    created_at: Optional[str] = None,
    path: Optional[str] = None,
    raw: Any = None,
) -> int:
    """Open one batch and return the ``source_id`` its rows must carry.

    Every call makes a *new* batch, including a second call naming the same file:
    re-running a tool is a new opinion, not a correction of the old one, and both
    survive, told apart by ``source_id`` and dated by ``imported_at``.

    :param conn: a writer from :func:`~e2e_devkit.database.audits.connection.audits_writer`.
    :param tool: what wrote the batch.
    :param tool_version: that tool's version.
    :param created_by: the person responsible.
    :param created_at: the source's own creation claim, not this import's.
    :param path: the file the batch was read from, when there was one.
    :param raw: the tool's file-level record, kept whole; JSON-encoded here.
    :return: the new ``source_id``.
    """
    cursor = conn.execute(
        "INSERT INTO meta_source (tool, tool_version, created_by, created_at, path, raw) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            require_text(tool, "source tool"),
            _optional_text(tool_version, "source tool_version"),
            _optional_text(created_by, "source created_by"),
            _optional_text(created_at, "source created_at"),
            _optional_text(path, "source path"),
            _json_or_none(raw),
        ),
    )
    return int(cursor.lastrowid or 0)


def add_scene_audits(
    conn: sqlite3.Connection,
    source_id: int,
    audits: Iterable[Mapping[str, Any]],
) -> int:
    """Write one tool's verdicts on scenes under one source.

    Keys: ``scene_dir``, ``kind`` and ``verdict`` are required; ``score``,
    ``produced_at`` and ``detail`` are optional.  ``scene_dir`` is the
    root-relative POSIX path and never a ``scene_id`` -- that column is a rowid
    in a catalog rebuilt from scratch, so a verdict keyed on one would silently
    re-target a different scene after the next build.

    Two runs of one tool coexist because ``source_id`` is part of the primary
    key.  A repeat *within* one batch is dropped rather than raised on, so one
    duplicated line cannot cost a caller the rest of the batch.

    :param conn: a writer.
    :param source_id: the batch these verdicts belong to.
    :param audits: the records to write.
    :return: how many ``scene_audit`` rows were written.
    """
    source = require_int(source_id, "source_id", minimum=1)
    before = conn.total_changes
    for record in audits:
        item = require_mapping(record, "scene audit")
        conn.execute(
            _AUDIT_INSERT,
            (
                require_text(item.get("scene_dir"), "scene audit scene_dir"),
                require_text(item.get("kind"), "scene audit kind"),
                require_text(item.get("verdict"), "scene audit verdict"),
                _optional_float(item.get("score")),
                source,
                _optional_text(item.get("produced_at"), "produced_at"),
                _json_or_none(item.get("detail")),
            ),
        )
    return conn.total_changes - before


def _optional_text(value: Any, field_name: str) -> Optional[str]:
    """
    :param value: the value as given.
    :param field_name: for the error message.
    :return: the text, or ``None``.
    """
    return None if value is None else require_text(value, field_name, allow_empty=True)


def _optional_float(value: Any) -> Optional[float]:
    """Read a headline number, tolerating the ``null`` the tools write.

    Deliberately not ``require_float``: a score of ``NaN`` or infinity is what a
    tool with no measurement writes, and a REAL column stores it faithfully.

    :param value: the value as given.
    :return: the number, or ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError("score must be a number")


def _json_text(value: Any) -> str:
    """
    :param value: any JSON-serialisable value.
    :return: its canonical encoding.
    """
    return json.dumps(value, sort_keys=True, default=str)


def _json_or_none(value: Any) -> Optional[str]:
    """Encode an optional JSON column, treating an empty container as absent.

    :param value: any JSON-serialisable value.
    :return: its canonical encoding, or ``None``.
    """
    if value is None:
        return None
    if isinstance(value, (Mapping, Sequence, set)) and not isinstance(value, str) and not value:
        return None
    return _json_text(value)
