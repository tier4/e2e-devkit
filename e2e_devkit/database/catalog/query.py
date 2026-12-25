"""Reading a catalog: DuckDB over the published Parquet files.

There is no database file.  A catalog is a directory of Parquet, and DuckDB is
the engine that reads it -- which is what makes a published catalog lock-free:
a ``.duckdb`` file refuses read-only opens while any writer holds it, and a
directory of Parquet has no writer at all.  N readers on N machines is a
non-event.

:func:`open_catalog` resolves the pointer **once** and every query is built
against the resolved path.  DuckDB expands a glob when it binds a statement and
opens the files lazily per thread, so handing it a path through the symlink
would let a publish landing mid-query mix rows from two builds with nothing to
show for it.

``where`` fragments are interpolated, because there is no other way to spell an
arbitrary predicate.  The connection is read-only over files the caller can
already read, so the blast radius of a hostile fragment is a slow query.
"""

from __future__ import annotations

import logging
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from e2e_devkit.database.catalog.publish import read_manifest, resolve
from e2e_devkit.database.catalog.schema import TABLES

__all__ = [
    "TRAINABLE_DERIVED",
    "Catalog",
    "open_catalog",
]

logger = logging.getLogger(__name__)

#: What a catalog can answer about trainability on its own: the scene opened.
TRAINABLE_DERIVED = "readable"


def _scene_tag_spans(
    by_scene: Mapping[int, Sequence[tuple[str, int | None, int | None]]],
    scene_id: int,
    n_frames: int,
    tag_filter: Mapping[str, Sequence[str]],
) -> tuple[list[list[tuple[int, int]]], list[tuple[int, int]]]:
    """One scene's tags as the span groups ``accepted_centers`` gates on.

    One group per ``include`` tag (``key:value``; all must be met by some overlapping
    interval, not necessarily the same one), and the flat spans of the ``exclude`` tags.

    :return: the include groups and the flat exclude spans.
    """

    tags = by_scene.get(scene_id, ())
    include, exclude = tag_filter.get("include", ()), set(tag_filter.get("exclude", ()))

    def span(first: int | None, last: int | None) -> tuple[int, int]:
        # The whole scene when the link names no frames.
        return (0 if first is None else int(first), n_frames if last is None else int(last))

    groups = [[span(f, e) for tag, f, e in tags if tag == wanted] for wanted in include]
    return groups, [span(f, e) for tag, f, e in tags if tag in exclude]


#: Positional or named. DuckDB spells a named parameter ``$name``.
_Params = Union[Sequence[Any], Mapping[str, Any]]


def _bind(params: _Params) -> Any:
    """:return: parameters in the shape DuckDB wants."""

    return dict(params) if isinstance(params, Mapping) else list(params)


#: Only ``agent_box`` is partitioned, so only it needs hive parsing.
_PARTITIONED = {"agent_box"}


class Catalog:
    """An open, read-only view of one published catalog version."""

    def __init__(self, version: Path) -> None:
        import duckdb

        self.path = version
        self.manifest: dict = read_manifest(version)
        self._db = duckdb.connect(":memory:")
        # Views, not tables: nothing is copied into memory, and a scan reads
        # only the columns and row groups a query actually asks for.
        #: Which tables this catalog actually has.  A build writes no directory
        #: for a table that stayed empty, so a query naming one has to ask first.
        self.tables: set[str] = set()
        # A table whose files cannot be opened gets no view: a query naming it fails, and
        # check() reports it.
        self._unreadable: dict[str, str] = {}
        for name in TABLES:
            files = version / name
            if not files.is_dir():
                continue
            self.tables.add(name)
            # The files go in as a list, never as SQL or a glob: a directory
            # may hold an apostrophe or a glob character like any other.
            paths = [str(path) for path in sorted(files.rglob("*.parquet"))]
            if paths:
                try:
                    self._db.read_parquet(
                        paths, hive_partitioning=name in _PARTITIONED
                    ).create_view(name)
                    continue
                except duckdb.Error as failure:
                    self._unreadable[name] = str(failure)
            else:
                self._unreadable[name] = "its directory holds no Parquet file"
            logger.warning(
                "catalog %s: table %s cannot be read: %s", version, name, self._unreadable[name]
            )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- reading -----------------------------------------------------------

    def attach_store(self, store: Path) -> None:
        """Make the audit store queryable beside the Parquet tables.

        Registers ``meta_source`` and ``meta_scene_audit``, and the view ``verdict``:
        the newest verdict of each kind on each scene (``scene_dir, kind, verdict,
        score, produced_at, source_id``). A re-run files its verdicts beside the
        previous run's, so a scene carries one row per run; the newest stands, an
        undated one never does over a dated one, and the later batch wins a tie.
        Select with ``--where``, e.g. ``scene_dir NOT IN (SELECT scene_dir FROM
        verdict WHERE kind = 'derive' AND verdict = 'excluded')``.

        The store is small, so each table is read once through ``sqlite3`` (DuckDB's
        SQLite reader asks for a ``ROWID``, which ``scene_audit`` does not have) and
        registered as Arrow; nothing here can write back to the store.

        :param store: the ``audits.sqlite`` to read.
        :raises FileNotFoundError: if there is no store at ``store``.
        """

        import pyarrow as pa

        from e2e_devkit.database.audits.connection import open_audits

        with closing(open_audits(Path(store))) as connection:
            connection.execute("BEGIN")  # one snapshot for both tables
            for table in ("meta_source", "scene_audit"):
                cursor = connection.execute(f"SELECT * FROM {table}")
                names = [d[0] for d in cursor.description]
                rows = cursor.fetchall()
                arrow = pa.table(
                    {
                        name: pa.array([row[i] for row in rows], None if rows else pa.string())
                        for i, name in enumerate(names)
                    }
                )
                self._db.register(f"meta_{table}" if table == "scene_audit" else table, arrow)
        self._db.execute(
            "CREATE OR REPLACE VIEW verdict AS SELECT scene_dir, kind, verdict, score, "
            "produced_at, source_id FROM meta_scene_audit QUALIFY row_number() OVER ("
            "PARTITION BY scene_dir, kind ORDER BY produced_at DESC NULLS LAST, source_id DESC"
            ") = 1"
        )

    def rows(self, statement: str, params: _Params = ()) -> list[dict]:
        """Run a statement and return dict rows.

        The named queries return tuples because that is what a column list
        implies; this is for callers that select a wide row and want to read it
        by name.
        """

        cursor = self._db.execute(statement, _bind(params))
        names = [description[0] for description in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def one(self, statement: str, params: _Params = ()) -> Optional[dict]:
        """:return: the first row as a dict, or ``None`` if there is none."""

        rows = self.rows(statement, params)
        return rows[0] if rows else None

    def sql(self, statement: str, params: _Params = ()) -> list[tuple]:
        """Run a statement and return its rows.

        The escape hatch: the named queries below cover what the devkit itself
        asks, and everything else a person wants to know is a SELECT they can
        write faster than anyone can wrap it.
        """

        return self._db.execute(statement, _bind(params)).fetchall()

    def columns(self, statement: str, params: _Params = ()) -> list[str]:
        """:return: the column names ``statement`` would produce."""

        cursor = self._db.execute(statement, _bind(params))
        return [description[0] for description in cursor.description]

    def scenes(
        self,
        *,
        where: Optional[str] = None,
        params: Sequence[Any] = (),
        columns: str = "*",
        limit: Optional[int] = None,
    ) -> list[tuple]:
        """Scene rows by ``scene_id``, optionally filtered.

        The order is always stated: without it the rows come in whichever order the scan
        reaches them, which changes as files are rewritten.

        :param where: a predicate over ``scene``, interpolated verbatim.
        :param limit: at most this many rows, lowest ``scene_id`` first; every row when ``None``.
        """

        statement = f"SELECT {columns} FROM scene"
        if where:
            statement += f" WHERE {where}"
        statement += " ORDER BY scene_id"
        if limit is not None:
            statement += f" LIMIT {int(limit)}"
        return self.sql(statement, params)

    def frames(self, scene_id: int, *, columns: str = "*") -> list[tuple]:
        """:return: one scene's frames, in frame order."""

        return self.sql(
            f"SELECT {columns} FROM frame WHERE scene_id = ? ORDER BY frame_index", (scene_id,)
        )

    def boxes(self, scene_id: int, *, source: str, columns: str = "*") -> list[tuple]:
        """One scene's boxes from one source.

        ``source`` is the partition key (the scene's annotation source, such as
        ``human``; :meth:`box_sources` lists them), so asking for one source never
        opens another's files.  It has no default: no single source is in every
        catalog, and a default that names an absent one reads as "no boxes".
        """

        return self.sql(
            f"SELECT {columns} FROM agent_box WHERE scene_id = ? AND source = ? "
            "ORDER BY frame_index, box_index",
            (scene_id, source),
        )

    def trainable(
        self, *, where: Optional[str] = None, params: _Params = (), columns: str = "scene_dir"
    ) -> list[tuple]:
        """Scenes a data list may draw from: readable ones, narrowed by ``where``.

        :param where: an extra predicate, ANDed with the gate; with a store attached
            it can read ``verdict`` (:meth:`attach_store`).
        :param columns: the select list.
        """

        statement = f"SELECT {columns} FROM scene WHERE {TRAINABLE_DERIVED}"
        if where:
            statement += f" AND ({where})"
        return self.sql(statement, params)

    def list_scenes(
        self,
        *,
        where: Optional[str] = None,
        params: _Params = (),
        tag_filter: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> list[tuple]:
        """The scenes a data list is drawn from, in list order, with their tag spans.

        Scene selection -- vehicle, time (``t_start_us``), verdicts -- is ``where``, a real
        column. The windows of each scene are then
        selected from its stored Scene by the one selection tree builds use too
        (:func:`~e2e_devkit.database.catalog.selection.select_scene`).

        :param tag_filter: ``include`` and ``exclude`` ``key:value`` tags, resolved to LiDAR-frame spans.
        :return: ``(scene_dir, include_spans, exclude_spans)``; a scene whose tags
            cannot satisfy an include group is left out.
        """
        columns = "scene_id, scene_dir, n_frames"
        fetched = {
            row[1]: row for row in self.trainable(where=where, params=params, columns=columns)
        }
        root = Path(self.manifest.get("root") or "")
        spans = self._tag_spans(tag_filter) if tag_filter else None
        out: list[tuple] = []
        for scene_dir in sorted(fetched, key=lambda scene_dir: root / scene_dir):
            scene_id, _, n_frames = fetched[scene_dir]
            if not n_frames:
                continue
            include: list = []
            exclude: list = []
            if spans is not None:
                include, exclude = _scene_tag_spans(
                    spans, int(scene_id), int(n_frames), tag_filter or {}
                )
                if any(not group for group in include):
                    continue
            out.append((scene_dir, include, exclude))
        return out

    def _tag_spans(self, tag_filter: Mapping[str, Sequence[str]]) -> dict:
        """The links of the tags a filter names, grouped by scene: ``(key:value, first, last)``.

        What an interval says is its ``tag_value`` rows; the frames it covers are the
        catalog's ``scene_tag``, built from ``--tags``.
        """
        if not self.manifest.get("tags"):
            raise RuntimeError("tag filters require a catalog built with --tags")
        wanted = [*tag_filter.get("include", ()), *tag_filter.get("exclude", ())]
        if not wanted or "scene_tag" not in self.tables:
            return {}
        marks = ", ".join("?" for _ in wanted)
        found: dict = {}
        for scene_id, tag, first, last in self.sql(
            "SELECT st.scene_id, v.key || ':' || v.value, st.first_frame, st.last_frame "
            "FROM scene_tag st JOIN tag_value v USING (tag_id) "
            f"WHERE v.key || ':' || v.value IN ({marks})",
            wanted,
        ):
            found.setdefault(int(scene_id), []).append((tag, first, last))
        return found

    def check(self) -> dict:
        """Verify the published files are readable, complete and internally consistent.

        Parquet carries its own footer checksums, so "is the file intact" is
        answered by opening it. What this adds is the part no format can check:
        that every table holds the rows the manifest records, and that every scene
        a child row names exists.
        """

        problems = []
        counts = {}
        for name in TABLES:
            if name in self._unreadable:
                problems.append({"table": name, "problem": self._unreadable[name]})
                continue
            found = 0  # a build writes no directory for a table without rows
            if name in self.tables:
                try:
                    found = counts[name] = self.sql(f"SELECT count(*) FROM {name}")[0][0]
                except Exception as failure:
                    problems.append({"table": name, "problem": str(failure)})
                    continue
            recorded = self.manifest["rows"][name]
            if found != recorded:
                problem = f"{found} rows, the manifest records {recorded}"
                problems.append({"table": name, "problem": problem})
        for child in ("frame", "agent_box", "track", "scene_camera", "route_primitive"):
            if child not in counts or "scene" not in counts:
                continue
            try:
                orphans = self.sql(
                    f"SELECT count(*) FROM {child} c "
                    "LEFT JOIN scene s USING (scene_id) WHERE s.scene_id IS NULL"
                )[0][0]
            except Exception as failure:
                problems.append({"table": child, "problem": str(failure)})
                continue
            if orphans:
                problems.append({"table": child, "problem": f"{orphans} rows name no scene"})
        return {"path": str(self.path), "rows": counts, "problems": problems}

    def counts(self) -> dict[str, int]:
        """:return: rows per table, read from Parquet metadata, not by scanning."""

        out = {}
        for name in TABLES:
            if (self.path / name).is_dir():
                out[name] = self.sql(f"SELECT count(*) FROM {name}")[0][0]
        return out

    def box_sources(self) -> dict[str, int]:
        """:return: boxes per ``source`` partition, from the directory names.

        Worth reporting rather than leaving to a query: :meth:`boxes` reads one
        source, and these are the ones it can name.
        """

        boxes = self.path / "agent_box"
        if not boxes.is_dir():
            return {}
        return {
            part.name.split("=", 1)[1]: self.sql(
                "SELECT count(*) FROM agent_box WHERE source = ?",
                (part.name.split("=", 1)[1],),
            )[0][0]
            for part in sorted(boxes.iterdir())
            if part.name.startswith("source=")
        }

    def summary(self) -> dict:
        """:return: what this catalog is, for ``catalog stats`` and for a human."""

        return {
            "path": str(self.path),
            "root": self.manifest.get("root"),
            "built_at": self.manifest.get("provenance", {}).get("written_at"),
            "engines": self.manifest.get("engines", {}),
            "schema_version": self.manifest.get("version"),
            "rows": self.counts(),
            "box_sources": self.box_sources(),
        }


def open_catalog(path: Path) -> Catalog:
    """Open the catalog ``path`` points at.

    :param path: the ``catalog`` pointer, or a version directory.
    :return: an open, read-only catalog.
    :raises FileNotFoundError: if there is nothing to open.
    """

    return Catalog(resolve(Path(path)))
