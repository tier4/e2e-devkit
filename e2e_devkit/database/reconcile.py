"""Report the verdicts a catalog can no longer place.

A verdict keys on ``scene_dir``, the root-relative POSIX path, never on the
catalog's ``scene_id``, which the next build reassigns. The path is stable only as
long as the tree keeps it: rename a scene or drop it upstream, and every verdict
naming it goes on pointing at a path that is not there. Nothing fails; a join that
used to return the verdict returns no row, which reads exactly like "never
audited". :func:`reconcile_audits` reports those orphans and writes nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from e2e_devkit.database.catalog.query import open_catalog

__all__ = ["reconcile_audits"]

#: One row per orphaned path, worst first: a truncated report should lose the
#: scene with one stale verdict rather than the one with forty.
_AUDIT_ORPHANS = (
    "SELECT a.scene_dir AS scene_dir, COUNT(*) AS n_rows, "
    "string_agg(DISTINCT a.kind, ',') AS kinds "
    "FROM meta_scene_audit a ANTI JOIN scene s ON s.scene_dir = a.scene_dir "
    "GROUP BY a.scene_dir ORDER BY n_rows DESC, a.scene_dir"
)


def reconcile_audits(store: Path, catalog_db: Path) -> Dict[str, Any]:
    """Compare every verdict's ``scene_dir`` against one catalog's scenes.

    Read-only on both.

    :param store: the audit store.
    :param catalog_db: the catalog to resolve its paths against.
    :return: a JSON-serialisable report; ``orphaned`` counts the verdicts on a path
        the catalog does not hold.
    :raises FileNotFoundError: if either is not there.
    :raises RuntimeError: if either was written by a different devkit.
    """
    with open_catalog(catalog_db) as conn:
        conn.attach_store(store)
        rows = int(conn.sql("SELECT COUNT(*) FROM meta_scene_audit")[0][0])
        orphans: list[Dict[str, Any]] = [
            {
                "scene_dir": str(row["scene_dir"]),
                "rows": int(row["n_rows"]),
                "kinds": sorted(str(row["kinds"]).split(",")),
            }
            for row in conn.rows(_AUDIT_ORPHANS)
        ]
        written = (conn.manifest.get("provenance") or {}).get("written_at")
    orphaned = sum(int(orphan["rows"]) for orphan in orphans)
    return {
        "db": str(store),
        "catalog": str(catalog_db),
        "catalog_built_at": None if written is None else str(written),
        "rows": rows,
        "resolved": rows - orphaned,
        "orphaned": orphaned,
        "orphans": orphans,
    }
