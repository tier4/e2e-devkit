"""Read-only queries for the audit store."""

from contextlib import closing
from pathlib import Path
from typing import Any

from e2e_devkit.database.audits.connection import open_audits
from e2e_devkit.database.audits.schema import SCHEMA_VERSION, store_ddl_digest


def audits_summary(path: Path) -> dict[str, Any]:
    """Report the store's schema, row counts and the batches behind them."""
    with closing(open_audits(path)) as conn:
        digest = store_ddl_digest(conn)
        table_names = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables = {
            str(name): int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
            for (name,) in table_names
        }
        sources = [
            dict(row)
            for row in conn.execute(
                "SELECT tool, COUNT(*) AS n_sources, MIN(imported_at) AS first_import, "
                "MAX(imported_at) AS last_import, COUNT(DISTINCT path) AS n_files "
                "FROM meta_source GROUP BY tool ORDER BY tool"
            )
        ]
    return {
        "db": str(path),
        "bytes": path.stat().st_size,
        "schema_version": SCHEMA_VERSION,
        "ddl_digest": digest,
        "tables": tables,
        "sources": sources,
    }
