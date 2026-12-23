"""Tab-separated output shared by the catalog and audit store commands."""

from __future__ import annotations

from typing import Any, Iterable, Sequence


def cell(value: Any) -> str:
    """Render one value for TSV, without letting it invent a column."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value).replace("\t", " ").replace("\n", " ")


def print_tsv(rows: Iterable[Sequence[Any]], header: Sequence[str] | None = None) -> None:
    """Print ``header`` (when given) and one line per row."""
    if header is not None:
        print("\t".join(header))
    for row in rows:
        print("\t".join(cell(value) for value in row))
