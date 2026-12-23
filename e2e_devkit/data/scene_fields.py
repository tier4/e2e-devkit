"""Public field selection for Scene materialization."""

from __future__ import annotations

from collections.abc import Iterable

from t4scene.requirements import FIELD_MEMBERS

ALL_FIELDS = frozenset(FIELD_MEMBERS)


def requested_fields(fields: Iterable[str] | None = None) -> frozenset[str]:
    """None requests ALL_FIELDS; unavailable fields stay absent."""
    selected = ALL_FIELDS if fields is None else frozenset(fields)
    unknown = selected - ALL_FIELDS
    if unknown:
        raise ValueError(f"Unknown scene fields: {sorted(unknown)}")
    return selected
