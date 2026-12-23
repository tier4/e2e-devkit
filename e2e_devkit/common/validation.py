"""Small, dependency-free validators for public configuration boundaries."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from numbers import Integral, Real
from os import PathLike, fspath
from typing import Any


def require_text(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    """Return a text value, rejecting implicit string coercion."""

    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{field_name} must not be empty")
    return value


def require_path_text(value: Any, field_name: str) -> str:
    """Return a path-like value as text."""

    if not isinstance(value, (str, PathLike)):
        raise ValueError(f"{field_name} must be a path or string")
    path = fspath(value)
    if isinstance(path, bytes):
        raise ValueError(f"{field_name} must use text, not bytes")
    if not path:
        raise ValueError(f"{field_name} must not be empty")
    return path


def require_int(value: Any, field_name: str, *, minimum: int | None = None) -> int:
    """Return an integer, rejecting booleans and lossy numeric coercion."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{field_name} must be an integer")
    normalized = int(value)
    if minimum is not None and normalized < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    return normalized


def require_int_sequence(
    value: Any,
    field_name: str,
    *,
    minimum: int | None = None,
    allow_empty: bool = True,
) -> tuple[int, ...]:
    """Return an iterable of strict integers as a tuple.

    This is intentionally independent of NumPy so array-backed and plain-Python
    callers share one boundary rule. Strings and mappings are rejected instead
    of being interpreted as iterables of keys or characters.
    """

    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{field_name} must be an iterable of integers")
    try:
        values = tuple(value)
    except TypeError as error:
        raise ValueError(f"{field_name} must be an iterable of integers") from error
    if not allow_empty and not values:
        raise ValueError(f"{field_name} must not be empty")
    return tuple(require_int(item, f"{field_name} item", minimum=minimum) for item in values)


def require_rank(rank: Any, world_size: Any) -> tuple[int, int]:
    """Return a validated ``(rank, world_size)`` pair."""

    normalized_rank = require_int(rank, "rank", minimum=0)
    normalized_world_size = require_int(world_size, "world_size", minimum=1)
    if normalized_rank >= normalized_world_size:
        raise ValueError(f"rank must be in [0, {normalized_world_size}), got {normalized_rank}")
    return normalized_rank, normalized_world_size


def require_float(
    value: Any,
    field_name: str,
    *,
    minimum: float | None = None,
    inclusive: bool = True,
    finite: bool = True,
) -> float:
    """Return a real number with an optional lower bound.

    Infinite values are rejected by default. Set ``finite=False`` for APIs
    where infinity is a meaningful sentinel, such as an unbounded threshold;
    ``NaN`` remains invalid in either mode.
    """

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        normalized = float(value)
    except OverflowError as error:
        raise ValueError(f"{field_name} is outside the float range") from error
    if math.isnan(normalized) or (finite and not math.isfinite(normalized)):
        raise ValueError(f"{field_name} must be finite")
    if minimum is not None and (normalized < minimum or (not inclusive and normalized == minimum)):
        if not inclusive and minimum == 0.0:
            raise ValueError(f"{field_name} must be positive")
        qualifier = "at least" if inclusive else "greater than"
        raise ValueError(f"{field_name} must be {qualifier} {minimum}")
    return normalized


def require_bool(value: Any, field_name: str) -> bool:
    """Return a real boolean, rejecting truthiness-based configuration."""

    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value


def require_choice(value: Any, field_name: str, allowed: Collection[str]) -> str:
    """Return a case-normalized value from a finite string vocabulary."""

    normalized = require_text(value, field_name).lower()
    if normalized not in allowed:
        raise ValueError(f"{field_name} must be one of the valid choices {sorted(allowed)}")
    return normalized


def require_string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    """Return an ordered tuple of non-empty strings.

    Sets are rejected because their iteration order would make fingerprints and
    reports depend on process state. A bare string is one item, not a sequence
    of characters.
    """

    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, (Mapping, bytes, bytearray, set, frozenset)):
        raise ValueError(f"{field_name} must be a string or a sequence of strings")
    else:
        try:
            values = tuple(value)
        except TypeError as error:
            raise ValueError(f"{field_name} must be a string or a sequence of strings") from error
    return tuple(require_text(item, f"{field_name} item") for item in values)


def require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    """Return a shallow copy of a mapping configuration section."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return dict(value)


__all__ = [
    "require_bool",
    "require_choice",
    "require_float",
    "require_int",
    "require_int_sequence",
    "require_mapping",
    "require_path_text",
    "require_rank",
    "require_string_tuple",
    "require_text",
]
