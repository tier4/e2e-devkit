"""JSON encoding of records, with numeric arrays stored as typed, shaped values."""

from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np


def encode(value: Any) -> Any:
    """``value`` as JSON-ready builtins.

    A numeric array becomes ``{"$type": "array", "dtype", "shape", "values"}``, empty arrays
    included. Non-finite floats become null. Masked arrays, non-numeric arrays and objects
    without a codec raise TypeError.
    """
    if isinstance(value, np.ma.MaskedArray):
        raise TypeError("masked arrays need an explicit diagnostic encoding")
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError("only numeric arrays may be persisted")
        return {
            "$type": "array",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": encode(value.tolist()),
        }
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return encode(asdict(value))  # type: ignore[arg-type]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("record keys must be strings")
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    raise TypeError(f"no artifact codec for {type(value).__name__}")


def decode(value: Any) -> Any:
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("$type") == "array":
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "biuf":
            raise ValueError("non-numeric artifact array")
        return np.asarray(value["values"], dtype=dtype).reshape(value["shape"])
    return {key: decode(item) for key, item in value.items()}
