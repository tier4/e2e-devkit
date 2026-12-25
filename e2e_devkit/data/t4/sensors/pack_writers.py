"""LiDAR pack encoding for the point-cloud resources of a recording.

t4pack v1 (``data/LIDAR_CONCAT.pack``)::

    magic b'T4PACK\\x00\\x01' | blob_0 .. blob_{N-1} | zstd(JSON index) | <QQ off size> | magic

A LiDAR blob stores the five point columns column-major with float32 columns
byte-shuffled (``f4s``): the four bytes of each float are split into planes,
which compresses far better than interleaved floats.

Each zstd frame carries a content checksum, so a reader refuses damaged bytes instead of
decoding them. Frames without one (older packs) read as before, unverified.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from e2e_devkit.common.artifact_io import atomic_file, stamp
from e2e_devkit.data.t4.sensors.lidar_pack import PACK_FORMAT, PACK_MAGIC, PACK_VERSION


def _shuffle_f32_column(column: np.ndarray) -> bytes:
    """Byte-shuffle one float32 column into four contiguous byte planes."""

    raw = np.ascontiguousarray(column, dtype=np.float32).view(np.uint8).reshape(-1, 4)
    return np.ascontiguousarray(raw.T).tobytes()


def encode_frame(frame: np.ndarray, level: int = 1) -> tuple[bytes, list[str], int]:
    """One ``[N, 5]`` float32 sweep as ``(zstd blob, column dtypes, N)``, losslessly.

    x, y, z are byte-shuffled float32 planes. Intensity is stored as u8 and ring as i8
    when every value is an integer in range, else as float planes too, so decoding
    returns the sweep byte for byte.
    """
    import zstandard as zstd

    frame = np.asarray(frame, dtype=np.float32)
    if frame.ndim != 2 or frame.shape[1] != 5:
        raise ValueError(f"must be [N, 5], got {frame.shape}")
    parts = [_shuffle_f32_column(frame[:, column]) for column in range(3)]
    dtypes = ["f4s"] * 3
    for column, (low, high, dtype, code) in (
        (3, (0, 255, np.uint8, "u1")),
        (4, (-128, 127, np.int8, "i1")),
    ):
        values = frame[:, column]
        if len(values) and np.all(
            (values >= low) & (values <= high) & (values == np.floor(values))
        ):
            parts.append(values.astype(dtype).tobytes())
            dtypes.append(code)
        else:
            parts.append(_shuffle_f32_column(values))
            dtypes.append("f4s")
    compressor = zstd.ZstdCompressor(level=level, write_checksum=True)
    return compressor.compress(b"".join(parts)), dtypes, len(frame)


def write_pack(
    path: str | Path,
    encoded: Sequence[tuple[str, bytes, Sequence[str], int, dict[str, Any]]],
    *,
    index_extra: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Write encoded frames as one t4pack v1.

    :param encoded: per frame ``(name, blob, dtypes, n_points, extra)`` as
        :func:`encode_frame` returns them; ``extra`` is added to the frame's index entry.
    :param index_extra: added to the pack's own index.
    """
    import zstandard as zstd

    entries = []
    path = Path(path)
    with atomic_file(path, mode="wb") as writer:
        writer.write(PACK_MAGIC)
        for name, blob, dtypes, n_points, extra in encoded:
            entries.append(
                {
                    "name": name,
                    "offset": writer.tell(),
                    "size": len(blob),
                    "n_points": n_points,
                    "dtypes": list(dtypes),
                    **extra,
                }
            )
            writer.write(blob)
        index_blob = zstd.ZstdCompressor(level=19, write_checksum=True).compress(
            json.dumps(
                {
                    **stamp(PACK_FORMAT, PACK_VERSION),
                    "n_frames": len(entries),
                    "fields": ["x", "y", "z", "intensity", "ring"],
                    "frames": entries,
                    **(index_extra or {}),
                },
                separators=(",", ":"),
            ).encode()
        )
        index_offset = writer.tell()
        writer.write(index_blob)
        writer.write(struct.pack("<QQ", index_offset, len(index_blob)))
        writer.write(PACK_MAGIC)
    return {"n_frames": len(entries), "bytes": path.stat().st_size}


def write_lidar_pack(
    path: str | Path, frames: Sequence[np.ndarray], level: int = 1
) -> dict[str, int]:
    """Write ``[N_i, 5]`` float32 point frames as one t4pack v1 (:func:`encode_frame`)."""
    encoded: list[tuple[str, bytes, Sequence[str], int, dict[str, Any]]] = []
    for index, frame in enumerate(frames):
        try:
            blob, dtypes, n = encode_frame(frame, level)
        except ValueError as error:
            raise ValueError(f"LiDAR frame {index} {error}") from error
        encoded.append((f"{index:05d}.pcd.bin", blob, dtypes, n, {}))
    return write_pack(path, encoded)
