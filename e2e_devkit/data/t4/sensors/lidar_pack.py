"""Reading the concatenated LiDAR sweeps a scene stores as one pack.

``data/LIDAR_CONCAT.pack`` holds every sweep of a scene in one file with an index, because one
open descriptor per sweep does not survive a DataLoader with several workers. The decompressor is
thread-local: the training path reads one scene from several workers at once, and ``pread`` takes
an explicit offset, so reads do not share a file position.
"""

from __future__ import annotations

import json
import os
import struct
import threading
from collections import OrderedDict
from contextlib import suppress
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Dict, Sequence

import numpy as np

from e2e_devkit.common.artifact_io import check_stamp

if TYPE_CHECKING:
    import zstandard as zstd

#: Decoded sweeps each reader keeps.
FRAME_CACHE_SIZE = 2
_LIDAR_TLS = threading.local()

#: The first and last eight bytes of a pack, and the one definition of them: the pack
#: writers and every reader of the format import it.
PACK_MAGIC = b"T4PACK\x00\x01"
PACK_FORMAT = "t4pack"
PACK_VERSION = 1


class T4LidarPackReader:
    """Random-access reader for T4 ``LIDAR_CONCAT.pack`` files.

    Three settings shape its cost:

    * Frame decompression reuses one ``ZstdDecompressor`` per reader thread (``_thread_dctx``)
      instead of constructing one per frame, because the reader sits on the DataLoader hot path.
    * ``T4E2E_PACK_READ_TIMEOUT`` (seconds, off by default) wraps each frame read in a watchdog
      thread. A filesystem that blocks inside ``pread`` otherwise hangs the worker with no
      diagnostic. It is opt-in because creating and joining a thread per read is an avoidable cost
      on a healthy filesystem.
    * ``FRAME_CACHE_SIZE`` (2 frames) keeps the most recently decoded sweeps. Consecutive windows
      overlap (window ``c``'s centre is window ``c+1``'s history), so a batch fetched in centre
      order asks for the same frame two or three times. The cache is small on purpose: a decoded
      sweep is ~8 MB and every worker holds one reader per cached scene, so the memory multiplies
      by (workers x cached scenes x ranks). ``0`` disables it.

    Cached arrays are handed out read-only, so a caller that mutates one fails loudly instead of
    corrupting a sweep that other windows read.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        self._dctx = self._make_dctx()
        size = self.path.stat().st_size
        trailer = os.pread(self._fd, 24, size - 24)
        if len(trailer) != 24 or trailer[16:] != PACK_MAGIC:
            self.close()
            raise ValueError(f"{self.path}: not a T4 LiDAR pack")
        index_offset, index_size = struct.unpack("<QQ", trailer[:16])
        if os.pread(self._fd, len(PACK_MAGIC), 0) != PACK_MAGIC:
            self.close()
            raise ValueError(f"{self.path}: invalid T4 LiDAR pack magic")
        import zstandard as zstd

        try:
            index = json.loads(self._dctx.decompress(os.pread(self._fd, index_size, index_offset)))
        except (ValueError, zstd.ZstdError) as error:
            self.close()
            raise ValueError(f"{self.path}: unreadable LiDAR pack index: {error}") from error
        try:
            check_stamp(index, PACK_FORMAT, PACK_VERSION, what=f"{self.path}: LiDAR pack")
        except ValueError:
            self.close()
            raise
        frames = index.get("frames")
        if not isinstance(frames, list) or not isinstance(index.get("n_frames"), int):
            self.close()
            raise ValueError(f"{self.path}: LiDAR pack index has invalid frame metadata")
        self._frame_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.n_frames = int(index["n_frames"])
        if self.n_frames < 0 or self.n_frames != len(frames):
            self.close()
            raise ValueError(f"{self.path}: n_frames does not match the frame index")
        data_end = index_offset
        try:
            for frame_index, frame in enumerate(frames):
                self._validate_frame_entry(frame, frame_index, data_end)
        except ValueError:
            self.close()
            raise
        self.frames = frames

    @staticmethod
    def _validate_frame_entry(frame: object, index: int, data_end: int) -> None:
        """Reject a corrupt index entry at open time, not at first read."""

        if not isinstance(frame, dict):
            raise ValueError(f"T4 LiDAR pack frame {index} is not an object")
        required = {"offset", "size", "n_points", "dtypes"}
        if not required <= frame.keys():
            raise ValueError(
                f"T4 LiDAR pack frame {index} is missing {sorted(required - frame.keys())}"
            )
        offset, size, n_points = frame["offset"], frame["size"], frame["n_points"]
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (offset, size, n_points)
        ):
            raise ValueError(f"T4 LiDAR pack frame {index} has non-integer bounds or point count")
        if offset < len(PACK_MAGIC) or size <= 0 or n_points < 0 or offset + size > data_end:
            raise ValueError(f"T4 LiDAR pack frame {index} has invalid bounds or point count")
        dtypes = frame["dtypes"]
        if not isinstance(dtypes, list) or len(dtypes) != 5:
            raise ValueError(f"T4 LiDAR pack frame {index} must describe 5 columns")
        if any(dtype not in {"u1", "i1", "f4s"} for dtype in dtypes):
            raise ValueError(f"T4 LiDAR pack frame {index} has an unknown column dtype")

    @staticmethod
    def _make_dctx() -> zstd.ZstdDecompressor:
        import zstandard as zstd

        return zstd.ZstdDecompressor()

    @staticmethod
    def _thread_dctx() -> zstd.ZstdDecompressor:
        """One reusable decompressor per reader thread.

        ``ZstdDecompressor`` is not documented thread-safe, and constructing
        one per frame costs measurably on the DataLoader hot path — hence one
        instance per thread, reused across frames.
        """
        import zstandard as zstd

        decoder = getattr(_LIDAR_TLS, "dctx", None)
        if decoder is None:
            decoder = _LIDAR_TLS.dctx = zstd.ZstdDecompressor()
        return decoder

    @staticmethod
    def decode_frame(compressed: bytes, dtypes: Sequence[str], n: int) -> np.ndarray:
        for column, dtype in enumerate(dtypes):
            if dtype not in ("f4s", "u1", "i1"):
                raise ValueError(f"{column}: unknown T4 pack dtype {dtype!r}")
        raw = np.frombuffer(T4LidarPackReader._thread_dctx().decompress(compressed), np.uint8)
        size = sum(4 * n if dtype == "f4s" else n for dtype in dtypes)
        if len(raw) != size:
            raise ValueError(
                f"T4 LiDAR frame holds {len(raw)} bytes, not the {size} its columns take"
            )
        out = np.empty((n, 5), dtype=np.float32)
        # A float column is stored as its four byte planes; each is written straight
        # into the bytes of the output's rows, the leading float columns in one copy.
        rows = out.view(np.uint8).reshape(n, 20)
        prefix = 0
        while prefix < len(dtypes) and dtypes[prefix] == "f4s":
            prefix += 1
        pos = 4 * n * prefix
        rows[:, : 4 * prefix] = raw[:pos].reshape(4 * prefix, n).T
        for column in range(prefix, len(dtypes)):
            if dtypes[column] == "f4s":
                rows[:, 4 * column : 4 * column + 4] = raw[pos : pos + 4 * n].reshape(4, n).T
                pos += 4 * n
            else:
                out[:, column] = raw[pos : pos + n].view(
                    np.int8 if dtypes[column] == "i1" else np.uint8
                )
                pos += n
        return out

    def read_frame(self, index: int) -> np.ndarray:
        index = int(index)
        if not 0 <= index < self.n_frames:
            raise IndexError(f"{self.path}: frame {index} outside pack")
        cached = self._frame_cache.get(index)
        if cached is not None:
            self._frame_cache.move_to_end(index)
            return cached
        return self._cache_frame(index, self._read_frame_uncached(index))

    def _cache_frame(self, index: int, array: np.ndarray) -> np.ndarray:
        """Keep ``array`` for the next window that asks for the same sweep."""

        array.flags.writeable = False
        self._frame_cache[index] = array
        while len(self._frame_cache) > FRAME_CACHE_SIZE:
            self._frame_cache.popitem(last=False)
        return array

    def _read_frame_uncached(self, index: int) -> np.ndarray:
        timeout = float(os.environ.get("T4E2E_PACK_READ_TIMEOUT", "0"))
        if timeout <= 0:
            return self._read_frame_direct(index)

        # Watchdog for diagnosing a filesystem that blocks inside pread(); opt-in, see the class
        # docstring.
        result: Dict[str, object] = {}

        def read() -> None:
            try:
                result["array"] = self._read_frame_direct(index)
            except Exception as exc:
                # The worker cannot raise into the caller; hand the exception
                # back so ``read_frame`` can preserve its original traceback.
                result["error"] = exc

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError(
                f"LiDAR pack read exceeded {timeout:g}s (possible filesystem "
                f"hang): {self.path} frame {index}"
            )
        if "error" in result:
            error = result["error"]
            if isinstance(error, BaseException):
                raise error
            raise RuntimeError(f"LiDAR pack read failed with non-exception: {error!r}")
        array = result.get("array")
        if not isinstance(array, np.ndarray):
            raise RuntimeError("LiDAR pack read completed without an array")
        return array

    def _read_frame_direct(self, index: int) -> np.ndarray:
        import zstandard as zstd

        frame = self.frames[index]
        compressed = os.pread(self._fd, int(frame["size"]), int(frame["offset"]))
        try:
            return self.decode_frame(compressed, frame["dtypes"], int(frame["n_points"]))
        except (ValueError, zstd.ZstdError) as error:
            raise ValueError(f"{self.path}: LiDAR frame {index}: {error}") from error

    # The reader owns a file descriptor: `with` guarantees it is released.
    def __enter__(self) -> "T4LidarPackReader":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.close()

    def close(self) -> None:
        file_descriptor = getattr(self, "_fd", -1)
        if file_descriptor >= 0:
            os.close(file_descriptor)
            self._fd = -1

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        with suppress(Exception):
            self.close()
