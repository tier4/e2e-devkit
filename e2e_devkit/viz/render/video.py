"""The one video encoder: RGB frames streamed into an ``ffmpeg`` subprocess encoding H.264 mp4."""

from __future__ import annotations

import os
import secrets
import subprocess
from pathlib import Path
from types import TracebackType

import numpy as np
import numpy.typing as npt

from e2e_devkit.common.extras import require_binary

#: libx264 at its default preset: on real renders it is ~1.9 dB (PSNR) sharper than "veryfast" at the same
#: size for ~12 ms more per 1080-pixel frame; CRF 23 is visually transparent (SSIM 0.998).
CRF = 23

__all__ = ["VideoWriter", "require_ffmpeg"]


def require_ffmpeg() -> None:
    """Raise when the ffmpeg binary that encodes the videos is not on PATH."""
    require_binary("ffmpeg", "videos are encoded through the ffmpeg binary")


class VideoWriter:
    """Stream RGB frames into an ``ffmpeg`` subprocess encoding H.264 mp4.

    libx264 with yuv420p output rejects odd frame dimensions, so every frame is
    padded to even width and height by repeating its last row and column: nothing
    is cropped away.

    Use as a context manager, or call :meth:`close` explicitly.  The video is encoded
    beside its path and put there once it is complete: leaving the block on an
    error discards it, and a file already at the path stays.
    """

    def __init__(self, path: str | Path, fps: float = 10.0, crf: int = CRF) -> None:
        """
        :param path: destination ``.mp4`` path; parent directories are created.
        :param fps: frames per second.
        :param crf: libx264 quality; lower is better and larger.
        :raises FileNotFoundError: when the ``ffmpeg`` binary is not on PATH.
        """
        require_ffmpeg()
        self.path = Path(path)
        # Not `atomic_file`: ffmpeg opens the file itself, and picks the container by its suffix.
        self._partial = self.path.with_name(
            f".{os.getpid()}.{secrets.token_hex(8)}.{self.path.name}"
        )
        self.fps = float(fps)
        self.crf = int(crf)
        self._process: subprocess.Popen | None = None
        self._size: tuple[int, int] | None = None  # (width, height)

    def write(self, frame: npt.NDArray[np.uint8]) -> None:
        """
        Append one frame.  The first frame fixes the video dimensions.
        :param frame: ``[H, W, 3]`` uint8 RGB.
        :raises ValueError: on a non-RGB frame, or one whose size changed.
        """
        frame = np.asarray(frame, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected an [H, W, 3] RGB frame, got shape {frame.shape}")
        frame = np.ascontiguousarray(
            np.pad(frame, ((0, frame.shape[0] % 2), (0, frame.shape[1] % 2), (0, 0)), mode="edge")
        )
        height, width = frame.shape[:2]

        if self._process is None:
            self._size = (width, height)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(self.fps),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-crf",
                    str(self.crf),
                    "-movflags",
                    "+faststart",
                    "-pix_fmt",
                    "yuv420p",
                    str(self._partial),
                ],
                stdin=subprocess.PIPE,
            )
        elif (width, height) != self._size:
            raise ValueError(
                f"frame size changed from {self._size} to {(width, height)}; "
                "every frame of one video must have the size of the first"
            )
        if self._process.stdin is None:  # pragma: no cover - defensive
            raise RuntimeError(f"the ffmpeg pipe for {self.path} is not open")
        try:
            self._process.stdin.write(frame.tobytes())
        except BrokenPipeError:
            status = self._process.wait()  # ffmpeg ended by itself, and has printed why
            self._end(complete=False)
            raise RuntimeError(f"ffmpeg exited with status {status} writing {self.path}") from None

    def close(self) -> None:
        """Finish the encode and put the video at its path.  Safe to call when nothing was written."""
        self._end(complete=True)

    def _end(self, complete: bool) -> None:
        """Stop the encoder, then put the video at its path when it is `complete`, or discard it."""
        if self._process is None:
            return
        process, self._process = self._process, None
        try:
            if not complete:
                process.kill()
            process.communicate()
            if complete:
                if process.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg exited with status {process.returncode} writing {self.path}"
                    )
                self._partial.replace(self.path)
        finally:
            self._partial.unlink(missing_ok=True)

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._end(complete=exc_type is None)
