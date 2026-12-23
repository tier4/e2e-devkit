"""The one video encoder: RGB frames streamed into an ``ffmpeg`` subprocess encoding H.264 mp4."""

from __future__ import annotations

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

    Use as a context manager, or call :meth:`close` explicitly; the file is not
    playable until the encoder has been allowed to finish.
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
                    str(self.path),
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
        self._process.stdin.write(frame.tobytes())

    def close(self) -> None:
        """Finish the encode.  Safe to call when nothing was written."""
        if self._process is None:
            return
        if self._process.stdin is not None:
            self._process.stdin.close()
        returncode = self._process.wait()
        self._process = None
        if returncode != 0:
            raise RuntimeError(f"ffmpeg exited with status {returncode} writing {self.path}")

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
