"""Read the cameras exposed by the public T4 contract, from JPEG directories or mp4."""

from __future__ import annotations

import functools
import json
import logging
import os
from abc import ABC, abstractmethod
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.extras import require_extra

COMPRESSION_MANIFEST = "compression_manifest.json"

#: Decoded frames an mp4 source keeps: one default history window.
_CACHE_FRAMES = 31
#: Decoder and scaler threads per mp4 source.
_DECODE_THREADS = 4
#: Seeks tried, each from an earlier keyframe, before decoding from the start.
_SEEK_ATTEMPTS = 4
#: How an mp4 source decodes and resizes: see :class:`Mp4VideoSource`.
VIDEO_DECODE_MODES: Tuple[str, ...] = ("auto", "nvdec", "swscale", "pil")
#: Set once NVDEC failed to open in this process, so ``auto`` stops trying.
_NVDEC_FAILED: List[str] = []

logger = logging.getLogger(__name__)
#: Decoder handles inherited across fork, kept alive because freeing them in the
#: child would join threads that only exist in the parent.
_INHERITED_HANDLES: List[Any] = []


class CameraSourceError(DevkitError):
    """A camera's frames cannot be read as requested."""


class CameraSource(ABC):
    """One camera's raw export frames, addressed by their original frame numbers.

    Derived readers add ``frame_offset`` before requesting a frame.
    """

    def __init__(self, name: str, image_size_hw: Tuple[int, int]) -> None:
        """
        :param name: camera channel name.
        :param image_size_hw: output resolution as ``(height, width)``.
        """
        self.name = name
        self.height, self.width = int(image_size_hw[0]), int(image_size_hw[1])

    def _resized(self, image: Any) -> npt.NDArray[np.uint8]:
        """``convert("RGB")``, then Pillow's default ``resize((W, H))``: JPEG directories and the
        ``pil`` mp4 mode (the other modes resize while they decode, :class:`Mp4VideoSource`)."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return np.asarray(image.resize((self.width, self.height)), np.uint8)

    @abstractmethod
    def read(self, frame_index: int) -> Optional[npt.NDArray[np.uint8]]:
        """
        Decode one frame.
        :param frame_index: raw export frame number.
        :return: ``[H, W, 3]`` uint8 RGB, or ``None`` when the frame is absent.
        """

    @abstractmethod
    def native_size(self) -> Optional[Tuple[int, int]]:
        """
        :return: the source resolution as ``(width, height)``, for rescaling
            intrinsics; ``None`` when no frame is readable.
        """

    def close(self) -> None:  # noqa: B027 - optional hook, not abstract
        """Release any held resources.

        A default no-op rather than an abstract method: a JPEG source holds
        nothing to release, and forcing every subclass to declare that would be
        noise.
        """

    def __enter__(self) -> CameraSource:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()


class JpegDirectorySource(CameraSource):
    """Frames stored as one JPEG per frame.

    A frame is read as ``convert("RGB")`` then ``resize((W, H))`` with Pillow's default
    resampling, without normalization.
    """

    def __init__(
        self,
        name: str,
        directory: Path,
        image_size_hw: Tuple[int, int],
        digits: Optional[int] = None,
    ) -> None:
        """
        :param name: camera channel name.
        :param directory: the camera's image directory.
        :param image_size_hw: output resolution as ``(height, width)``.
        :param digits: filename zero-padding; probed when omitted.
        """
        super().__init__(name, image_size_hw)
        self.directory = Path(directory)
        self._digits = digits if digits is not None else self._probe_digits(self.directory)
        self._native: Optional[Tuple[int, int]] = None

    @staticmethod
    def _probe_digits(directory: Path) -> int:
        """Resolve the export's filename convention once per camera."""
        for digits in (5, 4):
            if (directory / f"{0:0{digits}d}.jpg").is_file():
                return digits
        for entry in directory.iterdir():
            stem = entry.name[:-4]
            if entry.name.lower().endswith(".jpg") and stem.isdigit():
                return len(stem)
        return 5

    def path_for(self, frame_index: int) -> Optional[Path]:
        """
        :param frame_index: raw export frame number.
        :return: the JPEG path, or ``None`` when absent.
        """
        path = self.directory / f"{frame_index:0{self._digits}d}.jpg"
        if path.is_file():
            return path
        # Raw exports mix five- and four-digit names, sometimes in one directory.
        alternate = self.directory / f"{frame_index:0{4 if self._digits == 5 else 5}d}.jpg"
        return alternate if alternate.is_file() else None

    def read(self, frame_index: int) -> Optional[npt.NDArray[np.uint8]]:
        """
        :param frame_index: raw export frame number.
        :return: ``[H, W, 3]`` uint8 RGB, or ``None``.
        """
        from PIL import Image

        path = self.path_for(frame_index)
        if path is None:
            return None
        with Image.open(path) as image:
            self._native = image.size
            return self._resized(image)

    def native_size(self) -> Optional[Tuple[int, int]]:
        """:return: ``(width, height)`` of the stored images."""
        if self._native is not None:
            return self._native
        from PIL import Image

        for frame_index in range(256):
            path = self.path_for(frame_index)
            if path is None:
                continue
            with Image.open(path) as image:  # header only, no pixel decode
                self._native = image.size
                return self._native
        return None


class Mp4VideoSource(CameraSource):
    """Frames stored as one video per camera, located through the compression manifest.

    Scene frame N is the video frame at the position of N's JPEG name in the
    manifest's ``frames``; a name the manifest does not list reads as ``None``.

    How frames are decoded and resized is one of :data:`VIDEO_DECODE_MODES`,
    from the ``decode`` argument or else ``T4E2E_VIDEO_DECODE``:

    * ``auto`` (default): ``nvdec`` where a CUDA video decoder opens, else
      ``swscale``. The two return bit-identical frames (HEVC decoding is exact),
      so a machine without a GPU reads the same pixels, only slower. A fallback
      is logged once per process.
    * ``nvdec``: NVDEC (PyAV's CUDA hwaccel), no software fallback. Each process
      opens its own decoder on the GPU ``common.devices.resolve_device`` gives it: the GPU of its
      ``LOCAL_RANK`` when that is one of the visible devices, else the current CUDA device.
    * ``swscale``: software decode.
    * ``pil``: software decode to full-resolution RGB, then Pillow's resize; only requested frames
      are cached. Its frames differ from the other modes' by resize rounding.

    Every mode but ``pil`` resizes by swscale straight from the decoded picture
    and caches the frames a forward decode passes on its way to the requested
    one, so a window sliding over consecutive frames (``c - 10``, ``c - 5``, ``c``
    for consecutive ``c``) decodes each frame once instead of seeking back to a
    keyframe on every read.
    """

    def __init__(
        self,
        name: str,
        path: Path,
        frames: Sequence[str],
        image_size_hw: Tuple[int, int],
        decode: Optional[str] = None,
    ) -> None:
        """
        :param name: camera channel name.
        :param path: the camera's mp4.
        :param frames: the manifest's JPEG name for each video frame, in order.
        :param image_size_hw: output resolution as ``(height, width)``.
        :param decode: one of :data:`VIDEO_DECODE_MODES`; ``None`` reads
            ``T4E2E_VIDEO_DECODE`` (default ``auto``).
        """
        super().__init__(name, image_size_hw)
        self.decode = decode or os.environ.get("T4E2E_VIDEO_DECODE") or "auto"
        if self.decode not in VIDEO_DECODE_MODES:
            raise CameraSourceError(
                f"video decode mode {self.decode!r} is not one of {list(VIDEO_DECODE_MODES)}"
            )
        self.path = Path(path)
        self.frames = tuple(frames)
        self._positions = _frame_positions(self.frames)
        self._native: Optional[Tuple[int, int]] = None
        self._cache: Dict[int, npt.NDArray[np.uint8]] = {}
        self._lead = 0
        self._forget_handles()

    def __reduce__(self) -> Any:
        # Decoder handles belong to the process that opened them; a copy opens its own.
        return type(self), (
            self.name,
            self.path,
            self.frames,
            (self.height, self.width),
            self.decode,
        )

    def __del__(self) -> None:
        if "_container" in self.__dict__:
            self._close_handles()

    def read(self, frame_index: int) -> Optional[npt.NDArray[np.uint8]]:
        """
        :param frame_index: scene frame index.
        :return: ``[H, W, 3]`` uint8 RGB, or ``None`` when the manifest does not list it.
        """
        position = self._positions.get(frame_index)
        if position is None:
            return None
        image = self._cache.pop(position, None)
        if image is None:
            image = self._resize(self._decode(position))
        self._remember(position, image)
        return image

    def _remember(self, position: int, image: npt.NDArray[np.uint8]) -> None:
        self._cache[position] = image
        if len(self._cache) > _CACHE_FRAMES:
            # Drop the end of the cached range read longer ago: windows step on,
            # and a jump leaves a stale end.
            order = list(self._cache)
            del self._cache[min((min(order), max(order)), key=order.index)]

    def native_size(self) -> Optional[Tuple[int, int]]:
        """:return: ``(width, height)`` of the video."""
        if self._native is None:
            self._ensure_open()
        return self._native

    def close(self) -> None:
        """Close the video and drop the cached frames."""
        self._close_handles()
        self._cache.clear()

    def _forget_handles(self) -> None:
        self._container: Any = None
        self._stream: Any = None
        self._frames_iter: Optional[Iterator[Tuple[int, Any]]] = None
        self._reformatter: Any = None
        self._next_position: Optional[int] = None
        self._landing_dts: Optional[int] = None
        self._owner_pid: Optional[int] = None
        self._decoder: Optional[str] = None

    def _close_handles(self) -> None:
        if self._container is not None:
            if self._owner_pid == os.getpid():
                self._frames_iter = None
                self._container.close()
            else:
                _INHERITED_HANDLES.append((self._container, self._frames_iter, self._reformatter))
        self._forget_handles()

    def _ensure_open(self) -> None:
        if self._container is not None and self._owner_pid == os.getpid():
            return
        self._close_handles()
        av = require_extra("av")

        container = None
        if self.decode == "nvdec" or (self.decode == "auto" and not _NVDEC_FAILED):
            hwaccel = require_extra("av.codec.hwaccel").HWAccel(
                device_type="cuda", device=_nvdec_device(), allow_software_fallback=False
            )
            try:
                container = av.open(str(self.path), hwaccel=hwaccel)
            except av.error.FFmpegError as error:
                if self.decode == "nvdec":
                    raise
                _NVDEC_FAILED.append(str(error))
                logger.warning("NVDEC unavailable (%s); decoding mp4 cameras in software", error)
        decoder = "nvdec" if container is not None else "cpu"
        if container is None:
            container = av.open(str(self.path))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = _DECODE_THREADS
        rate, base = stream.average_rate, stream.time_base
        ticks = rate.denominator * base.denominator if rate and base else 0
        step = Fraction(ticks, rate.numerator * base.numerator) if rate and base and ticks else None
        if step is None or step.denominator != 1 or stream.start_time is None:
            container.close()
            raise CameraSourceError(f"{self.path}: frames cannot be located by timestamp")
        frames = stream.frames  # read before close(): the stream dies with the container
        if frames and frames != len(self.frames):
            container.close()
            raise CameraSourceError(
                f"{self.path}: {frames} frames, but {COMPRESSION_MANIFEST} lists {len(self.frames)}"
            )
        self._container, self._stream, self._owner_pid = container, stream, os.getpid()
        self._decoder = decoder
        self._step, self._origin = int(step), int(stream.start_time)
        self._native = (int(stream.codec_context.width), int(stream.codec_context.height))
        # Owned by the source: PyAV's shared converter hangs in a forked child.
        self._reformatter = av.video.reformatter.VideoReformatter()
        self._frames_iter, self._next_position = self._decoded_frames(), 0

    def _decoded_frames(self) -> Iterator[Tuple[int, Any]]:
        """Decoded frames from the demuxer's position, numbered by timestamp."""
        self._landing_dts = None
        for packet in self._container.demux(self._stream):
            if self._landing_dts is None and packet.dts is not None:
                self._landing_dts = int(packet.dts)
            if packet.is_keyframe and packet.pts is not None and packet.dts is not None:
                # How much later than decoded a keyframe is shown, at most.
                self._lead = max(self._lead, int(packet.pts) - int(packet.dts))
            for frame in packet.decode():
                number, off_grid = divmod(int(frame.pts) - self._origin, self._step)
                if off_grid:
                    raise CameraSourceError(f"{self.path}: timestamp {frame.pts} is off the grid")
                yield number, frame

    def _decode_forward(self, position: int) -> Any:
        """:return: frame ``position`` from the running decoder, or ``None`` past it."""
        for number, frame in self._frames_iter or ():
            self._next_position = number + 1
            if number >= position:
                return frame if number == position else None
            # Decoded anyway, and a sliding window asks for it next.
            window = self.decode != "pil" and position - number < _CACHE_FRAMES
            if window and number not in self._cache:
                self._remember(number, self._resize(frame))
        self._frames_iter = self._next_position = None
        return None

    def _decode(self, position: int) -> Any:
        """:return: video frame ``position``; under ``auto``, an NVDEC decoder that
        fails mid-stream (e.g. a size it does not support) is replaced by software."""
        av = require_extra("av")

        try:
            return self._decode_once(position)
        except av.error.FFmpegError as error:
            if self.decode != "auto" or self._decoder != "nvdec":
                raise
            _NVDEC_FAILED.append(str(error))
            logger.warning("NVDEC failed (%s); decoding mp4 cameras in software", error)
            self._close_handles()
            return self._decode_once(position)

    def _decode_once(self, position: int) -> Any:
        """:return: video frame ``position``, decoded on from the running decoder or
        from a keyframe before it."""
        av = require_extra("av")

        self._ensure_open()
        timestamp = self._origin + position * self._step
        if self._next_position is not None and self._next_position <= position:
            # Decode on if the running decoder is past the target's keyframe; the
            # index lists keyframes by decode time.
            entries = self._stream.index_entries
            found = entries.search_timestamp(timestamp - self._lead)
            shown = self._origin + self._next_position * self._step
            # Within the cache window, decoding on keeps the frames in between for
            # the reads a sliding window makes next, where a seek would skip them.
            near = self.decode != "pil" and position - self._next_position < _CACHE_FRAMES
            if near or found < 0 or entries[found].timestamp + self._lead <= shown:
                frame = self._decode_forward(position)
                if frame is not None:
                    return frame
        for _ in range(_SEEK_ATTEMPTS):
            try:
                self._container.seek(timestamp, stream=self._stream)
            except av.error.FFmpegError:
                break
            self._frames_iter = self._decoded_frames()
            frame = self._decode_forward(position)
            if frame is not None:
                return frame
            if self._landing_dts is None:
                break
            # Open GOP: the keyframe found is shown after the target.
            timestamp = self._landing_dts - 1
        self._close_handles()
        self._ensure_open()
        frame = self._decode_forward(position)
        if frame is None:
            raise CameraSourceError(f"{self.path}: video frame {position} could not be decoded")
        return frame

    def _resize(self, frame: Any) -> npt.NDArray[np.uint8]:
        if self.decode != "pil":
            # Area averaging: the output is several times smaller than the video.
            rgb = self._reformatter.reformat(
                frame,
                width=self.width,
                height=self.height,
                format="rgb24",
                interpolation="AREA",
                threads=_DECODE_THREADS,
            )
            return rgb.to_ndarray()
        from PIL import Image

        rgb = self._reformatter.reformat(frame, format="rgb24", threads=_DECODE_THREADS)
        return self._resized(Image.fromarray(rgb.to_ndarray()))


def _nvdec_device() -> Optional[str]:
    """:return: the index of this process's GPU (``resolve_device``), so every rank of a node
    decodes on its own GPU, or ``None`` (the decoder's first GPU) without CUDA."""
    from e2e_devkit.common.devices import resolve_device

    device = resolve_device()
    return None if device.type != "cuda" else str(device.index)


@functools.cache
def _video_readable() -> bool:
    """:return: whether PyAV, from the ``video`` extra, is installed.

    A PyAV that is installed but cannot load (its native libraries fail to import) raises: a broken
    install is not a missing extra, and treating it as one would make every video scene silently
    unreadable.
    """
    try:
        require_extra("av")
    except ModuleNotFoundError:
        return False
    return True


def _manifest_frames(scene_dir: Path) -> Dict[str, List[str]]:
    """:return: camera -> manifest ``frames``, for entries that name each video frame once."""
    path = scene_dir / COMPRESSION_MANIFEST
    try:
        stat = path.stat()
    except OSError:
        return {}
    try:
        return _parse_manifest(path, stat.st_mtime_ns, stat.st_size)
    except OSError:  # not cached: a failed NFS read must not hide the cameras
        return {}


@functools.lru_cache(maxsize=8)
def _parse_manifest(path: Path, _mtime_ns: int, _size: int) -> Dict[str, List[str]]:
    # Cached by file version: every camera of a scene is opened from one manifest.
    raw = path.read_bytes()
    try:
        cameras = json.loads(raw)["cameras"]
    except (ValueError, KeyError, TypeError):
        return {}
    usable = {}
    for name, entry in cameras.items() if isinstance(cameras, dict) else ():
        frames = entry.get("frames") if isinstance(entry, dict) else None
        if (
            isinstance(frames, list)
            and frames
            and all(isinstance(frame, str) for frame in frames)
            and len(set(frames)) == len(frames) == entry.get("n_frames", len(frames))
        ):
            usable[name] = frames
    return usable


def _frame_positions(frames: Sequence[str]) -> Dict[int, int]:
    """:return: frame number -> video position, keyed as the JPEG files are;
    sub-frame names are left out."""
    return {
        int(Path(frame).stem): position
        for position, frame in enumerate(frames)
        if Path(frame).stem.isdecimal()
    }


def available_cameras(scene_dir: str | Path, *, decodable: bool = True) -> Dict[str, str]:
    """Return the cameras a scene stores readably.

    A camera is readable as a JPEG directory, or as an mp4 that
    ``compression_manifest.json`` maps when PyAV is installed; the directory wins
    where both exist.

    This is deliberately separate from the recording's camera register, which is the
    *calibration* register. The two disagree in practice: a camera can be
    calibrated but not exported, or exported as an mp4 the manifest does not map.

    :param scene_dir: the T4 scene directory.
    :param decodable: drop mp4s when PyAV is missing; the catalog scan passes
        ``False`` to record what is on disk.
    :return: camera name -> ``"jpeg_dir"`` or ``"mp4"``.
    """
    data_dir = Path(scene_dir) / "data"
    found: Dict[str, str] = {}
    if not data_dir.is_dir():
        return found
    videos = []
    for entry in sorted(data_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir() and entry.name.startswith("CAM_"):
            found[entry.name] = "jpeg_dir"
        elif entry.name.startswith("CAM_") and entry.name.endswith(".mp4") and entry.is_file():
            videos.append(entry.name[: -len(".mp4")])
    readable = videos and (_video_readable() or not decodable)
    mapped = _manifest_frames(Path(scene_dir)) if readable else {}
    for name in videos:
        if name in mapped:
            found.setdefault(name, "mp4")
    return dict(sorted(found.items()))


def open_camera_source(
    scene_dir: str | Path,
    name: str,
    image_size_hw: Tuple[int, int],
) -> CameraSource:
    """Open one camera.

    :param scene_dir: the T4 scene directory.
    :param name: camera channel name.
    :param image_size_hw: output resolution as ``(height, width)``.
    :return: the source.
    :raises CameraSourceError: when the scene stores no frames for this camera,
        naming what it does have -- a camera that is calibrated but not exported
        is a different problem from one the vehicle does not carry.
    """
    scene_dir = Path(scene_dir)
    storage = available_cameras(scene_dir)
    if storage.get(name) == "jpeg_dir":
        return JpegDirectorySource(name, scene_dir / "data" / name, image_size_hw)
    video = scene_dir / "data" / f"{name}.mp4"
    if storage.get(name) == "mp4":
        return Mp4VideoSource(name, video, _manifest_frames(scene_dir)[name], image_size_hw)
    # Distinguish the ways a channel can be unreadable: a video
    # that cannot be decoded or that nothing maps to scene frames, or a channel
    # the scene never exported.
    if video.is_file():
        missing = "reading it needs the 'video' extra (e2e-devkit[video])"
        if _video_readable():
            try:
                json.loads((scene_dir / COMPRESSION_MANIFEST).read_bytes())
                missing = f"{COMPRESSION_MANIFEST} does not map its frames"
            except (OSError, ValueError) as error:
                missing = f"{COMPRESSION_MANIFEST} cannot be read ({error})"
        raise CameraSourceError(f"{scene_dir}: camera {name!r} is stored as video, but {missing}.")
    raise CameraSourceError(
        f"{scene_dir}: camera {name!r} has no frames on disk. "
        f"Readable cameras: {sorted(storage)}. "
        "A camera in the recording's register but absent here is calibrated "
        "but not exported."
    )
