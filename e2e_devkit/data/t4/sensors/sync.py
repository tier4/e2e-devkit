"""Camera capture offsets: how far each camera's image trails its LiDAR frame.

A recording names one frame index for every sensor, which reads as though the LiDAR sweep and
the camera frame were simultaneous. They are not: every camera trails its LiDAR frame, and by how
much depends on the channel and on the vehicle.

The offsets can exceed a frame and differ between channels of one rig and between vehicles for one
channel, so no table stands in for them. Every offset is read from the scene's own sensor times
(:func:`camera_offsets`, which the catalog records per camera). The video-backed channels have
degenerate leading timestamps (the first records share one value);
:meth:`SensorSync.validate_channel` reports such a channel unusable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from e2e_devkit.common.timestamps import ns_to_s, s_to_ms
from e2e_devkit.data.t4.constants import T4_LIDAR_PACK_NAME

#: An offset larger than this marks the channel unusable: at 10 Hz this is over two
#: frames of skew, which means the channel is misaligned.
MAX_CORRECTION_S = 0.25


@dataclass
class ChannelTimes:
    """One sensor channel's per-frame timestamps."""

    channel: str
    frames: Dict[int, int]  # frame index -> timestamp, nanoseconds

    def timestamp_ns(self, frame_index: int) -> Optional[int]:
        """
        :param frame_index: frame index.
        :return: the capture time in nanoseconds, or ``None`` when absent.
        """
        return self.frames.get(int(frame_index))

    @property
    def sorted_frames(self) -> List[int]:
        """:return: frame indices in order."""
        return sorted(self.frames)


@dataclass
class SensorSync:
    """Per-sensor timing for one scene."""

    scene_dir: Path
    channels: Dict[str, ChannelTimes] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Timing
    # ------------------------------------------------------------------ #

    @property
    def lidar(self) -> Optional[ChannelTimes]:
        """:return: the LiDAR channel's timing, if present."""
        return self.channels.get(T4_LIDAR_PACK_NAME)

    def offset_s(self, channel: str, frame_index: int) -> Optional[float]:
        """Seconds by which a camera frame trails its LiDAR frame.

        :param channel: camera channel name.
        :param frame_index: frame index.
        :return: the offset, positive when the camera is later; ``None`` when
            either timestamp is missing.
        """
        camera = self.channels.get(channel)
        lidar = self.lidar
        if camera is None or lidar is None:
            return None
        camera_ns = camera.timestamp_ns(frame_index)
        lidar_ns = lidar.timestamp_ns(frame_index)
        if camera_ns is None or lidar_ns is None:
            return None
        return ns_to_s(camera_ns - lidar_ns)

    def validate_channel(self, channel: str, max_frames: int = 64) -> Tuple[bool, str]:
        """Whether a channel's timestamps support a correction.

        Rejects the degenerate case found in the video-backed channels, where the
        leading records share one timestamp: a correction computed from a repeated
        timestamp is not a correction.

        :param channel: camera channel name.
        :param max_frames: how many frames to inspect.
        :return: ``(usable, reason)``.
        """
        camera = self.channels.get(channel)
        if camera is None:
            return False, f"channel {channel!r} is absent from the Scene's channels"
        if self.lidar is None:
            return False, "scene has no LiDAR channel to synchronise against"

        frames = camera.sorted_frames[:max_frames]
        if len(frames) < 2:
            return False, f"channel {channel!r} has fewer than two timestamped frames"

        timestamps = [camera.frames[index] for index in frames]
        duplicates = len(timestamps) - len(set(timestamps))
        if duplicates:
            return False, (
                f"channel {channel!r} repeats {duplicates} of its first {len(frames)} "
                "timestamps, so those frames carry no distinct capture time "
                "(seen on the video-backed channels)"
            )
        offsets = [self.offset_s(channel, index) for index in frames]
        valid_offsets: list[float] = [value for value in offsets if value is not None]
        if not valid_offsets:
            return False, f"channel {channel!r} shares no frame indices with the LiDAR"
        if max(abs(value) for value in valid_offsets) > MAX_CORRECTION_S:
            return False, (
                f"channel {channel!r} is offset by up to "
                f"{s_to_ms(max(abs(v) for v in valid_offsets)):.0f} ms, beyond the "
                f"{s_to_ms(MAX_CORRECTION_S):.0f} ms this correction will apply"
            )
        return True, "ok"


def camera_offsets(
    scene_dir: str | Path,
    channels: Dict[str, ChannelTimes],
    max_frames: int = 128,
) -> Dict[str, Dict[str, Any]]:
    """Report capture offsets and timing validity, independently of ego poses.

    :param scene_dir: the T4 scene directory.
    :param channels: channel name -> that channel's per-frame timestamps; the LiDAR channel is
        ``T4_LIDAR_PACK_NAME``.
    :param max_frames: frames to sample.
    :return: channel -> ``{mean_ms, std_ms, min_ms, max_ms, usable, reason}``.
    """
    sync = SensorSync(Path(scene_dir), channels)
    if sync.lidar is None:
        return {}
    report: Dict[str, Dict[str, Any]] = {}
    for channel in sorted(sync.channels):
        if channel == T4_LIDAR_PACK_NAME:
            continue
        frames = sync.channels[channel].sorted_frames[:max_frames]
        offset_values = [sync.offset_s(channel, index) for index in frames]
        offset_array = np.array(
            [s_to_ms(value) for value in offset_values if value is not None], dtype=np.float64
        )
        usable, reason = sync.validate_channel(channel)
        report[channel] = {
            "mean_ms": float(offset_array.mean()) if offset_array.size else float("nan"),
            "std_ms": float(offset_array.std()) if offset_array.size else float("nan"),
            "min_ms": float(offset_array.min()) if offset_array.size else float("nan"),
            "max_ms": float(offset_array.max()) if offset_array.size else float("nan"),
            "usable": usable,
            "reason": reason,
        }
    return report
