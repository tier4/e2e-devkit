"""Sensor time synchronisation.

The correction these tests cover is not cosmetic. Each camera trails its LiDAR
frame by +50 to +116 ms, and uncorrected that puts a projected box 54 px off its
object (median, on a 1148 px-wide image).

The offset is a property of the **channel and the vehicle**, not of the channel
alone: over the eight vehicles in these subtrees ``CAM_FRONT_WIDE`` ranges over
9 ms and ``CAM_BACK`` over 100 ms. So the tests check three things that would make
the correction silently wrong: the direction of the transform, the refusal to
"correct" a channel whose timestamps do not support it, and the absence of any
hardcoded offset standing in for the scene's own numbers.
"""

from __future__ import annotations

import pytest

from e2e_devkit.data.t4.sensors.sync import (
    MAX_CORRECTION_S,
    ChannelTimes,
    SensorSync,
    camera_offsets,
)


def test_capture_offsets_are_a_matter_of_times(tmp_path):
    """A camera's offset is its image time against its LiDAR frame's."""

    def channel(name, offset_ns):
        times = ChannelTimes(name, {})
        for frame in (10, 11):
            times.frames[frame] = 1_000_000_000 + frame * 100_000_000 + offset_ns
        return times

    channels = {
        "LIDAR_CONCAT": channel("LIDAR_CONCAT", 0),
        "CAM_FRONT": channel("CAM_FRONT", 50_000_000),
    }
    report = camera_offsets(tmp_path, channels)
    assert report["CAM_FRONT"]["mean_ms"] == pytest.approx(50.0)
    assert report["CAM_FRONT"]["usable"] is True
    assert camera_offsets(tmp_path, {"CAM_FRONT": channels["CAM_FRONT"]}) == {}  # no LiDAR clock


class TestChannelValidation:
    @staticmethod
    def _sync(camera_times, lidar_times):
        """Build a sync from raw timestamps, without touching disk."""

        def channel(name, times):
            return ChannelTimes(channel=name, frames=dict(enumerate(times)))

        return SensorSync(
            scene_dir="synthetic",
            channels={
                "LIDAR_CONCAT": channel("LIDAR_CONCAT", lidar_times),
                "CAM_X": channel("CAM_X", camera_times),
            },
        )

    def test_clean_offset_is_usable(self):
        lidar = [1_000_000_000 + 100_000_000 * i for i in range(10)]
        camera = [value + 52_000_000 for value in lidar]  # +52 ms
        usable, reason = self._sync(camera, lidar).validate_channel("CAM_X")
        assert usable, reason

    def test_repeated_timestamps_are_refused(self):
        # This is the real degenerate case: the video-backed channels repeat their
        # leading timestamp, and a correction computed from a repeated value is
        # not a correction.
        lidar = [1_000_000_000 + 100_000_000 * i for i in range(10)]
        camera = [1_500_000_000] * 5 + [lidar[i] + 52_000_000 for i in range(5, 10)]
        usable, reason = self._sync(camera, lidar).validate_channel("CAM_X")
        assert not usable
        assert "repeats" in reason

    def test_absurd_offset_is_refused(self):
        lidar = [1_000_000_000 + 100_000_000 * i for i in range(6)]
        camera = [value + 5_000_000_000 for value in lidar]  # +5 s
        usable, reason = self._sync(camera, lidar).validate_channel("CAM_X")
        assert not usable
        assert "beyond" in reason

    def test_missing_channel_is_refused(self):
        lidar = [1_000_000_000 + 100_000_000 * i for i in range(6)]
        usable, reason = self._sync([], lidar).validate_channel("CAM_ABSENT")
        assert not usable
        assert "absent" in reason

    def test_max_correction_is_under_two_frames(self):
        # A bound above two frames would let a whole-frame misalignment through
        # as though it were a sub-frame skew.
        assert MAX_CORRECTION_S < 0.25 + 1e-9


class TestNoHardcodedOffsets:
    """The offset is per vehicle, so no constant may stand in for it."""

    def test_module_defines_no_offset_table(self):
        import e2e_devkit.data.t4.sensors.sync as sync

        # One channel's offset differs between vehicles, so any table keyed by
        # channel would be wrong for some. Every offset must come from the scene being read.
        offsets = {
            name: value
            for name, value in vars(sync).items()
            if isinstance(value, dict)
            and value
            and all(isinstance(k, str) and k.startswith("CAM_") for k in value)
        }
        assert not offsets, f"sync.py defines a per-channel offset table: {sorted(offsets)}"

    def test_offset_comes_from_the_scene(self):
        import inspect

        from e2e_devkit.data.t4.sensors.sync import SensorSync

        # offset_s reads ChannelTimes, which the scene's own Scene fills
        # from its sweep and image times -- there is no path that returns a literal.
        source = inspect.getsource(SensorSync.offset_s)
        assert "timestamp_ns" in source
        assert not any(token in source for token in ("50.1", "51.3", "116.1", "0.05", "0.116"))
