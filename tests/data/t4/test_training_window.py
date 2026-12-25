"""The two container formats, the window's temporal contract, and the frame cache.

What a window CONTAINS is pinned in :mod:`tests.data.t4.test_scene_windows`; what is
pinned here is the layer under it: the packs round-trip byte for byte, a corrupt index
is refused rather than read, which centres a spec admits, and the reader's frame cache.

All on fabricated scenes, so none of it needs the corpus on disk.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

zstd = pytest.importorskip("zstandard")

from e2e_devkit.data.t4.temporal import DEFAULT_TEMPORAL_SPEC  # noqa: E402

PAST_FRAMES = DEFAULT_TEMPORAL_SPEC.past_frames
FUTURE_FRAMES = DEFAULT_TEMPORAL_SPEC.future_frames
MIN_T4_FRAMES = PAST_FRAMES + FUTURE_FRAMES
from e2e_devkit.data.t4.sensors.lidar_pack import T4LidarPackReader  # noqa: E402
from e2e_devkit.data.t4.sensors.pack_writers import (  # noqa: E402
    encode_frame,
    write_lidar_pack,
    write_pack,
)
from e2e_devkit.data.t4.temporal import valid_window_centers  # noqa: E402

N_FRAMES = MIN_T4_FRAMES + 8


def test_lidar_pack_round_trip(tmp_path):
    rng = np.random.default_rng(3)
    frames = [
        np.column_stack(
            [
                rng.uniform(-50, 50, (9, 3)).astype(np.float32),
                rng.integers(0, 255, (9, 1)).astype(np.float32),
                rng.integers(-4, 8, (9, 1)).astype(np.float32),
            ]
        )
        for _ in range(4)
    ]
    path = tmp_path / "LIDAR_CONCAT.pack"
    write_lidar_pack(path, frames)
    reader = T4LidarPackReader(path)
    assert reader.n_frames == 4
    for index, frame in enumerate(frames):
        got = reader.read_frame(index)
        # intensity/ring pass through their integer storage types
        expected = frame.copy()
        expected[:, 3] = frame[:, 3].astype(np.uint8)
        expected[:, 4] = frame[:, 4].astype(np.int8)
        np.testing.assert_array_equal(got, expected.astype(np.float32))
    reader.close()


def test_a_pack_frame_whose_bytes_do_not_fit_its_columns_is_refused(tmp_path):
    path = tmp_path / "LIDAR_CONCAT.pack"
    write_lidar_pack(path, [np.ones((4, 5), np.float32), np.zeros((0, 5), np.float32)])
    reader = T4LidarPackReader(path)
    assert reader.read_frame(1).shape == (0, 5)
    for n in (3, 5):  # the index states a point fewer, or one more, than the frame holds
        reader.frames[0]["n_points"] = n
        with pytest.raises(ValueError, match="not the"):
            reader.read_frame(0)
    reader.close()


def test_a_damaged_pack_is_refused_and_the_error_names_it(tmp_path):
    path = tmp_path / "LIDAR_CONCAT.pack"
    frame = np.random.default_rng(0).uniform(-50, 50, (64, 5)).astype(np.float32)
    write_lidar_pack(path, [frame])
    good = path.read_bytes()
    with T4LidarPackReader(path) as reader:
        offset, size = reader.frames[0]["offset"], reader.frames[0]["size"]
    # One bit flipped inside the points, then one inside the index (the trailer is 24 bytes).
    for position, message in (
        (offset + size // 2, "LIDAR_CONCAT.pack: LiDAR frame 0: "),
        (len(good) - 25, "LIDAR_CONCAT.pack: unreadable LiDAR pack index: "),
    ):
        bad = bytearray(good)
        bad[position] ^= 1
        path.write_bytes(bad)
        with pytest.raises(ValueError, match=message), T4LidarPackReader(path) as reader:
            reader.read_frame(0)


def test_a_pack_written_without_checksums_still_reads(tmp_path):
    frame = np.arange(20, dtype=np.float32).reshape(4, 5)
    blob, dtypes, n = encode_frame(frame)
    old = zstd.ZstdCompressor(level=1).compress(zstd.ZstdDecompressor().decompress(blob))
    assert not zstd.get_frame_parameters(old).has_checksum
    write_pack(tmp_path / "old.pack", [("00000.pcd.bin", old, dtypes, n, {})])
    with T4LidarPackReader(tmp_path / "old.pack") as reader:
        assert reader.read_frame(0).tobytes() == frame.tobytes()


def test_a_bad_frame_stops_the_pack_before_anything_is_written(tmp_path):
    path = tmp_path / "nested" / "LIDAR_CONCAT.pack"

    with pytest.raises(ValueError, match=r"frame 1 must be \[N, 5\]"):
        write_lidar_pack(path, [np.zeros((1, 5), np.float32), np.zeros((1, 4), np.float32)])

    assert not path.parent.exists()


def test_valid_window_centers_bounds_and_stride():
    centers = valid_window_centers(N_FRAMES)
    assert centers.start == PAST_FRAMES - 1
    assert centers.stop - 1 <= N_FRAMES - 1 - FUTURE_FRAMES
    strided = valid_window_centers(N_FRAMES, stride=5)
    assert list(strided) == list(centers)[::5]
    assert not valid_window_centers(MIN_T4_FRAMES - 1)


def test_a_span_trims_the_centres_at_both_ends():
    """What the retired per-frame mask used to say, as two integers: a scene
    serves only its longest gapless run, and one source is the only pool that has
    one."""
    # Long enough that a trimmed span still holds a window; the fixture scene
    # is 8 frames longer than one, so any trim at all empties it.
    n_frames = 300
    span = (5, n_frames - 7)
    centres = list(valid_window_centers(n_frames, span))
    assert centres[0] == span[0] + PAST_FRAMES - 1
    assert centres[-1] == span[1] - 1 - FUTURE_FRAMES
    assert list(valid_window_centers(n_frames))[0] == PAST_FRAMES - 1


def test_a_span_too_short_for_one_window_yields_nothing():
    assert not valid_window_centers(N_FRAMES, (0, MIN_T4_FRAMES - 1))


def test_a_span_outside_the_scene_is_refused():
    with pytest.raises(ValueError, match="not inside a scene"):
        valid_window_centers(N_FRAMES, (0, N_FRAMES + 1))
    with pytest.raises(ValueError, match="not inside a scene"):
        valid_window_centers(N_FRAMES, (-1, N_FRAMES))


def test_lidar_reader_rejects_corrupt_index_entry(tmp_path):
    path = tmp_path / "LIDAR_CONCAT.pack"
    write_lidar_pack(path, [np.zeros((3, 5), np.float32)])
    raw = bytearray(path.read_bytes())
    # Rewrite the index with an out-of-bounds frame size.
    reader_ok = T4LidarPackReader(path)
    frames = [dict(reader_ok.frames[0])]
    reader_ok.close()
    frames[0]["size"] = 1 << 40
    index_blob = zstd.ZstdCompressor(level=1).compress(
        json.dumps(
            {"format": "t4pack", "version": 1, "n_frames": 1, "frames": frames},
            separators=(",", ":"),
        ).encode()
    )
    magic = b"T4PACK\x00\x01"
    body_end = len(raw) - (len(magic) + 16)
    offset, _ = struct.unpack("<QQ", raw[body_end : body_end + 16])
    new = raw[:offset] + index_blob + struct.pack("<QQ", offset, len(index_blob)) + magic
    path.write_bytes(new)
    with pytest.raises(ValueError, match="invalid bounds"):
        T4LidarPackReader(path)


def test_valid_window_centers_all_false_has_no_rows():
    assert list(valid_window_centers(N_FRAMES, np.zeros(N_FRAMES, bool))) == []


def test_pack_read_timeout_watchdog_path_returns_identical_frames(tmp_path, monkeypatch):
    frames = [np.arange(15, dtype=np.float32).reshape(3, 5) for _ in range(2)]
    path = tmp_path / "LIDAR_CONCAT.pack"
    write_lidar_pack(path, frames)
    reader = T4LidarPackReader(path)
    direct = reader.read_frame(0)
    monkeypatch.setenv("T4E2E_PACK_READ_TIMEOUT", "30")
    watched = reader.read_frame(0)
    np.testing.assert_array_equal(direct, watched)
    reader.close()


# --------------------------------------------------------------------------- #
# TemporalSpec
# --------------------------------------------------------------------------- #

from e2e_devkit.data.t4.temporal import DEFAULT_TEMPORAL_SPEC, TemporalSpec  # noqa: E402


def test_default_spec_reproduces_the_historical_contract():
    spec = DEFAULT_TEMPORAL_SPEC
    assert spec.past_frames == PAST_FRAMES
    assert spec.future_frames == FUTURE_FRAMES
    assert spec.frame_stride == 1
    assert spec.interval_s == pytest.approx(0.1)


def test_spec_validation():
    with pytest.raises(ValueError, match="divisor"):
        TemporalSpec(hz=3)
    with pytest.raises(ValueError, match="divisor"):
        TemporalSpec(hz=20)
    with pytest.raises(ValueError, match="grid"):
        TemporalSpec(future_seconds=4.3, hz=2)  # 8.6 frames
    with pytest.raises(ValueError, match="positive"):
        TemporalSpec(future_seconds=0.0)
    spec = TemporalSpec(history_seconds=2.0, future_seconds=4.0, hz=5)
    assert spec.past_frames == 11
    assert spec.future_frames == 20
    assert spec.frame_stride == 2
    assert spec.history_span == 20
    assert spec.future_span == 40
    window = (
        spec.history_span + spec.future_span + 1
    )  # rows from first history row to last future row
    assert window == 61
    assert TemporalSpec.from_dict(spec.as_dict()) == spec


def test_valid_window_centers_follow_the_spec_spans():
    spec = TemporalSpec(history_seconds=2.0, future_seconds=4.0, hz=5)
    window = spec.history_span + spec.future_span + 1
    n = window + 10
    centers = valid_window_centers(
        n, history_frames=spec.history_span + 1, future_frames=spec.future_span
    )
    assert centers.start == spec.history_span
    assert max(centers) == n - 1 - spec.future_span
    assert not valid_window_centers(
        window - 1,
        history_frames=spec.history_span + 1,
        future_frames=spec.future_span,
    )


def test_short_horizon_spec_admits_short_scenes():
    """A 4 s @ 5 Hz spec must accept scenes the default 8 s contract rejects."""

    spec = TemporalSpec(history_seconds=2.0, future_seconds=4.0, hz=5)
    n = spec.history_span + spec.future_span + 1  # 61 << MIN_T4_FRAMES (111)
    assert not valid_window_centers(n)
    assert list(
        valid_window_centers(
            n, history_frames=spec.history_span + 1, future_frames=spec.future_span
        )
    ) == [spec.history_span]


def _lidar_pack_of(tmp_path, n_frames=4, n_points=6):
    rng = np.random.default_rng(3)
    frames = [
        np.column_stack(
            [
                rng.normal(size=n_points).astype(np.float32),
                rng.normal(size=n_points).astype(np.float32),
                rng.normal(size=n_points).astype(np.float32),
                rng.integers(0, 255, n_points).astype(np.float32),
                rng.integers(0, 32, n_points).astype(np.float32),
            ]
        )
        for _ in range(n_frames)
    ]
    path = tmp_path / "LIDAR_CONCAT.pack"
    write_lidar_pack(path, frames)
    return path, frames


def test_repeated_frame_reads_hit_the_cache(tmp_path):
    """A window's centre sweep is the next window's history sweep.

    Fetched in centre order, a batch asks for the same frame two or three
    times, and each ask used to cost a pread and a zstd decompress. The cache
    must return the identical array, so the saving is real rather than a second
    decode into an equal one.
    """
    path, frames = _lidar_pack_of(tmp_path)
    reader = T4LidarPackReader(path)
    try:
        decodes = []
        original = reader._read_frame_direct

        def counting(index):
            decodes.append(index)
            return original(index)

        reader._read_frame_direct = counting

        first = reader.read_frame(1)
        again = reader.read_frame(1)
        assert decodes == [1], "the second read must not decode again"
        assert again is first
        np.testing.assert_array_equal(first[:, :3], frames[1][:, :3])

        # Capacity 2: reading two more frames evicts frame 1.
        reader.read_frame(2)
        reader.read_frame(3)
        reader.read_frame(1)
        assert decodes == [1, 2, 3, 1]
    finally:
        reader.close()


def test_cached_frames_are_read_only(tmp_path):
    """Callers copy before mutating; one that forgets must fail loudly rather
    than corrupt the sweep the rest of the batch is about to read."""
    path, _ = _lidar_pack_of(tmp_path)
    reader = T4LidarPackReader(path)
    try:
        frame = reader.read_frame(0)
        with pytest.raises(ValueError):
            frame[:, 4] = 0.0
        # The copy every caller already makes stays writable.
        frame.copy()[:, 4] = 0.0
    finally:
        reader.close()


def test_a_pack_round_trips_byte_for_byte_even_when_ring_and_intensity_do_not_fit(tmp_path):
    from e2e_devkit.data.t4.sensors.lidar_pack import T4LidarPackReader

    odd = np.array([[1, 2, 3, 300.5, -200], [4, 5, 6, 7, 8]], np.float32)
    fits = np.array([[1, 2, 3, 255, -128]], np.float32)
    encoded = [
        (name, *encode_frame(frame), {"crc": 1})
        for name, frame in (("a.pcd.bin", odd), ("b.pcd.bin", fits))
    ]
    assert [e[2] for e in encoded] == [["f4s"] * 5, ["f4s", "f4s", "f4s", "u1", "i1"]]
    write_pack(tmp_path / "x.pack", [(n, b, d, k, x) for n, b, d, k, x in encoded])
    with T4LidarPackReader(tmp_path / "x.pack") as reader:
        assert reader.read_frame(0).tobytes() == odd.tobytes()
        assert reader.read_frame(1).tobytes() == fits.tobytes()
