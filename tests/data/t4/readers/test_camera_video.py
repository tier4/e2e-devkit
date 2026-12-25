"""Cameras stored as mp4, read through the compression manifest."""

from __future__ import annotations

import json
import multiprocessing
import pickle
import shutil

import numpy as np
import pytest

from e2e_devkit.data.t4.sensors import camera_source
from e2e_devkit.data.t4.sensors.camera_source import (
    CameraSourceError,
    JpegDirectorySource,
    Mp4VideoSource,
    available_cameras,
    open_camera_source,
)

NATIVE_HW = (96, 128)
OUTPUT_HW = (48, 64)
N_FRAMES = 40
KEYINT = 8
#: libx265 settings of the test clips. `pools=none`: x265 sizes its thread pools from the
#: machine's cores, and on a many-core host, once the process has decoded video with FFmpeg,
#: the encode spawns threads without end and never returns. These clips are a few dozen small
#: frames, so one thread encodes them.
X265_PARAMS = f"keyint={KEYINT}:min-keyint={KEYINT}:scenecut=0:pools=none:log-level=error"
NAMES = [f"{index:05d}.jpg" for index in range(N_FRAMES)]


def _picture(code: int) -> np.ndarray:
    rows, cols = np.mgrid[: NATIVE_HW[0], : NATIVE_HW[1]]
    channels = [cols * 2 + code * 6, rows * 3 + code * 11, np.full_like(rows, code * 23)]
    return (np.stack(channels, axis=-1) % 256).astype(np.uint8)


def _as_read(rgb: np.ndarray) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(rgb).resize(OUTPUT_HW[::-1]), np.uint8)


def _scene(directory, cameras):
    """A scene whose ``data/`` holds CAM_FRONT.mp4 and CAM_BACK.mp4, with this manifest."""
    (directory / "data").mkdir()
    for name in ("CAM_FRONT", "CAM_BACK"):
        (directory / "data" / f"{name}.mp4").touch()
    (directory / "compression_manifest.json").write_text(json.dumps({"cameras": cameras}))
    return directory


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """An open-GOP HEVC clip with B-frames, as the producer encodes; frame N shows picture N.

    :return: the mp4 path and each frame as the reader should return it.
    """
    av = pytest.importorskip("av")
    path = tmp_path_factory.mktemp("clip") / "CAM_FRONT.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx265", rate=10, options={"x265-params": X265_PARAMS})
        stream.width, stream.height, stream.pix_fmt = NATIVE_HW[1], NATIVE_HW[0], "yuv420p"
        for code in range(N_FRAMES):
            frame = av.VideoFrame.from_ndarray(_picture(code), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    with av.open(str(path)) as container:
        frames = [_as_read(frame.to_ndarray(format="rgb24")) for frame in container.decode(video=0)]
    assert len(frames) == N_FRAMES
    return path, frames


@pytest.fixture(scope="module")
def swscale_frames(clip):
    """Each frame as every mode but ``pil`` returns it: swscale, area, straight to the output size."""
    import av

    with av.open(str(clip[0])) as container:
        return [
            frame.reformat(OUTPUT_HW[1], OUTPUT_HW[0], "rgb24", interpolation="AREA").to_ndarray()
            for frame in container.decode(video=0)
        ]


def test_a_pyav_that_fails_to_load_raises_instead_of_reporting_no_video(monkeypatch):
    def broken(module):
        raise ImportError("libavcodec.so: cannot open shared object file")

    monkeypatch.setattr(camera_source, "require_extra", broken)
    camera_source._video_readable.cache_clear()
    try:
        with pytest.raises(ImportError, match="libavcodec"):
            camera_source._video_readable()
    finally:
        camera_source._video_readable.cache_clear()


def test_a_dangling_mp4_link_is_not_readable(tmp_path, monkeypatch):
    monkeypatch.setattr(camera_source, "_video_readable", lambda: True)
    scene = _scene(tmp_path, {"CAM_FRONT": {"frames": NAMES}})
    (scene / "data" / "CAM_FRONT.mp4").unlink()
    (scene / "data" / "CAM_FRONT.mp4").symlink_to(tmp_path / "missing.mp4")
    assert available_cameras(scene) == {}


def test_a_mapped_mp4_is_readable_and_jpeg_wins(tmp_path, monkeypatch):
    scene = _scene(tmp_path, {"CAM_FRONT": {"frames": NAMES, "n_frames": N_FRAMES}})
    monkeypatch.setattr(camera_source, "_video_readable", lambda: False)
    assert available_cameras(scene) == {}
    with pytest.raises(CameraSourceError, match="'video' extra"):
        open_camera_source(scene, "CAM_FRONT", OUTPUT_HW)
    monkeypatch.setattr(camera_source, "_video_readable", lambda: True)
    assert available_cameras(scene) == {"CAM_FRONT": "mp4"}
    (scene / "data" / "CAM_FRONT").mkdir()
    assert available_cameras(scene) == {"CAM_FRONT": "jpeg_dir"}
    assert isinstance(open_camera_source(scene, "CAM_FRONT", OUTPUT_HW), JpegDirectorySource)


def test_an_unreadable_manifest_or_camera_directory_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(camera_source, "_video_readable", lambda: True)
    scene = _scene(tmp_path, {})
    (scene / "compression_manifest.json").write_text('{"cameras": ')
    with pytest.raises(CameraSourceError, match="cannot be read .*Expecting value"):
        open_camera_source(scene, "CAM_FRONT", OUTPUT_HW)
    # A directory that cannot be listed is not a camera without frames.
    with pytest.raises(FileNotFoundError):
        JpegDirectorySource("CAM_FRONT", tmp_path / "gone", OUTPUT_HW)


@pytest.mark.parametrize(
    "cameras",
    [["CAM_FRONT"], {"CAM_FRONT": NAMES}, {"CAM_FRONT": {"frames": "00000.jpg"}}]
    + [{"CAM_FRONT": {"frames": frames}} for frames in ([0, 1], [["00000.jpg"]], NAMES[:2] * 2)]
    + [{"CAM_FRONT": {"frames": NAMES, "n_frames": N_FRAMES + 1}}],
)
def test_an_odd_manifest_maps_nothing(tmp_path, monkeypatch, cameras):
    monkeypatch.setattr(camera_source, "_video_readable", lambda: True)
    assert available_cameras(_scene(tmp_path, cameras)) == {}


def test_sequential_reads_are_exact(clip):
    path, frames = clip
    with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode="pil") as source:
        for index in range(N_FRAMES):
            assert np.array_equal(source.read(index), frames[index]), index
        assert source.native_size() == NATIVE_HW[::-1]


def test_random_reads_are_exact(clip, monkeypatch):
    import av

    path, frames = clip
    with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode="pil") as source:
        for index in np.random.default_rng(0).permutation(N_FRAMES).tolist():
            assert np.array_equal(source.read(index), frames[index]), index
    # The frames just before a keyframe, read once the decoder is past them: the
    # seek lands on a keyframe shown after them and has to retry from the one
    # before, not reopen the file and decode from the start.
    opened, open_ = [], av.open
    monkeypatch.setattr(av, "open", lambda *args: opened.append(args) or open_(*args))
    for index in [KEYINT * k - d for k in range(1, N_FRAMES // KEYINT) for d in (1, 2)]:
        opened.clear()
        with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode="pil") as source:
            source.read(N_FRAMES - 1)
            assert np.array_equal(source.read(index), frames[index]), index
        assert len(opened) == 1, index


def test_a_window_after_a_backward_jump_stays_cached(clip, monkeypatch):
    monkeypatch.setattr(camera_source, "_CACHE_FRAMES", 8)
    path, _ = clip
    with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode="pil") as source:
        for index in range(14, 22):
            source.read(index)
        decoded = []
        decode = source._decode
        source._decode = lambda position: decoded.append(position) or decode(position)
        for index in range(10, 18):  # back over the cached 14..21
            source.read(index)
        assert decoded == [10, 11, 12, 13]


def test_the_manifest_maps_frames_by_number(clip):
    path, frames = clip
    names = [f"{index:05d}.jpg" for index in range(N_FRAMES + 1) if index != 5]
    names[:2] = ["0000.jpg", "00001-01.jpg"]  # a short name; a sub-frame is not a frame
    with Mp4VideoSource("CAM_FRONT", path, names, OUTPUT_HW, decode="pil") as source:
        assert np.array_equal(source.read(0), frames[0])
        assert source.read(1) is None and source.read(5) is None
        assert np.array_equal(source.read(6), frames[5])
        assert np.array_equal(source.read(N_FRAMES), frames[N_FRAMES - 1])


def test_a_stream_the_manifest_miscounts_is_refused(clip):
    path, _ = clip
    source = Mp4VideoSource("CAM_FRONT", path, NAMES[:-1], OUTPUT_HW)
    with pytest.raises(CameraSourceError, match=f"{N_FRAMES} frames, but .* {N_FRAMES - 1}"):
        source.read(0)


@pytest.mark.parametrize("frame_offset", [0, 10])
def test_a_window_reads_an_mp4_at_its_stored_size(clip, tmp_path, frame_offset):
    from e2e_devkit.data.t4.stored import SensorRequest, StoredScene
    from e2e_devkit.viz.display_camera import native_camera_size
    from tests.fixtures.scene import make_scene

    path, frames = clip
    # A calibrated recording whose CAM_FRONT is stored as this mp4.
    scene = make_scene(tmp_path)
    shutil.copy(path, scene / "data" / "CAM_FRONT.mp4")
    manifest = {"cameras": {"CAM_FRONT": {"frames": NAMES}}}
    (scene / "compression_manifest.json").write_text(json.dumps(manifest))
    index_path = scene / "t4scene" / "manifest.json"
    index = json.loads(index_path.read_text())
    index["lidar"]["frame_offset"] = frame_offset
    index_path.write_text(json.dumps(index))
    native = native_camera_size(scene, "CAM_FRONT")
    assert native == NATIVE_HW[::-1]
    stored = StoredScene(scene, scene.relative_to(tmp_path).as_posix())
    sensors = SensorRequest(cameras={"CAM_FRONT": (0,)}, image_size_hw=native[::-1])
    window = stored.window(3, 1, 0, fields=("cameras",), sensors=sensors)
    image = window.cameras[window.current_index]["CAM_FRONT"].image
    assert image.shape == (*NATIVE_HW, 3)
    assert np.array_equal(_as_read(image), frames[3 + frame_offset])


def _read_in_child(source, index, connection):
    connection.send(source.read(index))


def test_pickled_and_forked_sources_open_their_own_decoder(clip):
    path, frames = clip
    with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode="pil") as source:
        source.read(3)
        with pickle.loads(pickle.dumps(source)) as copy:
            assert np.array_equal(copy.read(20), frames[20])
        context = multiprocessing.get_context("fork")
        receiver, sender = context.Pipe(duplex=False)
        child = context.Process(target=_read_in_child, args=(source, 30, sender), daemon=True)
        child.start()
        try:
            assert receiver.poll(60), "the forked child produced no frame"
            assert np.array_equal(receiver.recv(), frames[30])
            child.join(60)
            assert child.exitcode == 0
        finally:
            child.terminate()
        assert np.array_equal(source.read(4), frames[4])


def _shown(image: np.ndarray, frames) -> int:
    """The frame an image shows: the reference it is closest to (the pictures differ a lot)."""
    return int(np.argmin([np.abs(image.astype(int) - frame).mean() for frame in frames]))


@pytest.mark.parametrize("decode", ["auto", "swscale"])
@pytest.mark.parametrize("order", ["sequential", "random"])
def test_the_default_and_swscale_read_the_requested_frames_exactly(
    clip, swscale_frames, decode, order
):
    """``auto`` is ``nvdec`` or ``swscale``, and they decode bit-identically, so on any machine
    the default returns swscale's frames; these differ from Pillow's by rounding only."""
    path, frames = clip
    indices = range(N_FRAMES)
    if order == "random":
        indices = np.random.default_rng(0).permutation(N_FRAMES).tolist()
    with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode=decode) as source:
        for index in indices:
            image = source.read(index)
            assert np.array_equal(image, swscale_frames[index]), index
            assert np.abs(image.astype(int) - frames[index]).mean() < 6, index


@pytest.mark.parametrize("decode", ["pil", "swscale", "auto"])
def test_a_sliding_window_decodes_each_frame_once(clip, decode):
    """Rows c read frames c - 10, c - 5 and c, for consecutive c, as a temporal training window does.

    ``pil`` caches only what was asked for, so the first rows seek back for c - 10 and c - 5;
    the other modes decode on through the window, keep what they passed and decode in order.
    """
    path, frames = clip
    with Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode=decode) as source:
        decoded = []
        decode_ = source._decode
        source._decode = lambda position: decoded.append(position) or decode_(position)
        for centre in range(10, N_FRAMES):
            for index in (centre - 10, centre - 5, centre):
                assert _shown(source.read(index), frames) == index
    if decode != "pil":
        assert decoded == [0, 5, *range(10, N_FRAMES)]
    else:
        assert decoded != sorted(decoded)


def test_the_decode_mode_comes_from_the_environment_and_survives_pickling(clip, monkeypatch):
    path, _ = clip
    monkeypatch.setenv("T4E2E_VIDEO_DECODE", "swscale")
    source = Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW)
    assert source.decode == "swscale"
    monkeypatch.delenv("T4E2E_VIDEO_DECODE")
    assert Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW).decode == "auto"
    assert pickle.loads(pickle.dumps(source)).decode == "swscale"


def test_auto_falls_back_to_software_once_per_process(clip, swscale_frames, monkeypatch):
    import av

    monkeypatch.setattr(camera_source, "_NVDEC_FAILED", [])
    tried, open_ = [], av.open

    def no_gpu(*args, **kwargs):
        if "hwaccel" in kwargs:
            tried.append(args)
            raise av.error.FFmpegError(1, "no CUDA device")
        return open_(*args, **kwargs)

    monkeypatch.setattr(av, "open", no_gpu)
    for _ in range(2):
        with Mp4VideoSource("CAM_FRONT", clip[0], NAMES, OUTPUT_HW, decode="auto") as source:
            assert np.array_equal(source.read(7), swscale_frames[7])
            assert source._decoder == "cpu"
    assert len(tried) == 1
    monkeypatch.setattr(camera_source, "_NVDEC_FAILED", [])
    with pytest.raises(av.error.FFmpegError):
        Mp4VideoSource("CAM_FRONT", clip[0], NAMES, OUTPUT_HW, decode="nvdec").read(7)


@pytest.mark.parametrize(
    ("local_rank", "gpus", "device"),
    [
        (None, 4, "0"),
        ("3", 4, "3"),
        ("3", 1, "0"),
        ("x", 4, "0"),
        ("3", 0, None),
    ],
)
def test_each_rank_decodes_on_its_own_gpu(monkeypatch, local_rank, gpus, device):
    """NVDEC decodes on this process's GPU (`resolve_device`): `LOCAL_RANK` when it names a
    visible GPU, else the current one; without CUDA the decoder picks its first GPU."""
    import torch

    if local_rank is None:
        monkeypatch.delenv("LOCAL_RANK", raising=False)
    else:
        monkeypatch.setenv("LOCAL_RANK", local_rank)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpus > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert camera_source._nvdec_device() == device


def test_an_unknown_decode_mode_is_refused(clip):
    path, _ = clip
    with pytest.raises(CameraSourceError, match="'gpu' is not one of"):
        Mp4VideoSource("CAM_FRONT", path, NAMES, OUTPUT_HW, decode="gpu")


@pytest.fixture(scope="module")
def nvdec_clip(tmp_path_factory):
    """A clip large enough for NVDEC's minimum HEVC size; skips without a CUDA decoder."""
    av = pytest.importorskip("av")
    hw, n = (256, 320), 24
    path = tmp_path_factory.mktemp("nvdec") / "CAM_FRONT.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx265", rate=10, options={"x265-params": X265_PARAMS})
        stream.width, stream.height, stream.pix_fmt = hw[1], hw[0], "yuv420p"
        for code in range(n):
            rows, cols = np.mgrid[: hw[0], : hw[1]]
            picture = np.stack(
                [cols + code * 6, rows + code * 11, np.full_like(rows, code * 23)], -1
            )
            container.mux(
                stream.encode(av.VideoFrame.from_ndarray((picture % 256).astype(np.uint8)))
            )
        container.mux(stream.encode())
    names = [f"{index:05d}.jpg" for index in range(n)]
    with Mp4VideoSource("CAM_FRONT", path, names, OUTPUT_HW, decode="swscale") as source:
        expected = [source.read(index) for index in range(n)]
    try:
        with Mp4VideoSource("CAM_FRONT", path, names, OUTPUT_HW, decode="nvdec") as source:
            source.read(0)
    except (av.error.FFmpegError, CameraSourceError) as error:
        pytest.skip(f"no CUDA video decoder here: {error}")
    return path, names, expected


@pytest.mark.gpu
@pytest.mark.parametrize("decode", ["nvdec", "auto"])
def test_nvdec_reads_what_software_decoding_reads(nvdec_clip, decode, monkeypatch):
    monkeypatch.setattr(camera_source, "_NVDEC_FAILED", [])
    path, names, expected = nvdec_clip
    with Mp4VideoSource("CAM_FRONT", path, names, OUTPUT_HW, decode=decode) as source:
        assert source._decoder is None  # known once the video is open
        for index in np.random.default_rng(1).permutation(len(names)).tolist():
            assert np.array_equal(source.read(index), expected[index]), index
        assert source._decoder == "nvdec"
