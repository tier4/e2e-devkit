"""The grid lays pictures and clips out cell by cell.

It draws labels, outlines, frames, and header and footer lines.

The video tests need the ``ffmpeg`` and ``ffprobe`` binaries and skip without them.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from e2e_devkit.viz.render import canvas
from e2e_devkit.viz.render.grid import Cell, Frame, Text, grid, grid_video, wrap_text
from e2e_devkit.viz.render.style import Fill, Pen
from e2e_devkit.viz.render.video import VideoWriter

RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 255, 255)
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg or ffprobe is not on PATH",
)


def solid(color, width, height):
    return np.full((height, width, 3), color, dtype=np.uint8)


def near(pixel, color, tolerance=40):
    return bool(np.all(np.abs(np.asarray(pixel, dtype=int) - color) <= tolerance))


def ink(array):
    """The mask of dark (text) pixels."""
    return array.max(axis=2) < 128


def test_pictures_the_size_of_their_cells_are_placed_unchanged_side_by_side():
    rng = np.random.default_rng(0)
    pictures = [rng.integers(0, 256, (40, width, 3), dtype=np.uint8) for width in (40, 64, 32)]
    page = grid([[Cell(image=picture) for picture in pictures]], [40, 64, 32], [40])
    np.testing.assert_array_equal(np.asarray(page), np.hstack(pictures))


def test_a_picture_is_fitted_into_its_cell_with_its_aspect_kept_and_centred_on_the_fill():
    page = np.asarray(grid([[Cell(image=solid(RED, 80, 20), fill="#0000ff")]], [40], [40]))
    assert page.shape == (40, 40, 3)
    assert near(page[20, 20], RED, 2)
    assert tuple(page[5, 20]) == BLUE
    assert tuple(page[35, 20]) == BLUE


def test_rows_stack_and_outlines_and_frames_run_inside_their_cells():
    cells = [
        [Cell(image=solid(RED, 30, 20)), Cell(image=solid(GREEN, 30, 20))],
        [
            Cell(image=solid(GREEN, 30, 20)),
            Cell(image=solid(RED, 30, 20), outline=Pen("#0000ff", 3)),
        ],
    ]
    left_column = Frame(top=0, left=0, bottom=1, right=0, pen=Pen("#0000ff", 2))
    page = np.asarray(grid(cells, [30, 30], [20, 20], frames=[left_column]))
    assert page.shape == (40, 60, 3)
    # the frame is two pixels inside the left column's outer edge and does not cut between its rows
    assert tuple(page[10, 1]) == BLUE
    assert tuple(page[10, 2]) == RED
    assert tuple(page[30, 28]) == BLUE
    assert tuple(page[30, 27]) == GREEN
    assert tuple(page[39, 15]) == BLUE
    assert tuple(page[19, 15]) == RED
    # the outline is three pixels inside the bottom right cell
    assert tuple(page[30, 57]) == BLUE
    assert tuple(page[30, 56]) == RED
    assert tuple(page[20, 45]) == BLUE
    assert tuple(page[10, 45]) == GREEN


def test_header_lines_widen_the_page_to_fit_and_footer_lines_go_under_the_cells():
    header = [Text("a header line longer than the cells", 16)]
    footer = [Text("first note", 12), Text("second note", 12)]
    page = np.asarray(
        grid([[Cell(image=solid(RED, 50, 30))]], [50], [30], header=header, footer=footer)
    )
    red_rows = np.nonzero(np.all(page == RED, axis=2).any(axis=1))[0]
    top, bottom = red_rows.min(), red_rows.max() + 1
    assert bottom - top == 30
    assert page.shape[1] > 50
    header_ink = np.nonzero(ink(page[:top]).any(axis=0))[0]
    assert header_ink.min() > 0
    assert header_ink.max() < page.shape[1] - 1
    footer_ink = np.nonzero(ink(page[bottom:]).any(axis=1))[0]
    assert footer_ink.max() < page.shape[0] - bottom - 1
    # two footer lines, one under the other
    assert np.diff(footer_ink).max() > 1


def test_a_label_sits_on_its_box_at_the_bottom_left_of_its_cell():
    label = Text("label", 14, "#ffffff", box=Fill("#0000ff", 1.0))
    page = np.asarray(grid([[Cell(image=solid(GREEN, 200, 100), label=label)]], [200], [100]))
    rows, cols = np.nonzero(np.all(page == BLUE, axis=2))
    assert 0 < cols.min() < 16
    assert 100 - 16 < rows.max() < 99
    assert cols.max() < 100
    assert rows.min() > 50
    text_rows, text_cols = np.nonzero(page.min(axis=2) > 200)
    assert rows.min() < text_rows.min() <= text_rows.max() < rows.max()
    assert cols.min() < text_cols.min() <= text_cols.max() < cols.max()


def test_a_size_left_as_none_fits_the_text_of_its_column_or_row():
    head = Cell(lines=[Text("Head", 20, bold=True)], fill="#dde8f7")
    row_head = Cell(lines=[Text("OR", 16), Text("-5.0 s", 18)], centred=True)
    cells = [[Cell(), head], [row_head, Cell(image=solid(RED, 120, 40))]]
    page = np.asarray(grid(cells, [None, 120], [None, 40]))
    red = np.nonzero(np.all(page == RED, axis=2))
    left, top = red[1].min(), red[0].min()
    assert page.shape == (top + 40, left + 120, 3)
    # the row heads' text keeps clear of its column's edges, the head's of its row's
    row_ink = np.nonzero(ink(page[top:, :left]).any(axis=0))[0]
    assert 0 < row_ink.min() <= row_ink.max() < left - 1
    head_ink = np.nonzero(ink(page[:top, left:]).any(axis=1))[0]
    assert 0 < head_ink.min() <= head_ink.max() < top - 1
    # the row heads are centred: about as much room left of the text as right of it
    assert abs(row_ink.min() - (left - 1 - row_ink.max())) <= 2


def test_text_is_wrapped_between_characters_to_the_width():
    text = Text("a fairly long note that does not fit on one line", 14, "#333333")
    lines = wrap_text(text, 120)
    assert len(lines) > 1
    assert "".join(line.value for line in lines) == text.value
    assert all(line.size == 14 and line.color == "#333333" for line in lines)
    assert all(canvas.font(14).getlength(line.value) <= 120 for line in lines)
    assert [line.value for line in wrap_text(Text("ab", 14), 1)] == ["a", "b"]


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (lambda: grid([[Cell(), Cell()]], [10], [10]), ValueError),
        (lambda: grid([[Cell()]], [10], [10, 10]), ValueError),
        (lambda: grid([[Cell(image=solid(RED, 4, 4))]], [None], [10]), ValueError),
        (lambda: grid([[Cell()]], [0], [10]), ValueError),
        (lambda: grid([[Cell(clip="clip.mp4")]], [10], [10]), ValueError),
        (
            lambda: grid([[Cell()]], [10], [10], frames=[Frame(0, 0, 0, 1, Pen("#000000"))]),
            ValueError,
        ),
        (lambda: grid([[Cell()]], [10], [10], header=Text("title", 12)), TypeError),
        (lambda: Cell(lines=["text"]), TypeError),
        (lambda: Cell(image=solid(RED, 4, 4), clip="clip.mp4"), ValueError),
        (lambda: Cell(outline=Pen("#000000", dash="dash")), ValueError),
        (lambda: Frame(1, 0, 0, 0, Pen("#000000")), ValueError),
        (lambda: grid([[Cell(image=np.zeros((4, 4), dtype=np.uint8))]], [4], [4]), ValueError),
        (lambda: grid([], [10], []), ValueError),
        (lambda: grid([[Cell()]], [None], [10]), ValueError),
    ],
)
def test_a_grid_it_cannot_lay_out_is_refused(build, error):
    with pytest.raises(error):
        build()


def write_clip(path, colors, width=32, height=24):
    with VideoWriter(path, fps=10) as writer:
        for color in colors:
            writer.write(solid(color, width, height))


def decode(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
        + ["stream=width,height", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    width, height = stream["width"], stream["height"]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)


@needs_ffmpeg
def test_a_grid_video_plays_every_clip_and_holds_a_shorter_one_on_its_last_frame(tmp_path):
    short, long = tmp_path / "short.mp4", tmp_path / "long.mp4"
    write_clip(short, [RED] * 5 + [GREEN] * 5)
    write_clip(long, [BLUE] * 20, width=64, height=48)
    times = []

    def header(seconds):
        times.append(seconds)
        return [Text(f"{seconds:.1f} s from the start", 12)]

    out = tmp_path / "grid.mp4"
    cells = [[Cell(clip=short, label=Text("short", 10, "#ffffff")), Cell(clip=long)]]
    grid_video(out, cells, [32, 32], [24], header=header)

    assert times == pytest.approx([index / 10 for index in range(20)])
    assert sorted(path.name for path in tmp_path.glob("grid*")) == ["grid.mp4"]
    frames = decode(out)
    assert len(frames) == 20
    # the cells are the bottom 24 rows, under the header band; the page is wider for the header line
    assert frames.shape[1] > 24
    assert frames.shape[2] > 64
    assert near(frames[2][-18, 20], RED)
    assert near(frames[2][-12, 48], BLUE)
    assert near(frames[15][-18, 20], GREEN)
    assert near(frames[15][-12, 48], BLUE)
    assert ink(frames[0][: frames.shape[1] - 24]).any()


@needs_ffmpeg
def test_a_grid_video_is_refused_before_writing_when_a_clip_is_missing(tmp_path):
    out = tmp_path / "grid.mp4"
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        grid_video(out, [[Cell(clip=tmp_path / "missing.mp4")]], [32], [24], header=lambda t: ())
    with pytest.raises(ValueError, match="needs a cell with a clip"):
        grid_video(out, [[Cell()]], [32], [24], header=lambda t: ())
    assert not out.exists()


@needs_ffmpeg
@pytest.mark.parametrize("damage", ["cut", "raw"])
def test_a_clip_ffmpeg_cannot_read_whole_is_refused_and_no_video_is_left(tmp_path, damage):
    whole, rng = tmp_path / "whole.mp4", np.random.default_rng(0)
    with VideoWriter(whole, fps=10) as writer:  # noise, so that half the file holds half the frames
        for _ in range(60):
            writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    if damage == "cut":  # ffmpeg reads the first half, reports an error and ends with status 0
        clip = tmp_path / "cut.mp4"
        clip.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    else:  # a raw stream says nothing of its length
        clip = tmp_path / "raw.h264"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(whole), "-c", "copy", "-f", "h264", str(clip)],
            check=True,
        )
    out = tmp_path / "grid.mp4"
    with pytest.raises(ValueError, match=clip.name):
        grid_video(out, [[Cell(clip=clip)]], [64], [48], header=lambda t: ())
    assert list(tmp_path.glob("grid*")) == []


@needs_ffmpeg
def test_a_clip_named_like_an_option_or_a_protocol_plays(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("-v.mp4", "2026-12-10T10:00:00.mp4"):
        write_clip(tmp_path / name, [RED] * 5)
        grid_video(tmp_path / "grid.mp4", [[Cell(clip=name)]], [32], [24], header=lambda t: ())
        assert near(decode(tmp_path / "grid.mp4")[0][-12, 16], RED)


@needs_ffmpeg
def test_a_grid_video_leaves_standard_input_to_its_caller(tmp_path):
    clip = tmp_path / "clip.mp4"
    write_clip(clip, [RED] * 10)
    script = (
        "import sys\n"
        "from e2e_devkit.viz.render.grid import Cell, grid_video\n"
        "grid_video(sys.argv[1], [[Cell(clip=sys.argv[2])]], [32], [24], header=lambda t: ())\n"
        "print(sys.stdin.read())\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "grid.mp4"), str(clip)],
        input="q and the rest",
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "q and the rest"
    assert len(decode(tmp_path / "grid.mp4")) == 10
