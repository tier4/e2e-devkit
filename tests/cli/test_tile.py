"""`t4e2e tile` lays labelled pictures or clips out in a grid under header lines."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from e2e_devkit.cli import main
from e2e_devkit.cli.tile import HIGHLIGHT, LETTERBOX
from e2e_devkit.viz.render.canvas import rgb
from e2e_devkit.viz.render.video import VideoWriter
from tests.viz.render.test_grid import decode, near, needs_ffmpeg, solid

RED, GREEN, BLUE = (255, 0, 0), (0, 160, 0), (0, 0, 255)
W, H = 160, 120  # one cell; a label sits at its bottom left, so the checks look at its top right


def picture(path, color):
    Image.fromarray(solid(color, W, H)).save(path)
    return path


def tile(tmp_path, panels, output, *extra):
    argv = ["tile", "--columns", "2", "--cell-width", str(W), "--cell-height", str(H)]
    for label, path in panels.items():
        argv += ["--panel", f"{label}={path}"]
    return main([*argv, "--output", str(tmp_path / output), *extra])


def test_pictures_fill_the_rows_in_order_and_the_last_row_is_filled_up(tmp_path):
    colors = {"a": RED, "b": GREEN, "c": BLUE}
    panels = {name: picture(tmp_path / f"{name}.png", color) for name, color in colors.items()}
    assert tile(tmp_path, panels, "tile.png") == 0
    page = np.asarray(Image.open(tmp_path / "tile.png").convert("RGB"))
    assert page.shape == (2 * H, 2 * W, 3)  # no header: two rows of two cells
    assert near(page[10, W - 10], RED, 0) and near(page[10, 2 * W - 10], GREEN, 0)
    assert near(page[H + 10, W - 10], BLUE, 0)
    assert (page[H:, W:] == rgb(LETTERBOX)).all()


def test_the_highlighted_panel_is_outlined_and_the_header_runs_above(tmp_path):
    panels = {name: picture(tmp_path / f"{name}.png", RED) for name in "ab"}
    header = "a header line much wider than the two cells of the grid put side by side"
    assert tile(tmp_path, panels, "tile.png", "--highlight", "b", "--header", header) == 0
    page = np.asarray(Image.open(tmp_path / "tile.png").convert("RGB"))
    assert page.shape[1] == 2 * W  # the header is wrapped to the grid's width
    top = page.shape[0] - H
    assert top > 0 and (page[:top].max(axis=2) < 128).any()
    assert near(page[top + 10, 2 * W - 2], rgb(HIGHLIGHT), 0)
    assert near(page[top + 10, W - 2], RED, 0)


@pytest.mark.parametrize(
    ("names", "output", "extra", "named"),
    [
        (("a.png", "b.mp4"), "x.png", [], "all .png or all .mp4"),
        (("a.png",), "x.mp4", [], "--output must end in .png"),
        (("a.png",), "x.png", ["--highlight", "z"], "not a --panel label"),
        (("a.png",), "x.png", ["--start-offset", "-5"], "--start-offset is for clips"),
        (("a.png", "missing.png"), "x.png", [], "does not exist"),
    ],
)
def test_a_tile_it_cannot_lay_out_is_refused(tmp_path, capsys, names, output, extra, named):
    panels = {}
    for index, name in enumerate(names):
        path = tmp_path / name
        if name.endswith(".mp4"):
            path.write_bytes(b"")
        elif name != "missing.png":
            picture(path, RED)
        panels[f"p{index}"] = path
    assert tile(tmp_path, panels, output, *extra) == 2
    assert named in capsys.readouterr().err
    assert not (tmp_path / output).exists()


@needs_ffmpeg
def test_clips_play_side_by_side_under_the_time_from_the_start_offset(tmp_path):
    clips = {}
    for name, color, frames in (("a", RED, 5), ("b", BLUE, 20)):
        clips[name] = tmp_path / f"{name}.mp4"
        with VideoWriter(clips[name], fps=10) as writer:
            for _ in range(frames):
                writer.write(solid(color, W, H))
    assert tile(tmp_path, clips, "tile.mp4", "--start-offset", "-5") == 0
    frames = decode(tmp_path / "tile.mp4")
    assert len(frames) == 20  # as long as the longest clip, at the grid's 10 frames per second
    assert frames.shape[1] > H  # the time line runs above the cells
    # the shorter clip holds its last frame beside the longer one
    assert near(frames[15][-H + 10, W - 10], RED) and near(frames[15][-H + 10, 2 * W - 10], BLUE)
