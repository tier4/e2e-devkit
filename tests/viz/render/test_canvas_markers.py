"""Markers and dashed lines of the canvas.

Shapes point the way they are named, and edges and dashes have their width.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from e2e_devkit.viz.render.canvas import DASH_PX, dashed_line, draw_marker


@pytest.mark.parametrize(
    ("symbol", "inside", "outside"),
    [
        ("diamond", [(0.9, 0.0), (0.0, -0.9)], [(0.6, 0.6), (-0.6, -0.6)]),
        ("triangle-right", [(0.8, 0.0), (-0.4, 0.6)], [(-0.8, 0.0), (0.6, 0.6)]),
    ],
)
def test_new_marker_shapes_point_the_way_they_are_named(symbol, inside, outside):
    image = Image.new("L", (101, 101), 0)
    radius = 40.0
    draw_marker(ImageDraw.Draw(image), np.array([50.0, 50.0]), radius, symbol, 255, None)
    for dx, dy in inside:
        assert image.getpixel((round(50 + dx * radius), round(50 + dy * radius))) == 255
    for dx, dy in outside:
        assert image.getpixel((round(50 + dx * radius), round(50 + dy * radius))) == 0


@pytest.mark.parametrize(("edge_width", "drawn"), [(0.5, 1), (1.5, 3), (3.1, 6)])
def test_a_marker_edge_is_its_width_times_the_scale(edge_width, drawn):
    image = Image.new("L", (101, 101), 0)
    draw_marker(
        ImageDraw.Draw(image), np.array([50.0, 50.0]), 40.0, "circle", 0, 255, 2, edge_width
    )
    row = np.asarray(image)[50, 50:]
    assert int((row == 255).sum()) == drawn


def test_an_unknown_marker_symbol_is_refused():
    image = Image.new("L", (11, 11), 0)
    with pytest.raises(ValueError, match="unknown marker symbol"):
        draw_marker(ImageDraw.Draw(image), np.array([5.0, 5.0]), 4.0, "hexagon", 255, None)


@pytest.mark.parametrize("dash", sorted(DASH_PX))
def test_dashes_and_gaps_are_their_length_times_the_scale(dash):
    image = Image.new("L", (200, 5), 0)
    dashed_line(ImageDraw.Draw(image), np.array([[0.0, 2.0], [199.0, 2.0]]), 255, 1, dash, 2)
    on = np.asarray(image)[2] == 255
    edges = np.flatnonzero(np.diff(on.astype(np.int8)))
    lengths = np.diff(np.concatenate(([0], edges + 1, [len(on)])))[:-1]
    assert np.all(
        np.abs(lengths - {"dash": 16, "dot": 6}[dash]) <= 1
    )  # the frames' dashes at scale 2


def test_an_unknown_dash_is_refused():
    image = Image.new("L", (11, 11), 0)
    with pytest.raises(ValueError, match="unknown dash"):
        dashed_line(
            ImageDraw.Draw(image), np.array([[0.0, 5.0], [10.0, 5.0]]), 255, 1, "dashdot", 1
        )
