"""The PIL canvas of the rendered frames.

It draws at twice the output size and box filters down. Translucent shapes blend over what they
cover.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from e2e_devkit.geometry.segments import MIN_SEGMENT_M
from e2e_devkit.viz.render import style
from e2e_devkit.viz.render.payload import FramePayload
from e2e_devkit.viz.render.style import Fill, Font, Marker, Pen, RenderOptions

Array = NDArray[Any]
FontFace = ImageFont.FreeTypeFont | ImageFont.ImageFont
SIZE = 800
SUPERSAMPLE = 2
MARGIN_LEFT = 70
MARGIN_TOP = 85
MARGIN_RIGHT = 20
MARGIN_BOTTOM = 55
FONT_NAMES = ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
BOLD_FONT_NAMES = ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


@lru_cache(maxsize=64)
def font(size_px: int, bold: bool = False) -> FontFace:
    """DejaVu Sans of `size_px`, else Pillow's default font of that size, else its bitmap font."""
    for name in BOLD_FONT_NAMES if bold else FONT_NAMES:
        try:
            return ImageFont.truetype(name, size_px)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def rgb(color: str) -> tuple[int, int, int]:
    """The RGB triple of a `#rrggbb` colour."""
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def rgba(color: str, alpha: float) -> tuple[int, int, int, int]:
    """The RGBA quadruple of a `#rrggbb` colour at `alpha`."""
    return (*rgb(color), round(255 * min(max(alpha, 0.0), 1.0)))


def text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    face: FontFace,
    fill: Any,
    anchor: str,
) -> None:
    """Draw `value` at `xy`, anchored where the font supports anchors."""
    if isinstance(face, ImageFont.FreeTypeFont):
        draw.text(xy, value, fill=fill, font=face, anchor=anchor)
        return
    left, top, right, bottom = draw.textbbox((0, 0), value, font=face)
    width, height = right - left, bottom - top
    x = xy[0] - {"l": 0, "m": width / 2, "r": width}[anchor[0]]
    y = xy[1] - {"a": 0, "t": 0, "m": height / 2, "s": height, "b": height, "d": height}[anchor[1]]
    draw.text((x, y), value, fill=fill, font=face)


class PilCanvas:
    """A square plot of the payload's viewport around the ego, rasterized to a PNG."""

    def __init__(self, payload: FramePayload, options: RenderOptions) -> None:
        """Start the page, its axes and grid, and the scene layer drawn over them."""
        self.options = options
        self.s = SUPERSAMPLE
        self.image = Image.new("RGB", (SIZE * self.s, SIZE * self.s), rgb(style.BACKGROUND))
        self.draw = ImageDraw.Draw(self.image)
        self.blend = ImageDraw.Draw(self.image, "RGBA")
        half = options.view_half_m or payload.view_half_m
        plot = min(
            (SIZE - MARGIN_LEFT - MARGIN_RIGHT) * self.s,
            (SIZE - MARGIN_TOP - MARGIN_BOTTOM) * self.s,
        )
        self.scale = plot / (2.0 * half)
        self.x0, self.y0 = MARGIN_LEFT * self.s, MARGIN_TOP * self.s
        self.west, self.north = payload.ego.x - half, payload.ego.y + half
        self.half = half
        self.box = (self.x0, self.y0, self.x0 + plot, self.y0 + plot)
        if options.axes:
            self._axes()
        self._scene: Image.Image | None = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        self.draw = self.blend = ImageDraw.Draw(self._scene, "RGBA")

    def px(self, points: Array) -> Array:
        """World points `(..., 2)` in pixels."""
        points = np.asarray(points, dtype=np.float64)
        out = np.empty_like(points)
        out[..., 0] = self.x0 + (points[..., 0] - self.west) * self.scale
        out[..., 1] = self.y0 + (self.north - points[..., 1]) * self.scale
        return out

    def _width(self, width: float) -> int:
        """A line width in supersampled pixels."""
        return max(1, round(width * self.s))

    def _axes(self) -> None:
        """The plot ground, its grid and tick labels, under the scene."""
        self.draw.rectangle(self.box, fill=rgb(style.AXES))
        grid = rgba(style.GRID, 0.4)
        step = self.options.grid_m
        west, south = self.west, self.north - 2 * self.half
        for value in np.arange(math.ceil(west / step) * step, west + 2 * self.half, step):
            x = float(self.px(np.array([value, 0.0]))[0])
            self.blend.line([(x, self.box[1]), (x, self.box[3])], fill=grid, width=self.s)
            self._label((x, self.box[3] + 6 * self.s), f"{value:.0f}", "ma")
        for value in np.arange(math.ceil(south / step) * step, south + 2 * self.half, step):
            y = float(self.px(np.array([0.0, value]))[1])
            self.blend.line([(self.box[0], y), (self.box[2], y)], fill=grid, width=self.s)
            self._label((self.box[0] - 6 * self.s, y), f"{value:.0f}", "rm")
        self._frame_and_titles()

    def _frame_and_titles(self) -> None:
        """The box outline and the axis titles."""
        self.draw.rectangle(self.box, outline=(0, 0, 0), width=self.s)
        mid_x = (self.box[0] + self.box[2]) / 2
        self._label((mid_x, self.box[3] + 24 * self.s), "X (m)", "ma", 11)
        self._label((14 * self.s, (self.box[1] + self.box[3]) / 2), "Y (m)", "lm", 11)

    def _label(self, xy: tuple[float, float], value: str, anchor: str, size: int = 10) -> None:
        """Black page text of `size` points."""
        text(self.draw, xy, value, font(size * self.s), (0, 0, 0), anchor)

    def header(self, lines: Sequence[str]) -> None:
        """Title lines above the plot box, on the page."""
        self._paste_scene()
        mid_x = (self.box[0] + self.box[2]) / 2
        for index, line in enumerate(lines):
            self._label((mid_x, (22 + 26 * index) * self.s), line, "mm", 11 - index)

    def panel(self, lines: Sequence[str], size: int = 9) -> None:
        """Text lines in a translucent box at the top left of the plot."""
        if not lines:
            return
        face = font(size * self.s)
        step, pad = (size + 4) * self.s, 4 * self.s
        x, y = self.box[0] + 2 * pad, self.box[1] + 2 * pad
        width = max(self.draw.textlength(line, font=face) for line in lines)
        self.blend.rounded_rectangle(
            [x - pad, y - pad, x + width + pad, y + step * len(lines) + pad],
            radius=pad,
            fill=rgba("#ffffff", 0.85),
            outline=rgb(style.NOTES_EDGE),
            width=max(1, self.s // 2),
        )
        for index, line in enumerate(lines):
            text(self.draw, (x, y + index * step), line, face, (0, 0, 0), "la")

    def legend(self, entries: Sequence[tuple[str, str]], size: int = 9) -> None:
        """Colour-keyed lines in a translucent box at the top right of the plot.

        Each entry is a `(label, colour)`.
        """
        if not entries:
            return
        face = font(size * self.s)
        step, pad, key = (size + 5) * self.s, 4 * self.s, 22 * self.s
        width = max(self.draw.textlength(label, font=face) for label, _ in entries)
        right, y = self.box[2] - 2 * pad, self.box[1] + 2 * pad
        left = right - width - key - pad
        self.blend.rounded_rectangle(
            [left - pad, y - pad, right + pad, y + step * len(entries) + pad],
            radius=pad,
            fill=rgba("#ffffff", 0.85),
            outline=rgb(style.NOTES_EDGE),
            width=max(1, self.s // 2),
        )
        for index, (label, color) in enumerate(entries):
            mid = y + (index + 0.5) * step
            self.blend.line(
                [(left, mid), (left + key - pad, mid)], fill=rgba(color, 1.0), width=2 * self.s
            )
            text(self.draw, (left + key, mid), label, face, (0, 0, 0), "lm")

    def dots(self, points: torch.Tensor, color: str, alpha: float = 1.0) -> None:
        """Draw a one-pixel dot on every world point `(N, 2)`."""
        fill, size = rgba(color, alpha), self.s
        for x, y in self.px(points.numpy().reshape(-1, 2)).tolist():
            self.blend.rectangle([x, y, x + size, y + size], fill=fill)

    def polylines(self, lines: Sequence[torch.Tensor], pen: Pen) -> None:
        """Draw each world polyline `(P, 2)` of at least two points."""
        color, width = rgba(pen.color, pen.alpha), self._width(pen.width)
        for line in lines:
            points = self.px(line.numpy().reshape(-1, 2))
            if len(points) < 2:
                continue
            if pen.dash is None:
                self.blend.line(points.ravel().tolist(), fill=color, width=width, joint="curve")
            else:
                dashed_line(self.blend, points, color, width, pen.dash, self.s)

    def polygons(
        self, polygons: Sequence[torch.Tensor], pen: Pen | None, fill: Fill | None
    ) -> None:
        """Draw each world ring `(P, 2)` of at least three points, outlined and filled as given."""
        fill_color = None if fill is None else rgba(fill.color, fill.alpha)
        outline = None if pen is None else rgba(pen.color, pen.alpha)
        width = 1 if pen is None else self._width(pen.width)
        for polygon in polygons:
            points = [tuple(p) for p in self.px(polygon.numpy())]
            if len(points) >= 3:
                self.blend.polygon(points, fill=fill_color, outline=outline, width=width)

    def markers(self, points: torch.Tensor, marker: Marker) -> None:
        """Draw a marker on every world point `(N, 2)`."""
        pixels = self.px(points.numpy().reshape(-1, 2))
        symbols = (
            [marker.symbol] * len(pixels) if isinstance(marker.symbol, str) else list(marker.symbol)
        )
        color = rgb(marker.color)
        edge = None if marker.edge is None else rgb(marker.edge)
        for point, symbol in zip(pixels, symbols, strict=True):
            draw_marker(
                self.draw,
                point,
                marker.size * self.s,
                symbol,
                color,
                edge,
                self.s,
                marker.edge_width,
            )

    def arrows(self, tails: torch.Tensor, heads: torch.Tensor, pen: Pen) -> None:
        """Draw an arrow from every world tail `(N, 2)` to its head `(N, 2)`."""
        starts = self.px(tails.numpy().reshape(-1, 2))
        ends = self.px(heads.numpy().reshape(-1, 2))
        color, width = rgba(pen.color, pen.alpha), self._width(pen.width)
        for start, end in zip(starts, ends, strict=True):
            delta = end - start
            length = float(np.hypot(*delta))
            if length < MIN_SEGMENT_M:
                continue
            unit = delta / length
            side = np.array([-unit[1], unit[0]])
            head = min(0.35 * length, 9.0 * self.s)
            base = end - unit * head
            self.blend.line([tuple(start), tuple(base)], fill=color, width=width)
            self.blend.polygon(
                [tuple(end), tuple(base + side * head * 0.45), tuple(base - side * head * 0.45)],
                fill=color,
            )

    def text(
        self,
        points: torch.Tensor,
        texts: Sequence[str],
        style_: Font,
        anchor: str = "mm",
        offset_px: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """Write each text at its world point `(N, 2)`, boxed when the font asks for it."""
        pixels = self.px(points.numpy().reshape(-1, 2))
        face = font(style_.size * self.s)
        for point, value in zip(pixels, texts, strict=True):
            xy = (float(point[0]) + offset_px[0] * self.s, float(point[1]) + offset_px[1] * self.s)
            if style_.boxed is not None:
                self._text_box(xy, value, face, anchor, style_.boxed)
            text(self.draw, xy, value, face, rgb(style_.color), anchor)

    def _text_box(
        self, xy: tuple[float, float], value: str, face: FontFace, anchor: str, color: str
    ) -> None:
        """A translucent white rounded box outlined in `color` behind a text."""
        kwargs: dict[str, Any] = (
            {"anchor": anchor} if isinstance(face, ImageFont.FreeTypeFont) else {}
        )
        left, top, right, bottom = self.draw.textbbox(xy, value, font=face, **kwargs)
        pad = 3 * self.s
        self.blend.rounded_rectangle(
            [left - pad, top - pad, right + pad, bottom + pad],
            radius=3 * self.s,
            fill=rgba("#ffffff", 0.8),
            outline=rgb(color),
            width=max(1, self.s // 2),
        )

    def _paste_scene(self) -> None:
        """Composite the scene layer over the page, clipped to the plot box."""
        if self._scene is None:
            return
        left, top, right, bottom = (round(value) for value in self.box)
        plot = self._scene.crop((left, top, right, bottom))
        self.image.paste(plot, (left, top), plot)
        self._scene = None
        self.draw = ImageDraw.Draw(self.image)
        self.blend = ImageDraw.Draw(self.image, "RGBA")

    def finish(self) -> None:
        """Composite the scene and draw the box outline and axis titles over it."""
        self._paste_scene()
        if self.options.axes:
            self._frame_and_titles()

    def output(self) -> Image.Image:
        """The image at output size."""
        return self.image.reduce(self.s)


#: A Pen's dash: the length of each dash and of each gap in output pixels.
DASH_PX = {"dash": 8.0, "dot": 3.0}


def dashed_line(
    draw: ImageDraw.ImageDraw, points: Array, color: Any, width: int, dash: str, scale: int
) -> None:
    """Draw the polyline `points` `(P, 2)` in `dash` (`DASH_PX` times `scale`).

    The pattern runs on across the vertices.
    """
    if dash not in DASH_PX:
        raise ValueError(f"unknown dash {dash!r}, not one of {sorted(DASH_PX)}")
    step = DASH_PX[dash] * scale
    along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))

    def at(distance: float) -> tuple[float, float]:
        """The point `distance` along the polyline."""
        return (
            float(np.interp(distance, along, points[:, 0])),
            float(np.interp(distance, along, points[:, 1])),
        )

    for start in np.arange(0.0, along[-1], 2 * step):
        end = min(start + step, float(along[-1]))
        inner = points[(along > start) & (along < end)]
        dashed = [at(start), *(tuple(p) for p in inner), at(end)]
        draw.line(dashed, fill=color, width=width, joint="curve")


def draw_marker(
    draw: ImageDraw.ImageDraw,
    point: Array,
    radius: float,
    symbol: str,
    color: Any,
    edge: Any,
    scale: int = 1,
    edge_width: float = 0.5,
) -> None:
    """Draw one circle, square, diamond, star, up or right triangle marker of `radius` pixels.

    Its edge is `edge_width` output pixels wide (times `scale`, rounded down).
    """
    x, y = float(point[0]), float(point[1])
    width = max(1, int(edge_width * scale))
    bounds = [x - radius, y - radius, x + radius, y + radius]
    if symbol == "circle":
        draw.ellipse(bounds, fill=color, outline=edge, width=width)
    elif symbol == "square":
        draw.rectangle(bounds, fill=color, outline=edge, width=width)
    elif symbol in _SHAPES:
        draw.polygon(_SHAPES[symbol](x, y, radius), fill=color, outline=edge, width=width)
    else:
        raise ValueError(f"unknown marker symbol {symbol!r}")


def star_points(x: float, y: float, radius: float) -> list[tuple[float, float]]:
    """The ten vertices of a five-pointed star."""
    inner = radius * 0.45
    return [
        (
            x + (radius if k % 2 == 0 else inner) * math.cos(-math.pi / 2 + k * math.pi / 5),
            y + (radius if k % 2 == 0 else inner) * math.sin(-math.pi / 2 + k * math.pi / 5),
        )
        for k in range(10)
    ]


def triangle_points(x: float, y: float, radius: float) -> list[tuple[float, float]]:
    """The three vertices of an upward triangle."""
    return [
        (x, y - radius),
        (x + radius * 0.87, y + radius * 0.5),
        (x - radius * 0.87, y + radius * 0.5),
    ]


def diamond_points(x: float, y: float, radius: float) -> list[tuple[float, float]]:
    """The four vertices of a diamond."""
    return [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]


def right_triangle_points(x: float, y: float, radius: float) -> list[tuple[float, float]]:
    """The three vertices of a triangle pointing right."""
    return [
        (x + radius, y),
        (x - radius * 0.5, y + radius * 0.87),
        (x - radius * 0.5, y - radius * 0.87),
    ]


_SHAPES = {
    "star": star_points,
    "triangle-up": triangle_points,
    "diamond": diamond_points,
    "triangle-right": right_triangle_points,
}
