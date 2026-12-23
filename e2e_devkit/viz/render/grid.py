"""Pictures and clips in a grid of cells.

Each cell has a label and an outline. Frames outline blocks of cells, header lines run above the
grid and footer lines below it.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from e2e_devkit.common.extras import require_binary
from e2e_devkit.viz.render.canvas import FontFace, font, rgb, rgba
from e2e_devkit.viz.render.canvas import text as draw_text
from e2e_devkit.viz.render.style import Fill, Pen
from e2e_devkit.viz.render.video import VideoWriter, require_ffmpeg

__all__ = ["Cell", "Frame", "Text", "grid", "grid_video", "wrap_text"]

#: Frames per second of a grid video; every clip is read at this rate.
FPS = 10.0
#: The advance from one text line to the next, in font sizes.
LINE_SPACING = 1.5
#: The left and right margin of the header and footer lines, in pixels.
PAGE_MARGIN = 16
#: The space above and below the header lines and the footer lines, in pixels.
BAND_MARGIN = 8
#: The inset of a cell's text lines from its edges, in pixels.
CELL_INSET = 10
#: The gap between a label's box and its cell's left and bottom edges, in pixels.
LABEL_MARGIN = 8
#: The padding of a text's box around the text, in pixels.
BOX_PAD = 6
PAGE = "#ffffff"

Picture = Image.Image | NDArray[np.uint8]


@dataclass(frozen=True)
class Text:
    """One line of text of `size` pixels in `color`, bold or not, on a filled `box` or none."""

    value: str
    size: int
    color: str = "#000000"
    bold: bool = False
    box: Fill | None = None


@dataclass(frozen=True)
class Cell:
    """One cell of a grid.

    An `image`, or in a video a `clip`, is fitted into the cell and centred on its `fill`. The text
    `lines` start at its top left, or are centred in it with `centred`. A `label` sits at its bottom
    left and an `outline` runs inside its edge.
    """

    image: Picture | None = None
    clip: str | Path | None = None
    lines: Sequence[Text] = ()
    centred: bool = False
    fill: str = PAGE
    label: Text | None = None
    outline: Pen | None = None

    def __post_init__(self) -> None:
        """Refuse a cell with an image and a clip, lines that are not Text, or a dashed outline."""
        if self.image is not None and self.clip is not None:
            raise ValueError("a cell shows an image or a clip, not both")
        _require_texts(self.lines, "a cell's lines")
        if self.outline is not None:
            _require_solid(self.outline)


@dataclass(frozen=True)
class Frame:
    """An outline inside the edge of a block of cells.

    The block runs from row `top` to row `bottom` and from column `left` to column `right`, all
    included.
    """

    top: int
    left: int
    bottom: int
    right: int
    pen: Pen

    def __post_init__(self) -> None:
        """Refuse an empty block or a dashed pen."""
        if not 0 <= self.top <= self.bottom or not 0 <= self.left <= self.right:
            raise ValueError(f"a frame needs 0 <= top <= bottom and 0 <= left <= right, got {self}")
        _require_solid(self.pen)


def grid(
    cells: Sequence[Sequence[Cell]],
    widths: Sequence[int | None],
    heights: Sequence[int | None],
    *,
    header: Sequence[Text] = (),
    footer: Sequence[Text] = (),
    frames: Sequence[Frame] = (),
) -> Image.Image:
    """The rows of `cells` as one picture.

    `header` lines run above, `footer` lines below and `frames` over the cells.

    Columns are `widths` and rows `heights` pixels; a None sizes a column or row to the text of its
    cells. The picture is as wide as the columns, or as the widest header or footer line with its
    margins.

    :raises ValueError: when the cells do not match the widths and heights, a column or row with an
        image has no size, a frame leaves the grid, or a cell has a clip (`grid_video` draws those).
    """
    if any(cell.clip is not None for row in cells for cell in row):
        raise ValueError("a cell with a clip is drawn by grid_video")
    _require_texts(header, "the header")
    _require_texts(footer, "the footer")
    sizes = _sizes(cells, widths, heights)
    _require_inside(frames, sizes)
    width = max(sum(sizes[0]), _band_width(header), _band_width(footer))
    return _page(cells, sizes, header, footer, frames, width, _band_height(header))


def grid_video(
    path: str | Path,
    cells: Sequence[Sequence[Cell]],
    widths: Sequence[int | None],
    heights: Sequence[int | None],
    *,
    header: Callable[[float], Sequence[Text]],
) -> None:
    """An H.264 mp4 of the rows of `cells` under header lines, at `FPS` frames per second.

    The cells are laid out as `grid` lays them out.

    Every clip plays from its first frame, scaled by ffmpeg to fit its cell; one that ends earlier
    holds its last frame, and the video is as long as the longest clip. `header(t)` gives the header
    lines at `t` seconds from the start; the video is as wide as its widest header line needs.
    Frames go to `<stem>.part<suffix>` beside `path`, which takes its name only when the video is
    complete and is removed when it fails.

    :raises FileNotFoundError: when a clip, ffmpeg or ffprobe is missing.
    :raises ValueError: when no cell has a clip, ffmpeg reports an error reading a clip or a clip
        has no frame, or the cells do not match the widths and heights.
    """
    clips = {
        (row, column): Path(cell.clip)
        for row, cells_ in enumerate(cells)
        for column, cell in enumerate(cells_)
        if cell.clip is not None
    }
    if not clips:
        raise ValueError("a grid video needs a cell with a clip")
    sizes = _sizes(cells, widths, heights)
    require_ffmpeg()
    require_binary("ffprobe", "a grid video reads the size and length of its clips with ffprobe")
    probes = {key: _probe(clip) for key, clip in clips.items()}
    count = round(max(seconds for _, seconds in probes.values()) * FPS)
    if count < 1:
        raise ValueError(f"the clips are shorter than one frame at {FPS:g} frames per second")
    headers = [tuple(header(index / FPS)) for index in range(count)]
    for lines in headers:
        _require_texts(lines, "the header")
    width = max(sum(sizes[0]), *(_band_width(lines) for lines in headers))
    top = max(_band_height(lines) for lines in headers)
    readers: dict[tuple[int, int], _ClipReader] = {}
    shown: dict[tuple[int, int], NDArray[np.uint8]] = {}
    part = Path(path).with_name(f"{Path(path).stem}.part{Path(path).suffix}")
    try:
        for key, (size, _) in probes.items():
            readers[key] = _ClipReader(
                clips[key], _fitted(size, (sizes[0][key[1]], sizes[1][key[0]]))
            )
        with VideoWriter(part, fps=FPS) as writer:
            for lines in headers:
                for key, reader in readers.items():
                    frame = reader.read()
                    if frame is not None:
                        shown[key] = frame
                    elif key not in shown:
                        raise ValueError(f"clip {clips[key]} has no frame")
                rows = [
                    [
                        replace(cell, image=shown[(r, c)], clip=None) if (r, c) in shown else cell
                        for c, cell in enumerate(row)
                    ]
                    for r, row in enumerate(cells)
                ]
                writer.write(np.asarray(_page(rows, sizes, lines, (), (), width, top)))
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        for reader in readers.values():
            reader.close()


def wrap_text(text: Text, width: float) -> list[Text]:
    """`text` broken between characters into lines no wider than `width` pixels.

    A single wider character keeps its own line.
    """
    lines, line = [], ""
    for character in text.value:
        if line and _width(replace(text, value=line + character)) > width:
            lines.append(line)
            line = character
        else:
            line += character
    return [replace(text, value=value) for value in [*lines, line]]


def _require_texts(lines: Sequence[Text], name: str) -> None:
    """Refuse `lines` that are not a sequence of Text."""
    if isinstance(lines, (str, Text)) or not all(isinstance(line, Text) for line in lines):
        raise TypeError(f"{name} is a sequence of Text, got {lines!r}")


def _require_solid(pen: Pen) -> None:
    """Refuse a dashed pen: grid outlines are solid."""
    if pen.dash is not None:
        raise ValueError(f"grid outlines are solid; got dash={pen.dash!r}")


def _require_inside(frames: Sequence[Frame], sizes: tuple[list[int], list[int]]) -> None:
    """Refuse a frame around cells the grid does not have."""
    for frame in frames:
        if frame.bottom >= len(sizes[1]) or frame.right >= len(sizes[0]):
            raise ValueError(
                f"{frame} leaves a grid of {len(sizes[1])} rows and {len(sizes[0])} columns"
            )


def _face(text: Text) -> FontFace:
    """The font that draws `text`."""
    return font(text.size, text.bold)


def _advance(text: Text) -> int:
    """The step from the top of `text` to the top of the next line."""
    return round(text.size * LINE_SPACING)


def _width(text: Text) -> float:
    """The width `text` takes, its box included."""
    return _face(text).getlength(text.value) + (2 * BOX_PAD if text.box is not None else 0)


def _box_height(text: Text) -> int:
    """The height of `text`'s box: the font's ascent and descent with the padding."""
    face = _face(text)
    if isinstance(face, ImageFont.FreeTypeFont):
        ascent, descent = face.getmetrics()
        return ascent + descent + 2 * BOX_PAD
    return int(face.getbbox(text.value)[3]) + 2 * BOX_PAD


def _band_width(lines: Sequence[Text]) -> int:
    """The page width the header or footer `lines` need with their margins (0 without lines)."""
    if not lines:
        return 0
    return math.ceil(max(_width(line) for line in lines)) + 2 * PAGE_MARGIN


def _band_height(lines: Sequence[Text]) -> int:
    """The height of the band of header or footer `lines` (0 without lines)."""
    return 2 * BAND_MARGIN + sum(map(_advance, lines)) if lines else 0


def _text_size(cell: Cell) -> tuple[int, int]:
    """The width and height a cell's text lines and label take with their insets."""
    widths, height = [0.0], 0
    if cell.lines:
        widths.append(max(_width(line) for line in cell.lines) + 2 * CELL_INSET)
        height += sum(map(_advance, cell.lines)) + 2 * CELL_INSET
    if cell.label is not None:
        widths.append(_width(cell.label) + 2 * LABEL_MARGIN)
        height += _box_height(cell.label) + LABEL_MARGIN
    return math.ceil(max(widths)), height


def _sizes(
    cells: Sequence[Sequence[Cell]],
    widths: Sequence[int | None],
    heights: Sequence[int | None],
) -> tuple[list[int], list[int]]:
    """The width of every column and the height of every row.

    A None is replaced by the room its cells' text takes.
    """
    if not cells or not widths:
        raise ValueError("a grid needs at least one row and one column")
    if len(cells) != len(heights):
        raise ValueError(f"{len(cells)} rows of cells for {len(heights)} row heights")
    for index, row in enumerate(cells):
        if len(row) != len(widths):
            raise ValueError(f"row {index} has {len(row)} cells for {len(widths)} column widths")

    def resolve(given: int | None, line: list[Cell], axis: int, name: str) -> int:
        if given is not None:
            if given < 1:
                raise ValueError(f"{name} must be at least one pixel, got {given}")
            return int(given)
        if any(cell.image is not None or cell.clip is not None for cell in line):
            raise ValueError(f"{name} holds an image or a clip, so its size must be given")
        size = max(_text_size(cell)[axis] for cell in line)
        if size < 1:
            raise ValueError(f"{name} has no text to size it")
        return size

    columns = [
        resolve(width, [row[index] for row in cells], 0, f"column {index}")
        for index, width in enumerate(widths)
    ]
    rows = [
        resolve(height, list(cells[index]), 1, f"row {index}")
        for index, height in enumerate(heights)
    ]
    return columns, rows


def _page(
    cells: Sequence[Sequence[Cell]],
    sizes: tuple[list[int], list[int]],
    header: Sequence[Text],
    footer: Sequence[Text],
    frames: Sequence[Frame],
    width: int,
    top: int,
) -> Image.Image:
    """The page of the cells under a header band `top` pixels high."""
    xs = np.cumsum([0, *sizes[0]]).tolist()
    ys = (top + np.cumsum([0, *sizes[1]])).tolist()
    page = Image.new("RGB", (width, ys[-1] + _band_height(footer)), rgb(PAGE))
    for r, row in enumerate(cells):
        for c, cell in enumerate(row):
            page.paste(_cell(cell, sizes[0][c], sizes[1][r]), (xs[c], ys[r]))
    draw = ImageDraw.Draw(page, "RGBA")
    _lines(draw, header, PAGE_MARGIN, BAND_MARGIN)
    for frame in frames:
        box = (xs[frame.left], ys[frame.top], xs[frame.right + 1], ys[frame.bottom + 1])
        _outline(draw, box, frame.pen)
    _lines(draw, footer, PAGE_MARGIN, ys[-1] + BAND_MARGIN)
    return page


def _cell(cell: Cell, width: int, height: int) -> Image.Image:
    """One cell, drawn on its own image so that nothing spills over its edge."""
    picture = _picture(cell.image) if cell.image is not None else None
    bare = not cell.lines and cell.label is None and cell.outline is None
    if picture is not None and bare and picture.size == (width, height):
        return picture
    image = Image.new("RGB", (width, height), rgb(cell.fill))
    if picture is not None:
        size = _fitted(picture.size, (width, height))
        if size != picture.size:
            picture = picture.resize(size, Image.Resampling.LANCZOS)
        image.paste(picture, ((width - size[0]) // 2, (height - size[1]) // 2))
    draw = ImageDraw.Draw(image, "RGBA")
    if cell.centred:
        y = (height - sum(map(_advance, cell.lines))) / 2
        for line in cell.lines:
            _text(draw, ((width - _width(line)) / 2, y), line)
            y += _advance(line)
    else:
        _lines(draw, cell.lines, CELL_INSET, CELL_INSET)
    if cell.label is not None:
        _text(draw, (LABEL_MARGIN, height - LABEL_MARGIN - _box_height(cell.label)), cell.label)
    if cell.outline is not None:
        _outline(draw, (0, 0, width, height), cell.outline)
    return image


def _picture(image: Picture) -> Image.Image:
    """An image or an `[H, W, 3]` uint8 array as an RGB image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"a cell's array is [H, W, 3] uint8, got {array.dtype} {array.shape}")
    return Image.fromarray(array)


def _fitted(size: tuple[int, int], cell: tuple[int, int]) -> tuple[int, int]:
    """`size` scaled to fit `cell` with its aspect ratio kept."""
    if size == cell:
        return size
    scale = min(cell[0] / size[0], cell[1] / size[1])
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def _lines(draw: ImageDraw.ImageDraw, lines: Sequence[Text], x: float, y: float) -> None:
    """Text `lines` one under another from the top left `(x, y)`."""
    for line in lines:
        _text(draw, (x, y), line)
        y += _advance(line)


def _text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: Text) -> None:
    """`text` with its top left (its box's, when it has one) at `xy`."""
    face, (x, y) = _face(text), xy
    if text.box is not None:
        right, bottom = x + _width(text), y + _box_height(text)
        draw.rectangle([x, y, right - 1, bottom - 1], fill=rgba(text.box.color, text.box.alpha))
        x, y = x + BOX_PAD, y + BOX_PAD
    draw_text(draw, (x, y), text.value, face, rgb(text.color), "la")


def _outline(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], pen: Pen) -> None:
    """A rectangle of `pen` inside the pixel `box` `(left, top, right, bottom)`.

    The right and bottom edges are excluded.
    """
    left, top, right, bottom = box
    width = max(1, round(pen.width))
    draw.rectangle(
        [left, top, right - 1, bottom - 1], outline=rgba(pen.color, pen.alpha), width=width
    )


def _probe(clip: Path) -> tuple[tuple[int, int], float]:
    """The `(width, height)` of a clip's first video stream and the clip's length in seconds."""
    if not clip.is_file():
        raise FileNotFoundError(f"clip {clip} does not exist")
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:format=duration",
        "-of",
        "json",
        str(clip.resolve()),
    ]
    probe = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    if probe.returncode != 0:
        raise ValueError(f"ffprobe cannot read clip {clip}: {probe.stderr.strip()}")
    info = json.loads(probe.stdout)
    if not info["streams"]:
        raise ValueError(f"clip {clip} has no video stream")
    stream, duration = info["streams"][0], info.get("format", {}).get("duration")
    if duration is None:
        raise ValueError(f"clip {clip} does not say how long it is")
    return (int(stream["width"]), int(stream["height"])), float(duration)


class _ClipReader:
    """The RGB frames of a clip at `FPS`, scaled to `size`, read one at a time from ffmpeg."""

    def __init__(self, clip: Path, size: tuple[int, int]) -> None:
        """Start the decoder.

        Its messages go to a temporary file, which cannot fill up and stall it.
        """
        self.clip, self.size = clip, size
        self.errors = tempfile.TemporaryFile()  # noqa: SIM115 - closed by close()
        scale = f"fps={FPS:g},scale={size[0]}:{size[1]}"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(clip.resolve()), "-vf", scale]
        command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.process: subprocess.Popen[bytes] | None = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self.errors
        )

    def read(self) -> NDArray[np.uint8] | None:
        """The next frame `[H, W, 3]`, or None after the last.

        :raises ValueError: when the decoder fails, reports an error (a cut clip ends with status 0
            and an error) or stops inside a frame.
        """
        if self.process is None or self.process.stdout is None:
            return None
        width, height = self.size
        data = self.process.stdout.read(width * height * 3)
        if len(data) == width * height * 3:
            return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        self.process.stdout.close()
        code = self.process.wait()
        self.process = None
        self.errors.seek(0)
        message = self.errors.read().decode(errors="replace").strip()
        if code != 0 or data or message:
            raise ValueError(f"ffmpeg failed reading clip {self.clip} (status {code}): {message}")
        return None

    def close(self) -> None:
        """Stop the decoder if it still runs and drop its messages."""
        if self.process is not None:
            self.process.kill()
            if self.process.stdout is not None:
                self.process.stdout.close()
            self.process.wait()
            self.process = None
        self.errors.close()
