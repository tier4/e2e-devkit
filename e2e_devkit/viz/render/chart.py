"""Charts in the look of the rendered frames.

Rows of dots against reference lines, and small multiples of lines.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from e2e_devkit.viz.render import style
from e2e_devkit.viz.render.canvas import (
    SUPERSAMPLE,
    FontFace,
    dashed_line,
    draw_marker,
    font,
    rgb,
    text,
)
from e2e_devkit.viz.render.style import Marker, Pen

WIDTH = 1430
PAD = 16
TITLE_PX, LABEL_PX, TICK_PX, LEGEND_PX, ROW_LABEL_PX, NOTE_PX = 18, 15, 13, 15, 14, 13
PLOT_PX = 250
ROW_PX = 60
BAR_HALF = 0.42
KEY_PX = 44
DOT_TICK_PX = 100  # a dot chart's x ticks: about one per this many pixels of plot
NOTE_MAX_PX = 320  # a dot row's note wraps at this width; the row grows to hold its lines
NOTE_LINE_PX = NOTE_PX + 4
MIN_PLOT_PX = 200  # the narrowest plot the labels and notes may leave
TICKS = 6
MARGIN = 0.05
FLOAT_NOISE = 1e-9  #: a data spread under this fraction of its values counts as constant
Colour = int | tuple[int, int, int]


@dataclass(frozen=True)
class LegendEntry:
    """One key of a chart's legend.

    A line, a marker or both, over the halo their series has (see `Series`).
    """

    label: str
    pen: Pen | None = None
    marker: Marker | None = None
    halo: Pen | None = None

    def __post_init__(self) -> None:
        """Reject a key with nothing to draw, or a label of several lines."""
        _one_line("legend label", self.label)
        if self.pen is None and self.marker is None:
            raise ValueError(f"legend entry {self.label!r} has neither a pen nor a marker")


@dataclass(frozen=True)
class Rule:
    """A reference line across a plot at `at`: an x value when `vertical`, else a y value.

    A dot chart's rule may carry a label above the plot.
    """

    at: float
    pen: Pen
    vertical: bool
    label: str = ""

    def __post_init__(self) -> None:
        """Check that the rule is at a finite value and only a vertical one has a one-line label."""
        _one_line("rule label", self.label)
        if not math.isfinite(self.at):
            raise ValueError(f"rule at {self.at} is not finite")
        if self.label and not self.vertical:
            raise ValueError(f"horizontal rule at {self.at} cannot carry a label")


@dataclass(frozen=True)
class Series:
    """A line through `(x, y)`, broken where x or y is not finite.

    `marker` is drawn on every `mark_every`-th point. `halo` is a stroke `halo.width` wide under the
    line and a ring `halo.width / 2` beyond each marker under that marker, each blended on its own.
    """

    x: Sequence[float]
    y: Sequence[float]
    pen: Pen
    marker: Marker | None = None
    mark_every: int = 1
    halo: Pen | None = None

    def __post_init__(self) -> None:
        """Check that every x has its y and that the marker step is positive."""
        if len(self.x) != len(self.y):
            raise ValueError(f"series has {len(self.x)} x values and {len(self.y)} y values")
        if self.mark_every < 1:
            raise ValueError(f"mark_every must be at least 1, got {self.mark_every}")


@dataclass(frozen=True)
class Panel:
    """One plot of a line chart over `x_range`.

    A `y_range` of None fits the data and the rules with a margin. A title wider than the plot
    wraps.
    """

    series: Sequence[Series]
    x_range: tuple[float, float]
    y_range: tuple[float, float] | None = None
    rules: Sequence[Rule] = ()
    title: str = ""
    title_right: str = ""
    title_right_color: str = "#000000"
    y_label: str = ""
    x_label: str = ""

    def __post_init__(self) -> None:
        """Check that the ranges are increasing and that only the y label has several lines."""
        for what, value in (
            ("title", self.title),
            ("right title", self.title_right),
            ("x label", self.x_label),
        ):
            _one_line(what, value)
        _check_range("x_range", self.x_range)
        if self.y_range is not None:
            _check_range("y_range", self.y_range)


@dataclass(frozen=True)
class Dot:
    """One mark of a dot row at `x`, over `halo`.

    It sits `offset` times `ROW_PX` below the row's middle, within half of it.
    """

    x: float
    offset: float
    marker: Marker
    halo: Pen | None = None

    def __post_init__(self) -> None:
        """Keep the dot at a finite x and inside its row."""
        if not math.isfinite(self.x):
            raise ValueError(f"dot at x {self.x} is not finite")
        if not abs(self.offset) <= 0.5:
            raise ValueError(f"dot offset {self.offset} leaves its row (|offset| <= 0.5)")


@dataclass(frozen=True)
class DotRow:
    """One labelled row of a dot chart.

    Its dots, an optional bar at `bar`, and a note right of the plot, wrapped.
    """

    label: str
    dots: Sequence[Dot]
    bar: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        """Keep the bar at a finite x, and the label and note on one line each (the note wraps)."""
        _one_line("row label", self.label)
        _one_line("note", self.note)
        if self.bar is not None and not math.isfinite(self.bar):
            raise ValueError(f"row {self.label!r} has its bar at {self.bar}")


def render_line_panels(
    panels: Sequence[Panel],
    columns: int,
    legend: Sequence[LegendEntry],
    legend_columns: int,
    footnote: str = "",
) -> Image.Image:
    """Draw `panels` left to right, top to bottom in `columns`, under a legend, over a footnote."""
    if not panels or columns < 1 or legend_columns < 1:
        raise ValueError("a line chart needs a panel, and at least one column and legend column")
    _one_line("footnote", footnote)
    if any(rule.label for panel in panels for rule in panel.rules):
        raise ValueError("a line panel's rules carry no label: the panel's title is above the plot")
    s = SUPERSAMPLE
    faces = _Faces()
    y_ranges = [_fit_y(panel) for panel in panels]
    y_ticks = [_ticks(*y_range) for y_range in y_ranges]
    rows = math.ceil(len(panels) / columns)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    legend_px = _legend_height(legend, legend_columns, faces.legend)
    cell_width = (WIDTH - 2 * PAD - (columns - 1) * PAD) / columns
    _measure(probe, faces.note, footnote, WIDTH - 2 * PAD, "footnote")
    # per panel: its cell's left edge, the plot's left and right edge, and its y tick labels' width
    spans = []
    titles = []  # per panel: the lines of its title, and the line of its right title
    x_ticks = []  # per panel: its x ticks
    for index, (panel, ticks) in enumerate(zip(panels, y_ticks, strict=True)):
        cell = PAD + (index % columns) * (cell_width + PAD)
        tick_px = max(probe.textlength(label, font=faces.tick) / s for _, label in ticks)
        y_label_px = (LABEL_PX + 4) * len(panel.y_label.splitlines()) + 6
        ticks_x, left, right = _x_axis(
            probe,
            faces.tick,
            panel.x_range,
            TICKS,
            (cell + y_label_px + tick_px + 10, cell + cell_width - 8),
            (cell, cell + cell_width),
        )
        x_ticks.append(ticks_x)
        if right - left < MIN_PLOT_PX:
            raise ValueError(
                f"panel {panel.title!r} leaves {right - left:.0f} px for its plot, less than"
                f" {MIN_PLOT_PX}: fewer columns or a shorter y label"
            )
        for line in panel.y_label.splitlines():
            _measure(probe, faces.label, line, PLOT_PX, "y label")
        _measure(probe, faces.label, panel.x_label, cell_width, "x label")
        title_right = _measure(probe, faces.title, panel.title_right, right - left, "right title")
        lines = _wrap(probe, faces.title, panel.title, right - left) or [""]
        title_width = probe.textlength(lines[0], font=faces.title) / s
        beside = not panel.title or (
            len(lines) == 1 and title_width + title_right + 16 <= right - left
        )
        spans.append((cell, left, right, tick_px))
        titles.append((lines, 0 if not panel.title_right or beside else len(lines)))
    title_px = [
        TITLE_PX
        + 12
        + (TITLE_PX + 4)
        * max(max(len(lines) - 1, at) for lines, at in titles[row * columns : (row + 1) * columns])
        for row in range(rows)
    ]
    labelled = [
        any(panel.x_label for panel in panels[row * columns : (row + 1) * columns])
        for row in range(rows)
    ]
    row_px = [
        title_px[row] + PLOT_PX + TICK_PX + 12 + (LABEL_PX + 10 if labelled[row] else 0) + 16
        for row in range(rows)
    ]
    footnote_px = NOTE_PX + 14 if footnote else 0
    height = PAD + legend_px + sum(row_px) + footnote_px + PAD
    image = Image.new("RGB", (WIDTH * s, height * s), rgb(style.BACKGROUND))
    draw = ImageDraw.Draw(image)
    _legend(image, draw, faces, legend, legend_columns, PAD)
    top = PAD + legend_px
    for index, panel in enumerate(panels):
        row = index // columns
        cell, left, right, tick_px = spans[index]
        plot_top = top + title_px[row]
        box = (left * s, plot_top * s, right * s, (plot_top + PLOT_PX) * s)
        _panel(image, draw, faces, panel, box, y_ranges[index], y_ticks[index], x_ticks[index])
        lines, at = titles[index]
        for k, line in enumerate(lines):
            _write(draw, faces.title, (left, top + 4 + k * (TITLE_PX + 4)), line, "#000000", "la")
        _write(
            draw,
            faces.title,
            (right, top + 4 + at * (TITLE_PX + 4)),
            panel.title_right,
            panel.title_right_color,
            "ra",
        )
        if panel.y_label:
            _vertical_label(
                image,
                faces.label,
                panel.y_label,
                (left - tick_px - 10) * s,
                (box[1] + box[3]) / 2,
            )
        if panel.x_label:
            half = probe.textlength(panel.x_label, font=faces.label) / s / 2
            centre = min(max((left + right) / 2, cell + half), cell + cell_width - half)
            _write(
                draw,
                faces.label,
                (centre, plot_top + PLOT_PX + TICK_PX + 12),
                panel.x_label,
                "#000000",
                "ma",
            )
        if index % columns == columns - 1 or index == len(panels) - 1:
            top += row_px[row]
    if footnote:
        _write(draw, faces.note, (PAD, top + 4), footnote, style.MUTED_TEXT, "la")
    return image.reduce(s)


def render_dot_rows(
    rows: Sequence[DotRow],
    x_range: tuple[float, float],
    bar_pen: Pen,
    rules: Sequence[Rule],
    x_label: str,
    legend: Sequence[LegendEntry],
    legend_columns: int,
) -> Image.Image:
    """Draw one labelled row per entry of `rows` against `x_range`, with vertical `rules`.

    The rows sit under a legend.
    """
    _check_range("x_range", x_range)
    if not rows or legend_columns < 1:
        raise ValueError("a dot chart needs a row and at least one legend column")
    if any(not rule.vertical for rule in rules):
        raise ValueError("a dot chart's rules are vertical")
    _one_line("x label", x_label)
    x0, x1 = x_range
    values = [
        *(dot.x for row in rows for dot in row.dots),
        *(row.bar for row in rows if row.bar is not None),
        *(rule.at for rule in rules),
    ]
    outside = [value for value in values if not x0 <= value <= x1]
    if outside:
        raise ValueError(
            f"{len(outside)} values lie outside x_range {x_range}, such as {outside[0]}"
        )
    s = SUPERSAMPLE
    faces = _Faces()
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    label_px = max(probe.textlength(row.label, font=faces.row) for row in rows) / s
    notes = [_wrap(probe, faces.note, row.note, NOTE_MAX_PX) for row in rows]
    note_px = max(
        (probe.textlength(line, font=faces.note) / s for n in notes for line in n), default=0
    )
    legend_px = _legend_height(legend, legend_columns, faces.legend)
    inner = (PAD + label_px + 12, WIDTH - PAD - (note_px + 10 if note_px else 0))
    count = max(TICKS, round((inner[1] - inner[0]) / DOT_TICK_PX))
    ticks, left, right = _x_axis(probe, faces.tick, x_range, count, inner, (PAD, WIDTH - PAD))
    if right - left < MIN_PLOT_PX:
        raise ValueError(
            f"the row labels leave {right - left:.0f} px for the plot, less than {MIN_PLOT_PX}"
        )
    x_label_px = _measure(probe, faces.label, x_label, WIDTH - 2 * PAD, "x label")
    plot_top = PAD + legend_px + TICK_PX + 10
    heights = [max(ROW_PX, NOTE_LINE_PX * len(note) + 8) for note in notes]
    tops = [sum(heights[:index]) for index in range(len(rows))]
    plot_px = sum(heights)
    height = plot_top + plot_px + TICK_PX + 12 + LABEL_PX + 10 + PAD
    image = Image.new("RGB", (WIDTH * s, height * s), rgb(style.BACKGROUND))
    draw = ImageDraw.Draw(image)
    _legend(image, draw, faces, legend, legend_columns, PAD)
    box = (left * s, plot_top * s, right * s, (plot_top + plot_px) * s)
    draw.rectangle(box, fill=rgb(style.AXES))

    def px(x: float) -> float:
        return box[0] + (x - x0) / (x1 - x0) * (box[2] - box[0])

    def py(index: int, offset: float = 0.0) -> float:
        """The y of `offset` row heights (`ROW_PX`) below the middle of row `index`."""
        return box[1] + (tops[index] + heights[index] / 2 + offset * ROW_PX) * s

    for value, label in ticks:
        x = px(value)
        draw.line([(x, box[1]), (x, box[3])], fill=rgb(style.GRID), width=s)
        _write(draw, faces.tick, (x / s, plot_top + plot_px + 6), label, "#000000", "ma")
    for index in range(1, len(rows)):
        y = box[1] + tops[index] * s
        draw.line([(box[0], y), (box[2], y)], fill=rgb(style.GRID), width=s)
    crop = (round(box[0]), round(box[1]), round(box[2]), round(box[3]))
    plot = image.crop(crop)
    plot_draw = ImageDraw.Draw(plot)
    for index, row in enumerate(rows):
        if row.bar is not None:
            x, middle = px(row.bar) - crop[0], py(index) - crop[1]
            half = BAR_HALF * ROW_PX * s
            _stroke(plot, plot_draw, [(x, middle - half), (x, middle + half)], bar_pen)
    for rule in rules:
        x = px(rule.at) - crop[0]
        _stroke(plot, plot_draw, [(x, 0.0), (x, float(crop[3] - crop[1]))], rule.pen)
    for index, row in enumerate(rows):
        for dot in row.dots:
            at = (px(dot.x) - crop[0], py(index, dot.offset) - crop[1])
            _mark(plot, plot_draw, at, dot.marker, dot.halo)
    image.paste(plot, crop[:2])
    draw.rectangle(box, outline=rgb(style.NOTES_EDGE), width=s)
    for start, label in _rule_labels(
        [(px(rule.at) / s, rule.label) for rule in rules if rule.label],
        lambda label: probe.textlength(label, font=faces.tick) / s,
    ):
        _write(draw, faces.tick, (start, plot_top - 4), label, "#000000", "ld")
    for index, (row, note) in enumerate(zip(rows, notes, strict=True)):
        _write(draw, faces.row, (left - 10, py(index) / s), row.label, "#000000", "rm")
        for k, line in enumerate(note):
            middle = py(index) / s + (k - (len(note) - 1) / 2) * NOTE_LINE_PX
            _write(draw, faces.note, (right + 10, middle), line, style.MUTED_TEXT, "lm")
    centre = min(max((left + right) / 2, PAD + x_label_px / 2), WIDTH - PAD - x_label_px / 2)
    _write(draw, faces.label, (centre, plot_top + plot_px + TICK_PX + 12), x_label, "#000000", "ma")
    return image.reduce(s)


def _rule_labels(
    rules: Sequence[tuple[float, str]], width: Callable[[str], float]
) -> list[tuple[float, str]]:
    """The left edge of each rule label (at its rule's x), 4 px clear of the others.

    A label goes right of its rule where a layout allows.

    A label with no room beside its rule, or labels that no choice of sides keeps clear, raise.
    """
    order = sorted(rules, key=lambda rule: rule[0])
    # per label, left to right: its left and right edge on each side that fits, right first
    sides = []
    for x, label in order:
        w = width(label)
        fits = [
            side
            for side in ((x + 3, x + 3 + w), (x - 3 - w, x - 3))
            if side[0] >= PAD and side[1] <= WIDTH - PAD
        ]
        if not fits:
            raise ValueError(
                f"rule label {label!r} is {w:.0f} px wide, more than the"
                f" {max(WIDTH - PAD - x - 3, x - 3 - PAD):.0f} px beside its rule"
            )
        sides.append(fits)
    links: list[list[int]] = []  # per label and side: a side of the label before it clears, or -1
    for k, fits in enumerate(sides):
        row = []
        for start, _ in fits:
            before = (
                [0]
                if k == 0
                else [
                    j
                    for j, (_, end) in enumerate(sides[k - 1])
                    if links[k - 1][j] >= 0 and start >= end + 4
                ]
            )
            row.append(before[0] if before else -1)
        if all(link < 0 for link in row):
            raise ValueError(
                f"rule labels {order[k - 1][1]!r} and {order[k][1]!r} overlap:"
                " rules too close together"
            )
        links.append(row)
    chosen = next(j for j, link in enumerate(links[-1]) if link >= 0) if links else 0
    starts = []
    for k in range(len(order) - 1, -1, -1):
        starts.append((sides[k][chosen][0], order[k][1]))
        chosen = links[k][chosen]
    return starts[::-1]


class _Faces:
    """The chart's fonts at supersampled sizes."""

    def __init__(self) -> None:
        """Open the face of each text role."""
        s = SUPERSAMPLE
        self.title = font(TITLE_PX * s)
        self.label = font(LABEL_PX * s)
        self.tick = font(TICK_PX * s)
        self.legend = font(LEGEND_PX * s)
        self.row = font(ROW_LABEL_PX * s)
        self.note = font(NOTE_PX * s)


def _one_line(what: str, value: str) -> None:
    """Reject a line break in a text drawn on one line."""
    if value and value.splitlines() != [value]:
        raise ValueError(
            f"{what} {value!r} has a line break: only a panel's y label takes several lines"
        )


def _check_range(name: str, value: tuple[float, float]) -> None:
    """Reject an empty, reversed or unbounded range."""
    if not (math.isfinite(value[0]) and math.isfinite(value[1]) and value[0] < value[1]):
        raise ValueError(f"{name} must be finite and increase, got {value}")


def _measure(
    probe: ImageDraw.ImageDraw, face: FontFace, value: str, room: float, what: str
) -> float:
    """The width of `value` in output pixels; raise when it is wider than `room`."""
    width = probe.textlength(value, font=face) / SUPERSAMPLE
    if width > room:
        raise ValueError(f"{what} {value!r} is {width:.0f} px wide, more than its {room:.0f} px")
    return width


def _wrap(probe: ImageDraw.ImageDraw, face: FontFace, value: str, room: float) -> list[str]:
    """`value` without its outer whitespace in lines of at most `room` output pixels.

    A line breaks after the last space that fits, else between characters.
    """

    def fits(line: str) -> bool:
        return probe.textlength(line.rstrip(), font=face) / SUPERSAMPLE <= room

    lines: list[str] = []
    rest = value.strip()
    while rest and not fits(rest):
        low, high = 0, len(rest)  # rest[:low] fits and rest[:high] does not
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if fits(rest[:middle]) else (low, middle)
        if low == 0:
            raise ValueError(f"{rest[0]!r} is wider than the {room:.0f} px of its line")
        cut = max((k + 1 for k in range(low) if rest[k] == " "), default=low)
        lines.append(rest[:cut].rstrip())
        rest = rest[cut:]
    return [*lines, rest.rstrip()] if rest else lines


def _fit_y(panel: Panel) -> tuple[float, float]:
    """The panel's y range, or its data's and horizontal rules' with a margin.

    A spread under `FLOAT_NOISE` times the values' size counts as constant: the test is relative,
    not one around zero. Anything outside its ranges raises.
    """
    x0, x1 = panel.x_range
    if any(rule.vertical and not x0 <= rule.at <= x1 for rule in panel.rules):
        raise ValueError(f"panel {panel.title!r} has a vertical rule outside its x_range")
    points = [
        np.stack(
            [np.asarray(series.x, dtype=np.float64), np.asarray(series.y, dtype=np.float64)], -1
        )
        for series in panel.series
    ]
    points = [p[np.isfinite(p).all(axis=1)] for p in points]
    if any(((p[:, 0] < x0) | (p[:, 0] > x1)).any() for p in points):
        raise ValueError(f"panel {panel.title!r} has points outside its x_range {panel.x_range}")
    levels = [rule.at for rule in panel.rules if not rule.vertical]
    if panel.y_range is not None:
        y0, y1 = panel.y_range
        if any(((p[:, 1] < y0) | (p[:, 1] > y1)).any() for p in points) or any(
            not y0 <= level <= y1 for level in levels
        ):
            raise ValueError(
                f"panel {panel.title!r} has points or rules outside its y_range {panel.y_range}"
            )
        return panel.y_range
    values = np.concatenate([p[:, 1] for p in points] + [np.asarray(levels, dtype=np.float64)])
    if not len(values):
        raise ValueError(f"panel {panel.title!r} has no finite y value and no y_range")
    low, high = float(values.min()), float(values.max())
    constant = high - low <= FLOAT_NOISE * max(abs(low), abs(high))
    pad = max(abs(low), 1.0) * MARGIN if constant else MARGIN * (high - low)
    fitted = (low - pad, high + pad)
    _check_range(f"panel {panel.title!r}'s fitted y range", fitted)
    return fitted


def _ticks(low: float, high: float, count: int = TICKS) -> list[tuple[float, str]]:
    """About `count` round values within `low..high`, each with its label.

    The values are 1, 2, 2.5 or 5 times a power of ten apart.

    Every label has the decimals of the step and a true minus sign. A step under 100 float spacings
    of the range's values raises, as the values would not land on the labels.
    """
    raw = (high - low) / count
    exponent = math.floor(math.log10(raw))
    power = 10.0**exponent
    m = next(m for m in (1.0, 2.0, 2.5, 5.0, 10.0) if power * m >= raw)
    step = power * m
    decimals = max(0, -exponent + (m == 2.5) - (m == 10.0))
    values = [
        k * step for k in range(math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9) + 1)
    ]
    if step < 100 * math.ulp(max(abs(low), abs(high))):
        raise ValueError(
            f"the range {low!r}..{high!r} is too narrow for float values to tell its ticks apart"
        )
    labels = [f"{value:.{decimals}f}".replace("-", "−") for value in values]
    return list(zip(values, labels, strict=True))


def _x_axis(
    probe: ImageDraw.ImageDraw,
    face: FontFace,
    x_range: tuple[float, float],
    count: int,
    inner: tuple[float, float],
    outer: tuple[float, float],
) -> tuple[list[tuple[float, str]], float, float]:
    """A plot's x ticks and its left and right edge.

    The edges are within `inner`, pulled in so the end labels stay within `outer`.

    The ticks are those of the largest count up to `count` whose labels keep 8 px apart, else the
    one tick nearest the middle.
    """

    def edges(ticks: list[tuple[float, str]]) -> tuple[float, float, float]:
        """The plot's left and right edge for `ticks`, and their widest label's half width."""
        half = [probe.textlength(label, font=face) / SUPERSAMPLE / 2 for _, label in ticks]
        return max(inner[0], outer[0] + half[0]), min(inner[1], outer[1] - half[-1]), max(half)

    for n in range(count, 1, -1):  # two or more ticks asked always give one in the range
        ticks = _ticks(*x_range, n)
        left, right, half = edges(ticks)
        if len(ticks) < 2:
            return ticks, left, right
        gap = (right - left) * (ticks[1][0] - ticks[0][0]) / (x_range[1] - x_range[0])
        if gap >= 2 * half + 8:
            return ticks, left, right
    middle = (x_range[0] + x_range[1]) / 2
    ticks = [min(_ticks(*x_range, 2), key=lambda tick: abs(tick[0] - middle))]
    left, right, _ = edges(ticks)
    return ticks, left, right


def _legend_layout(
    entries: Sequence[LegendEntry], columns: int, face: FontFace
) -> tuple[int, list[float]]:
    """The rows and column widths (output pixels) of a legend filled column by column.

    It takes as many of `columns` as fit.
    """
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    labels = [probe.textlength(entry.label, font=face) / SUPERSAMPLE for entry in entries]
    for count in range(min(columns, len(entries)), 0, -1):
        rows = math.ceil(len(entries) / count)
        widths = [
            KEY_PX + 8 + max(labels[start : start + rows]) + 24
            for start in range(0, len(entries), rows)
        ]
        if sum(widths) - 24 <= WIDTH - 2 * PAD:
            return rows, widths
    raise ValueError(
        f"legend label {entries[int(np.argmax(labels))].label!r} is wider than the chart"
    )


def _legend_height(entries: Sequence[LegendEntry], columns: int, face: FontFace) -> int:
    """The legend block's height in output pixels."""
    if not entries:
        return 0
    rows, _ = _legend_layout(entries, columns, face)
    return rows * (LEGEND_PX + 9) + 10


def _legend(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    faces: _Faces,
    entries: Sequence[LegendEntry],
    columns: int,
    top: float,
) -> None:
    """The legend centred at the top: a key and its label per entry, filled column by column."""
    if not entries:
        return
    s = SUPERSAMPLE
    step = LEGEND_PX + 9
    rows, widths = _legend_layout(entries, columns, faces.legend)
    lefts = np.cumsum([0.0] + widths[:-1]) + (WIDTH - (sum(widths) - 24)) / 2
    for index, entry in enumerate(entries):
        x = float(lefts[index // rows])
        y = (top + (index % rows) * step + step / 2) * s
        line = [(x * s, y), ((x + KEY_PX) * s, y)]
        if entry.halo is not None and entry.pen is not None:
            _stroke(image, draw, line, entry.halo)
        if entry.pen is not None:
            _stroke(image, draw, line, entry.pen)
        if entry.marker is not None:
            _mark(image, draw, ((x + KEY_PX / 2) * s, y), entry.marker, entry.halo)
        _write(draw, faces.legend, (x + KEY_PX + 8, y / s), entry.label, "#000000", "lm")


def _panel(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    faces: _Faces,
    panel: Panel,
    box: tuple[float, float, float, float],
    y_range: tuple[float, float],
    ticks: list[tuple[float, str]],
    x_ticks: list[tuple[float, str]],
) -> None:
    """One plot: ground, y grid and ticks, x ticks, rules and series clipped to the box."""
    s = SUPERSAMPLE
    (x0, x1), (y0, y1) = panel.x_range, y_range
    left, top, right, bottom = box

    def px(x: Sequence[float] | np.ndarray) -> np.ndarray:
        return left + (np.asarray(x, dtype=np.float64) - x0) / (x1 - x0) * (right - left)

    def py(y: Sequence[float] | np.ndarray) -> np.ndarray:
        return top + (y1 - np.asarray(y, dtype=np.float64)) / (y1 - y0) * (bottom - top)

    draw.rectangle(box, fill=rgb(style.AXES))
    for value, label in ticks:
        y = float(py([value])[0])
        draw.line([(left, y), (right, y)], fill=rgb(style.GRID), width=s)
        _write(draw, faces.tick, (left / s - 6, y / s), label, "#000000", "rm")
    for value, label in x_ticks:
        x = float(px([value])[0])
        draw.line([(x, bottom), (x, bottom + 5 * s)], fill=rgb(style.NOTES_EDGE), width=s)
        _write(draw, faces.tick, (x / s, bottom / s + 7), label, "#000000", "ma")
    crop = (round(left), round(top), round(right), round(bottom))
    plot = image.crop(crop)
    plot_draw = ImageDraw.Draw(plot)
    shift = np.array([round(left), round(top)], dtype=np.float64)
    for rule in panel.rules:
        if rule.vertical:
            x = float(px([rule.at])[0])
            line = [(x, top), (x, bottom)]
        else:
            y = float(py([rule.at])[0])
            line = [(left, y), (right, y)]
        _stroke(plot, plot_draw, [(a - shift[0], b - shift[1]) for a, b in line], rule.pen)
    for series in panel.series:
        points = np.stack([px(series.x), py(series.y)], axis=-1) - shift
        runs = _finite_runs(points)
        for pen in (series.halo, series.pen):
            if pen is None:
                continue
            for run in runs:
                _stroke(plot, plot_draw, [tuple(p) for p in run], pen)
        if series.marker is not None:
            for point in points[:: series.mark_every]:
                if np.isfinite(point).all():
                    _mark(
                        plot,
                        plot_draw,
                        (float(point[0]), float(point[1])),
                        series.marker,
                        series.halo,
                    )
    image.paste(plot, (round(left), round(top)))
    draw.rectangle(box, outline=rgb(style.NOTES_EDGE), width=s)


def _finite_runs(points: np.ndarray) -> list[np.ndarray]:
    """The stretches of two or more consecutive finite points: what a line broken at NaN draws.

    A point alone has no length to draw.
    """
    finite = np.isfinite(points).all(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], finite.astype(np.int8), [0]))))
    return [
        points[start:end]
        for start, end in zip(edges[::2], edges[1::2], strict=True)
        if end - start > 1
    ]


def _stroke(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[float, float]],
    pen: Pen,
) -> None:
    """A polyline in `pen`, its width in output pixels.

    A translucent one is blended once, so its own overlaps do not darken.
    """
    width = max(1, round(pen.width * SUPERSAMPLE))
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)

    def paint(target: ImageDraw.ImageDraw, fill: Colour, offset: np.ndarray) -> None:
        shifted = xy - offset
        if pen.dash is None:
            target.line(shifted.ravel().tolist(), fill=fill, width=width, joint="curve")
        else:
            dashed_line(target, shifted, fill, width, pen.dash, SUPERSAMPLE)

    _paint(image, draw, pen.color, pen.alpha, paint, xy, width)


def _mark(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    point: tuple[float, float],
    marker: Marker,
    halo: Pen | None,
) -> None:
    """A marker of `marker.size` output pixels at `point`, over a halo `halo.width` wider."""
    s = SUPERSAMPLE
    if halo is not None:
        radius = (marker.size + halo.width / 2) * s
        center = np.asarray(point, dtype=np.float64)

        def ring(target: ImageDraw.ImageDraw, fill: Colour, offset: np.ndarray) -> None:
            draw_marker(target, center - offset, radius, _symbol(marker), fill, None, s)

        _paint(image, draw, halo.color, halo.alpha, ring, center[None], math.ceil(2 * radius))
    draw_marker(
        draw,
        np.asarray(point),
        marker.size * s,
        _symbol(marker),
        rgb(marker.color),
        None if marker.edge is None else rgb(marker.edge),
        s,
        marker.edge_width,
    )


def _symbol(marker: Marker) -> str:
    """The marker's one symbol."""
    if not isinstance(marker.symbol, str):
        raise ValueError("a chart marker has one symbol")
    return marker.symbol


def _paint(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    color: str,
    alpha: float,
    paint: Callable[[ImageDraw.ImageDraw, Colour, np.ndarray], None],
    points: np.ndarray,
    reach: int,
) -> None:
    """Run `paint` opaque on `draw`, or at `alpha` through one mask around `points`.

    The mask reaches `reach` pixels beyond the points.
    """
    if alpha >= 1.0:
        paint(draw, rgb(color), np.zeros(2))
        return
    low = np.maximum(np.floor(points.min(axis=0)) - reach, 0).astype(int)
    high = np.minimum(np.ceil(points.max(axis=0)) + reach + 1, image.size).astype(int)
    if (high <= low).any():
        return
    mask = Image.new("L", (int(high[0] - low[0]), int(high[1] - low[1])), 0)
    paint(ImageDraw.Draw(mask), 255, low.astype(np.float64))
    level = round(255 * min(max(alpha, 0.0), 1.0))
    mask = mask.point(lambda value: value * level // 255)
    image.paste(rgb(color), (int(low[0]), int(low[1]), int(high[0]), int(high[1])), mask)


def _write(
    draw: ImageDraw.ImageDraw,
    face: FontFace,
    xy: tuple[float, float],
    value: str,
    color: str,
    anchor: str,
) -> None:
    """Text at the output-pixel point `xy`, nothing for an empty text."""
    if value:
        s = SUPERSAMPLE
        text(draw, (xy[0] * s, xy[1] * s), value, face, rgb(color), anchor)


def _vertical_label(
    image: Image.Image, face: FontFace, value: str, right: float, middle: float
) -> None:
    """Lines of `value` turned to read upwards.

    Their right edge is at `right` and they are centred on `middle`, both in supersampled pixels.
    """
    lines = value.splitlines()
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    _, ascent, _, descent = probe.textbbox((0, 0), "Ag", font=face)
    step = round((descent - ascent) * 1.4)
    width = max(round(probe.textlength(line, font=face)) for line in lines) + 4
    strip = Image.new("L", (width, step * len(lines)), 0)
    strip_draw = ImageDraw.Draw(strip)
    for index, line in enumerate(lines):
        text(strip_draw, (width / 2, index * step + step / 2), line, face, 255, "mm")
    turned = strip.rotate(90, expand=True)
    image.paste((0, 0, 0), (round(right - turned.width), round(middle - turned.height / 2)), turned)
