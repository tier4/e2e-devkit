"""Charts draw what their data says.

Breaks at NaN, one blend per translucent pen, clipped lines, one x scale, room for
long text, and a loud error for what they cannot draw.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from e2e_devkit.viz.render import canvas, chart, style
from e2e_devkit.viz.render.chart import (
    Dot,
    DotRow,
    LegendEntry,
    Panel,
    Rule,
    Series,
    render_dot_rows,
    render_line_panels,
)
from e2e_devkit.viz.render.style import Marker, Pen

RED, GREEN, BLUE = "#ff0000", "#00ff00", "#0000ff"
SERIES = [Series([0.0, 1.0], [0.0, 1.0], Pen(RED, 1.0))]


@pytest.fixture(autouse=True)
def _fresh_faces():
    canvas.font.cache_clear()
    yield
    canvas.font.cache_clear()


def _mask(image: Image.Image, color: str, tolerance: int = 40) -> np.ndarray:
    """The pixels of `image` within `tolerance` of `color` in every channel."""
    target = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    return np.abs(np.asarray(image.convert("RGB"), dtype=int) - target).max(axis=-1) < tolerance


def _runs(indices: np.ndarray) -> list[tuple[int, int]]:
    """The first and last index of each stretch of consecutive values."""
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.concatenate(([indices[0]], indices[breaks + 1]))
    ends = np.concatenate((indices[breaks], [indices[-1]]))
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _line(
    y: list[float],
    halo: Pen | None = None,
    x: list[float] | None = None,
    pen: Pen | None = None,
) -> Image.Image:
    xs = x if x is not None else list(range(len(y)))
    series = Series(xs, y, pen if pen is not None else Pen(RED, 2.0), halo=halo)
    panel = Panel([series], (min(xs), max(xs)), (0.0, 2.0))
    return render_line_panels([panel], 1, [], 1)


def _panels(*panels: Panel, footnote: str = "", legend: list[LegendEntry] = ()) -> Image.Image:
    return render_line_panels(list(panels), 2, list(legend), 2, footnote)


def _dots(
    rows: list[DotRow], rules: list[Rule] = (), legend: list[LegendEntry] = ()
) -> Image.Image:
    return render_dot_rows(rows, (-1.0, 2.0), Pen(GREEN, 6.0), list(rules), "x", list(legend), 3)


def test_a_line_breaks_at_nan_and_runs_on_after_it():
    whole = np.flatnonzero(_mask(_line([1.0, 1.0, 1.0, 1.0, 1.0]), RED).any(axis=0))
    broken = np.flatnonzero(_mask(_line([1.0, 1.0, math.nan, 1.0, 1.0]), RED).any(axis=0))
    assert len(_runs(whole)) == 1
    (_, left_end), (right_start, _) = _runs(broken)
    assert right_start - left_end > 0.4 * (whole[-1] - whole[0])  # x 1..3 of 0..4 is empty


def test_a_point_alone_between_breaks_draws_no_line():
    rgb = np.asarray(_line([math.nan, 1.0, math.nan], pen=Pen(RED, 9.0)).convert("RGB"), dtype=int)
    assert not (rgb[..., 0] - rgb[..., 1] > 30).any()


def test_a_dashed_line_is_dashed_where_the_solid_one_is():
    solid = _mask(_line([1.0, 1.0]), RED)
    dashed = _mask(_line([1.0, 1.0], pen=Pen(RED, 2.0, dash="dash")), RED)
    assert set(np.flatnonzero(dashed.any(axis=1))) <= set(np.flatnonzero(solid.any(axis=1)))
    columns = np.flatnonzero(dashed.any(axis=0))
    span = np.flatnonzero(solid.any(axis=0))
    assert len(_runs(columns)) > 10 and abs(columns[0] - span[0]) <= 2


def test_a_translucent_halo_does_not_darken_where_its_line_doubles_back():
    picture = _line([1.0, 1.0, 1.0], Pen("#000000", 10.0, 0.5), x=[0.0, 4.0, 2.0])
    image = np.asarray(picture.convert("RGB"), dtype=int)
    rows, columns = np.nonzero(_mask(picture, RED))
    row = rows.min() - 2  # inside the halo, just above the line
    left, right = columns.min(), columns.max()
    once = image[row, left + (right - left) // 4]  # x 1: drawn once
    twice = image[row, left + 3 * (right - left) // 4]  # x 3: out and back
    assert (once == twice).all()
    assert (once < 200).all()  # the halo is there, half dark


def test_a_thick_line_on_the_edge_of_its_range_stays_in_its_plot():
    picture = _line([2.0, 2.0, 0.0], pen=Pen(RED, 12.0))
    rows, columns = np.nonzero(_mask(picture, RED))
    ground_rows, ground_columns = np.nonzero(_mask(picture, style.AXES, 3))
    assert rows.min() >= ground_rows.min() and rows.max() <= ground_rows.max()
    assert columns.min() >= ground_columns.min() and columns.max() <= ground_columns.max()


def test_dots_bars_and_rules_share_one_x_scale():
    rows = [DotRow("a", [Dot(0.5, 0.0, Marker(5.0, RED))]), DotRow("b", [], bar=0.5)]
    image = _dots(rows, [Rule(0.5, Pen(BLUE, 1.0), vertical=True)])
    centre = {
        color: np.flatnonzero(_mask(image, color).any(axis=0)).mean()
        for color in (RED, GREEN, BLUE)
    }
    assert abs(centre[RED] - centre[BLUE]) <= 1.0
    assert abs(centre[GREEN] - centre[BLUE]) <= 1.0


def test_a_long_note_wraps_beside_the_plot_and_its_row_grows_to_hold_it():
    def dots(note: str) -> Image.Image:
        return _dots([DotRow("a", [], note=note), DotRow("b", [Dot(0.5, 0.0, Marker(5.0, RED))])])

    short, long = dots("word"), dots("word " * 60)
    ground_rows, ground_columns = np.nonzero(_mask(long, style.AXES, 3))
    assert ground_columns.max() - ground_columns.min() >= chart.MIN_PLOT_PX
    beside = _mask(long, style.MUTED_TEXT)[
        ground_rows.min() : ground_rows.max(), ground_columns.max() + 4 :
    ]
    note_rows = np.flatnonzero(beside.any(axis=1)) + ground_rows.min()
    assert len(_runs(note_rows)) > chart.ROW_PX // chart.NOTE_LINE_PX  # more lines than a row holds
    assert note_rows.max() < np.flatnonzero(_mask(long, RED).any(axis=1)).min()  # all in row a
    assert long.height > short.height


def test_an_x_label_wider_than_the_plot_stays_inside_the_chart():
    width = canvas.font(chart.LABEL_PX).getlength("W")
    label = "W" * int((chart.WIDTH - 2 * chart.PAD - 20) / width)
    rows = [DotRow("a", [], note="word " * 60)]  # the note moves the plot to the left
    image = render_dot_rows(rows, (-1.0, 2.0), Pen(GREEN, 6.0), [], label, [], 3)
    band = _mask(image, "#000000")[image.height - chart.PAD - chart.LABEL_PX - 10 :]
    columns = np.flatnonzero(band.any(axis=0))
    assert columns.min() >= chart.PAD - 2 and columns.max() <= chart.WIDTH - chart.PAD + 2
    assert columns.max() - columns.min() >= 0.95 * len(label) * width


def test_long_legend_labels_take_fewer_columns_and_long_titles_a_second_line():
    def dots(labels: list[str]) -> Image.Image:
        return _dots(
            [DotRow("a", [])], legend=[LegendEntry(label, Pen(RED, 2.0)) for label in labels]
        )

    short, long = dots(["a", "b", "c"]), dots(["a" * 70, "b" * 70, "c" * 70])
    assert long.height > short.height
    assert _mask(long.crop((long.width - 4, 0, long.width, 60)), style.BACKGROUND, 3).all()

    def panel(title: str) -> Image.Image:
        series = [Series([0.0, 1.0], [0.0, 1.0], Pen(RED, 2.0))]
        return render_line_panels(
            [Panel(series, (0.0, 1.0), title=title, title_right="W" * 25)], 2, [], 1
        )

    assert panel("W" * 25).height > panel("W").height


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: LegendEntry("nothing"), "neither a pen nor a marker"),
        (lambda: Rule(1.0, Pen(RED, 1.0), vertical=False, label="1 m"), "cannot carry a label"),
        (lambda: Rule(math.inf, Pen(RED, 1.0), vertical=True), "not finite"),
        (lambda: Series([0.0, 1.0], [0.0], Pen(RED, 1.0)), "2 x values and 1 y values"),
        (lambda: Dot(0.0, 0.6, Marker(3.0, RED)), "leaves its row"),
        (lambda: Dot(0.0, math.nan, Marker(3.0, RED)), "leaves its row"),
        (lambda: Dot(math.nan, 0.0, Marker(3.0, RED)), "not finite"),
        (lambda: DotRow("a", [], bar=math.inf), "has its bar at inf"),
        (lambda: Panel([], (1.0, 1.0)), "x_range must be finite and increase"),
        (lambda: Panel([], (0.0, math.inf)), "x_range must be finite and increase"),
        (
            lambda: render_line_panels(
                [Panel([Series([0.0], [math.nan], Pen(RED, 1.0))], (0.0, 1.0))], 1, [], 1
            ),
            "no finite y value",
        ),
        (
            lambda: render_line_panels(
                [Panel(SERIES, (0.0, 1.0), rules=[Rule(0.5, Pen(RED, 1.0), True, "0.5")])], 1, [], 1
            ),
            "carry no label",
        ),
        (lambda: render_line_panels([Panel(SERIES, (0.0, 1.0))], 12, [], 1), "for its plot"),
        (
            lambda: render_line_panels([Panel(SERIES, (0.0, 1.0), title_right="W" * 80)], 2, [], 1),
            "right title 'WWW",
        ),
        (lambda: _panels(Panel(SERIES, (0.0, 1.0), (0.0, 0.5))), "outside its y_range"),
        (
            lambda: _panels(Panel(SERIES, (0.0, 1.0), (0.0, 1.0), [Rule(5.0, Pen(RED), False)])),
            "outside its y_range",
        ),
        (
            lambda: _panels(Panel(SERIES, (0.0, 1.0), rules=[Rule(2.0, Pen(RED), True)])),
            "vertical rule outside",
        ),
        (
            lambda: _panels(Panel([Series([0.0, 2.0], [0.0, 1.0], Pen(RED))], (0.0, 1.0))),
            "outside its x_range",
        ),
        (
            lambda: _panels(
                Panel(
                    [Series([0.0, 1.0], [100.0, 100.0], Pen(RED))],
                    (0.0, 1.0),
                    (100.0, 100.0 + 1e-12),
                )
            ),
            "too narrow",
        ),
        (
            lambda: render_line_panels([Panel(SERIES, (0.0, 1.0))] * 10, 10, [], 1),
            "leaves .* px for its plot, less than 200",
        ),
        (
            lambda: render_dot_rows([DotRow("W" * 100, [])], (5.5, 9.5), Pen(RED), [], "x", [], 1),
            "the row labels leave .* px for the plot, less than 200",
        ),
        (
            lambda: _dots([DotRow("a", [])], [Rule(0.5, Pen(RED), True, "rule label " * 40)]),
            "px wide, more than the .* px beside its rule",
        ),
        (
            lambda: _dots([DotRow("a", [])], [Rule(0.5, Pen(RED), True, label) for label in "abc"]),
            "rule labels 'b' and 'c' overlap",
        ),
        (lambda: Panel(SERIES, (0.0, 1.0), title="a\nb"), "title .* has a line break"),
        (lambda: Panel(SERIES, (0.0, 1.0), title_right="a\nb"), "right title"),
        (lambda: Panel(SERIES, (0.0, 1.0), x_label="a\rb"), "x label"),
        (lambda: LegendEntry("a\nb", Pen(RED)), "legend label"),
        (lambda: Rule(0.0, Pen(RED), True, "a\nb"), "rule label"),
        (lambda: DotRow("a\nb", []), "row label"),
        (lambda: DotRow("a", [], note="a\nb"), "note"),
        (lambda: _panels(Panel(SERIES, (0.0, 1.0)), footnote="a\nb"), "footnote"),
        (
            lambda: render_dot_rows([DotRow("a", [])], (0.0, 1.0), Pen(RED), [], "a\nb", [], 1),
            "x label",
        ),
        (lambda: render_line_panels([Panel(SERIES, (0.0, 1.0))], 1, [], 1, "w" * 400), "footnote"),
        (
            lambda: render_dot_rows([DotRow("a", [])], (0.0, 1.0), Pen(RED), [], "w" * 400, [], 1),
            "x label",
        ),
        (lambda: _dots([DotRow("a", [Dot(2.5, 0.0, Marker(3.0, RED))])]), "outside x_range"),
        (lambda: _dots([DotRow("a", [], bar=-1.5)]), "outside x_range"),
        (lambda: _dots([DotRow("a", [])], [Rule(0.5, Pen(RED, 1.0), False)]), "rules are vertical"),
        (
            lambda: _dots([DotRow("a", [])], legend=[LegendEntry("w" * 400, Pen(RED, 2.0))]),
            "wider than the chart",
        ),
        (
            lambda: _dots([DotRow("a", [Dot(0.5, 0.0, Marker(3.0, RED, ("circle", "star")))])]),
            "one symbol",
        ),
    ],
)
def test_charts_refuse_what_they_cannot_draw(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_a_title_wider_than_its_plot_wraps_above_it():
    one, wrapped = (
        _panels(Panel(SERIES, (0.0, 1.0), title="word")),
        _panels(Panel(SERIES, (0.0, 1.0), title="word " * 40)),
    )
    assert wrapped.height - one.height >= 2 * (chart.TITLE_PX + 4)  # three lines or more
    cell = (chart.WIDTH - 3 * chart.PAD) / 2
    assert not _mask(wrapped, "#000000")[:, round(chart.PAD + cell) :].any()  # within its cell


def test_a_fitted_panel_takes_in_its_rules():
    image = _panels(Panel(SERIES, (0.0, 1.0), rules=[Rule(3.0, Pen(BLUE, 2.0), False)]))
    assert _mask(image, BLUE).any()


def test_a_tiny_range_still_gets_its_grid():
    image = _panels(Panel([Series([0.0, 1.0], [1e-14, 2e-14], Pen(RED))], (0.0, 1.0)))
    ground = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=0))
    grid = _mask(image, style.GRID, 3)[:, ground.min() : ground.max()]
    lines = np.flatnonzero(grid.sum(axis=1) > 0.8 * (ground.max() - ground.min()))
    assert len(_runs(lines)) >= 2


def test_a_rule_label_without_room_on_the_right_goes_left_of_its_rule():
    image = _dots([DotRow("a", [])], [Rule(1.9, Pen(BLUE, 2.0), True, "1 m away")])
    rule = np.flatnonzero(_mask(image, BLUE).any(axis=0))
    top = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=1)).min()
    label = np.flatnonzero(_mask(image, "#000000")[top - 20 : top - 1].any(axis=0))
    assert len(label) and label.max() < rule.min()


def test_markers_sit_on_every_mark_every_th_point():
    for every, count in ((1, 7), (3, 3)):
        series = Series(list(range(7)), [1.0] * 7, Pen(RED, 1.0), Marker(5.0, BLUE), every)
        image = _panels(Panel([series], (-0.5, 6.5), (0.0, 2.0)))
        assert len(_runs(np.flatnonzero(_mask(image, BLUE).any(axis=0)))) == count


def test_a_dot_halo_reaches_half_its_width_beyond_the_dot():
    image = _dots([DotRow("a", [Dot(0.5, 0.0, Marker(5.0, RED), Pen("#000000", 10.0))])])
    ground_rows, ground_columns = np.nonzero(_mask(image, style.AXES, 3))
    plot = _mask(image, "#000000")[
        ground_rows.min() : ground_rows.max(), ground_columns.min() : ground_columns.max()
    ]
    ring = np.flatnonzero(plot.any(axis=0))
    assert 18 <= ring.max() - ring.min() + 1 <= 22  # 2 * (5 + 10 / 2)


def test_line_panels_label_their_x_ticks():
    image = _panels(Panel(SERIES, (0.0, 1.0)))
    bottom = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=1)).max()
    assert _mask(image, "#000000")[bottom + 2 :].any()


@pytest.mark.parametrize(
    ("with_it", "without", "colour"),
    [
        (
            lambda: _panels(Panel(SERIES, (0.0, 1.0), y_label="WWWW")),
            lambda: _panels(Panel(SERIES, (0.0, 1.0))),
            "#000000",
        ),
        (
            lambda: _panels(Panel(SERIES, (0.0, 1.0)), footnote="WWWW"),
            lambda: _panels(Panel(SERIES, (0.0, 1.0))),
            style.MUTED_TEXT,
        ),
        (
            lambda: _panels(Panel(SERIES, (0.0, 1.0), title_right="WWWW", title_right_color=GREEN)),
            lambda: _panels(Panel(SERIES, (0.0, 1.0))),
            GREEN,
        ),
        (
            lambda: _panels(
                Panel(SERIES, (0.0, 1.0)), legend=[LegendEntry("k", marker=Marker(6.0, BLUE))]
            ),
            lambda: _panels(Panel(SERIES, (0.0, 1.0)), legend=[LegendEntry("k", Pen(RED))]),
            BLUE,
        ),
        (
            lambda: _dots([DotRow("a", [])], [Rule(0.5, Pen(BLUE), True, "WWWW")]),
            lambda: _dots([DotRow("a", [])], [Rule(0.5, Pen(BLUE), True)]),
            "#000000",
        ),
    ],
)
def test_each_text_and_key_is_drawn(with_it, without, colour):
    assert _mask(with_it(), colour, 20).sum() > _mask(without(), colour, 20).sum() + 20


@pytest.mark.parametrize(
    ("low", "high", "labels"),
    [
        (-1.0, 2.0, ["−1.0", "−0.5", "0.0", "0.5", "1.0", "1.5", "2.0"]),
        (0.0, 1.5, ["0.00", "0.25", "0.50", "0.75", "1.00", "1.25", "1.50"]),
        (0.0, 5.7, ["0", "1", "2", "3", "4", "5"]),
        (0.0, 6000.0, ["0", "1000", "2000", "3000", "4000", "5000", "6000"]),
        (
            12345.0,
            12346.5,
            ["12345.00", "12345.25", "12345.50", "12345.75", "12346.00", "12346.25", "12346.50"],
        ),
        (1.7e9, 1.7e9 + 60, [f"{1_700_000_000 + 10 * k}" for k in range(7)]),
    ],
)
def test_tick_labels_carry_the_decimals_of_their_step(low, high, labels):
    ticks = chart._ticks(low, high)
    assert [label for _, label in ticks] == labels
    assert [value for value, _ in ticks] == pytest.approx(
        [float(v.replace("−", "-")) for v in labels]
    )


def test_float_noise_in_the_data_draws_as_a_flat_line():
    image = _panels(Panel([Series([0.0, 1.0], [100.0, 100.0 + 1e-12], Pen(RED, 3.0))], (0.0, 1.0)))
    rows = np.flatnonzero(_mask(image, RED).any(axis=1))
    assert rows.max() - rows.min() <= 3


def test_rules_on_the_edges_of_the_ranges_are_drawn():
    rules = [Rule(at, Pen(BLUE, 6.0), vertical) for at in (0.0, 1.0) for vertical in (False, True)]
    assert _mask(_panels(Panel(SERIES, (0.0, 1.0), (0.0, 1.0), rules)), BLUE).any()


def test_end_tick_labels_and_wide_x_labels_stay_in_their_cells():
    big = (1.7e9, 1.7e9 + 60)
    series = [Series(list(big), [0.0, 1.0], Pen(RED))]
    label = "W" * 46
    image = _panels(*(Panel(series, big, y_label="a\nb", x_label=label) for _ in range(2)))
    cell = (chart.WIDTH - 3 * chart.PAD) / 2
    ink = _mask(image, "#000000")
    assert not ink[
        :, round(chart.PAD + cell) + 1 : round(2 * chart.PAD + cell) - 1
    ].any()  # the gap
    assert not ink[:, : chart.PAD - 1].any() and not ink[:, chart.WIDTH - chart.PAD + 1 :].any()
    bigger = (1.7e12, 1.7e12 + 60)  # first tick label wider than the y tick labels' room
    image = _panels(Panel([Series(list(bigger), [0.0, 1.0], Pen(RED))], bigger))
    assert not _mask(image, "#000000")[:, : chart.PAD - 1].any()
    dots = render_dot_rows([DotRow("a", [])], big, Pen(GREEN), [], "x", [], 1)
    ink = _mask(dots, "#000000")
    assert not ink[:, : chart.PAD - 1].any() and not ink[:, chart.WIDTH - chart.PAD + 1 :].any()


def test_a_row_s_title_band_holds_the_longest_title_of_the_row():
    def row(*titles: str) -> Image.Image:
        return _panels(*(Panel(SERIES, (0.0, 1.0), title=title) for title in titles))

    assert row("a", "word " * 40).height == row("word " * 40, "a").height > row("a", "a").height


def test_a_rule_label_at_the_left_end_goes_right_of_its_rule():
    image = _dots([DotRow("a", [])], [Rule(-0.95, Pen(BLUE, 2.0), True, "1 m away from it")])
    rule = np.flatnonzero(_mask(image, BLUE).any(axis=0))
    top = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=1)).min()
    label = np.flatnonzero(_mask(image, "#000000")[top - 20 : top - 1].any(axis=0))
    assert len(label) and label.min() > rule.max()


def _width(face: canvas.FontFace, value: str) -> float:
    return face.getlength(value) / canvas.SUPERSAMPLE


@pytest.mark.parametrize(
    ("value", "fit", "lines"),
    [
        ("aa bb cc", "aa bb cc", ["aa bb cc"]),
        ("aaaa bbbb cccc", "aaaa bbbb c", ["aaaa bbbb", "cccc"]),
        ("aaaa  bbbb", "aaaa  b", ["aaaa", "bbbb"]),
        ("x" * 50, "x" * 20, ["x" * 20, "x" * 20, "x" * 10]),
        ("", "x", []),
        ("   ", "x", []),
        (" xx", "xx", ["xx"]),
        ("\u3000xx\t", "xx", ["xx"]),
    ],
)
def test_wrap_breaks_after_the_last_space_that_fits_else_between_characters(value, fit, lines):
    face = canvas.font(chart.NOTE_PX * canvas.SUPERSAMPLE)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    assert chart._wrap(probe, face, value, _width(face, fit) + 0.1) == lines


def test_wrap_refuses_a_line_narrower_than_one_character():
    face = canvas.font(chart.NOTE_PX * canvas.SUPERSAMPLE)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    with pytest.raises(ValueError, match="wider than the 1 px of its line"):
        chart._wrap(probe, face, "ab", 1.0)


def test_a_right_title_without_a_title_stays_on_the_first_line():
    plain = _panels(Panel(SERIES, (0.0, 1.0)))
    columns = np.flatnonzero(_mask(plain, style.AXES, 3).any(axis=0))
    plot = columns.max() - columns.min() + 1  # inside its frame
    face = canvas.font(chart.TITLE_PX * canvas.SUPERSAMPLE)
    right = "i" * int(plot // _width(face, "i"))  # within one "i" of the plot's width
    assert _panels(Panel(SERIES, (0.0, 1.0), title_right=right)).height == plain.height


def test_x_ticks_thin_out_until_their_labels_keep_apart():
    face = canvas.font(chart.TICK_PX * canvas.SUPERSAMPLE)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    ticks, left, right = chart._x_axis(
        probe, face, (1.7e9, 1.7e9 + 60), 6, (0.0, 300.0), (0.0, 300.0)
    )
    widest = max(_width(face, label) for _, label in ticks)
    gap = (right - left) * (ticks[1][0] - ticks[0][0]) / 60
    assert len(ticks) < len(chart._ticks(1.7e9, 1.7e9 + 60, 6)) and gap >= widest + 8
    image = render_line_panels(
        [Panel([Series([1.7e9, 1.7e9 + 60], [0.0, 1.0], Pen(RED))], (1.7e9, 1.7e9 + 60))] * 3,
        3,
        [],
        1,
    )
    bottom = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=1)).max()
    band = _mask(image, "#000000")[bottom + 4 : bottom + 4 + chart.TICK_PX + 4]
    columns = np.flatnonzero(band.any(axis=0))
    groups = [list(group) for group in np.split(columns, np.flatnonzero(np.diff(columns) > 5) + 1)]
    widest = canvas.font(chart.TICK_PX).getlength("1700000060")
    assert len(groups) >= 6  # at least two labels in each of the three panels
    assert all(group[-1] - group[0] + 1 <= widest + 2 for group in groups)  # none run into another


def test_when_even_two_x_ticks_touch_the_one_nearest_the_middle_is_drawn():
    face = canvas.font(chart.TICK_PX * canvas.SUPERSAMPLE)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    x_range = (1.7e13 + 5.5, 1.7e13 + 9.5)  # one step of 5 misses it; steps of 2 give 6 and 8
    ticks, left, right = chart._x_axis(probe, face, x_range, 6, (0.0, 340.0), (0.0, 340.0))
    assert [label for _, label in ticks] == ["17000000000008"] and right - left >= chart.MIN_PLOT_PX
    narrow = (1.7e12 + 5.5, 1.7e12 + 9.5)  # four columns: steps of 2 touch there too
    panel = Panel([Series(list(narrow), [0.0, 1.0], Pen(RED))], narrow)
    assert render_line_panels([panel] * 4, 4, [], 1).width == chart.WIDTH


def test_dot_marks_are_clipped_to_the_plot():
    big = Marker(14.0, RED)
    image = _dots([DotRow("a", [Dot(-1.0, -0.5, big), Dot(2.0, 0.5, big)])])
    rows, columns = np.nonzero(_mask(image, style.AXES, 3))
    red_rows, red_columns = np.nonzero(_mask(image, RED))
    assert red_columns.min() >= columns.min() - 1 and red_columns.max() <= columns.max() + 1
    assert red_rows.min() >= rows.min() - 1 and red_rows.max() <= rows.max() + 1


def test_a_rule_label_moves_left_when_the_next_one_needs_its_room():
    rules = [
        Rule(0.5, Pen(BLUE, 2.0), True, "threshold 1.0 m"),
        Rule(0.55, Pen(GREEN, 2.0), True, "1.1 m"),
    ]
    image = _dots([DotRow("a", [])], rules)
    plot = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=0))
    blue = np.flatnonzero(_mask(image, BLUE).any(axis=0)).mean()
    green = np.flatnonzero(_mask(image, GREEN).any(axis=0)).mean()
    top = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=1)).min()
    ink = np.flatnonzero(_mask(image, "#000000")[top - chart.TICK_PX - 6 : top - 2].any(axis=0))
    assert plot.min() < blue < green < plot.max()
    assert (
        ink.min() < blue - 20 and ink.max() > green + 20
    )  # one label left of the first rule, one right of the second
    assert not ((ink > blue + 2) & (ink < green - 2)).any()  # nothing between the rules


def test_a_rule_label_goes_right_of_its_rule_when_it_fits_there():
    image = _dots([DotRow("a", [])], [Rule(0.5, Pen(BLUE, 2.0), True, "1 m")])
    blue = np.flatnonzero(_mask(image, BLUE).any(axis=0)).mean()
    top = np.flatnonzero(_mask(image, style.AXES, 3).any(axis=1)).min()
    ink = np.flatnonzero(_mask(image, "#000000")[top - chart.TICK_PX - 6 : top - 2].any(axis=0))
    assert len(ink) and ink.min() > blue


def test_rule_labels_take_the_sides_that_keep_them_clear():
    width = {"a": 50.0, "b": 50.0, "c": 50.0, "wide": 200.0}.__getitem__
    assert chart._rule_labels([(300, "c"), (200, "a"), (260, "b")], width) == [
        (147, "a"),
        (207, "b"),
        (303, "c"),
    ]
    assert chart._rule_labels([(200, "a"), (400, "b")], width) == [(203, "a"), (403, "b")]
    assert chart._rule_labels([], width) == []
    with pytest.raises(ValueError, match="rule labels 'b' and 'c' overlap"):
        chart._rule_labels([(200, "a"), (200, "b"), (200, "c")], width)
