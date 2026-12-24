"""Charts of closed-loop results in the look of the rendered frames."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from e2e_devkit.evaluation.closed_loop.traces import RolloutTrace
from e2e_devkit.evaluation.evaluators.margin.evaluator import MARGIN_REFERENCE_KEY
from e2e_devkit.viz.render import style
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

__all__ = ["margin_chart", "rollout_chart"]

#: A margin chart draws a run more than this many metres above its line at the plot's right edge.
MARGIN_CHART_MAX_M = 5.0

#: A rollout chart puts a marker on every this many ticks of each line.
MARK_TICKS = 10


def rollout_chart(
    traces: dict[str, RolloutTrace], onsets: dict[str, list[int]], title: str
) -> Image.Image:
    """Line panels of each rollout's speed, road-border distance and deviation over its ticks.

    A rollout with an at-fault collision has a dark halo and a dashed vertical rule at each onset.
    A distance panel is left out when no rollout measured that distance (no road border in reach,
    or no recorded path near the ego).

    :raises ValueError: when there are more rollouts than `style.SERIES` has colours.
    """
    if len(traces) > len(style.SERIES):
        raise ValueError(f"a rollout chart tells at most {len(style.SERIES)} rollouts apart")
    halo = Pen("#000000", 7.0, alpha=0.3)
    colors = dict(zip(traces, style.SERIES, strict=False))
    collided = [label for label in traces if onsets[label]]
    ticks = max(len(trace.served) for trace in traces.values())
    x_range = (0.0, float(max(ticks - 1, 1)))

    def series(values: dict[str, np.ndarray]) -> list[Series]:
        """One line per rollout through `values` over its ticks."""
        return [
            Series(
                list(range(len(values[label]))),
                values[label].tolist(),
                Pen(colors[label], 2.0),
                Marker(3.5, colors[label]),
                MARK_TICKS,
                halo if label in collided else None,
            )
            for label in traces
        ]

    rules = [
        Rule(float(tick), Pen(colors[label], 1.0, dash="dash"), vertical=True)
        for label in collided
        for tick in onsets[label]
    ]
    right = f"collision: {', '.join(collided)}" if collided else "no collision"
    speeds = {label: trace.speeds.numpy() for label, trace in traces.items()}
    panels = [
        Panel(
            series(speeds),
            x_range,
            y_range=(0.0, max(1.0, *(float(np.nanmax(v)) * 1.05 for v in speeds.values()))),
            rules=rules,
            title="speed",
            title_right=right,
            title_right_color=style.NEIGHBOR_LINE if collided else style.MUTED_TEXT,
            y_label="m/s",
            x_label="tick",
        )
    ]
    distances: tuple[tuple[dict[str, np.ndarray], str, list[Rule]], ...] = (
        (
            {label: trace.border_m.numpy() for label, trace in traces.items()},
            "ego box to the road border",
            [Rule(0.0, Pen("#000000", 1.0), vertical=False)],
        ),
        (
            {label: trace.deviation_m.numpy() for label, trace in traces.items()},
            "distance to the recorded path",
            [],
        ),
    )
    panels += [
        Panel(
            series(values), x_range, rules=[*rules, *own], title=name, y_label="m", x_label="tick"
        )
        for values, name, own in distances
        if any(np.isfinite(line).any() for line in values.values())
    ]
    legend = [
        LegendEntry(label, Pen(colors[label], 2.0), Marker(3.5, colors[label])) for label in traces
    ]
    legend.append(LegendEntry("at-fault collision", Pen("#000000", 2.0), halo=halo))
    return render_line_panels(panels, len(panels), legend, len(legend), footnote=title)


def margin_chart(cases: list[dict[str, Any]], models: list[str]) -> Image.Image:
    """One row per margin case, one dot per model at its run's smallest distance above a line.

    The distance is the smallest ``distance_m - line_m`` of the run's ``road_users`` records
    (margin's diagnostics), in metres. A run the judge failed is a diamond with a dark halo, one
    without a verdict a square, and one farther than `MARGIN_CHART_MAX_M` a triangle at the right
    edge. A model with no run, or no road user that counted, is named in the row's note.

    :raises ValueError: when there are more models than `style.SERIES` has colours.
    """
    if len(models) > len(style.SERIES):
        raise ValueError(f"a margin chart tells at most {len(style.SERIES)} models apart")
    halo = Pen("#000000", 7.0, alpha=0.3)
    colors = dict(zip(models, style.SERIES, strict=False))

    def marker(color: str, symbol: str) -> Marker:
        """A dot of `color` and `symbol` with a white edge, so that touching dots stay apart."""
        return Marker(6.0, color, symbol, edge="#ffffff", edge_width=1.0)

    rows, lowest = [], 0.0
    for case in cases:
        dots, missing = [], []
        for index, model in enumerate(models):
            run = case["models"].get(model)
            if run is None:
                missing.append(f"{model}: no run")
                continue
            records = run["result"]["diagnostics"][MARGIN_REFERENCE_KEY]["road_users"]
            if not records:
                missing.append(f"{model}: no road user counted")
                continue
            above = min(record["distance_m"] - record["line_m"] for record in records)
            lowest = min(lowest, above)
            verdict = run["passed"]
            symbol = "circle" if verdict else "diamond" if verdict is False else "square"
            if above > MARGIN_CHART_MAX_M:
                above, symbol = MARGIN_CHART_MAX_M, "triangle-right"
            dots.append(
                Dot(
                    above,
                    (index - (len(models) - 1) / 2) * 0.8 / len(models),
                    marker(colors[model], symbol),
                    halo if verdict is False else None,
                )
            )
        level = f", {case['difficulty']}" if case["difficulty"] else ""
        rows.append(
            DotRow(f"{case['scene_id']} ({case['label']}{level})", dots, note="; ".join(missing))
        )
    line = Pen("#000000", 1.5, dash="dash")
    legend = [LegendEntry(model, marker=marker(colors[model], "circle")) for model in models]
    legend += [
        LegendEntry("judge failed", marker=marker(style.MUTED_TEXT, "diamond"), halo=halo),
        LegendEntry("no verdict", marker=marker(style.MUTED_TEXT, "square")),
        LegendEntry(
            f"over {MARGIN_CHART_MAX_M:g} m", marker=marker(style.MUTED_TEXT, "triangle-right")
        ),
        LegendEntry("the road user's line", pen=line),
    ]
    return render_dot_rows(
        rows,
        (lowest - 0.5, MARGIN_CHART_MAX_M + 0.25),
        [Rule(0.0, line, vertical=True, label="line")],
        "smallest distance above the line of a counted road user [m]",
        legend,
        min(len(legend), 4),
    )
