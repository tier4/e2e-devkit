"""The case PNG of a Scene open-loop result.

It shows the Scene around the anchor ego with the plan, the verdict and every evaluator's
metrics."""

from __future__ import annotations

import textwrap
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from t4scene import T4Scene
from t4scene.requirements import FIELD_MEMBERS

from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.runtime import construction
from e2e_devkit.viz.render.layers import render_png
from e2e_devkit.viz.render.scene import scene_payload

NOTE_WIDTH = 110

#: The Scene fields a case PNG reads.
DRAWN_FIELDS = frozenset({"ego", "annotations", "map", "route", "traffic_lights", "goal"})

#: Drawing processes per rank: more draw a run's cases faster, and each holds about 1-2 GB.
DRAWING_PROCESSES = 4


def metric_text(value: object) -> str:
    """A metric value written with four significant digits."""
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def result_notes(result: EvaluationResult) -> tuple[str, ...]:
    """One wrapped block per evaluator, `name passed=...: metric=value, ...`, then each error."""
    lines = []
    for name, scored in result.evaluators.items():
        metrics = ", ".join(f"{key}={metric_text(value)}" for key, value in scored.metrics.items())
        lines += textwrap.wrap(
            f"{name} passed={scored.passed}: {metrics}", NOTE_WIDTH, subsequent_indent="    "
        )
    for key, error in result.errors.items():
        lines += textwrap.wrap(f"{key} error: {error}", NOTE_WIDTH, subsequent_indent="    ")
    return tuple(lines)


def case_text(result: EvaluationResult) -> tuple[str, tuple[str, ...]]:
    """The title and notes (`result_notes`) a case PNG writes for `result`."""
    return f"{result.case_id}  passed={result.passed}", result_notes(result)


def drawn_fields(scene: T4Scene) -> frozenset[str]:
    """The fields of ``DRAWN_FIELDS`` that ``scene`` holds.

    A Source read of only these gives a Scene whose case PNG is the same.
    """
    return frozenset(
        name for name in DRAWN_FIELDS if getattr(scene, FIELD_MEMBERS[name]) is not None
    )


def render_case(
    scene: T4Scene,
    poses: ArrayLike,
    title: str,
    notes: tuple[str, ...],
    path: str | Path,
) -> None:
    """Write the case PNG at ``path``: the Scene around its anchor ego, the plan ``poses`` `(T, 3)`.

    ``title`` and ``notes`` are the text on the picture.
    """
    payload = scene_payload(scene, np.asarray(poses, dtype=np.float64), title=title, notes=notes)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    render_png(payload, path)


_source: Any = None


def open_drawing_source(spec: dict[str, Any]) -> None:
    """Initializer of a drawing process: open its own Source from the job's source ``spec``.

    ``draw_case`` reads from it.
    """
    global _source
    _source = construction.factory(spec)


def drawing_processes(source: dict[str, Any]) -> ProcessPoolExecutor:
    """The ``DRAWING_PROCESSES`` drawing processes of a rank, each with its own Source.

    Each Source is built from the job's ``source`` factory spec. The processes are spawned, so they
    never inherit the rank's CUDA context; they start on the first drawing.
    """
    return ProcessPoolExecutor(
        DRAWING_PROCESSES,
        mp_context=get_context("spawn"),
        initializer=open_drawing_source,
        initargs=(source,),
    )


def draw_case(
    index: int,
    fields: Iterable[str],
    poses: ArrayLike,
    title: str,
    notes: tuple[str, ...],
    path: str | Path,
) -> None:
    """In a drawing process: read the case at Source ``index`` and write its PNG (``render_case``).

    The read takes ``fields`` (``drawn_fields`` of the case's Scene).
    """
    if _source is None:
        raise RuntimeError("draw_case runs in a process started with open_drawing_source")
    render_case(_source.get_scene(index, fields=fields), poses, title, notes, path)
