"""Debug output per scored drive: time-series graph, series JSON and bird's-eye video."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from t4scene import T4Scene

from e2e_devkit.common.artifact_io import write_json_atomic
from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.evaluation.contacts.road_users import scene_ego
from e2e_devkit.evaluation.evaluators.driving_quality.speed_limit import SpeedLimitEvaluator
from e2e_devkit.viz.render.chart import LegendEntry, Panel, Series, render_line_panels
from e2e_devkit.viz.render.style import Pen
from e2e_devkit.viz.render.video import VideoWriter
from e2e_devkit.viz.render.views import bev_image

from .base.evaluator import EvaluatorResult
from .recording import EvaluationCase

_DRIVE = Pen("#3987e5", 2.0)
_LIMIT = Pen("#d32f2f", 2.0, dash="dash")
_RECORDED = Pen("#9e9e9e", 2.0)
_BEV_HALF_M = 40.0


def _speed_limit(case: EvaluationCase, scene: T4Scene, result: EvaluatorResult) -> Image.Image:
    """Speed and limit, overspeed and score so far over time."""
    metrics, trace = result.metrics, result.diagnostics["speed_limit"]
    time_s = trace["time_s"]
    limit = [np.nan if value is None else value for value in trace["lane_limit_mps"]]
    speed = [Series(time_s, trace["speed_mps"], _DRIVE), Series(time_s, limit, _LIMIT)]
    legend = [LegendEntry("drive", _DRIVE), LegendEntry("speed limit", _LIMIT)]
    reference = case.reference_scene
    if reference is not None and reference.ego is not None:
        # The recorded drive on the executed drive's clock, only where it covers it.
        times = np.asarray(reference.timestamps_ns, dtype=np.int64)
        seconds = np.asarray(ns_to_s(times - scene.timestamps_ns[0]))
        inside = (seconds >= time_s[0]) & (seconds <= time_s[-1])
        speeds = scene_ego(reference, torch.device("cpu")).speeds.numpy()
        speed.insert(0, Series(seconds[inside].tolist(), speeds[inside].tolist(), _RECORDED))
        legend.append(LegendEntry("recorded drive", _RECORDED))
    x_range = (time_s[0], time_s[-1])
    title = (
        f"score {metrics['score']:.3f}, max overspeed {metrics['max_overspeed_mps']:.2f} m/s,"
        f" over for {metrics['overspeed_s']:.1f} s"
    )
    panels = [
        Panel(speed, x_range, title=title, y_label="speed [m/s]"),
        Panel(
            [Series(time_s, trace["overspeed_mps"], _DRIVE)],
            x_range,
            title="overspeed [m/s]",
        ),
        Panel(
            [Series(time_s, trace["score_so_far"], _DRIVE)],
            x_range,
            y_range=(-0.05, 1.05),
            title="score so far",
            x_label="time from the first row [s]",
        ),
    ]
    return render_line_panels(panels, 1, legend, 3)


_PICTURES: dict[type, Callable[[EvaluationCase, T4Scene, EvaluatorResult], Image.Image]] = {
    SpeedLimitEvaluator: _speed_limit
}


def _speed_limit_caption(time_s: float, row: int, result: EvaluatorResult) -> str:
    """One frame's numbers: the drive's score, time, speed, limit under the ego and overspeed."""
    trace = result.diagnostics["speed_limit"]
    limit = trace["lane_limit_mps"][row]
    posted = "none" if limit is None else f"{limit:.2f}"
    return (
        f"score {result.metrics['score']:.3f}, t = {time_s:.1f} s,"
        f" speed {trace['speed_mps'][row]:.2f} m/s, limit {posted},"
        f" over {trace['overspeed_mps'][row]:.2f}"
    )


_CAPTIONS: dict[type, Callable[[float, int, EvaluatorResult], str]] = {
    SpeedLimitEvaluator: _speed_limit_caption
}


def write_debug_video(
    directory: Path, case: EvaluationCase, name: str, evaluator: object, result: EvaluatorResult
) -> bool:
    """Write ``{directory}/{case}/{name}.mp4``, the bird's eye of every row in real time.

    False for an evaluator type that draws no video.
    """
    caption = _CAPTIONS.get(type(evaluator))
    if caption is None:
        return False
    scene = case.executed_scene
    if Path(case.case_id).name != case.case_id or scene is None:
        raise ValueError(f"cannot draw case {case.case_id!r}: it needs a file name and a drive")
    fps = 1.0 / scene_step_s(scene)
    with VideoWriter(directory / case.case_id / f"{name}.mp4", fps=fps) as video:
        for row, stamp in enumerate(scene.timestamps_ns):
            seconds = ns_to_s(int(stamp) - int(scene.timestamps_ns[0]))
            video.write(
                bev_image(
                    replace(scene, current_index=row),
                    view_half_m=_BEV_HALF_M,
                    title=caption(seconds, row, result),
                    north_up=True,
                )
            )
    return True


def write_debug_images(
    directory: Path, case: EvaluationCase, name: str, evaluator: object, result: EvaluatorResult
) -> bool:
    """Write ``{directory}/{case}/{name}.png`` and ``.json``; False if this type draws nothing."""
    draw = _PICTURES.get(type(evaluator))
    if draw is None:
        return False
    if Path(case.case_id).name != case.case_id or case.executed_scene is None:
        raise ValueError(f"cannot draw case {case.case_id!r}: it needs a file name and a drive")
    folder = directory / case.case_id
    folder.mkdir(parents=True, exist_ok=True)
    draw(case, case.executed_scene, result).save(folder / f"{name}.png")
    series = {"metrics": result.metrics, "diagnostics": result.diagnostics}
    write_json_atomic(folder / f"{name}.json", json.loads(json.dumps(series)), allow_nan=False)
    return True
