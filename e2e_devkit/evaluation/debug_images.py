"""Debug output per scored drive: time-series graph, series JSON and bird's-eye video."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from t4scene import T4Scene

from e2e_devkit.common.artifact_io import write_json_atomic
from e2e_devkit.common.timestamps import ns_to_s, s_to_ns
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.contacts.road_users import scene_ego, scene_road_users
from e2e_devkit.evaluation.evaluators.driving_quality.drac import DracEvaluator
from e2e_devkit.evaluation.evaluators.driving_quality.speed_limit import SpeedLimitEvaluator
from e2e_devkit.evaluation.evaluators.driving_quality.sudden_speed_change import (
    SuddenAccelerationEvaluator,
    SuddenBrakingEvaluator,
)
from e2e_devkit.evaluation.evaluators.driving_quality.time_to_collision import (
    TimeToCollisionEvaluator,
)
from e2e_devkit.evaluation.evaluators.driving_quality.unnecessary_stop import (
    REASONS,
    UnnecessaryStopEvaluator,
)
from e2e_devkit.evaluation.evaluators.driving_quality.weaving import WeavingEvaluator
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M
from e2e_devkit.viz.render.chart import LegendEntry, Panel, Series, render_line_panels
from e2e_devkit.viz.render.style import Pen
from e2e_devkit.viz.render.video import VideoWriter
from e2e_devkit.viz.render.views import bev_image

from .base.evaluator import EvaluatorResult
from .recording import EvaluationCase

_DRIVE = Pen("#3987e5", 2.0)
_LIMIT = Pen("#d32f2f", 2.0, dash="dash")
_WARN = Pen("#f9a825", 2.0, dash="dash")
_RECORDED = Pen("#9e9e9e", 2.0)
_BEV_HALF_M = 40.0


def _speed_limit(
    evaluator: object, case: EvaluationCase, scene: T4Scene, result: EvaluatorResult
) -> Image.Image:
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


def _recorded_series(
    case: EvaluationCase, scene: T4Scene, time_s: list[float]
) -> tuple[T4Scene, Callable[[list[float]], Series]] | None:
    """The recorded drive and its values as a series on the executed drive's clock, if any."""
    reference = case.reference_scene
    if reference is None or reference.ego is None:
        return None
    times = np.asarray(reference.timestamps_ns, dtype=np.int64)
    seconds = np.asarray(ns_to_s(times - scene.timestamps_ns[0]))
    inside = (seconds >= time_s[0]) & (seconds <= time_s[-1])

    def recorded(values: list[float]) -> Series:
        return Series(seconds[inside].tolist(), np.asarray(values)[inside].tolist(), _RECORDED)

    return reference, recorded


def _observed(reference: T4Scene) -> bool:
    """Whether the recorded drive observes road users on every row."""
    return reference.annotations is not None and bool(reference.annotations.available.all())


def _time_to_collision(
    evaluator: TimeToCollisionEvaluator,
    case: EvaluationCase,
    scene: T4Scene,
    result: EvaluatorResult,
) -> Image.Image:
    """Speed, time to collision against its threshold and score so far over time.

    The recorded drive is drawn beside the executed one: its speed, and, when the reference
    Scene observes road users on every row, its TTC and score so far.
    """
    metrics, trace = result.metrics, result.diagnostics["time_to_collision"]
    time_s, threshold = trace["time_s"], trace["threshold_s"]
    speeds = scene_ego(scene, torch.device("cpu")).speeds.tolist()
    x_range = (time_s[0], time_s[-1])
    # A row at the threshold is one that is not below it.
    speed = [Series(time_s, speeds, _DRIVE)]
    ttc = [Series(time_s, [threshold if v is None else v for v in trace["ttc_s"]], _DRIVE)]
    score = [Series(time_s, trace["score_so_far"], _DRIVE)]
    legend = [LegendEntry("drive", _DRIVE), LegendEntry("threshold", _LIMIT)]
    if (found := _recorded_series(case, scene, time_s)) is not None:
        reference, recorded = found
        speed.insert(0, recorded(scene_ego(reference, torch.device("cpu")).speeds.tolist()))
        legend.insert(1, LegendEntry("recorded drive", _RECORDED))
        if _observed(reference):
            other = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=reference))
            its = other.diagnostics["time_to_collision"]
            ttc.insert(0, recorded([threshold if v is None else v for v in its["ttc_s"]]))
            score.insert(0, recorded(its["score_so_far"]))
    smallest = "none" if metrics["min_ttc_s"] is None else f"{metrics['min_ttc_s']:.2f} s"
    title = (
        f"score {metrics['score']:.3f}, min TTC {smallest}, TET {metrics['exposed_s']:.1f} s,"
        f" TIT {metrics['integrated_s2']:.2f} s2"
    )
    panels = [
        Panel(speed, x_range, title=title, y_label="speed [m/s]"),
        Panel(
            [*ttc, Series(time_s, [threshold] * len(time_s), _LIMIT)],
            x_range,
            y_range=(-0.05 * threshold, 1.1 * threshold),
            title="time to collision [s], drawn at the threshold where not below it",
        ),
        Panel(
            score,
            x_range,
            y_range=(-0.05, 1.05),
            title="score so far",
            x_label="time from the first row [s]",
        ),
    ]
    return render_line_panels(panels, 1, legend, 3)


def _gaps(values: list[float | None]) -> list[float]:
    """The values with the rows that have none left blank."""
    return [np.nan if value is None else value for value in values]


def _drac(
    evaluator: DracEvaluator, case: EvaluationCase, scene: T4Scene, result: EvaluatorResult
) -> Image.Image:
    """Speed, closing speed and time to contact, DRAC against its thresholds and score so far.

    The recorded drive is drawn beside the executed one: its speed, and, when the reference
    Scene observes road users on every row, its DRAC and score so far.
    """
    metrics, trace = result.metrics, result.diagnostics["drac"]
    time_s, low, high = trace["time_s"], trace["low_mps2"], trace["high_mps2"]
    speeds = scene_ego(scene, torch.device("cpu")).speeds.tolist()
    x_range = (time_s[0], time_s[-1])

    def drawn(values: list[float | None]) -> list[float]:
        return [0.0 if value is None else value for value in values]

    speed = [Series(time_s, speeds, _DRIVE)]
    drac = [Series(time_s, drawn(trace["drac_mps2"]), _DRIVE)]
    score = [Series(time_s, trace["score_so_far"], _DRIVE)]
    legend = [
        LegendEntry("drive", _DRIVE),
        LegendEntry("score starts to fall", _WARN),
        LegendEntry("score 0", _LIMIT),
    ]
    if (found := _recorded_series(case, scene, time_s)) is not None:
        reference, recorded = found
        speed.insert(0, recorded(scene_ego(reference, torch.device("cpu")).speeds.tolist()))
        legend.insert(1, LegendEntry("recorded drive", _RECORDED))
        if _observed(reference):
            other = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=reference))
            its = other.diagnostics["drac"]
            drac.insert(0, recorded(drawn(its["drac_mps2"])))
            score.insert(0, recorded(its["score_so_far"]))
    largest = metrics["max_drac_mps2"]
    shown = "none" if largest is None else f"{largest:.2f} m/s2"
    title = (
        f"score {metrics['score']:.3f}, max DRAC {shown},"
        f" above {low:.2f} for {metrics['exceeded_s']:.1f} s"
    )
    # A road user coming towards the ego closes in faster than the ego drives. The 1 keeps a
    # scale on a drive without a contact ahead.
    closing = _gaps(trace["closing_mps"])
    closing_top = 1.1 * np.nanmax([1.0, *closing])
    # The scale holds both thresholds and the largest value drawn.
    top = 1.1 * max(high, *(value for series in drac for value in series.y))
    panels = [
        Panel(speed, x_range, title=title, y_label="speed [m/s]"),
        Panel(
            [Series(time_s, closing, _DRIVE)],
            x_range,
            y_range=(-0.05 * closing_top, closing_top),
            title="closing speed on the road user of the DRAC [m/s]",
        ),
        Panel(
            [Series(time_s, _gaps(trace["contact_s"]), _DRIVE)],
            x_range,
            y_range=(-0.05 * evaluator.horizon_s, 1.1 * evaluator.horizon_s),
            title="time to that contact [s]",
        ),
        Panel(
            [
                *drac,
                Series(time_s, [low] * len(time_s), _WARN),
                Series(time_s, [high] * len(time_s), _LIMIT),
            ],
            x_range,
            y_range=(-0.05 * high, top),
            title="DRAC [m/s2], 0 without a contact ahead",
        ),
        Panel(
            score,
            x_range,
            y_range=(-0.05, 1.05),
            title="score so far",
            x_label="time from the first row [s]",
        ),
    ]
    return render_line_panels(panels, 1, legend, 3)


def _weaving(
    evaluator: WeavingEvaluator, case: EvaluationCase, scene: T4Scene, result: EvaluatorResult
) -> Image.Image:
    """Speed, drift across the lanes, reversals and wobble against their limits and the score.

    The recorded drive is drawn beside the executed one where its reference Scene is on the map.
    """
    metrics, trace = result.metrics, result.diagnostics["weaving"]
    time_s = trace["time_s"]
    most, widest = trace["max_reversals"], trace["max_wobble_m"]
    x_range = (time_s[0], time_s[-1])
    speeds = scene_ego(scene, torch.device("cpu")).speeds.tolist()
    speed = [Series(time_s, speeds, _DRIVE)]
    drift = [Series(time_s, trace["drift_m"], _DRIVE)]
    count = [Series(time_s, trace["reversals"], _DRIVE)]
    wobble = [Series(time_s, _gaps(trace["wobble_m"]), _DRIVE)]
    score = [Series(time_s, trace["score_so_far"], _DRIVE)]
    legend = [LegendEntry("drive", _DRIVE), LegendEntry("fail limit", _LIMIT)]
    if (found := _recorded_series(case, scene, time_s)) is not None:
        reference, recorded = found
        speed.insert(0, recorded(scene_ego(reference, torch.device("cpu")).speeds.tolist()))
        legend.insert(1, LegendEntry("recorded drive", _RECORDED))
        # The evaluator needs three rows and the map.
        if len(reference.timestamps_ns) >= 3 and reference.map is not None:
            other = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=reference))
            its = other.diagnostics["weaving"]
            drift.insert(0, recorded(its["drift_m"]))
            count.insert(0, recorded(its["reversals"]))
            wobble.insert(0, recorded(_gaps(its["wobble_m"])))
            score.insert(0, recorded(its["score_so_far"]))
    title = (
        f"score {metrics['score']:.0f}, {metrics['lateral_reversals']:.0f} reversals,"
        f" max wobble {metrics['max_lateral_wobble_m']:.2f} m"
    )
    panels = [
        Panel(speed, x_range, title=title, y_label="speed [m/s]"),
        Panel(drift, x_range, title="drift across the lanes, left positive [m]"),
        Panel(
            [*count, Series(time_s, [most] * len(time_s), _LIMIT)],
            x_range,
            title="reversals so far",
        ),
        Panel(
            [*wobble, Series(time_s, [widest] * len(time_s), _LIMIT)],
            x_range,
            title="wobble over the last window [m]",
        ),
        Panel(
            score,
            x_range,
            y_range=(-0.05, 1.05),
            title="score so far",
            x_label="time from the first row [s]",
        ),
    ]
    return render_line_panels(panels, 1, legend, 3)


def _sudden_speed_change(
    evaluator: SuddenAccelerationEvaluator | SuddenBrakingEvaluator,
    case: EvaluationCase,
    scene: T4Scene,
    result: EvaluatorResult,
) -> Image.Image:
    """Speed, acceleration against its threshold, events and the score over time.

    The recorded drive is drawn beside the executed one where it is long enough to score.
    """
    metrics, trace = result.metrics, result.diagnostics[evaluator.kind]
    time_s = trace["time_s"]
    threshold = evaluator.direction * trace["threshold_mps2"]
    x_range = (time_s[0], time_s[-1])
    speed = [Series(time_s, trace["speed_mps"], _DRIVE)]
    acceleration = [Series(time_s, _gaps(trace["acceleration_mps2"]), _DRIVE)]
    events = [Series(time_s, trace["events_so_far"], _DRIVE)]
    score = [Series(time_s, trace["score_so_far"], _DRIVE)]
    legend = [LegendEntry("drive", _DRIVE), LegendEntry("threshold", _LIMIT)]
    if (found := _recorded_series(case, scene, time_s)) is not None:
        reference, recorded = found
        speed.insert(0, recorded(scene_ego(reference, torch.device("cpu")).speeds.tolist()))
        legend.insert(1, LegendEntry("recorded drive", _RECORDED))
        # The evaluator needs a full window.
        if reference.timestamps_ns[-1] - reference.timestamps_ns[0] >= s_to_ns(evaluator.window_s):
            other = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=reference))
            its = other.diagnostics[evaluator.kind]
            acceleration.insert(0, recorded(_gaps(its["acceleration_mps2"])))
            events.insert(0, recorded(its["events_so_far"]))
            score.insert(0, recorded(its["score_so_far"]))
    title = (
        f"score {metrics['score']:.0f}, {metrics['events']:.0f} events,"
        f" {evaluator.peak_name.split('_')[1]} up to {metrics[evaluator.peak_name]:.2f} m/s2"
    )
    panels = [
        Panel(speed, x_range, title=title, y_label="speed [m/s]"),
        Panel(
            [*acceleration, Series(time_s, [threshold] * len(time_s), _LIMIT)],
            x_range,
            title="acceleration over the window from each row [m/s2]",
        ),
        Panel(events, x_range, title="events so far"),
        Panel(
            score,
            x_range,
            y_range=(-0.05, 1.05),
            title="score so far",
            x_label="time from the first row [s]",
        ),
    ]
    return render_line_panels(panels, 1, legend, 3)


def _reason_codes(reasons: list[str | None]) -> list[float]:
    """Each row's reason as a height: the first of ``REASONS`` highest, "none" 0, moving NaN."""
    codes = {name: float(len(REASONS) - i) for i, name in enumerate(REASONS)} | {"none": 0.0}
    return [np.nan if reason is None else codes[reason] for reason in reasons]


def _unnecessary_stop(
    evaluator: UnnecessaryStopEvaluator,
    case: EvaluationCase,
    scene: T4Scene,
    result: EvaluatorResult,
) -> Image.Image:
    """Speed, the reason of every standing row, the time without one and the score.

    The recorded drive is drawn beside the executed one where its road users are observed.
    """
    metrics, trace = result.metrics, result.diagnostics["unnecessary_stop"]
    time_s = trace["time_s"]
    x_range = (time_s[0], time_s[-1])
    speed = [Series(time_s, trace["speed_mps"], _DRIVE)]
    reason = [Series(time_s, _reason_codes(trace["reason"]), _DRIVE)]
    waited = [Series(time_s, trace["unnecessary_s"], _DRIVE)]
    score = [Series(time_s, trace["score_so_far"], _DRIVE)]
    legend = [LegendEntry("drive", _DRIVE), LegendEntry("standing", _LIMIT)]
    if (found := _recorded_series(case, scene, time_s)) is not None:
        reference, recorded = found
        speed.insert(0, recorded(scene_ego(reference, torch.device("cpu")).speeds.tolist()))
        legend.insert(1, LegendEntry("recorded drive", _RECORDED))
        if _observed(reference) and reference.map is not None:
            other = evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=reference))
            its = other.diagnostics["unnecessary_stop"]
            reason.insert(0, recorded(_reason_codes(its["reason"])))
            waited.insert(0, recorded(its["unnecessary_s"]))
            score.insert(0, recorded(its["score_so_far"]))
    title = (
        f"score {metrics['score']:.3f}, {metrics['unnecessary_stops']:.0f} unnecessary stops,"
        f" {metrics['unnecessary_stop_s']:.1f} s of {metrics['stopped_s']:.1f} s stopped"
    )
    names = ", ".join(f"{len(REASONS) - i} {name}" for i, name in enumerate(REASONS))
    standstill = [trace["standstill_mps"]] * len(time_s)
    panels = [
        Panel(
            [*speed, Series(time_s, standstill, _LIMIT)],
            x_range,
            title=title,
            y_label="speed [m/s]",
        ),
        Panel(
            reason,
            x_range,
            y_range=(-0.3, len(REASONS) + 0.3),
            title=f"reason while standing: {names}, 0 none",
        ),
        Panel(waited, x_range, title="time standing without a reason [s]"),
        Panel(
            score,
            x_range,
            y_range=(-0.05, 1.05),
            title="score so far",
            x_label="time from the first row [s]",
        ),
    ]
    return render_line_panels(panels, 1, legend, 3)


_PICTURES: dict[type, Callable[[Any, EvaluationCase, T4Scene, EvaluatorResult], Image.Image]] = {
    SpeedLimitEvaluator: _speed_limit,
    TimeToCollisionEvaluator: _time_to_collision,
    DracEvaluator: _drac,
    WeavingEvaluator: _weaving,
    UnnecessaryStopEvaluator: _unnecessary_stop,
    SuddenAccelerationEvaluator: _sudden_speed_change,
    SuddenBrakingEvaluator: _sudden_speed_change,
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


def _time_to_collision_caption(time_s: float, row: int, result: EvaluatorResult) -> str:
    """One frame's numbers: the drive's score, time and the TTC of the road user outlined."""
    ttc = result.diagnostics["time_to_collision"]["ttc_s"][row]
    shown = "not below the threshold" if ttc is None else f"{ttc:.2f} s (outlined in red)"
    return f"score {result.metrics['score']:.3f}, t = {time_s:.1f} s, TTC {shown}"


def _drac_caption(time_s: float, row: int, result: EvaluatorResult) -> str:
    """One frame's numbers: the drive's score, time and the DRAC of the road user outlined."""
    drac = result.diagnostics["drac"]["drac_mps2"][row]
    shown = "none" if drac is None else f"{drac:.2f} m/s2 (outlined in red)"
    return f"score {result.metrics['score']:.3f}, t = {time_s:.1f} s, DRAC {shown}"


def _weaving_caption(time_s: float, row: int, result: EvaluatorResult) -> str:
    """One frame's numbers: the drive's score, time, drift, reversals so far and wobble."""
    trace = result.diagnostics["weaving"]
    wobble = trace["wobble_m"][row]
    shown = "none" if wobble is None else f"{wobble:.2f} m"
    return (
        f"score {result.metrics['score']:.0f}, t = {time_s:.1f} s,"
        f" drift {trace['drift_m'][row]:.2f} m, reversals {trace['reversals'][row]},"
        f" wobble {shown}"
    )


def _sudden_speed_change_caption(
    kind: str, time_s: float, row: int, result: EvaluatorResult
) -> str:
    """One frame's numbers: the drive's score, time, speed and the acceleration from this row."""
    trace = result.diagnostics[kind]
    value = trace["acceleration_mps2"][row]
    shown = "none" if value is None else f"{value:.2f} m/s2"
    return (
        f"score {result.metrics['score']:.0f}, t = {time_s:.1f} s,"
        f" speed {trace['speed_mps'][row]:.2f} m/s, acceleration {shown}"
    )


def _unnecessary_stop_caption(time_s: float, row: int, result: EvaluatorResult) -> str:
    """One frame's numbers: the drive's score, time, speed and why the ego may stand."""
    trace = result.diagnostics["unnecessary_stop"]
    reason = trace["reason"][row]
    shown = "moving" if reason is None else f"standing, reason {reason}"
    if reason == "road_user":
        shown += " (outlined in red)"
    return (
        f"score {result.metrics['score']:.3f}, t = {time_s:.1f} s,"
        f" speed {trace['speed_mps'][row]:.2f} m/s, {shown}"
    )


_CAPTIONS: dict[type, Callable[[float, int, EvaluatorResult], str]] = {
    SpeedLimitEvaluator: _speed_limit_caption,
    TimeToCollisionEvaluator: _time_to_collision_caption,
    DracEvaluator: _drac_caption,
    WeavingEvaluator: _weaving_caption,
    UnnecessaryStopEvaluator: _unnecessary_stop_caption,
    SuddenAccelerationEvaluator: partial(_sudden_speed_change_caption, "sudden_acceleration"),
    SuddenBrakingEvaluator: partial(_sudden_speed_change_caption, "sudden_braking"),
}

# The diagnostics naming the road user of each row, for the types that outline one.
_MARKED: dict[type, str] = {
    TimeToCollisionEvaluator: "time_to_collision",
    DracEvaluator: "drac",
    UnnecessaryStopEvaluator: "unnecessary_stop",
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
    # The road user each row is about, by track ID.
    marked = [None] * len(scene.timestamps_ns)
    road = None
    if (key := _MARKED.get(type(evaluator))) is not None:
        marked = result.diagnostics[key]["track_ids"]
        road = scene_road_users(scene, min_side_m=MIN_BOX_SIDE_M, device=torch.device("cpu"))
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
                    outlines=()
                    if road is None or marked[row] is None
                    else (road.corners[row, road.track_ids.index(marked[row])].numpy(),),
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
    draw(evaluator, case, case.executed_scene, result).save(folder / f"{name}.png")
    series = {"metrics": result.metrics, "diagnostics": result.diagnostics}
    write_json_atomic(folder / f"{name}.json", json.loads(json.dumps(series)), allow_nan=False)
    return True
