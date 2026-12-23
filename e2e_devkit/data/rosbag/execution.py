"""Executed Scenes from simulator recordings, on the rows of the recorded Scenes they replay.

The Scene is built by the T4Scene ROS 2 generator (``t4scene_generation``); this module
supplies what the generator does not: the recorded Scene's rows, the simulator's clock offset,
the ego shape, and the closed-loop judges' acceptance rules.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from t4scene import Array, T4Scene
from t4scene.data.timestamps import scene_interval_ns

from e2e_devkit.common.timestamps import NS_PER_MS, s_to_ns
from e2e_devkit.maps.signals import ROW_LIGHT_AGE_NS

#: The Autoware topics of a simulator recording; the map is the recorded Scene's.
INPUTS = {
    "odometry": "/localization/kinematic_state",
    "acceleration": "/localization/acceleration",
    "steering": "/vehicle/status/steering_status",
    "indicator": "/vehicle/status/turn_indicators_status",
    "annotations": "/perception/object_recognition/tracking/objects",
    "traffic_lights": "/perception/traffic_light_recognition/traffic_signals",
}
#: The tag key of the simulator's own verdict of a run: passed, failure or error.
SIMULATOR_RESULT = "simulator_result"


def simulator_result(junit: str | Path) -> str:
    """The simulator's verdict of one run from its JUnit report: passed, failure or error.

    The report holds one test case, the run; a ``failure`` element fails it and an
    ``error`` element (a timeout too) errs it.
    """
    from xml.etree import ElementTree

    try:
        cases = list(ElementTree.parse(junit).getroot().iter("testcase"))
    except ElementTree.ParseError as error:
        raise ValueError(f"{junit} is not a JUnit report: {error}") from error
    if len(cases) != 1:
        raise ValueError(f"{junit} has {len(cases)} test cases, not one run")
    if cases[0].find("error") is not None:
        return "error"
    return "failure" if cases[0].find("failure") is not None else "passed"


def _off_row_unknown(times: np.ndarray, rows: np.ndarray) -> tuple[np.ma.MaskedArray, int]:
    """Batch times as a masked array whose known values off their own row become unknown."""
    times = np.ma.asarray(times)
    known = ~np.ma.getmaskarray(times)
    off_row = known & (times.filled(0) != rows)
    return np.ma.masked_array(times.filled(0), mask=~known | off_row), int(off_row.sum())


def off_row_times_unknown(scene: T4Scene) -> tuple[T4Scene, dict[str, int]]:
    """The Scene with object and signal batch times off their own row made unknown, and how many.

    The closed-loop judges accept unknown batch times, not known ones off their row.
    ``executed_scene`` applies this to a run. Apply it to a recorded Scene read on its own grid
    (a recording's range) to have it judged the same way. The counts are keyed
    ``annotation_times_made_unknown`` and ``signal_times_made_unknown``.
    """
    rows = np.asarray(scene.timestamps_ns, dtype=np.int64)
    counts = {}
    for field, name in (("annotations", "annotation"), ("traffic_lights", "signal")):
        sequence = getattr(scene, field)
        unknown = 0
        if sequence is not None and sequence.timestamps_ns is not None:
            times, unknown = _off_row_unknown(sequence.timestamps_ns, rows)
            scene = replace(scene, **{field: replace(sequence, timestamps_ns=times)})
        counts[f"{name}_times_made_unknown"] = unknown
    return scene, counts


def _on_scene_clock(scene: T4Scene, offset_ns: int) -> T4Scene:
    """The Scene with every time on the recorded Scene's clock.

    The recording's clock minus ``offset_ns`` is the recorded Scene's.
    """

    def shifted(times: Array | None) -> Array | None:
        return None if times is None else times - offset_ns

    if scene.ego is None or scene.annotations is None:
        raise ValueError("the run has no ego or object rows")
    ego_times: dict[str, Any] = {
        f.name: shifted(getattr(scene.ego, f.name))
        for f in fields(scene.ego)
        if f.name.endswith("timestamps_ns")
    }
    ego = replace(scene.ego, **ego_times)
    annotations = replace(scene.annotations, timestamps_ns=shifted(scene.annotations.timestamps_ns))
    lights = scene.traffic_lights
    if lights is not None:
        values = replace(
            lights.values, element_timestamps_ns=shifted(lights.values.element_timestamps_ns)
        )
        lights = replace(lights, values=values, timestamps_ns=shifted(lights.timestamps_ns))
    return replace(
        scene,
        timestamps_ns=scene.timestamps_ns - offset_ns,
        ego=ego,
        annotations=annotations,
        traffic_lights=lights,
    )


def _run_profile(
    max_gap_s: float, interval_ns: int, history_steps: int, future_steps: int
) -> dict[str, Any]:
    """The T4Scene profile that reads a simulator recording on the recorded Scene's grid."""
    gap, age = s_to_ns(max_gap_s), 200 * NS_PER_MS
    # The rows before current are ground truth here, not model inputs: all_observations lets
    # them interpolate with the odometry after them.
    interpolate = {"method": "interpolate_or_hold", "max_delta_ns": gap}
    resampling = {
        "odometry": {**interpolate, "method": "interpolate", "max_interpolation_gap_ns": gap},
        "acceleration": {**interpolate, "options": {"axes": "body"}},
        "steering": interpolate,
        "indicator": {"method": "previous", "max_age_ns": age},
        "annotations": {"method": "previous", "max_age_ns": age},
        "traffic_lights": {"method": "previous_per_group", "max_age_ns": ROW_LIGHT_AGE_NS},
    }
    return {
        "mode": "window",
        "grid": {
            "interval_ns": interval_ns,
            "history_steps": history_steps,
            "future_steps": future_steps,
        },
        "frames": {"scene": "map", "body": "base_link"},
        "inputs": INPUTS,
        "observations": {"visibility": "all_observations", "timestamp_order": "sorted"},
        "resampling": resampling,
    }


def executed_scene(
    recorded: T4Scene, bag: str | Path, *, clock_offset_ns: int, max_gap_s: float
) -> tuple[T4Scene, dict]:
    """Read one simulator recording on the first rows of the recorded Scene it replays.

    ``clock_offset_ns`` is the recording's clock minus the recorded Scene's clock. ``max_gap_s`` is
    the longest odometry gap the ego interpolates across.

    The run keeps the recorded Scene's identity, coordinate frame and ego shape, and as many of its
    first rows as the ego odometry covers, so the closed-loop judges join it to its recording. The
    ego pose is the odometry's: a simulator writes no usable /tf. Object and signal batch times that
    are not on their own row become unknown, because a simulator steps on its own period and the
    judges accept unknown batch times, not off-row ones (``off_row_times_unknown``). The Scene has
    no map: the caller attaches the recorded Scene's.

    Every executed row needs a known ego pose, as the judges do. A run with a longer odometry gap is
    refused, and so is a recording rosbag2 cannot open.

    :return: the Scene and notes. The notes count the rows and the batch times made unknown;
        ``truncated`` says the run ended before the recorded Scene's last row (the judges record
        whether it covers their window).
    """
    from t4scene_generation import LEGACY_VEHICLE_BOX_EXPANSION, SceneBuilder

    rows = np.asarray(recorded.timestamps_ns, dtype=np.int64)
    interval_ns = scene_interval_ns(rows)
    if interval_ns is None:
        raise ValueError("the recorded Scene needs at least two rows")
    if recorded.ego is None or recorded.ego.shape is None:
        raise ValueError("the recorded Scene has no ego shape for the run to keep")
    origin_3d = recorded.global_origin_3d
    if origin_3d is None:
        raise ValueError("the recorded Scene has no global_origin_3d")
    if not np.array_equal(origin_3d, np.eye(4)):
        raise ValueError("the recorded Scene must use world coordinates, as a recording does")
    profile = _run_profile(
        max_gap_s, interval_ns, recorded.current_index, len(rows) - 1 - recorded.current_index
    )
    # T4Scene's open_bag takes its profile as a file path only, not a mapping; drop
    # this temporary file once it accepts one.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "profile.json")
        path.write_text(json.dumps(profile))
        try:
            recording = SceneBuilder.open_bag(
                Path(bag), path, box_expansion=LEGACY_VEHICLE_BOX_EXPANSION
            )
        except RuntimeError as error:  # rosbag2's error for a missing or unreadable recording
            raise ValueError(f"cannot open {bag}: {error}") from error
    ego_times = recording.observation_timestamps_ns("odometry") - clock_offset_ns
    if not len(recording.observation_timestamps_ns("annotations")):
        raise ValueError(f"the recording has no {INPUTS['annotations']}")
    if not len(ego_times) or ego_times[0] > rows[0]:
        raise ValueError("the run's ego odometry starts after the recorded Scene's first row")
    count = int(np.searchsorted(rows, ego_times[-1], side="right"))
    current = recorded.current_index
    if count < 2 or count <= current:
        raise ValueError(f"the run's ego odometry covers {count} recorded rows")
    metadata = recorded.scene_metadata
    run = recording.build_window(int(rows[current]) + clock_offset_ns, metadata.scene_id)
    run = _on_scene_clock(run, clock_offset_ns).slice_time(0, count)
    ego = run.ego
    if ego is None:
        raise ValueError("the run has no ego rows")
    if not np.array_equal(run.timestamps_ns, rows[:count]):
        raise ValueError("the run's rows differ from the recorded Scene's")
    if gaps := np.flatnonzero(~np.asarray(ego.available)).tolist():
        raise ValueError(
            f"the run's ego odometry has a gap over {max_gap_s} s at rows {gaps[:5]}"
            f"{' ...' if len(gaps) > 5 else ''}"
        )
    run, unknown = off_row_times_unknown(run)
    notes = {
        "rows": count,
        "recorded_rows": len(rows),
        "truncated": count < len(rows),
        "missing_topics": sorted(
            topic
            for key, topic in INPUTS.items()
            if not len(recording.observation_timestamps_ns(key))
        ),
        **unknown,
    }
    run = replace(
        run,
        ego=replace(ego, shape=recorded.ego.shape),
        # Identity is the recorded Scene's; the objects' origin is the generator's own.
        scene_metadata=replace(
            metadata, object_annotation_source=run.scene_metadata.object_annotation_source
        ),
        global_origin_3d=origin_3d,
    )
    run.validate()
    return run, notes


def executed_run(
    recorded: T4Scene,
    bag: str | Path,
    *,
    clock_offset_ns: int,
    max_gap_s: float,
    junit: str | Path | None = None,
) -> tuple[T4Scene, dict]:
    """One run as an executed Scene (:func:`executed_scene`) with the simulator's verdict of it.

    The verdict comes from the run's JUnit report ``junit`` (:func:`simulator_result`) and is kept
    as the Scene's ``simulator_result:<verdict>`` tag and in the notes. A report that does not
    parse or does not hold exactly one test case (cut off when the simulator was killed) gives
    ``error``, and the notes say why (``simulator_result_note``). Without a report there is no
    verdict.
    """
    verdict, unreadable = None, None
    if junit is not None:
        try:
            verdict = simulator_result(junit)
        except ValueError as error:  # no verdict from the simulator
            verdict, unreadable = "error", str(error)
    run, notes = executed_scene(recorded, bag, clock_offset_ns=clock_offset_ns, max_gap_s=max_gap_s)
    if verdict is not None:
        metadata = run.scene_metadata
        tags = (*metadata.tags, f"{SIMULATOR_RESULT}:{verdict}")
        run = replace(run, scene_metadata=replace(metadata, tags=tags))
        notes["simulator_result"] = verdict
        if unreadable is not None:
            notes["simulator_result_note"] = unreadable
    return run, notes
