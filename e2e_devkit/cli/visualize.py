"""Render planning frames and videos of a selected scene, using stored ego plans or closed-loop rollout traces."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from t4scene.data.camera import Camera, Cameras

from e2e_devkit.cli.options import fail, output_path, parse_named_paths
from e2e_devkit.common.timestamps import NOMINAL_RATE_HZ, ns_to_s
from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList, load_data_list
from e2e_devkit.data.t4.stored import SensorRequest
from e2e_devkit.viz.display_camera import front_camera_for_scene, native_camera_size
from e2e_devkit.viz.render.style import OPEN_LOOP_VIEW_HALF_M
from e2e_devkit.viz.render.video import CRF, VideoWriter

if TYPE_CHECKING:
    from t4scene import PlanningOutput, T4Scene


def _render_rollouts(
    args: argparse.Namespace, listing: AnchorDataList | RangeDataList, scene_dir: str
) -> int:
    """Render the `--rollout` routes as a BEV mp4, one frame per tick of the first rollout.

    The frames show the recorded rows the first rollout was served, read from its recording once.
    """
    import torch

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.evaluation.closed_loop.segments import event_onsets
    from e2e_devkit.evaluation.closed_loop.traces import read_trace
    from e2e_devkit.viz.render.views import rollout_bev

    if args.view != "bev" or args.prediction or args.output.suffix.lower() != ".mp4":
        fail("--rollout draws BEV videos: use --view bev and an .mp4 --output without --prediction")
    traces = {
        label: read_trace(path)
        for label, path in parse_named_paths(args.rollout, "--rollout").items()
    }
    starts = {trace.start_row for trace in traces.values()}
    if len(starts) != 1:
        fail(f"the rollouts start at different rows {sorted(starts)}; give routes of one episode")
    lead = next(iter(traces.values()))
    for label, trace in traces.items():
        ticks = min(len(trace.served), len(lead.served))
        if trace.served[:ticks] != lead.served[:ticks]:
            fail(f"--rollout {label} was served other recorded rows than the first rollout")
    onsets = {
        label: event_onsets(torch.tensor([trace.collisions]))[0].nonzero()[:, 0].tolist()
        for label, trace in traces.items()
    }
    first, last = lead.start_row + min(lead.served), lead.start_row + max(lead.served)
    selected_rows = (
        {(ref.scene_id, ref.start_row, ref.stop) for ref in listing}
        if isinstance(listing, RangeDataList)
        else set(listing.rows)
    )
    source = SceneSource(listing, history=1, future=0)
    try:
        stored = source.stored(scene_dir)
        for label, trace in traces.items():
            selected = (
                trace.start_row >= trace.list_row
                and (scene_dir, trace.list_row, trace.start_row + trace.frames) in selected_rows
                if isinstance(listing, RangeDataList)
                else (scene_dir, trace.list_row) in selected_rows
            )
            if (
                not selected
                or trace.start_row + trace.frames > stored.rows
                or int(stored.frame_indices[trace.start_row]) != trace.start_frame_id
            ):
                fail(
                    f"--rollout {label} (list row {trace.list_row}, {trace.frames} frames from row"
                    f" {trace.start_row}, frame id {trace.start_frame_id}) is not an episode of"
                    f" {scene_dir} in the data list"
                )
        span = stored.read(first, last + 1, first)
        served_tracks = _episode_tracks(stored, lead)
        with VideoWriter(
            args.output, fps=args.fps or float(NOMINAL_RATE_HZ), crf=args.crf
        ) as writer:
            for k, served in enumerate(lead.served):
                row = lead.start_row + served - first
                scene = _drawn_window(span, row, lead, k, served_tracks, scene_dir)
                drawn = {}
                for label, trace in traces.items():
                    tick = min(k, len(trace.served) - 1)
                    hits = [i for i in onsets[label] if i <= tick]
                    drawn[label if k < len(trace.served) else f"{label} (ended)"] = (
                        trace.poses[: tick + 1],
                        float(trace.speeds[tick]),
                        trace.poses[hits, :2],
                    )
                title = f"{scene_dir} @ {lead.start_row} | tick {k} | " + " vs ".join(traces)
                writer.write(
                    rollout_bev(
                        scene, drawn, view_half_m=args.view_range, title=title, size=args.height
                    )
                )
    finally:
        source.close()
    print(args.output)
    return 0


def _episode_tracks(stored, trace) -> tuple[str, ...] | None:
    """The Scene track id of each track number of the episode of `trace` (`track_numbering`), read from `stored`; None when its agents were replayed."""
    from e2e_devkit.data.scene_boxes import sequence_row_boxes
    from e2e_devkit.sim.batched.scene_episodes import track_numbering

    if trace.agents is None:
        return None
    episode = stored.read(trace.start_row, trace.start_row + trace.frames, trace.start_row)
    return track_numbering(sequence_row_boxes(episode.annotations)[0].track_ids)


def _drawn_window(span, row: int, trace, tick: int, tracks, scene_dir: str):
    """Row `row` of `span` re-anchored for drawing, with the agents `trace` served on `tick` in place of their recorded boxes when a controller drove them (`tracks` names its track numbers)."""
    from e2e_devkit.data.annotations import with_track_boxes
    from e2e_devkit.data.scene_pose import scene_center_pose

    scene = replace(span, current_index=row).slice_time(row, row + 1)
    if tracks is None:
        return scene.reanchor()
    if scene.annotations is None:
        fail(f"{scene_dir} has no annotations to draw the served agents in")
    boxes = trace.served_boxes(tick, tracks, scene_center_pose(span))
    rows = np.zeros(len(boxes), dtype=np.int64)
    return replace(scene, annotations=with_track_boxes(scene.annotations, boxes, rows)).reanchor()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-list", type=Path, required=True)
    parser.add_argument(
        "--scene", help="exact scene_dir from the data list; optional for a single-scene list"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frame", type=int, help="one Scene row (a data list's centre)")
    selection.add_argument(
        "--frames", help="continuous Scene rows START:STOP[:STRIDE], STOP excluded"
    )
    parser.add_argument("--view", choices=("front", "bev"), default="front")
    parser.add_argument("--prediction", action="append", default=[], metavar="LABEL=PLANS_DIR")
    parser.add_argument(
        "--rollout",
        action="append",
        default=[],
        metavar="LABEL=TRACE",
        help=(
            "a closed-loop route's rollout.jsonl; the frames follow the first, later ones are drawn as ghost egos"
            " in the first's recorded world, so they must have been served the same recorded rows (a replayer"
            " serves them by time), and a ghost whose episode ended stays at its last pose, labelled (ended);"
            " every trace must be an episode of --scene in the data list"
        ),
    )
    parser.add_argument("--camera", help="defaults to the geometrically forward-facing camera")
    parser.add_argument(
        "--output", type=output_path, required=True, help=".png for one frame, .mp4 for a sequence"
    )
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--view-range", type=float, default=OPEN_LOOP_VIEW_HALF_M, help="BEV half extent in metres"
    )
    parser.add_argument(
        "--north-up",
        action="store_true",
        help="draw the BEV in the map's axes, north up, instead of around the ego facing right "
        "(--view bev without --rollout; needs the Scene's map registration)",
    )
    parser.add_argument("--fps", type=float, help="playback FPS; defaults to source timestamps")
    parser.add_argument(
        "--crf", type=int, default=CRF, help="H.264 quality, 0..51; lower is better"
    )


def _frame_centers(
    frames: str | None, frame: int | None, listing: AnchorDataList, scene_dir: str
) -> list[int]:
    """The Scene rows to draw.

    These are the `--frames` range, else `--frame`, else every centre the list has in `scene_dir`.
    """
    if frames:
        try:
            parts = [int(part) for part in frames.split(":")]
            if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] <= 0):
                raise ValueError
            centers = list(range(*parts))
        except ValueError:
            fail("--frames requires START:STOP[:positive STRIDE]")
    elif frame is not None:
        centers = [frame]
    else:
        centers = sorted({center for scene, center in listing if scene == scene_dir})
    if not centers or centers[0] < 0:
        fail("the selected frame range is empty or negative")
    return centers


def _timestamp_fps(first: T4Scene, second: T4Scene, centers: list[int]) -> float:
    """The playback FPS of `centers`, from the recorded interval between their first two windows.

    Irregular timing is refused.
    """
    interval = ns_to_s(second.current_frame.timestamp_ns - first.current_frame.timestamp_ns)
    if interval <= 0 or (len(centers) > 2 and len(set(np.diff(centers))) != 1):
        fail("irregular frame timing; select a uniform --frames range or specify --fps")
    return 1.0 / interval


def _front_image(
    scene: T4Scene,
    predictions: dict[str, PlanningOutput | None],
    camera: str,
    native: tuple[int, int] | None,
    height: int,
    view_half_m: float,
) -> np.ndarray:
    """The front frame of a window, each plan captioned with its FDE.

    A row without a recorded camera gets an empty `camera` entry.
    """
    from e2e_devkit.evaluation.evaluators.trajectory.error import (
        FDE_HORIZON_S,
        final_displacement_error,
    )
    from e2e_devkit.viz.render.views import front_frame

    cameras = list(scene.cameras or [None] * len(scene.timestamps_ns))
    if cameras[scene.current_index] is None:  # the Scene records no camera here
        cameras[scene.current_index] = Cameras({camera: Camera(name=camera)})
    scene.cameras = cameras
    captions = {}
    for label, plan in predictions.items():
        error = None if plan is None else final_displacement_error(scene, plan)
        if error is not None:
            captions[label] = f"{label}   FDE@{FDE_HORIZON_S:g}s {error:.2f}m"
    return front_frame(
        scene,
        predictions,
        camera,
        height=height,
        view_half_m=view_half_m,
        camera_size=native,
        captions=captions,
    )


def run(args: argparse.Namespace) -> int:
    from e2e_devkit.data.t4.plan_files import plan_index, read_ego_plans, window_plan
    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.viz.render.views import bev_image

    if args.height < 200 or not np.isfinite(args.view_range) or args.view_range <= 0:
        fail("--height must be >=200 and --view-range positive")
    if args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0):
        fail("--fps must be finite and positive")
    if not 0 <= args.crf <= 51:
        fail("--crf must be between 0 and 51")
    if args.north_up and args.view != "bev":
        fail("--north-up draws the BEV view only: use it with --view bev")
    if args.north_up and args.rollout:
        fail("--north-up does not draw --rollout videos, which follow the ego facing right")
    listing = load_data_list(args.data_list)
    scene_dir = args.scene or (listing.scene_dirs[0] if len(listing.scene_dirs) == 1 else None)
    if scene_dir not in listing.scene_dirs:
        fail("specify --scene with an exact scene_dir present in the data list")
    if args.rollout:
        return _render_rollouts(args, listing, scene_dir)
    if not isinstance(listing, AnchorDataList):
        fail("frame views require an anchor DataList; use --rollout with a range DataList")
    centers = _frame_centers(args.frames, args.frame, listing, scene_dir)
    if args.output.suffix.lower() not in (".png", ".mp4"):
        fail("--output must end in .png or .mp4")
    if args.output.suffix.lower() == ".png" and len(centers) != 1:
        fail("PNG output requires exactly one frame (--frame)")
    plans = {}
    for label, path in parse_named_paths(args.prediction, "--prediction").items():
        plans[label] = plan_index(read_ego_plans(path))
    # The window shape is the list's own: its history rows and recorded future.
    sensors = SensorRequest()
    camera = native = None
    if args.view == "front":
        camera = args.camera or front_camera_for_scene(listing.absolute_scene_dir(scene_dir))
        native = native_camera_size(listing.absolute_scene_dir(scene_dir), camera)
        sensors = SensorRequest(lidar=(0,), cameras={camera: (0,)}, image_size_hw=native[::-1])
    source = SceneSource(listing, sensors=sensors)
    writer = None
    try:
        first = source.window(scene_dir, centers[0])
        fps = args.fps
        if fps is None and len(centers) > 1:
            fps = _timestamp_fps(first, source.window(scene_dir, centers[1]), centers)
        if args.output.suffix.lower() == ".mp4":
            writer = VideoWriter(args.output, fps=fps or float(NOMINAL_RATE_HZ), crf=args.crf)
        for index, center in enumerate(centers):
            scene = first if index == 0 else source.window(scene_dir, center)
            predictions = {label: window_plan(index, scene) for label, index in plans.items()}
            if camera is not None:
                image = _front_image(
                    scene, predictions, camera, native, args.height, args.view_range
                )
            else:
                title = f"{scene_dir} @ {center} | {', '.join(predictions) or 'Recorded future'}"
                image = bev_image(
                    scene,
                    predictions,
                    view_half_m=args.view_range,
                    title=title,
                    size=args.height,
                    north_up=args.north_up,
                )
            if writer is not None:
                writer.write(image)
            else:
                from PIL import Image

                args.output.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(args.output)
    finally:
        source.close()
        if writer is not None:
            writer.close()
    print(args.output)
    return 0
