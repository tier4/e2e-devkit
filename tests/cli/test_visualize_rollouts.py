"""Closed-loop rollout traces drawn by `t4e2e visualize --rollout`, read back by `read_trace`."""

from __future__ import annotations

import json
import math
import shutil
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

from e2e_devkit.cli import main
from e2e_devkit.evaluation.closed_loop.traces import read_trace
from e2e_devkit.viz.render.canvas import rgb
from e2e_devkit.viz.render.style import SERIES
from tests.fixtures.closed_loop import closed_loop_listing


@pytest.fixture(params=["anchor", "range"])
def rolled_out(tmp_path, request):
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, run_rank

    listing = tmp_path / "list.json"
    data_list = closed_loop_listing(tmp_path, 1)
    if request.param == "range":
        from e2e_devkit.data.t4.datalists import RangeDataList
        from e2e_devkit.data.t4.references import RangeRef

        data_list = RangeDataList(
            data_list.dataset,
            [RangeRef(scene, row, 4) for scene, row in data_list],
        )
    data_list.write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
    }
    if request.param == "range":
        config["simulator"].pop("episode_s")
    source, rules = build_job(config, "cpu")
    run_rank(source, rules, tmp_path / "run", 0, 1)
    (trace,) = (tmp_path / "run/rollouts/driver").glob("*.rollout.jsonl")
    return listing, data_list.scene_dirs[0], trace


def test_a_trace_reads_back_the_poses_and_rows_it_wrote(rolled_out):
    _, _, path = rolled_out
    steps = [line for line in map(json.loads, path.read_text().splitlines()) if "rec_idx" in line]
    trace = read_trace(path)
    assert trace.served == [step["rec_idx"] for step in steps]
    assert trace.poses[:, :2].tolist() == [step["ego"] for step in steps]
    border = [math.nan if step["rb_dist_m"] is None else step["rb_dist_m"] for step in steps]
    torch.testing.assert_close(
        trace.border_m, torch.tensor(border, dtype=torch.float64), equal_nan=True
    )
    deviation = torch.tensor([step["gt_deviation_m"] for step in steps], dtype=torch.float64)
    torch.testing.assert_close(trace.deviation_m, deviation, equal_nan=True)
    torch.testing.assert_close(
        trace.poses[:, 2:].norm(dim=-1), torch.ones(len(steps), dtype=torch.float64)
    )


def test_a_trace_starts_at_its_scene_row_not_at_its_frame_id(rolled_out, tmp_path):
    _, _, path = rolled_out
    start, *rest = path.read_text().splitlines()
    moved = tmp_path / "moved.rollout.jsonl"
    moved.write_text(
        "\n".join([json.dumps({**json.loads(start), "start_frame_id": 900}), *rest]) + "\n"
    )
    assert read_trace(moved).start_row == json.loads(start)["model_start_row"]


def test_a_file_that_is_not_a_trace_is_refused(tmp_path):
    path = tmp_path / "x.rollout.jsonl"
    path.write_text(json.dumps({"event": "start", "trace_format": -1}) + "\n")
    with pytest.raises(ValueError, match="not a rollout trace"):
        read_trace(path)


def test_a_ghost_served_other_recorded_rows_is_refused(rolled_out, tmp_path, capsys):
    listing, scene, trace = rolled_out
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    steps = [line for line in lines if "rec_idx" in line]
    steps[-1]["rec_idx"] += 1
    ghost = tmp_path / "ghost.rollout.jsonl"
    ghost.write_text("".join(json.dumps(line) + "\n" for line in lines))
    code = main(
        [
            "visualize",
            "--data-list",
            str(listing),
            "--scene",
            scene,
            "--view",
            "bev",
            "--rollout",
            f"a={trace}",
            "--rollout",
            f"b={ghost}",
            "--output",
            str(tmp_path / "x.mp4"),
        ]
    )
    assert code != 0 and "b was served other recorded rows" in capsys.readouterr().err


@pytest.mark.parametrize("changed", [{"start_frame_id": 900}, {"start_row": 7}, {"frames": 9000}])
def test_a_trace_that_is_not_an_episode_of_the_scene_is_refused(
    rolled_out, tmp_path, capsys, changed
):
    listing, scene, trace = rolled_out
    start, *rest = trace.read_text().splitlines()
    other = tmp_path / "other.rollout.jsonl"
    other.write_text("\n".join([json.dumps({**json.loads(start), **changed}), *rest]) + "\n")
    code = main(
        [
            "visualize",
            "--data-list",
            str(listing),
            "--scene",
            scene,
            "--view",
            "bev",
            "--rollout",
            f"a={other}",
            "--output",
            str(tmp_path / "x.mp4"),
        ]
    )
    assert code != 0 and "is not an episode of" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="videos are encoded through ffmpeg")
def test_two_rollouts_of_one_episode_are_drawn_one_frame_per_tick(rolled_out, tmp_path):
    listing, scene, trace = rolled_out
    output = tmp_path / "both.mp4"
    code = main(
        [
            "visualize",
            "--data-list",
            str(listing),
            "--scene",
            scene,
            "--view",
            "bev",
            "--rollout",
            f"a={trace}",
            "--rollout",
            f"b={trace}",
            "--height",
            "200",
            "--output",
            str(output),
        ]
    )
    frames = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert code == 0 and int(frames) == len(read_trace(trace).served)


@pytest.mark.parametrize("rolled_out", ["range"], indirect=True)
@pytest.mark.parametrize("frames", [3, 5])
def test_range_trace_must_end_at_the_selected_range(rolled_out, tmp_path, capsys, frames):
    listing, scene, trace = rolled_out
    start, *rest = trace.read_text().splitlines()
    other = tmp_path / "wrong-bound.rollout.jsonl"
    other.write_text("\n".join([json.dumps({**json.loads(start), "frames": frames}), *rest]) + "\n")
    code = main(
        [
            "visualize",
            "--data-list",
            str(listing),
            "--scene",
            scene,
            "--view",
            "bev",
            "--rollout",
            f"a={other}",
            "--output",
            str(tmp_path / "out.mp4"),
        ]
    )
    assert code != 0 and "is not an episode of" in capsys.readouterr().err


def _visualize(listing, scene, rollouts, *extra):
    argv = ["visualize", "--data-list", str(listing), "--scene", scene, "--view", "bev"]
    for label, trace in rollouts.items():
        argv += ["--rollout", f"{label}={trace}"]
    return main([*argv, "--height", "200", *extra])


@pytest.mark.parametrize("rolled_out", ["anchor"], indirect=True)
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="videos are encoded through ffmpeg")
def test_the_rollout_chart_draws_a_line_per_rollout(rolled_out, tmp_path):
    listing, scene, trace = rolled_out
    chart = tmp_path / "rollouts.png"
    video = ["--output", str(tmp_path / "x.mp4")]
    assert _visualize(listing, scene, {"a": trace, "b": trace}, *video, "--chart", str(chart)) == 0
    image = np.asarray(Image.open(chart).convert("RGB"))
    for color in SERIES[:2]:
        assert (image == rgb(color)).all(axis=-1).sum() > 50


@pytest.mark.parametrize("rolled_out", ["anchor"], indirect=True)
@pytest.mark.parametrize(
    ("count", "chart", "named"),
    [(1, "x.svg", "a .png --chart"), (5, "x.png", "at most 4 rollouts")],
)
def test_a_rollout_chart_it_cannot_draw_is_refused(
    rolled_out, tmp_path, capsys, count, chart, named
):
    listing, scene, trace = rolled_out
    rollouts = {f"r{index}": trace for index in range(count)}
    output = ["--output", str(tmp_path / "x.mp4"), "--chart", str(tmp_path / chart)]
    assert _visualize(listing, scene, rollouts, *output) == 2
    assert named in capsys.readouterr().err


def test_a_chart_needs_rollouts(tmp_path, capsys):
    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(listing)
    argv = ["visualize", "--data-list", str(listing), "--output", str(tmp_path / "x.png")]
    assert main([*argv, "--chart", str(tmp_path / "c.png")]) == 2
    assert "--chart draws --rollout traces" in capsys.readouterr().err
