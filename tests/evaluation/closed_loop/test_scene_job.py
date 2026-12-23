"""Driver rollouts over stored Scenes on the batched simulator."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from t4scene.protobuf import MapResourceStore

from e2e_devkit.common.provenance import devkit_stamp
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.data.t4.stored import SensorRequest, StoredScene
from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import SessionDriver
from e2e_devkit.evaluation.closed_loop.rollout import ReplaySettings, roll_out_scenes
from e2e_devkit.evaluation.contacts.collisions import ContactKind
from e2e_devkit.sim.batched.scene_episodes import build_scene_episode
from e2e_devkit.sim.batched.simulator import PERCEPTION
from tests.fixtures.closed_loop import forward_driver
from tests.fixtures.scene import edit_recording, make_scene

HISTORY, STEPS, START = 3, 6, 30
CLOCK = replace(PERCEPTION["replayer"], replan_steps=1, goal_reach_m=0.0, diverge_m=None)
"""The simulator that serves the recorded frames on the clock and runs every tick."""


def recorded_episodes(stored, starts, frames, history):
    ranges = stored.read_ranges(starts, frames, history)
    return [
        build_scene_episode(value, start, history, is_recording=stored.is_recording)
        for value, start in zip(ranges, starts, strict=True)
    ]


def _roll_out(tmp_path, rows: int = 1):
    directory = make_scene(tmp_path)
    recording = directory.relative_to(tmp_path).as_posix()
    stored = StoredScene(directory, recording)
    episode = recorded_episodes(stored, [START], [STEPS], HISTORY)[0]
    out = roll_out_scenes(
        forward_driver(),
        [episode] * rows,
        CLOCK,
        torch.device("cpu"),
        history_frames=HISTORY,
    )
    return directory, stored, episode, out


def test_recording_start_masks_only_missing_history_in_a_mixed_batch(tmp_path, monkeypatch):
    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    driver = forward_driver()
    drive = driver.drive_batch
    seen = []

    def capture(scenes, sessions):
        for scene in scenes:
            scene.validate()
        seen.append(scenes)
        return drive(scenes, sessions)

    monkeypatch.setattr(driver, "drive_batch", capture)
    times = stored.times_ns.copy()
    try:
        episodes = [recorded_episodes(stored, [start], [4], 3)[0] for start in (0, 1, 2)]
        roll_out_scenes(driver, episodes, CLOCK, torch.device("cpu"), history_frames=3)
    finally:
        stored.close()

    for index, scene in enumerate(seen[0]):
        known = np.arange(3) >= 2 - index
        assert scene.current_index == 2
        np.testing.assert_array_equal(scene.timestamps_ns[-1], times[index])
        np.testing.assert_array_equal(np.ma.getmaskarray(scene.ego.poses_3d)[:, 0, 3], ~known)
        np.testing.assert_array_equal(np.ma.getmaskarray(scene.goal_poses_3d)[:, 0, 3], ~known)
        assert (scene.frame_indices is None) == (index < 2)
        if index < 2:
            np.testing.assert_array_equal(scene.ego.available, known)
            np.testing.assert_array_equal(scene.routes.indices[: 2 - index], -1)
        # Once a new tick is executed, its ego state becomes observable.
        assert not np.ma.getmaskarray(seen[1][index].ego.poses_3d)[-2:, 0, 3].any()


def test_cold_pose_replay_keeps_sensor_history_on_the_served_frame_and_reseeds_ego(
    tmp_path, monkeypatch
):
    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    driver = forward_driver()
    # A stationary plan holds the selected frame until the reproducer unsticks the ego.
    monkeypatch.setattr(
        driver.planner, "plan_batch", lambda batch: [np.zeros((8, 3)) for _ in batch["keys"]]
    )
    drive = driver.drive_batch
    seen = []
    history = 9
    sensors = SensorRequest(lidar=(-4, -1, 0))

    def capture(scenes, sessions):
        seen.extend(scenes)
        return drive(scenes, sessions)

    monkeypatch.setattr(driver, "drive_batch", capture)
    config = replace(
        PERCEPTION["reproducer"],
        replan_steps=1,
        unstick_after=2,
        unstick_radius_mult=1.0,
        unstick_advance_m=0.49,
        goal_reach_m=0,
        diverge_m=None,
    )
    try:
        (episode,) = recorded_episodes(stored, [0], [8], history)
        out = roll_out_scenes(
            driver,
            [episode],
            config,
            torch.device("cpu"),
            history_frames=history,
            sensor_windows=[stored.window],
            sensors=sensors,
        )
    finally:
        stored.close()
    counts = []
    for tick, (scene, served) in enumerate(zip(seen, out["frame"][0].tolist(), strict=True)):
        assert scene.timestamps_ns[-1] == episode.times_ns[0] + tick * 100_000_000
        known = np.arange(history) >= history - 1 - served
        np.testing.assert_array_equal(scene.annotations.available, known)
        assert scene.annotations.source_label_names == {1: "car"}
        for i, sweep in enumerate(scene.lidar):
            assert (sweep is not None) == (known[i] and i - history + 1 in sensors.lidar)
            if sweep is not None:
                assert sweep.timestamp_ns == scene.timestamps_ns[i]
        ego_known = ~np.ma.getmaskarray(scene.ego.poses_3d)[:, 0, 3]
        counts.append((int(known.sum()), int(ego_known.sum())))
    assert counts[0] == (1, 1)
    assert any(ego > perception for perception, ego in counts)
    resets = out["teleported"][0].tolist()
    assert any(resets[:-1])
    for tick, (perception, ego) in enumerate(counts[1:], 1):
        assert ego == (perception if resets[tick - 1] else min(history, counts[tick - 1][1] + 1))


def test_batch_grouping_keeps_unknown_maps_apart():
    from e2e_devkit.evaluation.closed_loop import rollout
    from e2e_devkit.evaluation.closed_loop.episodes import EpisodeRow

    keys = {"first": None, "second": None, "third": "shared", "fourth": "shared"}
    names = ["first", "second", "first", "third", "second", "fourth", "third"]
    rows = [EpisodeRow(name, i, i, "digest", None) for i, name in enumerate(names)]
    batches = rollout._batches(rows, keys, 2)
    assert [row.start_row for batch in batches for row in batch] == [0, 2, 1, 4, 3, 5, 6]

    modes = ["replayer", "reproducer", "replayer", "reproducer", None, None, None]
    rows = [replace(row, perception_mode=mode) for row, mode in zip(rows, modes, strict=True)]
    batches = rollout._batches(rows, dict.fromkeys(names, "shared"), 4)
    assert [[row.start_row for row in batch] for batch in batches] == [[0, 2], [1, 3], [4, 5, 6]]


def test_the_ego_is_placed_on_its_plan_tick_by_tick(tmp_path):
    _, stored, _, out = _roll_out(tmp_path)
    stored.close()

    poses = torch.cat((out["pose"], out["final_pose"][:, None]), 1)[0]
    # The fixture's driver plans 1 m/s straight ahead and the recorded ego drives at 1 m/s.
    steps = torch.linalg.vector_norm(poses[1:, :2] - poses[:-1, :2], dim=-1)
    torch.testing.assert_close(steps, torch.full_like(steps, 0.1), atol=1e-6, rtol=0)
    assert out["ticks"].tolist() == [3 * STEPS]  # the step limit: three ticks per recorded frame


def test_episodes_keep_only_their_own_rows_and_share_the_rows_they_overlap_on(tmp_path):
    """Episodes on overlapping rows live in one copy of those rows, an episode apart from them in
    its own: none holds the buffers of the whole recording.
    """
    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    try:
        first, second, apart = recorded_episodes(stored, [10, 12, 40], [STEPS] * 3, HISTORY)
    finally:
        stored.close()
    poses = [np.ma.getdata(episode.scene.ego.poses_3d) for episode in (first, second, apart)]
    assert np.shares_memory(poses[0], poses[1]) and not np.shares_memory(poses[0], poses[2])
    # rows 8..17 hold the first two episodes with their history, rows 38..45 the third
    assert [len(p if p.base is None else p.base) for p in poses] == [10, 10, 8]


def test_a_tilted_recording_replays_while_its_ego_stays_on_the_recorded_one(tmp_path):
    """The recording's axes are tilted 0.2 rad about x and its ego stands still 15 m along x: each
    window is served in the axes of its recorded ego, where the simulated ego has not moved, so
    every tick plans.
    """
    from e2e_devkit.drivers.constant_velocity import constant_velocity_driver

    def tilted(scene):
        origin = np.eye(4)
        origin[1:3, 1:3] = [[np.cos(0.2), -np.sin(0.2)], [np.sin(0.2), np.cos(0.2)]]
        poses = np.tile(np.eye(4), (len(scene.timestamps_ns), 1, 1))
        poses[:, 0, 3] = 15.0
        still = np.zeros((len(poses), 3))
        ego = replace(scene.ego, poses_3d=poses, velocities_3d=still)
        return replace(scene, global_origin_3d=origin, ego=ego)

    directory = edit_recording(make_scene(tmp_path), tilted)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    try:
        (episode,) = recorded_episodes(stored, [START], [STEPS], HISTORY)
        out = roll_out_scenes(
            constant_velocity_driver(),
            [episode],
            CLOCK,
            torch.device("cpu"),
            history_frames=HISTORY,
        )
    finally:
        stored.close()
    assert not episode.planar and out["ticks"].tolist() == [3 * STEPS]
    torch.testing.assert_close(out["final_pose"][0], episode.poses[0], atol=1e-9, rtol=0)


def test_an_ego_lagging_its_replay_on_a_slope_drives_at_the_height_under_it(tmp_path):
    """The recording climbs 10 % at 5 m/s and the driver plans 1 m/s: the Driver sees every row of
    its ego's history at the recorded height under it, not at the heights of the rows served on
    the clock ahead of it.
    """

    def slope(scene):
        poses = np.array(scene.ego.poses_3d, copy=True)
        poses[:, 2, 3] = 0.1 * poses[:, 0, 3]
        return replace(scene, ego=replace(scene.ego, poses_3d=poses))

    directory = edit_recording(make_scene(tmp_path), slope)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    driver, seen = forward_driver(), []
    build = driver.adapter._build_input
    driver.adapter._build_input = lambda scene: (seen.append(scene), build(scene))[1]
    try:
        (episode,) = recorded_episodes(stored, [START], [STEPS], HISTORY)
        out = roll_out_scenes(driver, [episode], CLOCK, torch.device("cpu"), history_frames=HISTORY)
    finally:
        stored.close()

    along = torch.linalg.vector_norm(out["pose"][0, :, :2] - episode.poses[0, :2], dim=-1)
    heights = episode.ground[HISTORY - 1 :, 0]
    under = np.interp(along.numpy() / 0.5, np.arange(len(heights)), heights)
    served = heights[out["reached_so_far"][0].numpy()]
    used = np.array([np.asarray(scene.ego.poses_3d)[-1, 2, 3] for scene in seen])
    np.testing.assert_allclose(used, under, atol=1e-6)
    assert served[-1] - used[-1] > 0.05
    # every history row is 10 % of its distance behind the ego below it
    for scene in seen:
        rows = np.ma.filled(np.ma.asarray(scene.ego.poses_3d, dtype=np.float64), np.nan)
        known = np.isfinite(rows[:, 2, 3])
        climbed = rows[known, 2, 3] - rows[-1, 2, 3]
        np.testing.assert_allclose(climbed, 0.1 * rows[known, 0, 3], atol=1e-6)


def test_the_clearance_to_a_replayed_agent_is_measured_while_it_is_annotated(tmp_path):
    _, stored, episode, out = _roll_out(tmp_path)
    stored.close()

    clearance = out["clearance_m"][0]
    # The fixture's parked car is annotated on every frame but the 17th: frame 34, the fifth tick.
    assert torch.isinf(clearance).nonzero().flatten().tolist() == [4]
    assert float(clearance[0]) == pytest.approx(float(clearance[5]))
    assert episode.agents.shape[-1] == 6


def test_episodes_read_together_equal_episodes_read_alone(tmp_path):
    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    starts, frames = [START, START + 4, START + 9], [STEPS, STEPS, 3]
    together = recorded_episodes(stored, starts, frames, HISTORY)
    alone = [
        recorded_episodes(stored, [s], [f], HISTORY)[0] for s, f in zip(starts, frames, strict=True)
    ]
    fields = ("poses", "speeds", "turns", "history", "turn_history", "agents", "agent_shape")
    for a, b in zip(together, alone, strict=True):
        for name in fields:
            torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
        assert np.array_equal(a.times_ns, b.times_ns)
        assert a.scene.current_index == b.scene.current_index
        assert np.array_equal(a.scene.timestamps_ns, b.scene.timestamps_ns)
        assert plan_key(a.scene) == plan_key(b.scene) == stored.anchor(a.first_row)


def test_a_window_cut_from_an_episode_has_the_identity_of_the_stored_window(tmp_path):
    """Every frame of every episode read together carries the plan key of the stored window anchored
    at its row, whatever it was read with.
    """
    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    starts = [START, START + 4]
    for episode in recorded_episodes(stored, starts, [STEPS, STEPS], HISTORY):
        for frame in range(episode.frames):
            row = episode.first_row + frame
            cut = episode.rows(frame, HISTORY)
            assert plan_key(cut) == stored.anchor(row) == plan_key(stored.window(row, HISTORY, 0))


def test_rows_of_one_batch_run_as_they_run_alone(tmp_path):
    _, stored, _, alone = _roll_out(tmp_path)
    stored.close()
    _, stored, _, batch = _roll_out(tmp_path / "again", rows=3)
    stored.close()

    for row in range(3):
        torch.testing.assert_close(batch["pose"][row], alone["pose"][0])


def test_a_data_list_is_evaluated_and_merged_into_one_report(tmp_path):
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 4).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {
            "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
        },
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
    }
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, directory in enumerate(ranks):
        source, rules = build_job(config, "cpu")
        run_rank(source, rules, directory, rank, 2)
    summary = merge_ranks(ranks, tmp_path / "merged")

    rows = [
        json.loads(line) for line in (tmp_path / "merged/segments.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 4 and summary["all"]["n_segments"] == 4
    assert {row["group"] for row in rows} == {"driver"} == set(summary["groups"])
    assert {"max_speed_mps", "stuck"} <= rows[0]["comfort"].keys()
    kinds = {f"{kind.name.lower()}_count" for kind in ContactKind if kind != ContactKind.NONE}
    assert {"count", "at_fault_count", "ttc_violation", *kinds} == rows[0]["contact"].keys()
    for key in kinds:
        pooled = summary["groups"]["driver"]["contact"][key]
        assert pooled == sum(row["contact"][key] for row in rows)
    assert len(list((tmp_path / "merged/rollouts/driver").glob("*.rollout.jsonl"))) == 4
    assert (tmp_path / "merged/failures.csv").exists()
    # The merged run names the devkit its ranks ran on.
    assert json.loads((tmp_path / "merged/run.json").read_text())["devkit"] == devkit_stamp()


def test_merged_groups_get_the_rows_the_filter_per_group_gave(tmp_path, monkeypatch):
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop import job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 5).write(listing)
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, directory in enumerate(ranks):
        source, rules = job.build_job(_rank_config(listing), "cpu")
        job.run_rank(source, rules, directory, rank, 2)

    # Spread the routes over two groups, interleaved so the first appearances alternate.
    spread: dict = {}

    def regroup(route):
        return spread.setdefault(route, f"g{len(spread) % 2}")

    read_lines, read_records = job._read_lines, job.read_rank_records
    monkeypatch.setattr(job, "check_input_coverage", lambda *_: None)
    monkeypatch.setattr(
        job,
        "_read_lines",
        lambda path: [
            {**line, "group": regroup(line["route"])} if "group" in line else line
            for line in read_lines(path)
        ],
    )

    def records(paths):
        found = read_records(paths)
        return [
            {**r, "routes": [[regroup(route), route] for _, route in r["routes"]]} for r in found
        ]

    monkeypatch.setattr(job, "read_rank_records", records)
    calls = []
    summarize = job.summarize
    monkeypatch.setattr(job, "summarize", lambda *a: calls.append(a) or summarize(*a))
    summary = job.merge_ranks(ranks, tmp_path / "merged")

    def lines(name):
        return [json.loads(x) for x in (tmp_path / "merged" / name).read_text().splitlines()]

    rows, digests = lines("segments.jsonl"), {s["route"]: s for s in lines("tdigests.jsonl")}
    expected = []
    for group in dict.fromkeys(row["group"] for row in rows):  # the filter per group it replaced
        mine = [row for row in rows if row["group"] == group]
        expected.append((mine, [digests[row["route"]] for row in mine if row["route"] in digests]))
    assert len(expected) == 2 and [len(m) for m, _ in expected] == [3, 2]
    assert [tuple(map(list, call)) for call in calls] == [tuple(map(list, e)) for e in expected]
    assert list(summary["groups"]) == ["g0", "g1"]


def _rank_config(listing):
    return {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
    }


def test_ranks_that_sharded_different_lists_do_not_merge(tmp_path):
    """A rank rerun after its list was regenerated at the same path shards other content: the path
    is the same run, the input is not.
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, (directory, count) in enumerate(zip(ranks, (4, 5), strict=True)):
        closed_loop_listing(tmp_path / f"v{count}", count).write(listing)
        source, rules = build_job(_rank_config(listing), "cpu")
        run_rank(source, rules, directory, rank, 2)
    with pytest.raises(ValueError, match="different inputs"):
        merge_ranks(ranks, tmp_path / "merged")
    assert not (tmp_path / "merged/summary.json").exists()


def test_a_list_regenerated_with_other_anchor_rows_is_another_input_even_when_tokens_collide(
    tmp_path, monkeypatch
):
    """With a missing sweep two anchor rows use one LiDAR frame, so their route tokens are equal:
    the identity is the rows themselves. (The collision is made by serving rows 31 and 32 as one
    frame.)
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop import episodes
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import window_manifest

    real = episodes.window_id
    monkeypatch.setattr(
        episodes,
        "window_id",
        lambda scene, frame, digest: real(scene, (frame + 1) // 2 * 2, digest),
    )
    root = tmp_path / "root"
    scene = closed_loop_listing(tmp_path, 1).rows[0][0]
    listing = tmp_path / "list.json"
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, (directory, anchors) in enumerate(zip(ranks, ([40, 31], [40, 32]), strict=True)):
        identified(root, [(scene, row) for row in anchors], manifest=window_manifest(2, 1)).write(
            listing
        )
        source, rules = build_job(_rank_config(listing), "cpu")
        run_rank(source, rules, directory, rank, 2)
    with pytest.raises(ValueError, match="different inputs"):
        merge_ranks(ranks, tmp_path / "merged")


def test_a_rank_starts_when_another_ranks_recording_is_missing(tmp_path):
    """Only a rank's own recordings are opened, even when the index has no `first_frame` to avoid
    it.
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import window_manifest

    scene = closed_loop_listing(tmp_path, 1).rows[0][0]
    listing = tmp_path / "list.json"
    identified(
        tmp_path / "root", [(scene, 31), ("missing/recording", 3)], manifest=window_manifest(2, 1)
    ).write(listing)
    source, rules = build_job(_rank_config(listing), "cpu")
    run_rank(source, rules, tmp_path / "rank0", 0, 2)
    assert (tmp_path / "rank0/rank_0.json").exists()


def test_a_scene_restored_before_the_record_is_written_does_not_merge(tmp_path, monkeypatch):
    """The record describes the input the rank started with: rank 0 started without its Scene and
    failed its route, though the file was back before the record was written (the failures file
    is written just before it).
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop import job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 4).write(listing)
    (payload,) = (tmp_path / "root").glob("**/t4scene/scene.pb")
    hidden = payload.with_name("scene.pb.hidden")
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    real = job.write_csv_atomic
    for rank, directory in enumerate(ranks):
        source, rules = job.build_job(_rank_config(listing), "cpu")
        if rank == 0:
            # `rows` opens the recording when the index has no `first_frame`: fix its answer.
            rows = source.rows(0, 2)
            source.rows = lambda *_, rows=rows: rows
            payload.rename(hidden)
            monkeypatch.setattr(
                job,
                "write_csv_atomic",
                lambda *a, **k: (hidden.rename(payload), real(*a, **k))[1],
            )
        job.run_rank(source, rules, directory, rank, 2)
        monkeypatch.setattr(job, "write_csv_atomic", real)
    with pytest.raises(ValueError, match="different inputs"):
        job.merge_ranks(ranks, tmp_path / "merged")


def test_ranks_that_leave_a_route_uncovered_do_not_merge(tmp_path):
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 4).write(listing)
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, directory in enumerate(ranks):
        source, rules = build_job(_rank_config(listing), "cpu")
        if rank == 1:
            # Rank 1 consistently drops its last route: every check of its own rows passes.
            rows = source.rows
            source.rows = lambda r, w, rows=rows: rows(r, w)[: -1 if w == 2 else None]
        run_rank(source, rules, directory, rank, 2)
    with pytest.raises(ValueError, match="exactly once"):
        merge_ranks(ranks, tmp_path / "merged")
    assert not (tmp_path / "merged/summary.json").exists()


def test_ranks_with_different_steps_per_frame_do_not_merge(tmp_path):
    """`max_steps_per_frame` changes how long a row runs, so it is in the run scope: two ranks that
    differ only in it are two runs.
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 2).write(listing)
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, (directory, steps) in enumerate(zip(ranks, (1, 2), strict=True)):
        config = {
            "input": {"data_list": str(listing)},
            "driver": {
                "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
            },
            "simulator": {
                "perception_mode": "replayer",
                "goal_reach_m": 0,
                "episode_s": 0.4,
                "max_steps_per_frame": steps,
            },
        }
        source, rules = build_job(config, "cpu")
        assert source.scope["simulators"]["replayer"]["max_steps_per_frame"] == steps
        run_rank(source, rules, directory, rank, 2)
    with pytest.raises(ValueError):
        merge_ranks(ranks, tmp_path / "merged")


def test_a_recording_spanning_several_batches_is_opened_once(tmp_path, monkeypatch):
    """Consecutive batches of one recording reuse its opened Scene instead of reading, hashing and
    parsing it per batch.
    """
    from e2e_devkit.evaluation.closed_loop import job as closed_loop_job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 5).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"goal_reach_m": 0.5, "episode_s": 0.4},
    }
    source = closed_loop_job.build_job(config, "cpu")[0]
    source.batch_size = 2
    opened = []
    real = source.data_list.open_scene

    def open_scene(scene, maps=None):
        if maps is not None:  # the rollout's opens, not the row index's
            opened.append(scene)
        return real(scene, maps)

    monkeypatch.setattr(source.data_list, "open_scene", open_scene)
    failures: list[tuple[str, str]] = []
    batches = list(source.batches(0, 1, failures, NO_TIMING))

    assert not failures and len(batches) == 3
    assert len(opened) == 1


def test_only_the_running_batch_s_recordings_stay_open(tmp_path, monkeypatch):
    """Recordings the incoming batch does not read are closed before it runs: two disjoint
    batches of two never hold more than two recordings open."""
    from e2e_devkit.evaluation.closed_loop import job as closed_loop_job
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import make_scene, window_manifest

    root = tmp_path / "root"
    scenes = [make_scene(root, name=f"scene-{i:03d}") for i in range(4)]
    listing = tmp_path / "list.json"
    rows = [(scene.relative_to(root).as_posix(), 31) for scene in scenes]
    identified(root, rows, manifest=window_manifest(2, 1)).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"goal_reach_m": 0.5, "episode_s": 0.4},
    }
    source = closed_loop_job.build_job(config, "cpu")[0]
    source.batch_size = 2
    live: set[str] = set()
    peak = [0]
    real = source.data_list.open_scene

    def open_scene(scene, maps=None):
        store = real(scene, maps)
        if maps is not None:  # the rollout's opens, not the row index's
            live.add(scene)
            peak[0] = max(peak[0], len(live))
            close = store.close

            def closing():
                live.discard(scene)
                close()

            store.close = closing
        return store

    monkeypatch.setattr(source.data_list, "open_scene", open_scene)
    failures: list[tuple[str, str]] = []
    batches = list(source.batches(0, 1, failures, NO_TIMING))

    assert not failures and len(batches) == 2
    assert peak[0] == 2


@pytest.mark.parametrize("indexed", [False, True])
def test_route_specific_ends_shard_and_roll_out_in_one_batch(tmp_path, indexed):
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    path = tmp_path / "routes.json"
    listing = closed_loop_listing(tmp_path, 2)
    recording = listing.scene_dirs[0]
    if indexed:
        from e2e_devkit.data.t4.writer import SceneDatasetWriter
        from e2e_devkit.evaluation.closed_loop.episodes import build_data_list

        store = listing.open_scene(recording)
        scene = store.read(0, store.rows, 0)
        store.close()
        writer = SceneDatasetWriter(
            tmp_path,
            profile={
                "mode": "range",
                "grid": {"interval_ns": int(scene.timestamps_ns[1] - scene.timestamps_ns[0])},
            },
        )
        writer.write(scene, path="lap/drive.pb")
        writer.finish()
        key = scene.scene_metadata.scene_id
        from e2e_devkit.data.t4.references import RangeRef

        build_data_list(
            tmp_path / "index.json", [RangeRef(key, 31, 4), RangeRef(key, 32, 7)]
        ).write(path)
        with pytest.raises(ValueError, match="already define"):
            build_job(
                {
                    "input": {"data_list": str(path)},
                    "driver": {"factory": "unused"},
                    "simulator": {"episode_s": 8},
                },
                "cpu",
            )
    else:
        from e2e_devkit.data.t4.datalists import RangeDataList
        from e2e_devkit.data.t4.references import RangeRef

        RangeDataList(
            listing.dataset, [RangeRef(recording, 31, 4), RangeRef(recording, 32, 7)]
        ).write(path)
    source, _ = build_job(
        {
            "input": {"data_list": str(path)},
            "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
            "simulator": {"perception_mode": "replayer", "goal_reach_m": 0},
        },
        "cpu",
    )
    rows = source.rows(0, 1)
    assert source.rows(0, 2) + source.rows(1, 2) == rows
    assert [(r.start_row, r.end_row) for r in rows] == [(31, 35), (32, 39)]
    result = source._roll_out(rows, MapResourceStore(max_maps=1), NO_TIMING, {}).results
    assert result["ticks"].tolist() == [12, 21]


def test_each_span_runs_under_the_perception_mode_its_list_names(tmp_path):
    from e2e_devkit.data.t4.datalists import RangeDataList
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    path = tmp_path / "routes.json"
    listing = closed_loop_listing(tmp_path, 2)
    recording = listing.scene_dirs[0]
    spans = [RangeRef(recording, 31, 4, "replayer"), RangeRef(recording, 32, 7, "reproducer")]
    RangeDataList(listing.dataset, spans).write(path)
    config = {
        "input": {"data_list": str(path)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"goal_reach_m": 0},
    }
    source, _ = build_job(config, "cpu")
    assert source.perception_mode is None
    assert {mode: sim.frames_on_clock for mode, sim in source.configs.items()} == {
        "replayer": True,
        "reproducer": False,
    }
    timer = StageTimer(enabled=True)
    batches = list(source.batches(0, 1, [], timer))
    assert [[job.entry.perception_mode for job in batch.jobs] for batch in batches] == [
        ["replayer"],
        ["reproducer"],
    ]
    assert [batch.settings["unstick_after"] for batch in batches] == [0, 50]
    assert [len(timer.spans[stage]) for stage in ("read", "judge")] == [2, 2]

    named = {**config, "simulator": {"perception_mode": "replayer"}}
    with pytest.raises(ValueError, match="drop simulator.perception_mode"):
        build_job(named, "cpu")
    RangeDataList(listing.dataset, [spans[0], RangeRef(recording, 32, 7)]).write(path)
    with pytest.raises(ValueError, match="on every span"):
        build_job(config, "cpu")
    RangeDataList(listing.dataset, [RangeRef(recording, 31, 4, "replay")]).write(path)
    with pytest.raises(ValueError, match="a span's perception_mode"):
        build_job(config, "cpu")


def test_first_object_observation_starts_with_an_empty_batch_inside_each_route(
    tmp_path, monkeypatch
):
    from t4scene.data.objects import Objects, ObjectSequence
    from t4scene.requirements import SceneRequirements

    from e2e_devkit.drivers.constant_velocity import ConstantVelocityAdapter
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import edit_recording

    directory = make_scene(tmp_path)
    recording = directory.relative_to(tmp_path).as_posix()

    def observations(scene):
        rows = [Objects() if i in (0, 34, 39) else None for i in range(len(scene.timestamps_ns))]
        return replace(scene, annotations=ObjectSequence.from_frames(rows))

    edit_recording(directory, observations)
    stops = {31: 37, 37: 39, 38: 40, 39: 44}
    listing = tmp_path / "episodes.json"
    from e2e_devkit.data.t4.datalists import RangeDataList
    from e2e_devkit.data.t4.references import RangeRef

    anchors = identified(tmp_path, [(recording, start) for start in stops])
    RangeDataList(
        anchors.dataset, [RangeRef(recording, start, stop - start) for start, stop in stops.items()]
    ).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"perception_mode": "replayer"},
    }
    monkeypatch.setattr(
        ConstantVelocityAdapter,
        "requirements",
        property(lambda self: SceneRequirements(fields={"ego", "annotations"})),
    )
    ranks = [tmp_path / "r0", tmp_path / "r1"]
    source, rules = build_job(config, "cpu")
    routes = {row.start_row: row.token for row in source.rows(0, 1)}
    for rank, path in enumerate(ranks):
        run_rank(source, rules, path, rank, 2)
    merged = tmp_path / "merged"
    summary = merge_ranks(ranks, merged)
    outcome = json.loads((merged / "run.json").read_text())
    assert (outcome["num_completed"], outcome["num_failed"]) == (2, 2)
    scored = [json.loads(line) for line in (merged / "segments.jsonl").read_text().splitlines()]
    assert [
        (
            row["route"],
            row["start_row"],
            row["model_start_row"],
            row["stop_row_exclusive"],
            row["frames"],
        )
        for row in scored
    ] == [(routes[31], 31, 34, 37, 3), (routes[39], 39, 39, 44, 5)]
    traces = [
        [json.loads(line) for line in p.read_text().splitlines()]
        for p in (merged / "rollouts/driver").glob("*.rollout.jsonl")
    ]
    first = next(lines for lines in traces if lines[0]["start_row"] == 31)
    store = StoredScene(directory, recording)
    try:
        assert first[0]["model_start_row"] == 34
        assert first[0]["start_frame_id"] == first[1]["rec_frame_id"] == store.frame_indices[34]
    finally:
        store.close()
    errors = (merged / "failures.csv").read_text()
    assert routes[37] in errors and "no tracked-object observation" in errors
    assert routes[38] in errors and "leaves fewer than two rows" in errors
    assert summary["all"]["failed_routes"] == 2

    # An optional stream is still requested, but does not delay the first decision.
    monkeypatch.setattr(
        ConstantVelocityAdapter,
        "requirements",
        property(lambda self: SceneRequirements(fields={"ego"}, optional_fields={"annotations"})),
    )
    direct, _ = build_job(config, "cpu")
    batch = direct._roll_out([direct.rows(0, 1)[1]], MapResourceStore(max_maps=1), NO_TIMING, {})
    assert batch.jobs[0].entry.extra["model_start_row"] == 37


@pytest.mark.parametrize(
    ("count", "simulator", "error"),
    [
        (0, {}, "at least"),
        (1, {}, "at least"),
        (100_000, {}, "exceeds"),
        (True, {}, "integer"),
        (4, {"episode_s": 2}, "already define"),
    ],
)
def test_route_specific_ends_reject_invalid_ranges(tmp_path, count, simulator, error):
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.evaluation.closed_loop.episodes import build_data_list
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    path = tmp_path / "routes.json"
    listing = closed_loop_listing(tmp_path, 1)
    with pytest.raises(ValueError, match=error):
        build_data_list(listing.dataset.path, [RangeRef(listing.scene_dirs[0], 31, count)]).write(
            path
        )
        build_job(
            {
                "input": {"data_list": str(path)},
                "driver": {"factory": "unused"},
                "simulator": simulator,
            },
            "cpu",
        )


def test_anchor_list_requires_a_fixed_episode_duration(tmp_path):
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    path = closed_loop_listing(tmp_path, 1).write(tmp_path / "anchors.json")
    with pytest.raises(ValueError, match="requires simulator.episode_s"):
        build_job({"input": {"data_list": str(path)}, "driver": {"factory": "unused"}}, "cpu")


def test_route_specific_ends_reject_rebuilt_recordings(tmp_path):
    from e2e_devkit.data.t4.datalists import RangeDataList
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = closed_loop_listing(tmp_path, 1)
    path = tmp_path / "routes.json"
    RangeDataList(listing.dataset, [RangeRef(listing.scene_dirs[0], 31, 4)]).write(path)
    index = listing.dataset.path
    content = json.loads(index.read_text())
    content["samples"][0]["tags"] = ["new-version"]
    index.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="index changed"):
        build_job({"input": {"data_list": str(path)}, "driver": {"factory": "unused"}}, "cpu")


def test_episode_identity_uses_the_registered_recording_with_implicit_frames(tmp_path):
    from t4scene import SceneMetadata, T4Scene

    from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList
    from e2e_devkit.data.t4.recording import SensorResources
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.data.t4.writer import SceneDatasetWriter
    from e2e_devkit.data.window_id import window_id
    from e2e_devkit.evaluation.closed_loop.episodes import episode_rows

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "range", "grid": {"interval_ns": 10}})
    sample, _, _ = writer.write(
        T4Scene(SceneMetadata("drive"), np.array([10, 20, 30]), 0),
        sensor_resources=SensorResources("drive", None, 3),
    )
    writer.finish()
    index = tmp_path / "index.json"
    for listing in (
        AnchorDataList.from_dataset(index, [("drive", 1)]),
        RangeDataList(index, [RangeRef("drive", 1, 2)]),
    ):
        (row,) = episode_rows(listing, 0, 1, 1)
        assert row.digest == sample["recording_digest"]
        assert row.token.startswith(window_id("drive", 1, sample["recording_digest"]))


def test_a_session_driver_has_one_session_per_episode_closed_with_the_run(tmp_path):
    from e2e_devkit.drivers.contract import ModelDriver

    class Recording(ModelDriver):
        def __init__(self, base):
            super().__init__(base.planner, base.adapter)
            self.log: list[tuple[str, str | None]] = []
            self.ticks: dict[str | None, int] = {}

        def on_session_start(self, session):
            self.log.append(("start", session.session_id))

        def on_session_end(self, session):
            self.log.append(("end", session.session_id))

        def on_tick(self, session, plan, scene):
            self.ticks[session.session_id] = self.ticks.get(session.session_id, 0) + 1

    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    episode = recorded_episodes(stored, [START], [STEPS], HISTORY)[0]
    driver = Recording(forward_driver())
    roll_out_scenes(driver, [episode] * 2, CLOCK, torch.device("cpu"), history_frames=HISTORY)
    stored.close()

    assert [kind for kind, _ in driver.log] == ["start", "start", "end", "end"]
    assert sorted(driver.ticks.values()) == [3 * STEPS, 3 * STEPS]


@pytest.mark.parametrize("phase", ["start", "plan", "close"])
def test_rollout_preserves_cancellation_when_session_cleanup_fails(tmp_path, phase, monkeypatch):
    """A cancelled rollout must never reach the retry path as a cleanup error."""
    directory = make_scene(tmp_path)
    stored = StoredScene(directory, directory.relative_to(tmp_path).as_posix())
    try:
        episode = recorded_episodes(stored, [START], [STEPS], HISTORY)[0]
    finally:
        stored.close()
    opened, closed = [], []

    def start(session):
        if phase == "start" and opened:
            raise KeyboardInterrupt
        opened.append(session.session_id)

    def end(session):
        closed.append(session.session_id)
        if phase == "close" and len(closed) == 1:
            raise KeyboardInterrupt
        raise RuntimeError("cleanup failed")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    driver = forward_driver()
    monkeypatch.setattr(driver, "on_session_start", start)
    monkeypatch.setattr(driver, "on_session_end", end)
    if phase == "plan":
        monkeypatch.setattr(driver, "plan_batch", interrupt)
    with pytest.raises(KeyboardInterrupt, match="cleanup failed"):
        roll_out_scenes(driver, [episode] * 2, CLOCK, torch.device("cpu"), history_frames=HISTORY)
    assert len(opened) == (1 if phase == "start" else 2)
    assert sorted(closed) == sorted(opened)


@pytest.mark.data
def test_a_real_t4_scene_with_wide_cameras_is_rolled_out():
    """Acceptance test for a mounted T4 scene; skipped without dataset paths."""
    value = os.environ.get("T4E2E_REAL_SCENE")
    if not value:
        pytest.skip(
            "set T4E2E_REAL_SCENE to a mounted T4 scene directory with JPEG-backed wide cameras"
        )
    scene_dir = Path(value).resolve()
    root = Path(os.environ.get("T4E2E_REAL_ROOT", scene_dir.parents[3])).resolve()
    from e2e_devkit.data.t4.sensors.rigs import readable_camera_names
    from e2e_devkit.data.t4.stored import SensorRequest

    names = readable_camera_names(scene_dir)
    assert names, "the smoke test requires a JPEG-backed camera"
    sensors = SensorRequest(cameras={names[0]: (0,)}, image_size_hw=(64, 96))
    stored = StoredScene(scene_dir, scene_dir.relative_to(root).as_posix())
    try:
        start = stored.rows // 2
        episode = recorded_episodes(stored, [start], [3], HISTORY)[0]
        out = roll_out_scenes(
            forward_driver(),
            [episode],
            CLOCK,
            torch.device("cpu"),
            sensor_windows=[stored.window],
            sensors=sensors,
            history_frames=HISTORY,
        )
    finally:
        stored.close()
    assert out["ticks"].tolist() == [9]


def test_the_window_holds_the_drivers_history_before_the_current_row_and_the_current_row(tmp_path):
    """A Driver requiring `history_frames` rows before the current one gets that many and the
    current row: the job reads one row more than the requirement.
    """
    from e2e_devkit.evaluation.closed_loop.rollout import SceneInput

    class Needs:
        requirements = SimpleNamespace(history_frames=30)

    job = SceneInput.__new__(SceneInput)
    job.driver, job.replay = Needs(), ReplaySettings()
    assert job.history_frames == 31


def driver_with_sweeps(device: str = "cpu"):
    """A driver whose adapter declares the LiDAR sweeps it reads (the factory of the test below)."""
    from e2e_devkit.data.t4.stored import SensorRequest

    driver = forward_driver()
    driver.adapter.sensors = SensorRequest(lidar=(-10, -5, 0))
    return driver


def test_the_job_serves_the_sweeps_the_drivers_adapter_declares(tmp_path):
    """The Source reads the Driver's own sensor request: no `sensors:` key, and a Driver without one
    gets none.
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.data.t4.stored import NO_SENSORS
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 2).write(listing)

    def source(factory: str):
        config = {
            "input": {"data_list": str(listing)},
            "driver": {"factory": factory},
            "simulator": {"episode_s": 20},
        }
        return build_job(config, "cpu")[0]

    swept = source("tests.evaluation.closed_loop.test_scene_job:driver_with_sweeps")
    assert swept.sensors.lidar == (-10, -5, 0)
    plain = source("e2e_devkit.drivers.constant_velocity:constant_velocity_driver")
    assert plain.sensors == NO_SENSORS


def test_an_adapter_declares_no_sensors_unless_it_overrides_them():
    """`sensors` is part of the adapter contract, so a job reads it without a default."""
    from e2e_devkit.data.t4.stored import NO_SENSORS
    from e2e_devkit.drivers.constant_velocity import ConstantVelocityAdapter

    assert ConstantVelocityAdapter().sensors == NO_SENSORS


def test_a_closed_loop_route_id_is_the_open_loop_window_id_of_its_row(tmp_path):
    """A Scene missing a sweep before the start row: the list names the row, and the route id is the
    window id (`<recording>@<LiDAR frame>@<version>`) open loop keys that row's plan by.
    """
    import numpy as np

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.temporal import TemporalSpec
    from e2e_devkit.evaluation.closed_loop.rollout import Perturbation, SceneInput
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import edit_recording

    def drop(stored):
        stored.lidar = [None if i in (4, 5) else s for i, s in enumerate(stored.lidar)]
        stored.frame_indices = np.cumsum([s is not None for s in stored.lidar]) - 1
        return stored

    directory = make_scene(tmp_path)
    edit_recording(directory, drop)
    recording = directory.relative_to(tmp_path).as_posix()
    data_list = identified(
        tmp_path, [(recording, START)], {"temporal": TemporalSpec(1.0, 1.0).as_dict()}
    )
    job = SceneInput.__new__(SceneInput)
    job.data_list, job.perturbations = data_list, (Perturbation(),)

    (route,) = job.assigned(0, 1)
    with SceneSource(data_list, verify_scenes=False) as source:
        window = source.sample_metadata(0).scene_id
    digest = data_list.manifest["scene_identity"][recording][:12]
    assert route[1] == window == f"{recording}@{START - 2}@{digest}"


def test_a_batch_whose_rollout_raises_fails_only_the_bad_row(tmp_path, monkeypatch):
    """The rollout of a batch that raises is split in halves: the bad row alone is a failure, the
    others are rolled out in smaller batches.
    """
    from e2e_devkit.evaluation.closed_loop import job as closed_loop_job
    from e2e_devkit.evaluation.closed_loop import rollout
    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from e2e_devkit.evaluation.runner import EvaluationRunner
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 5).write(listing)
    config = {
        "recording": "facts",
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"goal_reach_m": 0.5, "episode_s": 0.4},
    }
    source, rules = closed_loop_job.build_job(config, "cpu")
    rows = source.rows(0, 1)
    bad = rows[2]
    real = rollout.roll_out_scenes
    sizes = []

    def roll_out(driver, episodes, *args, **kwargs):
        sizes.append(len(episodes))
        if any(episode.first_row == bad.start_row for episode in episodes):
            raise RuntimeError("bad row")
        return real(driver, episodes, *args, **kwargs)

    monkeypatch.setattr(rollout, "roll_out_scenes", roll_out)
    failures: list[tuple[str, str]] = []
    batches = list(source.batches(0, 1, failures, NO_TIMING))

    assert failures == [(bad.token, "RuntimeError('bad row')")]
    done = [job.entry.route_id for batch in batches for job in batch.jobs]
    assert sorted(done) == sorted(row.token for row in rows if row is not bad)
    assert sizes[0] == 5 and len(sizes) > 2

    output = tmp_path / "results"
    closed_loop_job.run_rank(source, rules, output, 0, 1)
    report = EvaluationRunner(
        {"health": {"type": "simulation_health"}, "replay": {"type": "batched_replay"}}
    ).evaluate(EvaluationRunReader(output / "recording/run.json"))
    assert report["summary"]["health"]["aggregate"]["error_codes"] == {"rollout": 1}
    assert report["summary"]["replay"]["scored"] == 4
    assert report["summary"]["replay"]["unavailable"] == 1


def test_interval_uses_actual_range_grid_and_an_exclusive_stop(tmp_path):
    from t4scene import SceneMetadata, T4Scene

    from e2e_devkit.data.t4.writer import SceneDatasetWriter
    from e2e_devkit.evaluation.closed_loop.episodes import (
        EpisodeInterval,
        build_data_list,
        episode_rows,
    )

    writer = SceneDatasetWriter(tmp_path, profile={"mode": "range", "grid": {"interval_ns": 10}})
    writer.write(T4Scene(SceneMetadata("drive"), np.arange(101, 201, 10), 0))
    writer.finish()
    index = tmp_path / "index.json"
    selected = build_data_list(
        index, [EpisodeInterval("drive", 110, 141), EpisodeInterval("drive", 141, 200)]
    )
    with pytest.raises(ValueError, match="overwrite"):
        selected.write(index)
    for lo, hi in [(100, 141), (141, 202), (141, 151)]:
        with pytest.raises(ValueError):
            build_data_list(index, [EpisodeInterval("drive", lo, hi)])
    # Splitting a list should only need the index, even for a long recording.
    (tmp_path / "scenes/0.pb").unlink()
    assert [(row.start_row, row.end_row) for row in episode_rows(selected, 0, 1, 1)] == [
        (1, 4),
        (4, 10),
    ]


@pytest.mark.parametrize("steps", [1, 3])
def test_a_goal_reached_on_the_last_allowed_tick_ends_on_the_goal(tmp_path, steps):
    """At one tick per frame a replayed row serves its goal frame on its last allowed tick: it ends
    on the goal, as it does with ticks to spare.
    """
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from e2e_devkit.sim.batched.simulator import GOAL
    from tests.fixtures.closed_loop import closed_loop_listing

    path = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(path)
    source, _ = build_job(
        {
            "input": {"data_list": str(path)},
            "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
            "simulator": {
                "perception_mode": "replayer",
                "episode_s": 0.8,
                "max_steps_per_frame": steps,
            },
        },
        "cpu",
    )
    result = source._roll_out(
        source.rows(0, 1), MapResourceStore(max_maps=1), NO_TIMING, {}
    ).results
    assert result["termination"].tolist() == [GOAL] and result["ticks"].tolist() == [8]


class _BrokenDriver(SessionDriver):
    """A Driver in shape only: its drive_batch is not callable."""

    closed = 0
    drive_batch = 42

    def close(self):
        type(self).closed += 1


def broken_driver(*, device):
    return _BrokenDriver()


def test_build_job_refuses_and_closes_a_driver_that_cannot_drive(tmp_path):
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": f"{__name__}:broken_driver"},
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
    }
    _BrokenDriver.closed = 0
    with pytest.raises(TypeError, match="must return a Driver"):
        build_job(config, "cpu")
    assert _BrokenDriver.closed == 1


def test_a_rerun_drops_the_traces_of_earlier_runs(tmp_path):
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 2).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
    }
    rank, merged = tmp_path / "rank0", tmp_path / "merged"
    stale = [rank / "rollouts/old/a.rollout.jsonl", merged / "rollouts/old/b.rollout.jsonl"]
    for path in stale:
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    source, rules = build_job(config, "cpu")
    run_rank(source, rules, rank, 0, 1)
    assert not stale[0].exists()
    stale[0].parent.mkdir(parents=True, exist_ok=True)
    stale[0].write_text("{}")
    merge_ranks([rank], merged)
    assert not stale[1].exists() and list((merged / "rollouts/driver").glob("*.rollout.jsonl"))
    published = sorted(merged.glob("rollouts/**/*.rollout.jsonl"))
    merged_rows = (merged / "segments.jsonl").read_bytes()
    # A rank whose rows only the pooled summary can refuse changes nothing either.
    segments = rank / "segments_0.jsonl"
    good = segments.read_text()
    rows = [json.loads(line) for line in good.splitlines()]
    for row in rows:
        row.pop("n_steps_run")
    segments.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(KeyError):
        merge_ranks([rank], merged)
    assert sorted(merged.glob("rollouts/**/*.rollout.jsonl")) == published
    assert (merged / "segments.jsonl").read_bytes() == merged_rows
    segments.write_text(good)
    # Ranks merge into a directory of their own; a lone rank merges in place.
    with pytest.raises(ValueError, match="only a lone rank merges in place"):
        merge_ranks([rank, merged], merged)
    # A merge that fails validation leaves the published traces as they were.
    (rank / "segments_0.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        merge_ranks([rank], merged)
    assert sorted(merged.glob("rollouts/**/*.rollout.jsonl")) == published
    assert not (merged / ".rollouts.staging").exists()


def test_a_non_finite_plan_is_a_failure_not_a_goal(tmp_path, monkeypatch):
    """A NaN pose would hold the ego still until the unstick logic teleports it to the goal: the
    rollout validates every plan, so each route of a NaN-planning driver is a listed failure."""
    from dataclasses import replace

    from e2e_devkit.evaluation.closed_loop import job as closed_loop_job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 2).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"goal_reach_m": 0.5, "episode_s": 0.4},
    }
    source = closed_loop_job.build_job(config, "cpu")[0]
    real = source.driver.drive_batch

    def drive_batch(*args, **kwargs):
        return [
            replace(
                out, planning=replace(out.planning, poses=np.full_like(out.planning.poses, np.nan))
            )
            for out in real(*args, **kwargs)
        ]

    monkeypatch.setattr(source.driver, "drive_batch", drive_batch)
    failures: list[tuple[str, str]] = []
    batches = list(source.batches(0, 1, failures, NO_TIMING))

    assert not [job for batch in batches for job in batch.jobs]
    assert sorted(route for route, _ in failures) == sorted(row.token for row in source.rows(0, 1))
    assert all("plan poses" in error for _, error in failures), failures


def test_replay_never_silently_replaces_a_driver_controller_with_an_executor():
    from e2e_devkit.drivers.constant_velocity import constant_velocity_driver
    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    driver = constant_velocity_driver(controller_factory=pure_pursuit_controller)
    with pytest.raises(ValueError, match="omit driver.controller"):
        roll_out_scenes(driver, [], CLOCK, torch.device("cpu"), history_frames=HISTORY)


@pytest.mark.parametrize("ranks", [1, 2])
def test_replay_recording_matches_live_segments(tmp_path, ranks):
    """The optional run reproduces the report metrics across ranks."""
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from e2e_devkit.evaluation.runner import EvaluationRunner
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 3).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
        "recording": "facts",
    }
    output = tmp_path / "merged"
    paths = [output] if ranks == 1 else [tmp_path / f"rank{i}" for i in range(ranks)]
    for rank, path in enumerate(paths):
        source, rules = build_job(config, "cpu")
        run_rank(source, rules, path, rank, ranks)
    merge_ranks(paths, output)
    rows = [json.loads(line) for line in (output / "segments.jsonl").read_text().splitlines()]
    reader = EvaluationRunReader(output / "recording/run.json")
    runner = EvaluationRunner(
        {"replay": {"type": "batched_replay"}, "health": {"type": "simulation_health"}}
    )
    results = list(runner.score(reader))
    assert len(results) == len(rows) == 3
    for result in results:
        row = next(item for item in rows if item["route"] == result.case_id)
        assert not result.errors
        assert result.evaluators["health"].passed
        assert result.evaluators["replay"].metrics["progress_m"] == row["progress_m"]
        segment = result.evaluators["replay"].diagnostics["segment"]
        assert json.dumps(segment) == json.dumps({key: row[key] for key in segment})

    report = runner.evaluate(reader, tag_groups=["perception_mode"])
    assert report["summary"]["replay"]["scored"] == 3
    assert report["summary"]["health"]["aggregate"]["completed"] == 3
    assert "perception_mode:reproducer" in report["groups"]
    with pytest.raises(FileExistsError, match="fresh output"):
        run_rank(source, rules, output, 0, 1)
    assert len(list(reader)) == 3


@pytest.mark.parametrize("ranks", [1, 2])
def test_full_recording_keeps_actual_planner_inputs_and_execution(tmp_path, ranks):
    """Replay simulated decisions and trajectories at different cadences through the public reader."""
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 2).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 2, "goal_reach_m": 0.1, "episode_s": 0.6},
        "recording": "full",
    }
    output = tmp_path / "job"
    paths = [output] if ranks == 1 else [tmp_path / f"rank{i}" for i in range(ranks)]
    for rank, path in enumerate(paths):
        source, rules = build_job(config, "cpu")
        run_rank(source, rules, path, rank, ranks)
    merge_ranks(paths, output)
    cases = list(EvaluationRunReader(output / "recording/run.json"))
    assert len(cases) == 2
    for case in cases:
        assert case.status == "completed"
        assert not case.errors
        assert case.control_outputs is None
        assert case.reference_scene is not None
        execution = case.executed_scene
        assert execution.scene_metadata.scene_id == case.planning_outputs.meta.scene_id
        facts = case.simulation_context.facts
        ticks = int(facts["ticks"])
        assert len(execution.timestamps_ns) == ticks
        assert ticks > 2
        np.testing.assert_array_equal(
            execution.timestamps_ns[::2],
            [plan.timestamp_ns for plan in case.planning_outputs.outputs],
        )
        np.testing.assert_array_equal(execution.annotations.timestamps_ns, execution.timestamps_ns)
        assert np.all(np.diff(execution.timestamps_ns) == round(facts["dt_s"] * 1e9))
        assert len(case.planning_scenes) == len(case.planning_outputs.outputs) < ticks
        errors = {}
        snapshots = case.observations(errors)
        assert not errors
        for plan in case.planning_outputs.outputs:
            scene = snapshots[plan.timestamp_ns]
            assert plan.timestamp_ns == scene.timestamps_ns[-1]
            assert plan.timestamp_ns in execution.timestamps_ns
        np.testing.assert_allclose(
            execution.ego.longitudinal_speeds, facts["speed"][:ticks], atol=1e-5
        )


class TestPlant:
    """A command-driven plant with a predictable acceleration measurement."""

    __test__ = False

    @staticmethod
    def build():
        return {
            "vehicle_model_source": "example/plant",
            "vehicle_model": "abc",
            "controller": "def",
        }

    def __init__(self, vehicle):
        self.state = np.zeros((len(vehicle), 7))
        self.times = np.zeros(len(vehicle), dtype=np.int64)

    def reset(self, rows, states, time_ns):
        self.state[rows, :6] = states
        self.times[rows] = time_ns

    def step(self, rows, commands, until_ns):
        delta = (until_ns - self.times[rows]) / 1e9
        assert np.all(delta >= 0)
        self.state[rows, 0] += delta * self.state[rows, 3]
        self.state[rows, 5] = [c.acceleration_mps2 if c else 0 for c in commands]
        self.times[rows] = until_ns
        return self.state[rows]


class TestController:
    """Increment acceleration using fresh feedback and track the age of the held plan."""

    __test__ = False
    name = "test"
    period_ns = 30_000_000
    from t4scene.requirements import SceneRequirements

    requirements = SceneRequirements(fields={"ego"})

    def __init__(self, device):
        self.device = device

    def control(self, scene, reference):
        from t4scene import ControlOutput

        now = int(scene.timestamps_ns[scene.current_index])
        ego = scene.ego.at(scene.current_index)
        assert ego.tire_steering_timestamp_ns == ego.odometry_timestamp_ns == now
        return ControlOutput(
            now,
            0.0,
            (now - reference.plan.timestamp_ns) / 1e9,
            acceleration_mps2=ego.longitudinal_acceleration + 1,
        )


def test_controller_clock_and_command_recording(tmp_path):
    """Control reuses the latest delivered plan across incommensurate observation boundaries."""
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 2).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {
            "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
            "controller": {"factory": f"{__name__}:TestController"},
        },
        "simulator": {
            "episode_s": 0.6,
            "goal_reach_m": 0.1,
            "replan_steps": 2,
            "planner_latency_s": 0.05,
        },
        "recording": "full",
    }
    with pytest.raises(ValueError, match="vehicle_model"):
        build_job(config, "cpu")
    sim = config["simulator"]
    sim["vehicle_model"] = {"factory": f"{__name__}:TestPlant"}
    source, rules = build_job(config, "cpu")
    path = tmp_path / "job"
    run_rank(source, rules, path, 0, 1)
    report = tmp_path / "report"
    merge_ranks([path], report)
    assert json.loads((report / "run.json").read_text())["source"]["build"] == TestPlant.build()
    cases = list(EvaluationRunReader(path / "recording/run.json"))
    assert len(cases) == 2
    for case in cases:
        assert not case.simulation_context.error_code, case.simulation_context.error_message
        commands = case.control_outputs.outputs
        origin = case.planning_outputs.outputs[0].timestamp_ns
        assert [o.timestamp_ns - origin for o in commands[:9]] == list(
            range(60_000_000, 301_000_000, 30_000_000)
        )
        assert [o.velocity_mps for o in commands[:9]] == pytest.approx(
            [0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.07, 0.1]
        )
        assert [o.acceleration_mps2 for o in commands[:9]] == pytest.approx(range(1, 10))


@pytest.mark.parametrize("latency", [float("nan"), float("inf"), -0.01, 1e10])
def test_reject_invalid_latency_before_loading_scenes(latency):
    from e2e_devkit.evaluation.closed_loop.job import build_job

    with pytest.raises(ValueError, match="planner_latency_s|int64 nanoseconds"):
        build_job(
            {
                "input": {"data_list": "unused"},
                "driver": {
                    "factory": "unused",
                    "controller": {"factory": f"{__name__}:TestController"},
                },
                "simulator": {
                    "vehicle_model": {"factory": f"{__name__}:TestPlant"},
                    "planner_latency_s": latency,
                },
            },
            "cpu",
        )


def test_rolling_start_needs_motion_and_observations_on_the_same_row(tmp_path, monkeypatch):
    """Keep the requested span, choose a valid handover, and fail spans without one."""
    from t4scene.data.objects import Objects, ObjectSequence
    from t4scene.requirements import SceneRequirements

    from e2e_devkit.data.t4.datalists import RangeDataList
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.drivers.constant_velocity import ConstantVelocityAdapter
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.datalist import identified

    directory = make_scene(tmp_path)
    recording = directory.relative_to(tmp_path).as_posix()

    def departure(scene):
        """A moving row with no perception and a stopped row precede the handover."""
        velocities = np.zeros_like(scene.ego.velocities_3d)
        velocities[[31, 33], 0] = 1.0
        frames = [Objects() if i != 31 else None for i in range(len(velocities))]
        return replace(
            scene,
            ego=replace(scene.ego, velocities_3d=velocities),
            annotations=ObjectSequence.from_frames(frames),
        )

    edit_recording(directory, departure)
    anchors = identified(tmp_path, [(recording, 30)])
    listing = tmp_path / "ranges.json"
    RangeDataList(anchors.dataset, [RangeRef(recording, 30, n) for n in (4, 8)]).write(listing)
    monkeypatch.setattr(
        ConstantVelocityAdapter,
        "requirements",
        property(lambda self: SceneRequirements(fields={"ego", "annotations"})),
    )
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"perception_mode": "replayer", "rolling_start_mps": 1.0},
    }
    source, rules = build_job(config, "cpu")
    path = tmp_path / "merged"
    run_rank(source, rules, tmp_path / "rank", 0, 1)
    merge_ranks([tmp_path / "rank"], path)
    (row,) = map(json.loads, (path / "segments.jsonl").read_text().splitlines())
    assert (row["start_row"], row["model_start_row"], row["stop_row_exclusive"]) == (30, 33, 38)
    assert "fewer than two rows" in (path / "failures.csv").read_text()
    for invalid in (True, 0, -1, float("nan"), "1"):
        config["simulator"]["rolling_start_mps"] = invalid
        with pytest.raises(ValueError, match="rolling_start_mps"):
            build_job(config, "cpu")
