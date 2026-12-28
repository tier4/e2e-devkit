"""Closed-loop mining: each episode's first offence under mining's rules, its contact kind and the frames credited with it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from e2e_devkit.evaluation.closed_loop.mining import LabelRules, MiningRules, mined_records, mpd
from e2e_devkit.evaluation.contacts.collisions import ContactKind

RULES = MiningRules(border_margin_m=0.1, moving_mps=1.0, credit_gap_ticks=2, credit_width_ticks=3)
TICKS = 12


def _results(rows: int) -> dict[str, torch.Tensor]:
    """`rows` clean episodes of `TICKS` ticks, driving 1 m per tick along x at 10 m/s, served frame
    = tick.
    """
    ticks = torch.arange(TICKS, dtype=torch.float64)
    pose = torch.zeros(rows, TICKS, 4, dtype=torch.float64)
    pose[..., 0] = ticks
    pose[..., 2] = 1.0
    recorded = pose.clone()
    recorded[..., 1] = 0.5
    return {
        "active": torch.ones(rows, TICKS, dtype=torch.bool),
        "pose": pose,
        "route_poses": recorded,
        "speed": torch.full((rows, TICKS), 10.0),
        "clearance_m": torch.full((rows, TICKS), 5.0),
        "border_m": torch.full((rows, TICKS), 5.0),
        "frame": torch.arange(TICKS).expand(rows, TICKS).clone(),
        "overlap_kind": torch.zeros(rows, TICKS, dtype=torch.long),
        "overlap_at_fault": torch.zeros(rows, TICKS, dtype=torch.bool),
    }


def _extras(rows: int) -> list[dict]:
    """Episodes asked for at row `100 * i` and served from three rows later."""
    return [
        {"route": f"r{i}", "scene": f"s{i}", "start_row": 100 * i, "model_start_row": 100 * i + 3}
        for i in range(rows)
    ]


def test_each_episode_gets_its_first_offence_credit_frames_and_contact_kind() -> None:
    """Row 0 stays clean; row 1 collides at tick 9 (rear-ended); row 2 nears a border at tick 8 and
    later collides; row 3 collides while standing, which is no offence; row 4 offends too early
    for a credit window; row 5 hits a parked car at tick 9, its fault.
    """
    results = _results(6)
    results["clearance_m"][1, 9:] = -0.1
    results["overlap_kind"][1, 9:] = ContactKind.REAR
    results["clearance_m"][5, 9:] = -0.1
    results["overlap_kind"][5, 9:] = ContactKind.TRACK_STOPPED
    results["overlap_at_fault"][5, 9:] = True
    results["border_m"][2, 8:] = 0.05
    results["clearance_m"][2, 10:] = -0.1
    results["clearance_m"][3, 6:] = -0.1
    results["speed"][3] = 0.5
    results["border_m"][4, 3] = 0.0
    records = mined_records(_extras(6), results, 1, RULES)

    assert [record["outcome"] for record in records] == [
        "clean",
        "offence",
        "offence",
        "clean",
        "offence_before_credit_window",
        "offence",
    ]
    assert (records[1]["offence"], records[1]["offence_tick"], records[1]["contact_kind"]) == (
        "collision",
        9,
        "REAR",
    )
    assert [records[i]["at_fault"] for i in (1, 2, 5)] == [False, None, True]
    assert [c["tick"] for c in records[1]["credited"]] == [4, 5, 6, 7]
    assert [c["row"] for c in records[1]["credited"]] == [107, 108, 109, 110]
    assert (records[1]["start_row"], records[1]["model_start_row"]) == (100, 103)
    assert (records[2]["offence"], records[2]["offence_tick"], records[2]["contact_kind"]) == (
        "road_border",
        8,
        None,
    )
    assert records[1]["driven_m"] == pytest.approx(9.0)
    assert records[0]["driven_m"] == pytest.approx(TICKS - 1)


def test_a_credited_frame_carries_the_simulated_and_recorded_ego_and_the_driven_poses() -> None:
    """A slice that repairs labels needs no re-simulation: each credited entry has the ego's pose
    and speed on its tick and the recorded pose at its frame, and the record the poses driven
    from the first credited tick to the offence.
    """
    results = _results(1)
    results["pose"][0, :, 1] = torch.linspace(0.0, 1.1, TICKS, dtype=torch.float64)
    results["speed"][0] = torch.arange(TICKS, dtype=torch.float32) + 5.0
    results["clearance_m"][0, 9:] = -0.1
    (record,) = mined_records(_extras(1), results, 1, RULES)
    for entry in record["credited"]:
        assert entry["pose"] == results["pose"][0, entry["tick"]].tolist()
        assert entry["speed"] == results["speed"][0, entry["tick"]].item()
        assert entry["recorded_pose"] == results["route_poses"][0, entry["frame"]].tolist()
    first = record["credited"][0]["tick"]
    assert record["driven_poses"] == results["pose"][0, first : record["offence_tick"] + 1].tolist()


def test_a_collision_that_began_slowly_takes_the_verdict_of_its_first_contact() -> None:
    """The ego touches a car at 0.5 m/s on tick 4, its fault, and is still overlapping it when it
    passes `moving_mps` on tick 9: the offence on tick 9 has that contact's kind and fault;
    without an overlap there it has none.
    """
    results = _results(2)
    results["speed"][:, :9] = 0.5
    results["clearance_m"][:, 4:] = -0.1
    results["overlap_kind"][0, 4:] = ContactKind.FRONT
    results["overlap_at_fault"][0, 4:] = True
    first, second = mined_records(_extras(2), results, 1, RULES)
    assert (first["offence_tick"], first["contact_kind"], first["at_fault"]) == (9, "FRONT", True)
    assert (second["contact_kind"], second["at_fault"]) == ("NONE", False)


def test_by_default_touching_or_crossing_a_border_is_an_offence() -> None:
    results = _results(3)
    results["border_m"][0, 9:] = 0.01
    results["border_m"][1, 9:] = 0.0
    results["border_m"][2, 9:] = -0.01
    near, *hits = mined_records(_extras(3), results, 1, MiningRules())
    assert near["outcome"] == "clean"
    assert [(hit["offence"], hit["offence_tick"]) for hit in hits] == [("road_border", 9)] * 2


def test_a_frame_served_on_several_credited_ticks_is_credited_once() -> None:
    results = _results(1)
    results["frame"][0, 5:7] = 5
    results["clearance_m"][0, 9:] = -0.1
    (record,) = mined_records(_extras(1), results, 1, RULES)
    assert [(c["tick"], c["frame"]) for c in record["credited"]] == [(4, 4), (5, 5), (7, 7)]


def test_mpd_counts_each_clean_start_route_once_by_its_first_offence() -> None:
    records = [
        {"outcome": "clean", "driven_m": 600.0},
        {"outcome": "offence", "driven_m": 200.0, "offence": "collision", "at_fault": True},
        {"outcome": "offence", "driven_m": 100.0, "offence": "collision", "at_fault": False},
        {
            "outcome": "offence_before_credit_window",
            "driven_m": 100.0,
            "offence": "road_border",
            "at_fault": None,
        },
        {"outcome": "start_not_clean", "driven_m": 900.0},
    ]
    table = mpd(records)

    assert (table["routes"], table["km"]) == (4, pytest.approx(1.0))
    assert {kind: value["routes"] for kind, value in table["offences"].items()} == {
        "collision": 2,
        "collision_at_fault": 1,
        "road_border": 1,
        "any": 3,
        "any_at_fault": 2,
    }
    assert table["offences"]["any_at_fault"]["km_per_offence"] == pytest.approx(0.5)
    assert mpd(records[:1])["offences"]["any"]["km_per_offence"] is None


def test_a_mining_job_writes_one_record_per_route_beside_the_report(tmp_path) -> None:
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 4).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 0.4},
        "mining": {"credit_gap_ticks": 1, "credit_width_ticks": 1, "label": {}},
    }
    ranks = [tmp_path / f"rank{rank}" for rank in range(2)]
    for rank, directory in enumerate(ranks):
        source, rules = build_job(config, "cpu")
        run_rank(source, rules, directory, rank, 2)
    merge_ranks(ranks, tmp_path / "merged")

    segments = [
        json.loads(line) for line in (tmp_path / "merged/segments.jsonl").read_text().splitlines()
    ]
    mined = [
        json.loads(line) for line in (tmp_path / "merged/mined.jsonl").read_text().splitlines()
    ]
    assert sorted(record["route"] for record in mined) == sorted(row["route"] for row in segments)
    assert all(
        record["outcome"] in {"clean", "offence", "start_not_clean", "offence_before_credit_window"}
        for record in mined
    )
    index = json.loads((tmp_path / "merged/mined_scenes/index.json").read_text())
    assert index["samples"] == []
    summary = json.loads((tmp_path / "merged/summary.json").read_text())
    assert summary["mpd"] == mpd(mined)
    with pytest.raises(ValueError, match="unknown mining keys"):
        build_job(config | {"mining": {"margin": 1}}, "cpu")
    with pytest.raises(ValueError, match="unknown mining.label keys"):
        build_job(config | {"mining": {"label": {"clearance": 1}}}, "cpu")
    with pytest.raises(ValueError, match="border_margin_m 2.0 is outside"):
        build_job(config | {"mining": {"border_margin_m": 2.0}}, "cpu")

    unlabelled = config | {"mining": {"credit_gap_ticks": 1, "credit_width_ticks": 1}}
    for rank, directory in enumerate(ranks):
        source, rules = build_job(unlabelled, "cpu")
        run_rank(source, rules, directory, rank, 2)
    merge_ranks(ranks, tmp_path / "merged")
    assert (tmp_path / "merged/mined.jsonl").exists()
    assert "mpd" in json.loads((tmp_path / "merged/summary.json").read_text())
    assert not (tmp_path / "merged/mined_scenes").exists()
    assert not any((directory / "mined_scenes").exists() for directory in ranks)

    plain = {key: value for key, value in config.items() if key != "mining"}
    for rank, directory in enumerate(ranks):
        source, rules = build_job(plain, "cpu")
        run_rank(source, rules, directory, rank, 2)
    merge_ranks(ranks, tmp_path / "merged")
    assert not (tmp_path / "merged/mined.jsonl").exists()
    assert not (tmp_path / "merged/mined_scenes").exists()
    assert not any((ranks[rank] / f"mined_{rank}.jsonl").exists() for rank in range(2))
    assert not any((directory / "mined_scenes").exists() for directory in ranks)


def _mine_drifting(tmp_path, *, edit=None, interval_ns=100_000_000, start=10, **changes):
    """Mine a driver drifting into the standing car of a fixture recording (rewritten by `edit`)
    from row `start`, the job config updated by `changes`: its one mining record, the training
    Scenes and the dataset profile.
    """
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.datalist import identified
    from tests.fixtures.scene import edit_recording, make_scene, window_manifest

    root = tmp_path / "root"
    scene_dir = make_scene(root, interval_ns=interval_ns)
    if edit is not None:
        edit_recording(scene_dir, edit)
    listing = tmp_path / "list.json"
    identified(
        root, [(scene_dir.relative_to(root).as_posix(), start)], manifest=window_manifest(2, 1)
    ).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {
            "factory": "tests.fixtures.closed_loop:drifting_driver",
            "kwargs": {"lateral_mps": 0.6},
        },
        "simulator": {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 8.0},
        "mining": {"label": {"horizon_s": 4.0}},
    } | changes
    source, rules = build_job(config, "cpu")
    run_rank(source, rules, tmp_path / "out", 0, 1)
    merge_ranks([tmp_path / "out"], tmp_path / "out")
    (record,) = [
        json.loads(line) for line in (tmp_path / "out/mined.jsonl").read_text().splitlines()
    ]
    with SceneSource(tmp_path / "out/mined_scenes") as mined:
        scenes = [mined.get_scene(i) for i in range(len(mined))]
    metadata = json.loads((tmp_path / "out/mined_scenes/metadata.json").read_text())
    return record, scenes, metadata["profile"]


def test_every_credited_frame_gets_a_label_decision_and_the_kept_ones_a_scene(tmp_path) -> None:
    """A driver drifting into the standing car: its credited frames each carry a label decision, the
    Scene dataset lists exactly the kept ones, and a kept Scene is its recorded window with the
    label's horizon of future rows around the simulated ego, the recorded turn indicators on its
    future rows and no sensor payloads.
    """
    from e2e_devkit.evaluation.closed_loop.label_repair import LABEL_DECISIONS

    record, scenes, profile = _mine_drifting(tmp_path)

    assert (record["outcome"], record["offence"]) == ("offence", "collision")
    assert record["credited"]
    assert all(entry["label"] in LABEL_DECISIONS for entry in record["credited"])
    kept = [entry for entry in record["credited"] if entry["label"] == "kept"]
    assert kept and [scene.scene_metadata.scene_id for scene in scenes] == [
        entry["scene_id"] for entry in kept
    ]
    assert profile == {"mode": "window", "grid": {"interval_ns": 100_000_000}}
    scene = scenes[0]
    current = scene.current_index
    assert len(scene.timestamps_ns) - current - 1 == 40
    assert scene.scene_metadata.tags == ("mined:collision",)
    np.testing.assert_allclose(scene.ego.poses[current], 0.0, atol=1e-9)
    lateral = np.asarray(scene.ego.poses[current:, 1])
    assert lateral[-1] < -0.3 and (np.diff(lateral) <= 1e-9).all()
    rows = kept[0]["row"] + 1 + np.arange(40)
    np.testing.assert_array_equal(scene.ego.turn_indicators[current + 1 :], rows % 3)
    assert scene.cameras is None and scene.lidar is None


def test_a_label_over_an_unobserved_object_row_is_not_kept(tmp_path) -> None:
    """Row 51 of the fixture is observed with no objects, and a label over it can be kept; made
    unobserved, every label that crosses it and was not refused for its recorded rows is
    `unobserved_agents`, and the rest keep their decision.
    """
    from dataclasses import replace

    def unobserved(scene):
        available = np.asarray(scene.annotations.available).copy()
        available[51] = False
        return replace(scene, annotations=replace(scene.annotations, available=available))

    observed, _, _ = _mine_drifting(tmp_path / "observed")
    edited, _, _ = _mine_drifting(tmp_path / "unobserved", edit=unobserved)

    recorded = {"no_recorded_history", "no_recorded_future"}
    crossing = [
        before["row"] < 51 <= before["row"] + 40 and before["label"] not in recorded
        for before in observed["credited"]
    ]
    assert any(
        cross and before["label"] == "kept"
        for cross, before in zip(crossing, observed["credited"], strict=True)
    )
    for cross, before, after in zip(
        crossing, observed["credited"], edited["credited"], strict=True
    ):
        assert after["label"] == ("unobserved_agents" if cross else before["label"])


def test_a_label_the_recording_cannot_give_is_not_kept_and_the_route_is_still_judged(
    tmp_path,
) -> None:
    """A 4 s episode from row 10 whose labels reach past its end, and the recording loses its ego
    velocity on row 55, which only the labels read: the route is judged and mined as before, and
    its credited frames that were not refused for their recorded rows are `unreadable_recording`.
    """
    from dataclasses import replace

    def no_velocity(scene):
        velocities = np.array(scene.ego.velocities_3d, dtype=np.float64, copy=True)
        velocities[55] = np.nan
        return replace(scene, ego=replace(scene.ego, velocities_3d=velocities))

    simulator = {"replan_steps": 1, "goal_reach_m": 0.5, "episode_s": 4.0}
    record, scenes, _ = _mine_drifting(tmp_path, edit=no_velocity, simulator=simulator)
    rows = (tmp_path / "out/segments.jsonl").read_text().splitlines()

    assert (len(rows), record["outcome"]) == (1, "offence")
    recorded = {"no_recorded_history", "no_recorded_future"}
    labels = {entry["label"] for entry in record["credited"]} - recorded
    assert labels == {"unreadable_recording"} and scenes == []


def test_a_frame_served_before_the_driver_knew_its_whole_history_is_no_recorded_history(
    tmp_path,
) -> None:
    """An episode from row 8 with a 31-row history and a driver faster than the recording: its
    served frames run ahead of its ticks, so a frame with 30 recorded rows before it is
    `no_recorded_history` while its tick's driver still had masked rows (fewer than 31 known, 9
    on the first tick and one more per tick), and judged from the first tick it knew all 31.
    """
    driver = {
        "factory": "tests.fixtures.closed_loop:drifting_driver",
        "kwargs": {"lateral_mps": 1.0, "forward_mps": 6.5, "history_frames": 30},
    }
    mining = {"credit_gap_ticks": 0, "credit_width_ticks": 3, "label": {"agent_clearance_m": 0.0}}
    record, _, _ = _mine_drifting(tmp_path, start=8, driver=driver, mining=mining)

    credited = record["credited"]
    assert all(entry["row"] >= 30 for entry in credited)
    assert any(8 + 1 + entry["tick"] < 31 for entry in credited)
    assert any(8 + 1 + entry["tick"] >= 31 for entry in credited)
    for entry in credited:
        masked = 8 + 1 + entry["tick"] < 31
        assert (entry["label"] == "no_recorded_history") == masked


@pytest.mark.parametrize(
    ("gap_m", "decision"),
    [(0.01, "kept"), (0.0, "label_near_border"), (-0.01, "label_near_border")],
)
def test_by_default_a_label_touching_or_crossing_a_border_is_near_it(gap_m, decision) -> None:
    """The simulated ego drives on its recording, straight along x, so its label does too; a road
    border runs along the left side of its 2 m wide box, `gap_m` away.
    """
    from e2e_devkit.evaluation.closed_loop.label_repair import LABEL_DECISIONS, _judged

    steps, dt, speed = 40, 0.1, 10.0
    pose = torch.zeros(1, 1 + steps, 4, dtype=torch.float64)
    pose[0, :, 0], pose[0, :, 2] = speed * dt * torch.arange(1 + steps), 1.0
    recorded = {
        "pose": pose,
        "speed": torch.full((1, 1 + steps), speed, dtype=torch.float64),
        "yaw_rate": torch.zeros(1, 1 + steps, dtype=torch.float64),
        "agents": torch.zeros(1, steps, 1, 4, dtype=torch.float64),
        "agent_shape": torch.zeros(1, steps, 1, 2, dtype=torch.float64),
        "absent": torch.ones(1, steps, 1, dtype=torch.bool),
        "observed": torch.ones(1, steps, dtype=torch.bool),
        "ego_shape": torch.tensor([[4.0, 5.0, 2.0, 3.0, 1.0]], dtype=torch.float64),
    }
    side = 1.0 + gap_m
    source = SimpleNamespace(
        borders=torch.tensor([[[-20.0, side], [80.0, side]]], dtype=torch.float64),
        border_heights=torch.zeros(1, dtype=torch.float64),
        poses=pose[0],
        ground=np.zeros((1 + steps, 4)),
    )

    _, decided = _judged(
        recorded,
        pose[:, 0],
        recorded["speed"][:, 0],
        MiningRules(),
        LabelRules(),
        dt,
        [source],
        torch.zeros(1, dtype=torch.long),
    )

    assert LABEL_DECISIONS[int(decided[0])] == decision


def test_a_label_behind_its_recording_on_a_slope_stands_on_the_ground_under_it() -> None:
    """The recording climbs a 10 % grade at 1 m per row and the label starts 10 m behind it, closing
    the gap: each label step reads the height under its own position, not the recorded row of its
    time; with the ground unknown from row 40 on, the late steps find none and the label is
    reported without ground.
    """
    from e2e_devkit.evaluation.closed_loop.label_repair import _label_ground

    lead, steps = 30, 40
    x = torch.arange(-lead, steps + 1, dtype=torch.float64) + 30.0
    route = torch.zeros(1, len(x), 4, dtype=torch.float64)
    route[0, :, 0], route[0, :, 2] = x, 1.0
    ground = torch.zeros(1, len(x), 4, dtype=torch.float64)
    ground[0, :, 0], ground[0, :, 3] = 0.1 * x, 1.0
    label = torch.zeros(1, steps, 4, dtype=torch.float64)
    label[0, :, 0] = 20.0 + torch.linspace(1.0, 50.0, steps, dtype=torch.float64)
    label[0, :, 2] = 1.0

    under, found = _label_ground(label, route, ground, lead)

    torch.testing.assert_close(under[0, :, 0], 0.1 * label[0, :, 0])
    assert (under[0, :, 3] == 1.0).all() and found.tolist() == [True]
    ground[0, 40:, :] = float("nan")
    assert _label_ground(label, route, ground, lead)[1].tolist() == [False]


def test_a_kept_scene_keeps_hazard_lights_on_its_future_rows(tmp_path) -> None:
    from dataclasses import replace

    from t4scene.data.ego import TurnIndicator

    def hazard(scene):
        turns = np.full(len(scene.timestamps_ns), TurnIndicator.HAZARD)
        return replace(scene, ego=replace(scene.ego, turn_indicators=turns))

    _, scenes, _ = _mine_drifting(tmp_path, edit=hazard)

    assert scenes
    for scene in scenes:
        assert (scene.ego.turn_indicators[scene.current_index + 1 :] == TurnIndicator.HAZARD).all()


def test_a_kept_scene_shows_the_steering_bias_on_its_history_and_not_its_label(tmp_path) -> None:
    """The drifting driver ignores the steering angle, so a biased route drives as the plain one:
    its Scenes differ only by the bias on the history rows.
    """
    _, plain, _ = _mine_drifting(tmp_path / "plain")
    _, biased, _ = _mine_drifting(tmp_path / "biased", perturbations=[{"steering_bias_rad": 0.2}])

    assert plain and len(plain) == len(biased)
    for before, after in zip(plain, biased, strict=True):
        history = before.current_index + 1
        steer = np.asarray(after.ego.tire_steering_angles) - before.ego.tire_steering_angles
        np.testing.assert_allclose(steer[:history], 0.2, atol=1e-9)
        np.testing.assert_allclose(steer[history:], 0.0, atol=1e-9)


def test_mined_scenes_take_the_frame_interval_of_their_input(tmp_path) -> None:
    record, scenes, profile = _mine_drifting(
        tmp_path,
        interval_ns=200_000_000,
        simulator={"replan_steps": 1, "episode_s": 8.0},
        mining={"credit_gap_ticks": 7, "credit_width_ticks": 7, "label": {"horizon_s": 8.0}},
    )

    assert profile == {"mode": "window", "grid": {"interval_ns": 200_000_000}}
    assert any(entry["label"] == "kept" for entry in record["credited"])
    assert scenes and all(
        len(scene.timestamps_ns) - scene.current_index - 1 == 40 for scene in scenes
    )


def test_label_settings_are_checked_before_any_rollout(tmp_path) -> None:
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.job import build_job
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(listing)
    config = {
        "input": {"data_list": str(listing)},
        "driver": {"factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"},
        "simulator": {"replan_steps": 1, "episode_s": 0.4},
    }
    for label, message in (
        ({"agent_clearance_m": float("nan")}, "agent_clearance_m"),
        ({"horizon_s": float("nan")}, "horizon_s"),
        ({"agent_clearance_m": -0.1}, "agent_clearance_m"),
        ({"horizon_s": 0.04}, "horizon_s 0.04 s is not a whole number of 0.1 s steps"),
        ({"horizon_s": 0.25}, "horizon_s 0.25 s is not a whole number of 0.1 s steps"),
    ):
        with pytest.raises(ValueError, match=message):
            build_job(config | {"mining": {"label": label}}, "cpu")


def _whole_route(tmp_path, driver, mining, ranges=((10, 100),)):
    """The pieces `(start row, ticks, offence tick)` of a drifting driver over the routes `ranges` `(start row, rows)` of the fixture recording (0.5 m a row), by default one from row 10 to 110, restarting under `mining`."""
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.data.t4.datalists import RangeDataList
    from e2e_devkit.data.t4.references import RangeRef
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank
    from tests.fixtures.closed_loop import closed_loop_listing

    listing = closed_loop_listing(tmp_path, 1)
    path = tmp_path / "routes.json"
    RangeDataList(
        listing.dataset, [RangeRef(listing.scene_dirs[0], start, rows) for start, rows in ranges]
    ).write(path)
    config = {
        "input": {"data_list": str(path)},
        "driver": {"factory": "tests.fixtures.closed_loop:drifting_driver", "kwargs": driver},
        "simulator": {"perception_mode": "replayer", "goal_reach_m": 0.5},
        "pass_conditions": {"default": {"goal_reach": False}},
        "mining": mining,
    }
    source, rules = build_job(config, "cpu")
    run_rank(source, rules, tmp_path / "out", 0, 1)
    merge_ranks([tmp_path / "out"], tmp_path / "out")
    read = [
        sorted(
            (json.loads(line) for line in (tmp_path / f"out/{name}.jsonl").open()),
            key=lambda record: record["start_row"],
        )
        for name in ("segments", "mined")
    ]
    return [
        (piece["start_row"], piece["n_steps_run"], record.get("offence_tick"))
        for piece, record in zip(*read, strict=True)
    ]


def test_a_whole_route_starts_again_after_an_offence_and_when_its_ego_leaves_the_recording(
    tmp_path,
) -> None:
    """With a 0.5 s (5-row) gap: a drifting driver hits the standing car and its route starts again 5 rows after the frame of the offence; a driver at 2 m/s falls 3 m behind the 5 m/s recording and starts again 5 rows after the last frame served; one at 8 m/s gets 3 m ahead and starts again 5 rows after the row its ego reached; without `max_lead_m` that driver runs the route in one piece."""
    gap = {"restart_gap_s": 0.5}
    hit = _whole_route(tmp_path / "hit", {"lateral_mps": 0.6}, gap)
    assert hit[0][2] is not None and hit[1][0] == 10 + hit[0][2] + 5

    slow = _whole_route(
        tmp_path / "slow", {"lateral_mps": 0.0, "forward_mps": 2.0}, gap | {"max_lag_m": 3.0}
    )
    assert len(slow) > 3
    for (start, ticks, _), (after, _, _) in zip(slow, slow[1:], strict=False):
        assert after == start + ticks - 1 + 5

    fast = {"lateral_mps": 0.0, "forward_mps": 8.0}
    ahead = _whole_route(tmp_path / "ahead", fast, gap | {"max_lead_m": 3.0})
    assert len(ahead) > 3
    for (start, ticks, _), (after, _, _) in zip(ahead, ahead[1:], strict=False):
        assert after > start + ticks - 1 + 5
    assert len(_whole_route(tmp_path / "free", fast, gap)) == 1


def test_a_route_that_starts_again_on_another_route_s_first_row_keeps_its_own_identity(
    tmp_path,
) -> None:
    slow = {"lateral_mps": 0.0, "forward_mps": 2.0}
    mining = {"restart_gap_s": 0.5, "max_lag_m": 3.0}
    pieces = _whole_route(tmp_path, slow, mining, ranges=((10, 40), (25, 40)))
    starts = [start for start, _, _ in pieces]
    assert starts.count(25) == 2
    routes = [json.loads(line)["route"] for line in (tmp_path / "out/segments.jsonl").open()]
    assert len(set(routes)) == len(routes)
