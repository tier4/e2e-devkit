"""evaluate-executed-scenes judges stored runs of tagged recordings with the evaluators of a YAML file."""

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import yaml
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.cli import main
from e2e_devkit.common.provenance import devkit_stamp
from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.evaluation.closed_loop import executed_scenes
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginEvaluator
from e2e_devkit.evaluation.runtime.scoring_identity import scoring_identity
from tests.evaluation.closed_loop.test_yielding import eager_run
from tests.evaluation.closed_loop.test_yielding import recording as yield_recording
from tests.fixtures.lead_departure import LEAD_NS, setting_off
from tests.fixtures.margin import (
    DT,
    RIGHT,
    ROUTE_ROAD,
    SHOULDER,
    TICKS,
    ego_poses,
    lane_change,
    pull_out_poses,
    road_user,
    route,
    routed,
    routed_recording,
    scene,
    swerve,
)

EVALUATORS = {
    "margin": {"type": "margin"},
    "lane_goal": {"type": "lane_goal"},
    "yield_crossing": {"type": "yield_crossing"},
    "lead_departure": {"type": "lead_departure"},
}


def case_tags(run, label, level, *, start_row=0, window_rows=None, extra=()):
    """The case tags of `label` for the episode from row `start_row` of `run` over `window_rows` rows (all the rest by default)."""
    rows = run.timestamps_ns
    interval = int(rows[1] - rows[0])
    end = rows[-1] + interval if window_rows is None else rows[start_row + window_rows]
    return (
        f"label:{label}",
        f"difficulty:{label}={level}",
        f"episode_start_ns:{int(rows[start_row])}",
        f"episode_end_ns:{int(end)}",
        *extra,
    )


def stored(tmp_path, recorded, tags, runs, evaluators=EVALUATORS, *, mode="window"):
    """The command's argv over `recorded` stored with `tags` and the runs `runs` (name to Scene) stored as models' runs."""
    datasets = {
        "recorded": replace(recorded, scene_metadata=replace(recorded.scene_metadata, tags=tags))
    }
    datasets |= {f"model-{name}": run for name, run in runs.items()}
    for name, run in datasets.items():
        writer = SceneDatasetWriter(
            tmp_path / name,
            profile={
                "mode": mode,
                "grid": {"interval_ns": int(run.timestamps_ns[1] - run.timestamps_ns[0])},
            },
        )
        writer.write(run, name="episode")
        writer.finish()
    (tmp_path / "evaluators.yaml").write_text(yaml.safe_dump({"evaluators": evaluators}))
    argv = ["evaluate-executed-scenes", "--recorded", str(tmp_path / "recorded")]
    for name in runs:
        argv += ["--execution", f"{name}={tmp_path / f'model-{name}'}"]
    return [
        *argv,
        "--evaluators",
        str(tmp_path / "evaluators.yaml"),
        "--output-dir",
        str(tmp_path / "out"),
        "--device",
        "cpu",
    ]


def results(tmp_path):
    return json.loads((tmp_path / "out" / "results_0.json").read_text())


@pytest.mark.parametrize("mode", ["window", "range"])
def test_the_command_judges_each_models_run_by_the_recordings_tags(tmp_path, mode):
    raw = routed_recording()
    tags = case_tags(raw, "lane_change", "normal", window_rows=80)
    assert main(stored(tmp_path, raw, tags, {"a": raw, "b": raw}, mode=mode)) == 0
    record = results(tmp_path)
    # A rank record of this run, naming the devkit and the judges' settings it judged with.
    assert (record["rank"], record["world_size"], record["devkit"]) == (0, 1, devkit_stamp())
    assert record["scoring_identity"] == scoring_identity(EVALUATORS)
    (case,) = record["judged"]
    assert (case["label"], case["difficulty"], case["judge"]) == ("lane_change", "normal", "margin")
    assert case["aliases"] == {"last": "first"}
    assert {name: model["passed"] for name, model in case["models"].items()} == {
        "a": False,
        "b": False,
    }
    # A normal lane change has a lane goal too: this run stays in its lane.
    assert (
        case["models"]["a"]["lane_goal"]["diagnostics"]["lane_goal"]["failure"]
        == "not_in_target_lane"
    )


@pytest.mark.parametrize("start_row", [0, 3])
def test_the_command_lists_the_observations_each_models_join_dropped(tmp_path, start_row):
    # Model b's run shows "last" once on stored row 5, a row before "first" ends (row 6), and
    # again from row 8: the join drops that lone observation, and the result lists it with its
    # public ID. Its tick is counted from the episode's first row, its time is row 5's.
    raw = routed_recording()
    pieces = [
        road_user("first", PerceptionLabelV1.CAR, 9.0, RIGHT, ticks=range(7)),
        road_user("last", PerceptionLabelV1.CAR, 9.0, RIGHT, ticks=[5, 8, 9]),
    ]
    lone = routed(scene(ego_poses(lateral=lambda t: np.full_like(t, RIGHT)), pieces))
    tags = case_tags(raw, "lane_change", "normal", start_row=start_row)
    assert main(stored(tmp_path, raw, tags, {"a": raw, "b": lone})) == 0
    (case,) = results(tmp_path)["judged"]
    assert case["dropped_switch_rows"] == {
        "a": [],
        "b": [
            {
                "track_id": "last",
                "owner": "first",
                "tick": 5 - start_row,
                "timestamp_ns": int(raw.timestamps_ns[5]),
            }
        ],
    }


def test_the_rows_before_the_episode_start_are_cut_from_the_recording_and_every_run(tmp_path):
    cut = replace(routed_recording(), current_index=3).slice_time(3, TICKS)
    whole = routed_recording()
    (tmp_path / "cut").mkdir()
    (tmp_path / "whole").mkdir()
    assert (
        main(
            stored(
                tmp_path / "cut",
                cut,
                case_tags(cut, "lane_change", "normal", window_rows=60),
                {"a": cut},
            )
        )
        == 0
    )
    tags = case_tags(whole, "lane_change", "normal", start_row=3, window_rows=60)
    assert main(stored(tmp_path / "whole", whole, tags, {"a": whole})) == 0
    (a,), (b,) = results(tmp_path / "cut")["judged"], results(tmp_path / "whole")["judged"]
    assert a["models"] == b["models"]
    diagnostics = b["models"]["a"]["result"]["diagnostics"]["margin"]
    assert (diagnostics["recorded_rows"], diagnostics["executed_rows"]) == (TICKS - 3, TICKS - 3)


def test_an_easy_lane_change_is_judged_on_its_margin_and_its_lane_goal(tmp_path):
    def stays(raw):  # model b keeps its lane
        poses = ego_poses(lateral=lambda t: np.full_like(t, RIGHT))
        return replace(raw, ego=type(raw.ego).from_planar(poses=poses, shape=raw.ego.shape))

    # A lane change on a route whose preferred lane shifts left.
    raw = scene(ego_poses(), map_data=ROUTE_ROAD, routes=route(11, 22))
    tags = case_tags(raw, "lane_change", "easy")
    evaluators = {"safety": {"type": "margin"}, "goal": {"type": "lane_goal"}}
    assert main(stored(tmp_path, raw, tags, {"a": raw, "b": stays(raw)}, evaluators)) == 0
    (case,) = results(tmp_path)["judged"]
    assert {name: m["passed"] for name, m in case["models"].items()} == {"a": True, "b": False}
    assert {name: m["lane_goal"]["passed"] for name, m in case["models"].items()} == {
        "a": True,
        "b": False,
    }
    assert case["scenario"]["lane_goal"] is True


def _pull_out(t):
    """Standing at the kerb for 3 s, then out to the right."""
    x = np.where(t < 3.0, 0.0, 0.75 * (t - 3.0) ** 2)
    u = np.clip((t - 4.0) / 3.0, 0.0, 1.0)
    y = 2.6 - 0.85 * (3 * u**2 - 2 * u**3)
    yaw = np.arctan2(np.gradient(y), np.maximum(np.gradient(x), 1e-6))
    return np.column_stack([x, y, yaw])


#: A move the turn indicator is scored on: its tags, its poses, its route and its side.
SIGNALLED = {
    "lane_change": (
        ("ego_maneuver:lane_change_left",),
        ego_poses(lateral=lambda t: lane_change(t, 5.0, 7.0)),
        route(11, 22),
        "left",
    ),
    "object_avoidance": ((), ego_poses(lateral=swerve), route(11, 12), "left"),
    "pull_out": ((), _pull_out(np.arange(TICKS) * DT), route(21, 22), "right"),
}


def _with_and_without_the_signal(tmp_path, raw, tags, runs):
    """The one judged case of the command without and with turn_indicator_on, and each run's score."""
    judged = []
    for name, extra in (("without", {}), ("with", {"signal": {"type": "turn_indicator_on"}})):
        (tmp_path / name).mkdir()
        assert main(stored(tmp_path / name, raw, tags, runs, {**EVALUATORS, **extra})) == 0
        judged += results(tmp_path / name)["judged"]
    without, scored = judged
    return without, scored, {m: v.pop("turn_indicator_on") for m, v in scored["models"].items()}


@pytest.mark.parametrize("label", SIGNALLED)
def test_a_moves_turn_indicator_is_timed_and_never_changes_its_verdict(tmp_path, label):
    extra, poses, preferred, side = SIGNALLED[label]

    def run(turns, poses=poses):
        executed = scene(poses, map_data=ROUTE_ROAD, routes=preferred)
        return replace(executed, ego=replace(executed.ego, turn_indicators=turns))

    def signalled(first_row):
        rows = np.arange(TICKS)
        return np.where(rows >= first_row, 2 if side == "left" else 3, 1)

    raw = run(signalled(0))
    stays = poses.copy()
    stays[:] = poses[0]
    runs = {
        "driver": raw,
        "never": run(signalled(TICKS)),
        "no_signal_data": run(None),
        "stands": run(signalled(0), stays),
    }
    tags = case_tags(raw, label, "normal", extra=extra)
    without, judged, scores = _with_and_without_the_signal(tmp_path, raw, tags, runs)
    assert judged == without
    timing = {name: score["metrics"]["timing_score"] for name, score in scores.items()}
    assert timing == {"driver": 1.0, "never": 0.0, "no_signal_data": None, "stands": None}
    assert scores["driver"]["diagnostics"]["turn_indicator_on"]["side"] == side


@pytest.mark.parametrize("sides", [(), ("left", "right")])
def test_a_lane_change_without_one_side_keeps_its_verdict_and_says_why_it_has_no_timing(
    tmp_path, sides
):
    _, poses, preferred, _ = SIGNALLED["lane_change"]
    raw = scene(poses, map_data=ROUTE_ROAD, routes=preferred)
    extra = tuple(f"ego_maneuver:lane_change_{side}" for side in sides)
    tags = case_tags(raw, "lane_change", "normal", extra=extra)
    without, judged, scores = _with_and_without_the_signal(tmp_path, raw, tags, {"driver": raw})
    assert judged == without
    assert scores["driver"]["diagnostics"]["turn_indicator_on"]["undecided"] == "no_side"


def test_the_turn_indicator_is_scored_on_the_rows_of_the_episode(tmp_path):
    # Before its episode the recorded drive is 2.5 m further left: from there, its furthest shift
    # is to the right.
    poses = ego_poses(lateral=swerve)
    poses[:5, 1] += 2.5
    raw = scene(poses, map_data=ROUTE_ROAD, routes=route(11, 12))
    raw = replace(raw, ego=replace(raw.ego, turn_indicators=np.full(TICKS, 2)))
    tags = case_tags(raw, "object_avoidance", "normal", start_row=5, window_rows=60)
    _, _, scores = _with_and_without_the_signal(tmp_path, raw, tags, {"driver": raw})
    d = scores["driver"]["diagnostics"]["turn_indicator_on"]
    assert (d["window_rows"], d["rows"], d["side"]) == (60, 60, "left")
    assert 3.0 < d["ref_s"] < 3.4  # 0.5 s sooner than from the Scene's first row


def test_the_yield_judge_picks_once_and_scores_each_models_run(tmp_path):
    raw = yield_recording()
    tags = case_tags(raw, "vehicle_yield", "normal")
    assert main(stored(tmp_path, raw, tags, {"a": raw, "b": eager_run()})) == 0
    (case,) = results(tmp_path)["judged"]
    assert case["judge"] == "yield_crossing"
    assert case["pick"]["target_track_ids"] == ["car"]
    assert case["pick"]["final_track_id"] == "car"
    assert {name: m["passed"] for name, m in case["models"].items()} == {"a": True, "b": False}
    assert case["dropped_switch_rows"] == {"a": [], "b": []}


def test_a_label_without_an_evaluator_is_left_out_and_a_missing_run_has_no_result(tmp_path):
    raw = routed_recording()
    tags = case_tags(raw, "lane_change", "normal") + (
        "label:pedestrian_yield",
        "difficulty:pedestrian_yield=normal",
    )
    evaluators = {"margin": {"type": "margin"}, "lane_goal": {"type": "lane_goal"}}
    argv = stored(tmp_path, raw, tags, {"a": raw}, evaluators=evaluators)
    assert main(argv) == 0
    out = results(tmp_path)
    assert out["unjudged_labels"] == {
        raw.scene_metadata.scene_id: ["pedestrian_yield (no yield_crossing)"]
    }
    assert set(out["judged"][0]["models"]) == {"a"}


@pytest.mark.parametrize("extra", [(), (f"lead_departure_ns:{10**360}",)])
def test_refused_departure_keeps_the_lane_change_verdict(tmp_path, extra):
    """One bad label must not remove another judge's result for the same drive."""
    raw = routed_recording()
    tags = case_tags(raw, "lane_change", "normal") + (
        "label:departure_with_lead_vehicle",
        "difficulty:departure_with_lead_vehicle=normal",
        *extra,
    )
    assert main(stored(tmp_path, raw, tags, {"a": raw})) == 1
    out = results(tmp_path)
    assert out["judged"][0]["models"]["a"]["passed"] is False
    assert "lead_departure_ns" in out["refused"][raw.scene_metadata.scene_id][0]


def test_a_run_the_join_refuses_is_named_and_the_rest_is_written(tmp_path):
    raw = routed_recording()

    def wider(run):  # model b's run is stored with another ego shape
        return replace(run, ego=replace(run.ego, shape=replace(run.ego.shape, width=2.1)))

    argv = stored(
        tmp_path, raw, case_tags(raw, "lane_change", "normal"), {"a": raw, "b": wider(raw)}
    )
    assert main(argv) == 1
    out = results(tmp_path)
    assert out["judged"] == []
    ((reason,),) = out["refused"].values()
    assert "execution must use the recorded ego shape" in reason


@pytest.mark.parametrize("level", ["easy", "normal"])
def test_a_case_with_a_lane_goal_needs_a_lane_goal_evaluator(tmp_path, level):
    raw = scene(ego_poses(), map_data=ROUTE_ROAD, routes=route(11, 22))
    argv = stored(
        tmp_path,
        raw,
        case_tags(raw, "lane_change", level),
        {"a": raw},
        evaluators={"margin": {"type": "margin"}},
    )
    assert main(argv) == 1
    assert "needs a lane_goal evaluator" in next(iter(results(tmp_path)["refused"].values()))[0]


@pytest.mark.parametrize("level", ["easy", "normal"])
def test_a_case_with_a_lane_goal_without_a_route_is_refused_not_raised(tmp_path, level):
    raw = scene(ego_poses(), map_data=ROUTE_ROAD)
    argv = stored(
        tmp_path,
        raw,
        case_tags(raw, "lane_change", level),
        {"a": raw},
        evaluators={"margin": {"type": "margin"}, "lane_goal": {"type": "lane_goal"}},
    )
    assert main(argv) == 1
    refused = next(iter(results(tmp_path)["refused"].values()))[0]
    assert "lane_goal needs the recording's route on its first row" in refused


def test_a_file_with_two_evaluators_of_one_type_is_refused(tmp_path, capsys):
    raw = routed_recording()
    argv = stored(
        tmp_path,
        raw,
        case_tags(raw, "lane_change", "normal"),
        {"a": raw},
        evaluators={"one": {"type": "margin"}, "two": {"type": "margin"}},
    )
    assert main(argv) == 2
    assert "at most one evaluator of each type" in capsys.readouterr().err


def test_an_evaluators_file_that_holds_no_object_is_refused(tmp_path, capsys):
    raw = routed_recording()
    argv = stored(tmp_path, raw, case_tags(raw, "lane_change", "normal"), {"a": raw})
    (tmp_path / "evaluators.yaml").write_text("[1]\n")
    assert main(argv) == 2
    assert "must hold an object" in capsys.readouterr().err


def test_the_command_leaves_an_evaluator_error_to_the_evaluator(tmp_path, monkeypatch):
    # Only the preparation and the join refuse a case; an error inside the evaluator keeps its traceback.
    raw = routed_recording()

    def fail(_self, _inputs):
        raise ValueError("raised inside the evaluator")

    monkeypatch.setattr(MarginEvaluator, "evaluate_episode", fail)
    with pytest.raises(ValueError, match="raised inside the evaluator"):
        main(stored(tmp_path, raw, case_tags(raw, "lane_change", "normal"), {"a": raw}))


def test_a_scene_keeps_the_reason_of_every_case_it_is_refused_for(tmp_path):
    raw = routed_recording()
    tags = case_tags(raw, "lane_change", "normal")
    tags = (*tags, "label:pedestrian_yield", "difficulty:pedestrian_yield=normal")

    def wider(run):
        return replace(run, ego=replace(run.ego, shape=replace(run.ego.shape, width=2.1)))

    assert main(stored(tmp_path, raw, tags, {"a": raw, "b": wider(raw)})) == 1
    (reasons,) = results(tmp_path)["refused"].values()
    assert [reason.partition(":")[0] for reason in reasons] == ["margin", "yield_crossing"]


def test_unjudged_labels_do_not_load_extra_fields(tmp_path, monkeypatch):
    """A hard lane change adds no map or actor reads to a scored lead departure."""
    from e2e_devkit.data.t4.source import SceneSource

    raw = scene(setting_off(4.0))
    tags = case_tags(
        raw,
        "departure_with_lead_vehicle",
        "normal",
        extra=(f"lead_departure_ns:{LEAD_NS}", "label:lane_change", "difficulty:lane_change=hard"),
    )
    reads = []
    get_scene = SceneSource.get_scene

    def read(source, index, *, fields=None):
        """Capture the actual requests made to the reference and execution sources."""
        reads.append(fields)
        return get_scene(source, index, fields=fields)

    monkeypatch.setattr(SceneSource, "get_scene", read)
    assert main(stored(tmp_path, raw, tags, {"a": raw})) == 0
    report = results(tmp_path)
    assert report["judged"][0]["judge"] == "lead_departure"
    assert list(report["unjudged_labels"].values()) == [
        ["lane_change (level 'hard' is not judged)"]
    ]
    assert reads == [{"ego", "route"}] * 2


@pytest.mark.parametrize("start_row", [0, 5])
def test_a_departure_behind_a_lead_vehicle_is_judged_against_the_leads_set_off(tmp_path, start_row):
    # Model a sets off as recorded, 1.5 s after the lead (it starts 1 s after it and reaches
    # 0.5 m/s 0.5 s later); model b 1.5 s before it. With a history context of start_row rows,
    # the lead's time stays on the Scene's clock.
    raw = scene(setting_off(4.0 + 0.1 * start_row))
    lead = int(raw.timestamps_ns[0]) + LEAD_NS + s_to_ns(0.1) * start_row
    tags = case_tags(
        raw,
        "departure_with_lead_vehicle",
        "normal",
        start_row=start_row,
        window_rows=100,
        extra=(f"lead_departure_ns:{lead}",),
    )
    early = scene(setting_off(1.0 + 0.1 * start_row))
    assert main(stored(tmp_path, raw, tags, {"a": raw, "b": early})) == 0
    (case,) = results(tmp_path)["judged"]
    assert (case["judge"], case["scenario"]["lead_departure_ns"]) == ("lead_departure", lead)
    assert {name: m["passed"] for name, m in case["models"].items()} == {"a": True, "b": False}
    delays = {name: m["result"]["metrics"]["delay_s"] for name, m in case["models"].items()}
    assert delays == {"a": pytest.approx(1.5, abs=0.01), "b": pytest.approx(-1.5, abs=0.01)}
    assert (case["aliases"], case["dropped_switch_rows"]) == ({}, {"a": [], "b": []})


def test_a_departure_behind_a_lead_vehicle_the_recording_cannot_judge_is_refused(tmp_path):
    raw = scene(setting_off(-1.0))  # the recorded ego moves at the episode start
    tags = case_tags(
        raw, "departure_with_lead_vehicle", "normal", extra=(f"lead_departure_ns:{LEAD_NS}",)
    )
    assert main(stored(tmp_path, raw, tags, {"a": raw})) == 1
    ((reason,),) = results(tmp_path)["refused"].values()
    assert reason.startswith("lead_departure: the recorded ego moves at the episode start")


def test_the_recordings_check_takes_the_evaluators_standstill_speed(tmp_path):
    # The recorded ego creeps at 0.7 m/s at the episode start: standing for a set-off speed of
    # 1 m/s, so the case is judged (it reaches 1 m/s 0.3 s after it speeds up at 4 s).
    t = np.arange(120) * 0.1
    x = 0.7 * t + np.where(t > 4.0, 0.5 * (t - 4.0) ** 2, 0.0)
    raw = scene(np.column_stack([x, np.zeros(120), np.zeros(120)]))
    tags = case_tags(
        raw, "departure_with_lead_vehicle", "normal", extra=(f"lead_departure_ns:{LEAD_NS}",)
    )
    evaluators = {"lead_departure": {"type": "lead_departure", "standstill_mps": 1.0}}
    assert main(stored(tmp_path, raw, tags, {"a": raw}, evaluators=evaluators)) == 0
    (case,) = results(tmp_path)["judged"]
    assert case["models"]["a"]["result"]["metrics"]["delay_s"] == pytest.approx(1.3, abs=0.01)


def test_the_device_option_reaches_every_evaluator_but_the_cpu_judge():
    """Device-independent evaluators must not receive an unsupported device argument."""
    mapping = executed_scenes.judge_settings({"evaluators": EVALUATORS}, "cpu")
    assert "device" not in mapping["lead_departure"]
    assert {name: spec["device"] for name, spec in mapping.items() if name != "lead_departure"} == {
        "margin": "cpu",
        "lane_goal": "cpu",
        "yield_crossing": "cpu",
    }


def test_a_dataset_republished_between_ranks_is_another_run(tmp_path, capsys):
    """A run binds the datasets as they are on disk: rank 1 judging a dataset republished
    at the same path, under the same Scene ID, is refused by the report."""
    raw = routed_recording()
    argv = stored(
        tmp_path, raw, case_tags(raw, "lane_change", "normal", window_rows=80), {"a": raw}
    )
    main([*argv, "--rank", "0", "--world-size", "2"])
    shutil.rmtree(tmp_path / "model-a")
    writer = SceneDatasetWriter(
        tmp_path / "model-a", profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(scene(ego_poses(lateral=lambda t: np.full_like(t, RIGHT))), name="episode")
    writer.finish()
    main([*argv, "--rank", "1", "--world-size", "2"])
    report = [
        "closed-loop-report",
        "--results-dir",
        str(tmp_path / "out"),
        "--execution",
        f"a={tmp_path / 'model-a'}",
        "--output-dir",
        str(tmp_path / "report"),
    ]
    capsys.readouterr()
    assert main(report) == 2
    assert "different runs" in capsys.readouterr().err


def test_an_execution_given_through_a_linked_index_is_read_where_the_link_points(tmp_path):
    raw = routed_recording()
    argv = stored(
        tmp_path, raw, case_tags(raw, "lane_change", "normal", window_rows=80), {"a": raw}
    )
    (tmp_path / "aliases").mkdir()
    (tmp_path / "aliases" / "index.json").symlink_to(tmp_path / "model-a" / "index.json")
    linked = [
        f"a={tmp_path / 'aliases' / 'index.json'}" if part == f"a={tmp_path / 'model-a'}" else part
        for part in argv
    ]
    assert linked != argv
    assert main(linked) == 0
    assert results(tmp_path)["judged"]


def test_a_scene_file_changed_while_a_rank_judges_stops_the_rank(tmp_path, monkeypatch, capsys):
    import os

    from e2e_devkit.evaluation.closed_loop import executed_scenes

    raw = routed_recording()
    argv = stored(
        tmp_path, raw, case_tags(raw, "lane_change", "normal", window_rows=80), {"a": raw}
    )
    judge = executed_scenes.judge_executed_scenes

    def judged_while_republished(*args, **kwargs):
        result = judge(*args, **kwargs)
        (scene_file,) = (tmp_path / "model-a" / "scenes").iterdir()
        stat = scene_file.stat()
        os.utime(scene_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        return result

    monkeypatch.setattr(executed_scenes, "judge_executed_scenes", judged_while_republished)
    assert main(argv) == 2
    assert "changed while this rank judged it" in capsys.readouterr().err
    assert not (tmp_path / "out" / "results_0.json").exists()


def test_a_lane_goal_without_a_verdict_leaves_a_normal_scene_margins_and_an_easy_one_none(tmp_path):
    # The route keeps its lane, so the lane change has no lane goal to judge.
    raw = scene(ego_poses(), map_data=ROUTE_ROAD, routes=route(11, 12))
    scene_passed = {}
    for level in ("easy", "normal"):
        (tmp_path / level).mkdir()
        tags = case_tags(raw, "lane_change", level)
        assert main(stored(tmp_path / level, raw, tags, {"a": raw})) == 0
        model = results(tmp_path / level)["judged"][0]["models"]["a"]
        assert model["result"]["passed"] is True and model["lane_goal"]["passed"] is None
        scene_passed[level] = model["passed"]
    assert scene_passed == {"easy": None, "normal": True}


def test_a_normal_pull_out_is_judged_on_its_margin_and_its_lane_goal(tmp_path):
    raw = scene(pull_out_poses(SHOULDER), map_data=ROUTE_ROAD, routes=route(11, 12))
    assert main(stored(tmp_path, raw, case_tags(raw, "pull_out", "normal"), {"a": raw})) == 0
    (case,) = results(tmp_path)["judged"]
    model = case["models"]["a"]
    assert case["scenario"]["lane_goal"] is True and "every_road_user" not in case["scenario"]
    assert (model["passed"], model["lane_goal"]["passed"]) == (True, True)


def test_the_level_not_margins_mode_makes_an_undecided_pull_out_lane_goal_count(tmp_path):
    # Far from the route: no lane goal. An easy pull-out (margin in its roles) has no verdict.
    raw = scene(pull_out_poses(-12.0, -12.0), map_data=ROUTE_ROAD, routes=route(11, 12))
    scene_passed = {}
    for level in ("easy", "normal"):
        (tmp_path / level).mkdir()
        tags = case_tags(raw, "pull_out", level)
        assert main(stored(tmp_path / level, raw, tags, {"a": raw})) == 0
        (case,) = results(tmp_path / level)["judged"]
        model = case["models"]["a"]
        assert "every_road_user" not in case["scenario"]
        assert model["result"]["passed"] is True
        assert model["lane_goal"]["diagnostics"]["lane_goal"]["undecided"] == "starts_off_route"
        scene_passed[level] = model["passed"]
    assert scene_passed == {"easy": None, "normal": True}


@pytest.mark.parametrize(
    "kind", ["road_user_contact", "proposal_score", "turn_indicator", "lane_goal"]
)
def test_tagged_job_refuses_metrics_it_cannot_dispatch(tmp_path, capsys, kind):
    """A drive or plan metric must not silently disappear from a tagged report."""
    raw = routed_recording()
    metrics = {"metric": {"type": kind}}
    if kind == "turn_indicator":
        metrics["metric"]["expected"] = "DISABLED"
        metrics["margin"] = {"type": "margin"}
    argv = stored(
        tmp_path, raw, case_tags(raw, "lane_change", "normal"), {"a": raw}, evaluators=metrics
    )
    assert main(argv) == 2
    assert "t4e2e evaluate" in capsys.readouterr().err


def test_empty_comparison_cannot_succeed_without_a_judge(tmp_path, capsys):
    """The comparison CLI needs at least one metric even with valid recordings."""
    raw = routed_recording()
    argv = stored(tmp_path, raw, case_tags(raw, "lane_change", "normal"), {"a": raw}, evaluators={})
    assert main(argv) == 2
    assert "evaluators are required" in capsys.readouterr().err
