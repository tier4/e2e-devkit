"""MarginEvaluator on synthetic lane changes: who counts and when, collisions, the judging cut."""

import copy
import pickle

import numpy as np
import pytest
import torch
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.margin import evaluator as evaluator_module
from e2e_devkit.evaluation.evaluators.margin.evaluator import (
    MarginConfig,
    MarginEvaluator,
    MarginReference,
)
from tests.fixtures.margin import (
    DT,
    LEFT,
    RIGHT,
    TICKS,
    counted,
    diag,
    ego_poses,
    evaluate,
    lane_change,
    road_user,
    scene,
    seamed_road,
)

CAR = PerceptionLabelV1.CAR
PEDESTRIAN = PerceptionLabelV1.PEDESTRIAN
T = np.arange(TICKS) * DT


def test_road_users_count_once_the_ego_leaves_its_lane():
    poses = ego_poses()
    ego_x = poses[:, 0]
    lead = road_user("lead", CAR, ego_x + 12.0, LEFT)  # ahead in the target lane
    behind = road_user("behind", CAR, ego_x - 10.0, RIGHT)  # behind in the old lane
    parked = road_user("parked", CAR, 30.0, 6.0)  # beside the road: off the map
    far = road_user("far", CAR, ego_x + 60.0, LEFT)  # never within 15 m
    result = evaluate(scene(poses, [lead, behind, parked, far]))
    assert result.passed is True and diag(result)["start_lane"] is True
    records = counted(result)
    assert set(records) == {"lead", "behind"}
    assert {record["role"] for record in records.values()} == {"road_user"}
    # The ego's front bumper is 3 m ahead of the pose: 12 - 3 - 2.25 m to the lead's rear,
    # a little less while the ego is turned during the change.
    assert 6.5 < records["lead"]["distance_m"] <= 6.75
    # Nothing counts before the ego's box leaves the right lane (about 2.3 s).
    assert min(record["tick"] for record in records.values()) >= 20
    assert result.metrics["counted_road_user_count"] == 2
    assert result.metrics["at_fault_collision_count"] == 0


def test_a_close_road_user_counts_only_while_the_ego_is_out_of_its_lane():
    poses = ego_poses()
    # Alongside in the left lane only while the ego is still wholly in its own lane.
    alongside = road_user("alongside", CAR, poses[:15, 0], LEFT, ticks=range(15))
    later = road_user("later", CAR, poses[50:, 0] + 8.0, LEFT, ticks=range(50, TICKS))
    records = counted(evaluate(scene(poses, [alongside, later])))
    assert set(records) == {"later"}


def test_lines_fail_a_road_user_too_close_and_zero_lines_do_not():
    poses = ego_poses()
    lead = road_user("lead", CAR, poses[:, 0] + 12.0, LEFT)
    executed = scene(poses, [lead])
    assert evaluate(executed).passed is True
    strict = evaluate(executed, line_m={"road_user": 7.0})
    assert strict.passed is False and strict.metrics["margin_failure_count"] == 1
    assert diag(strict)["fail_reasons"][0].startswith("distance 6.6")


def test_hitting_a_road_user_fails_until_the_run_ends():
    poses = ego_poses()
    stopped = road_user("stopped", CAR, 40.0, LEFT)  # in the target lane, hit after the window
    result = evaluate(scene(poses, [stopped]), window_rows=30)
    assert result.passed is False and result.events["at_fault_collision"] is True
    (contact,) = diag(result)["contacts"]
    assert contact["track_id"] == "stopped" and contact["at_fault"] and contact["judged"]
    assert contact["tick"] > 30  # after the window: collisions count until the run ends
    assert "stopped" not in counted(result)  # its distance is outside the window


def test_a_road_user_driving_into_the_ego_stops_the_judging():
    poses = ego_poses()
    # A faster car from behind in the target lane drives 1 m into the ego's rear at 6 s.
    rear = road_user("rear", CAR, poses[:, 0] - 2.25 - 2.0 * np.maximum(0.0, 6.0 - T), LEFT)
    stopped = road_user("stopped", CAR, 40.0, LEFT)  # hit later, the ego's fault
    result = evaluate(scene(poses, [rear, stopped]))
    contacts = {record["track_id"]: record for record in diag(result)["contacts"]}
    assert contacts["rear"]["at_fault"] is False
    cut = diag(result)["judged_until_tick"]
    assert cut == contacts["rear"]["tick"]
    assert contacts["stopped"]["at_fault"] is True and contacts["stopped"]["judged"] is False
    assert result.passed is True
    assert "rear" not in counted(result)  # a road user that hit the ego never counts
    # A contact's `counted` agrees with the road users whose distances were judged.
    assert contacts["rear"]["counted"] is False
    assert contacts["stopped"]["counted"] is True and "stopped" in counted(result)
    # A lighter touch does not stop the judging.
    assert evaluate(scene(poses, [rear, stopped]), cut_depth_m=2.0).passed is False


def test_a_side_contact_while_straddling_on_the_recorded_path_is_not_the_egos_fault():
    poses = ego_poses(lateral=lambda t: lane_change(t, 2.0, 6.0))  # a slow change
    # A car alongside in the target lane, its front well short of the ego's: the change hits its side.
    alongside = road_user("alongside", CAR, poses[:, 0] - 1.0, LEFT)
    executed = scene(poses, [alongside])
    following = evaluate(executed)
    (contact,) = diag(following)["contacts"]
    assert contact["at_fault"] is False and "on the recorded path" in contact["kind"]
    # The same drive, recorded in its own lane all along: straddling is the ego's fault.
    recorded = ego_poses(lateral=lambda t: np.full_like(t, RIGHT))
    own_way = evaluate(executed, recorded=recorded)
    (contact,) = diag(own_way)["contacts"]
    assert contact["at_fault"] is True and own_way.passed is False


def test_a_standing_ego_and_ignored_road_users_never_count():
    stopped_ego = ego_poses(speed=0.0, lateral=lambda t: np.full_like(t, RIGHT))
    beside = road_user("beside", CAR, 2.0, LEFT)
    assert counted(evaluate(scene(stopped_ego, [beside]))) == {}
    poses = ego_poses()
    lead = road_user("lead", CAR, poses[:, 0] + 12.0, LEFT)
    assert counted(evaluate(scene(poses, [lead]), ignored=("lead",))) == {}


def test_reference_and_config_are_checked():
    poses = ego_poses()
    with pytest.raises(ValueError, match="kind"):
        MarginReference(kind="u_turn", recorded_poses=poses)
    with pytest.raises(ValueError, match="recorded_poses"):
        MarginReference(kind="lane_change", recorded_poses=poses[:1])
    with pytest.raises(ValueError, match="window_rows"):
        MarginReference(kind="lane_change", recorded_poses=poses, window_rows=0)
    # A window past the recording would mark a complete run as shortened (its notes).
    with pytest.raises(ValueError, match="window_rows exceeds"):
        MarginReference(kind="lane_change", recorded_poses=poses, window_rows=len(poses) + 1)
    whole = MarginReference(kind="lane_change", recorded_poses=poses, window_rows=len(poses))
    assert whole.window_rows == len(poses)
    with pytest.raises(ValueError, match="line_m"):
        MarginConfig(line_m={"pedestrian": 1.0})
    with pytest.raises(ValueError, match="line_m"):
        MarginConfig(line_m={"road_user": -1.0})
    with pytest.raises(ValueError, match="device"):
        MarginConfig(device="tpu")
    with pytest.raises(ValueError, match="cut_window_s"):
        MarginConfig(cut_window_s=0.0)
    with pytest.raises(ValueError, match="cut_window_s"):  # under half a 0.1 s row: no row
        evaluate(scene(poses), cut_window_s=0.04)
    assert MarginConfig(line_m={"road_user": 0.3}).line_m["road_user"] == 0.3
    assert hash(MarginConfig()) == hash(MarginConfig()) and MarginConfig() == MarginConfig()
    reference = MarginReference(kind="LANE_CHANGE", recorded_poses=poses)
    assert reference.kind == "lane_change"
    for clone in (pickle.loads(pickle.dumps(reference)), copy.deepcopy(reference)):
        assert clone.kind == "lane_change" and np.array_equal(clone.recorded_poses, poses)
    evaluator = MarginEvaluator()
    executed = scene(poses)
    with pytest.raises(ValueError, match="MarginReference"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=executed))
    with pytest.raises(ValueError, match="executed Scene"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput())


def test_aggregate_builds_by_name_and_open_loop_tools_refuse_it():
    from e2e_devkit.evaluation.evaluators.builders import build_evaluators
    from e2e_devkit.evaluation.runtime.construction import planning_requirements

    poses = ego_poses()
    passing = evaluate(scene(poses))
    failing = evaluate(scene(poses, [road_user("stopped", CAR, 40.0, LEFT)]))
    evaluator = MarginEvaluator()
    assert evaluator.aggregate([passing, failing]) == {
        "num_episodes": 2,
        "num_passed": 1,
        "success_rate_percent": 50.0,
        "failures": {"collision": 1, "margin": 0},
    }
    assert evaluator.aggregate([])["success_rate_percent"] is None
    built = build_evaluators({"margin": {"type": "margin", "standstill_mps": 1.0}})["margin"]
    assert isinstance(built, MarginEvaluator) and built.config.standstill_mps == 1.0
    with pytest.raises(ValueError, match="open loop"):
        planning_requirements(built)


@pytest.mark.gpu
def test_cuda_gives_the_cpu_results(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    devices, measure = [], evaluator_module._gaps

    def watched(ego, road):
        devices.append(ego.device.type)
        return measure(ego, road)

    monkeypatch.setattr(evaluator_module, "_gaps", watched)
    poses = ego_poses()
    objects = [
        road_user("lead", CAR, poses[:, 0] + 12.0, LEFT),
        road_user("behind", CAR, poses[:, 0] - 10.0, RIGHT),
        road_user("stopped", CAR, 40.0, LEFT),
        road_user("parked", CAR, 30.0, 6.0),
    ]
    executed = scene(poses, objects)
    cpu, gpu = (evaluate(executed, device=device) for device in ("cpu", "cuda"))
    assert devices == ["cpu", "cpu", "cuda", "cuda"]  # executed and recorded gaps
    assert cpu.passed == gpu.passed and cpu.metrics == gpu.metrics
    cpu_diag, gpu_diag = diag(cpu), diag(gpu)
    for key in ("road_users", "contacts", "fail_reasons", "judged_until_tick"):
        assert cpu_diag[key] == gpu_diag[key], key


def test_a_run_shorter_than_its_window_is_judged_on_its_rows_and_says_so():
    poses = ego_poses()
    lead = road_user("lead", CAR, poses[:, 0] + 12.0, LEFT)
    full = evaluate(scene(poses, [lead]), window_rows=80)
    # The run ended after 60 rows: the window and the recorded drive are cut to them, not rejected.
    short = evaluate(scene(poses[:60], [lead]), recorded=poses, window_rows=80)
    rows = ("window_rows", "executed_rows", "recorded_rows")
    assert [diag(full)[key] for key in rows] == [80, TICKS, TICKS]
    assert [diag(short)[key] for key in rows] == [80, 60, TICKS]
    assert short.passed and short.metrics["counted_road_user_count"] == 1


def test_the_closest_gap_is_its_first_row_and_none_is_minus_one():
    inf = torch.inf
    gaps = torch.tensor([[3.0, inf], [2.0, 5.0], [2.0, 5.0], [4.0, inf]], dtype=torch.float64)
    masks = torch.tensor([[True, True], [True, False], [True, False], [True, False]])[None]
    closest, tick = evaluator_module._closest(masks, gaps)
    assert closest.tolist() == [[2.0, inf]]  # the second road user counts on no row with a gap
    assert tick.tolist() == [[1, -1]]  # a tied minimum gives its first row


def test_a_box_centre_on_a_lanelet_seam_finds_the_lane_found_beside_it():
    # The ego's box centre (1 m ahead of its pose) on the seam of two consecutive lanelets, and a
    # micrometre either side; a car alongside in the next lane while the ego is still in its own.
    # At a junction the centre also lies inside a crossing lanelet that does not hold the box.
    for map_data in (seamed_road(), seamed_road(crossing=True)):
        for offset in (-1e-6, 0.0, 1e-6):
            poses = ego_poses(x0=-1.0 + offset)
            alongside = road_user("alongside", CAR, poses[:15, 0], LEFT, ticks=range(15))
            executed = scene(poses, [alongside], map_data=map_data)
            result = evaluate(executed, line_m={"road_user": 2.0})
            assert diag(result)["start_lane"] is True, offset
            assert counted(result) == {} and result.passed is True, offset


def test_a_box_centre_on_a_lane_line_starts_in_no_lane_as_beside_it():
    # The ego starts centred on the line between the two lanes, and a micrometre either side,
    # then moves into the left one: its start lane is neither lane, nor both joined.
    for y0 in (-1e-6, 0.0, 1e-6):
        poses = ego_poses(lateral=lambda t, y0=y0: y0 + (LEFT - y0) * np.clip(t - 1.0, 0.0, 1.0))
        lead = road_user("lead", CAR, poses[:, 0] + 13.0, LEFT)
        result = evaluate(scene(poses, [lead]))
        assert diag(result)["start_lane"] is False, y0
        assert set(counted(result)) == {"lead"}, y0


def test_dropped_road_users_are_never_contacts():
    straight = ego_poses(lateral=lambda t: np.full_like(t, RIGHT))

    def stopped(first_tick):  # stopped ahead in the ego's lane; hit at tick 50
        return road_user("stopped", CAR, 30.0, RIGHT, ticks=range(first_tick, 55))

    hit = evaluate(scene(straight, [stopped(45)]))  # seen on 10 rows: min_track_s
    (contact,) = diag(hit)["contacts"]
    assert contact["at_fault"] is True and contact["tick"] == 50 and hit.passed is False
    for result in (
        evaluate(scene(straight, [stopped(46)])),  # seen on 9 rows: a detection blip
        evaluate(scene(straight, [stopped(45)]), ignored=("stopped",)),
    ):
        assert result.passed is True and diag(result)["contacts"] == []


def test_the_candidate_reach_is_the_configured_value():
    # The ego straddles the lane line all along (no start lane, so every row counts), and a
    # pedestrian walks beside it 0.300000005 m off its left side.
    poses = ego_poses(lateral=lambda t: np.full_like(t, -0.5))
    left_side = -0.5 + 1.95 / 2
    walker = road_user(
        "walker",
        PEDESTRIAN,
        poses[:, 0] + 1.0,
        left_side + 0.300000005 + 0.3,
        length=0.6,
        width=0.6,
    )
    executed = scene(poses, [walker])
    assert counted(evaluate(executed, candidate_vru_m=0.3)) == {}  # 0.30000001 in float32
    assert set(counted(evaluate(executed, candidate_vru_m=0.31))) == {"walker"}
