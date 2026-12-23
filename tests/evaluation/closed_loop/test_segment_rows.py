"""The segment rows of a rolled-out batch, and the pass verdicts built from them."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from e2e_devkit.evaluation.closed_loop.job import closed_loop_rows
from e2e_devkit.evaluation.closed_loop.judging import judge_rollout
from e2e_devkit.evaluation.closed_loop.summary import (
    PASS_CHECKS,
    Route,
    passes,
)
from e2e_devkit.evaluation.evaluators.batched_replay.segments import (
    clearance_block,
    driven_distance,
    event_onsets,
    executed_acceleration,
    gt_speed_block,
    gt_speed_ticks,
    route_completion,
    segment_rows,
    strong_brake_block,
    turn_indicator_block,
)
from e2e_devkit.sim.batched.metrics import (
    NEAR_MISS_M,
    Clearances,
    ObservedTick,
    ServedAgents,
)
from e2e_devkit.sim.batched.simulator import (
    TERMINATIONS,
    BatchedReplaySimulator,
    SimulatorConfig,
)
from e2e_devkit.sim.batched.storage import FrameStore
from e2e_devkit.sim.batched.tracking import PlacedTracking
from tests.fixtures.borders import no_borders, polyline_borders
from tests.fixtures.closed_loop import (
    SLOT_GROUPS,
    STEPS,
    sim_episodes,
    sim_forward_plans,
    sim_frames,
    sim_route,
)

EGO_SHAPE = [3.8, 4.8, 1.9]


EGO_AT_ORIGIN = torch.tensor([[0.0, 0.0, 1.0, 0.0]])  # [x, y, cos, sin], facing +x


def test_an_event_starts_after_three_clear_ticks_and_shorter_gaps_continue_it() -> None:
    """Flags 1 1 0 0 1 0 0 0 1: the gap of two continues the first event, the gap of three ends it."""
    flags = torch.tensor([[1, 1, 0, 0, 1, 0, 0, 0, 1]], dtype=torch.bool)
    assert event_onsets(flags).nonzero()[:, 1].tolist() == [0, 8]


def test_the_clearance_block_counts_collision_and_near_miss_events() -> None:
    """Clearances 2, -0.2, -0.1, 3, 3, 3, -0.3, 0.4 and a dead tick: two collision events, two near-
    miss events, statistics over the eight live ticks.
    """
    clearance = torch.tensor([[2.0, -0.2, -0.1, 3.0, 3.0, 3.0, -0.3, 0.4, -5.0]])
    live = torch.ones_like(clearance, dtype=torch.bool)
    live[0, -1] = False
    block = clearance_block(clearance, live)
    assert block["collision_steps"].item() == 3
    assert block["collision_count"].item() == 2
    assert block["miss_steps"].item() == 4
    assert block["miss_count"].item() == 2
    assert block["clearance_min_m"].item() == pytest.approx(-0.3)
    assert block["clearance_mean_m"].item() == pytest.approx(
        sum([2, -0.2, -0.1, 3, 3, 3, -0.3, 0.4]) / 8
    )
    assert block["clearance_finite_steps"].item() == 8


def test_a_segment_without_agents_has_no_clearance() -> None:
    """With every clearance infinite, there are no events and the statistics stay infinite."""
    clearance = torch.full((1, 5), math.inf)
    block = clearance_block(clearance, torch.ones(1, 5, dtype=torch.bool))
    assert block["collision_count"].item() == 0
    assert math.isinf(block["clearance_min_m"].item())
    assert math.isinf(block["clearance_p5_m"].item())


def test_strong_brake_events_follow_the_shared_event_rule() -> None:
    """Unaveraged accelerations -3 0 0 -3 0 0 0 -3, NaN, -1 and a dead tick at -4: one braking tick
    starts an event, a gap of two calm ticks continues it, a gap of three ends it, so three steps
    and two events.
    """
    acceleration = torch.tensor([[-3.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, -3.0, math.nan, -1.0, -4.0]])
    live = torch.ones_like(acceleration, dtype=torch.bool)
    live[0, -1] = False
    block = strong_brake_block(acceleration, live, window_ticks=1)
    assert block["steps"].item() == 3
    assert block["count"].item() == 2
    assert block["strongest_mps2"].item() == pytest.approx(-3.0)


def test_a_one_tick_spike_is_not_a_strong_brake_and_half_a_second_of_braking_is() -> None:
    """Averaged over five ticks, a single tick at -6 m/s^2 is -1.2 and no brake, while five ticks at
    -3 m/s^2 are one brake at -3.
    """
    spike = torch.tensor([[0.0, 0.0, -6.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    held = torch.tensor([[0.0, -3.0, -3.0, -3.0, -3.0, -3.0, 0.0, 0.0]])
    live = torch.ones_like(spike, dtype=torch.bool)
    assert strong_brake_block(spike, live)["count"].item() == 0
    block = strong_brake_block(held, live)
    assert block["steps"].item() == 1
    assert block["count"].item() == 1
    assert block["strongest_mps2"].item() == pytest.approx(-3.0)


def test_strong_braking_averages_half_a_second_and_ignores_a_teleport() -> None:
    """Speeds 10 9.5 9 8.5 8 8 8 (0.05 m/s per tick, i.e. -5 m/s^2), a teleport, and a last tick
    braking to a final 1.5 m/s: the windows from the first two ticks average -4 and -3, every
    later one spans the teleport or the episode's end, so two steps, one event, strongest -4.
    """
    speed = torch.tensor([[10.0, 9.5, 9.0, 8.5, 8.0, 8.0, 8.0, 2.0, 2.0, 0.0]])
    teleported = torch.zeros_like(speed, dtype=torch.bool)
    teleported[0, 6] = True
    acceleration = executed_acceleration(
        speed, torch.tensor([1.5]), torch.tensor([9]), teleported, 0.1
    )
    assert math.isnan(acceleration[0, 6].item())
    assert acceleration[0, 8].item() == pytest.approx(-5.0)
    assert math.isnan(acceleration[0, 9].item())
    block = strong_brake_block(acceleration, torch.ones_like(teleported))
    assert block["steps"].item() == 2
    assert block["count"].item() == 1
    assert block["strongest_mps2"].item() == pytest.approx(-4.0)


def test_turn_indicators_score_transitions_and_false_positives() -> None:
    """Recorded LEFT from tick 2; predictions on ticks 0, 2, 4 and 6 (a teleport on tick 4 reseeds
    both references to the recorded LEFT): ticks 0 and 4 differ from their seed, tick 2 is a
    caught transition, and tick 6 repeats tick 4's prediction.
    """
    recorded = torch.tensor([[1, 1, 2, 2, 2, 2, 2, 2]])
    predicted = torch.tensor([[3, 3, 2, 2, 1, 1, 1, 1]])
    scored = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0]], dtype=torch.bool)
    teleported = torch.zeros_like(scored)
    teleported[0, 3] = True
    block = turn_indicator_block(recorded, predicted, scored, teleported)
    assert {key: value.item() for key, value in block.items()} == {
        "transition_correct": 1,
        "transition_total": 1,
        "fp_count": 2,
        "fp_total": 3,
    }


def test_route_completion_is_the_furthest_projection_along_the_recorded_path() -> None:
    """On a path (0, 0) (10, 0) (10, 10) of 20 m, ticks projecting to 2 m and 15 m, one without a
    nearest segment and a dead one at the end give 0.75; a 4 m path passed at 6 m gives 1; a
    route without a projected tick gives 0.
    """
    route_poses = torch.zeros(3, 3, 3, dtype=torch.float64)
    route_poses[0, :, :2] = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    route_poses[1, :2, :2] = torch.tensor([[0.0, 0.0], [4.0, 0.0]])
    route_poses[2, :, :2] = route_poses[0, :, :2]
    pose = torch.zeros(3, 4, 3, dtype=torch.float64)
    pose[0, :, :2] = torch.tensor([[2.0, 0.5], [10.5, 5.0], [9.0, 0.0], [10.0, 10.0]])
    pose[1, :, :2] = torch.tensor([6.0, 0.0])
    nearest = torch.tensor([[0, 1, -1, 1], [0, 0, 0, 0], [-1, -1, -1, -1]])
    live = torch.ones(3, 4, dtype=torch.bool)
    live[0, 3] = False
    completion = route_completion(pose, nearest, live, route_poses, torch.tensor([3, 2, 3]))
    assert completion.tolist() == pytest.approx([0.75, 1.0, 0.0])


def test_progress_is_the_driven_arc_length_without_teleports() -> None:
    """Steps of 5 m and 4 m and a teleport 47 m away drive 9 m; a route that ended after two ticks
    drives the 5 m between them. The step after the last tick, to a pose that is not judged, is not
    counted.
    """
    pose = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 8.0, 0.0], [50.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 2.0, 0.0], [5.0, 2.0, 0.0]],
        ]
    )
    live = torch.tensor([[True, True, True, True], [True, True, False, False]])
    teleported = torch.zeros_like(live)
    teleported[0, 2] = True
    assert driven_distance(pose, live, teleported).tolist() == pytest.approx([9.0, 5.0])


def test_gt_speed_takes_a_batch_with_a_route_that_ran_no_tick() -> None:
    """A route that ended at reset (zero ticks) beside one that ran three ticks gives empty
    differences for the first and three for the second.
    """
    results = {
        "ticks": torch.tensor([0, 3]),
        "frame_counts": torch.tensor([4, 4]),
        "frame_interval_s": torch.tensor([0.1, 0.1], dtype=torch.float64),
        "route_speeds": torch.full((2, 4), 5.0, dtype=torch.float64),
        "speed": torch.tensor([[0.0, 0.0, 0.0], [5.0, 5.5, 6.0]], dtype=torch.float64),
        "teleported": torch.zeros(2, 3, dtype=torch.bool),
        "deviation_frame": torch.tensor([[-1, -1, -1], [0, 1, 2]]),
    }
    (empty, _, _), (speed_diff, accel_diff, _) = gt_speed_ticks(results, 0.1)
    assert len(empty) == 0
    assert speed_diff.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert len(accel_diff) == 3


def test_harsh_and_gentle_acceleration_compare_magnitudes_whatever_the_signs() -> None:
    """The live acceleration's magnitude over the recorded one counts as harsh and under it as
    gentle, in the same direction or against it, and a tick without a recording counts as
    neither.
    """
    recorded = np.array([1.0, 1.0, 0.5, -1.0, -1.0, 1.0], dtype=np.float32)
    live = np.array([3.0, 0.5, -3.0, -3.0, -0.5, 0.0], dtype=np.float32)
    accel_diff = live - recorded
    accel_diff[5] = np.nan
    block = gt_speed_block(np.zeros(6, dtype=np.float32), accel_diff, recorded)
    assert block["n"] == 5
    assert block["harsh_accel_sum"] == pytest.approx(2.0)
    assert block["harsh_brake_sum"] == pytest.approx(2.5 + 2.0)
    assert block["harsh_brake_max"] == pytest.approx(2.5)
    assert block["gentle_accel_sum"] == pytest.approx(0.5)
    assert block["gentle_brake_sum"] == pytest.approx(0.5)
    assert not {"quad", "brake_sum", "accel_sum"} & block.keys()


@pytest.mark.parametrize("interval_s", [0.1, 0.5])
def test_the_recorded_acceleration_follows_the_recording_s_frame_interval(
    interval_s: float,
) -> None:
    """A recording speeding up by 1 m/s per frame accelerates at 1 m/s per frame interval, whatever
    the simulator's tick.
    """
    frames = 12
    results = {
        "ticks": torch.tensor([5]),
        "frame_counts": torch.tensor([frames]),
        "frame_interval_s": torch.tensor([interval_s], dtype=torch.float64),
        "route_speeds": torch.arange(frames, dtype=torch.float64)[None],
        "speed": torch.full((1, 5), 5.0, dtype=torch.float64),
        "teleported": torch.zeros(1, 5, dtype=torch.bool),
        "deviation_frame": torch.tensor([[4, 5, 5, 6, 6]]),
    }
    ((_, _, recorded),) = gt_speed_ticks(results, 0.1)
    assert recorded.tolist() == pytest.approx([1.0 / interval_s] * 5)


def _segment_row(heading_cos: float = 1.0, max_steps: int = 200) -> tuple[dict, dict]:
    """Drive the recorded straight route of 40 frames forward at its own speed with plans heading
    `heading_cos` along x for at most `max_steps` ticks, and return the simulator's results and
    the segment row.
    """
    route = sim_route(40, 0)
    frames = sim_frames(route)
    store = FrameStore(
        {key: torch.as_tensor(value)[None] for key, value in frames.items()},
        slot_groups=SLOT_GROUPS,
    )
    sim = BatchedReplaySimulator(
        sim_episodes(store, route, 40, max_steps),
        PlacedTracking(),
        SimulatorConfig(replan_steps=5),
        [
            Clearances(no_borders(), NEAR_MISS_M),
            ServedAgents(),
        ],
    )
    step = sim.reset()
    while bool(step.active.any()):
        rows = torch.nonzero(step.replan).flatten()
        turns = torch.ones(len(rows), dtype=torch.long)
        plans = sim_forward_plans(rows)
        plans[..., 2] = heading_cos
        step = sim.step(plans if len(rows) else None, turns if len(rows) else None)
    results = sim.results()
    results.update(judge_rollout(results, 0.1, [None]))
    (row,) = segment_rows(results, TERMINATIONS, 0.1)
    return results, row


def test_a_clean_drive_to_the_goal_gives_a_clean_segment_row() -> None:
    """Driving the recorded straight route at its own speed reaches the goal with no events, on the
    path.
    """
    _, row = _segment_row()
    assert row["terminated"] == "goal"
    assert 0.7 < row["route_completion"] <= 1.0
    assert row["contact"]["at_fault_count"] == 0
    assert row["road_border"]["collision_count"] == 0
    assert row["red_light_violation"]["count"] == 0
    assert row["strong_brake"]["count"] == 0
    assert row["reproducer"]["snap_count"] == 0
    assert row["mean_gt_deviation_m"] == pytest.approx(0.0, abs=1e-3)
    assert row["gt_deviation_unmeasured_rate"] == 0.0
    assert row["turn_indicator"]["fp_total"] > 0


def test_the_mean_gt_deviation_skips_the_ticks_without_a_recorded_segment() -> None:
    """Plans heading backwards turn the ego around every five ticks: on the five ticks it faces
    against the recording no recorded segment heads its way, so the mean deviation is over the
    other five, on the path, and half the ticks are unmeasured.
    """
    results, row = _segment_row(heading_cos=-1.0, max_steps=10)
    assert int(results["deviation_ticks"][0]) == 10
    assert int(results["deviation_measured"][0]) == 5
    assert row["mean_gt_deviation_m"] == pytest.approx(0.0, abs=1e-3)
    assert row["gt_deviation_unmeasured_rate"] == pytest.approx(0.5)


@pytest.mark.parametrize("in_lane", [True, False])
def test_the_border_distance_is_the_box_geometry_one_inside_or_outside_a_lane(
    in_lane: bool,
) -> None:
    """A border runs along y = -3, 2.05 m from the ego's side: the measured distance is that
    geometric distance whether or not the ego is inside a lane of the scene.
    """
    lanes = torch.zeros(1, 1, 20, 6)
    if in_lane:
        lanes[0, 0, :, 0] = torch.arange(-5.0, 15.0)
        lanes[0, 0, :, 3], lanes[0, 0, :, 5] = 1.75, -1.75
    borders = [[[-20.0, -3.0], [20.0, -3.0]]]
    observer = Clearances(polyline_borders(torch.tensor([borders])), NEAR_MISS_M)
    observer.observe(
        ObservedTick(
            scene={
                "ego_shape": torch.tensor([EGO_SHAPE]),
                "neighbor_agents_past": torch.zeros(1, 1, STEPS, 4),
                "agent_shape": torch.zeros(1, 1, 2),
                "lanes": lanes,
                "road_borders": torch.zeros(1, 1, 2, 2),
            },
            pose=EGO_AT_ORIGIN.clone(),
            previous_pose=EGO_AT_ORIGIN.clone(),
            speed=torch.zeros(1),
            frame=torch.zeros(1, dtype=torch.long),
            active=torch.ones(1, dtype=torch.bool),
        )
    )
    border = observer.results()["border_m"][0, 0].item()
    assert border == pytest.approx(2.05, abs=1e-4)


EGO = torch.tensor([[3.6, 4.5, 1.8]], dtype=torch.float64)


"""The ego box of the replay kernels: it reaches 3.6 m ahead of its pose and 0.9 m behind it."""


@pytest.fixture(scope="module")
def native():
    results, _ = _segment_row()
    jobs = [SimpleNamespace(entry=Route("0", "reproducer", 3))]
    return SimpleNamespace(jobs=jobs, results=results)


def test_recorded_replay_requires_a_valid_perception_mode(native):
    """A missing or unknown mode cannot be interpreted as assisted replay."""
    from e2e_devkit.evaluation.base.episode_evaluator import (
        EpisodeEvaluatorInput,
        SimulationContext,
    )
    from e2e_devkit.evaluation.evaluators.batched_replay import (
        BatchedReplayEvaluator,
        ReplayFacts,
    )

    facts = dict(ReplayFacts.rows(native.results, 0.1, ["replayer"])[0])
    evaluator = BatchedReplayEvaluator()
    for mode in (None, "unknown"):
        if mode is None:
            del facts["perception_mode"]
        else:
            facts["perception_mode"] = mode
        inputs = EpisodeEvaluatorInput(
            simulation_context=SimulationContext(simulator="batched_replay", facts=facts)
        )
        with pytest.raises(ValueError, match="perception_mode"):
            evaluator.evaluate_episode(inputs)


def test_rows_follow_the_jobs_and_a_condition_passes_them(native):
    rows, sidecars = closed_loop_rows(native.jobs, native.results, 0.1)
    assert [row["route"] for row in rows] == [job.entry.route_id for job in native.jobs]
    assert [side["route"] for side in sidecars] == [row["route"] for row in rows]
    assert all(passes(row, dict.fromkeys(PASS_CHECKS, False)) for row in rows)


def test_no_finite_clearance_leaves_no_digest(native):
    data = {
        **native.results,
        "clearance_m": torch.full_like(native.results["clearance_m"], math.inf),
        "border_m": torch.full_like(native.results["border_m"], math.inf),
    }
    rows, sidecars = closed_loop_rows(native.jobs, data, 0.1)
    for row, side in zip(rows, sidecars, strict=True):
        assert row["object"]["clearance_finite_steps"] == 0
        assert side == {"route": row["route"]}


def test_an_unmeasured_frame_association_is_not_scored_as_the_last_interval(native):
    data = {**native.results}
    data["frame"] = torch.full_like(data["frame"], -1)
    data["route_turns"] = data["route_turns"].clone()
    data["route_turns"][:, -10:] = 3  # the last recorded interval is a right turn
    rows, _ = closed_loop_rows(native.jobs, data, 0.1)
    assert rows[0]["turn_indicator"]["intervals"] == []


def test_a_digest_matches_the_library_seeded_globally_and_leaves_the_global_random_alone() -> None:
    """The digest draws ties from its own generator: the global state is untouched, and the
    centroids equal the library's run under the same seed.
    """
    import random

    import numpy as np
    from tdigest import TDigest

    from e2e_devkit.evaluation.evaluators.batched_replay.clearance import DIGEST_SEED, digest

    values = np.random.default_rng(3).integers(0, 40, 3000) / 4.0
    random.seed(7)
    before = random.getstate()
    ours = digest(values)
    assert random.getstate() == before
    random.seed(DIGEST_SEED)
    library = TDigest()
    library.batch_update(values.tolist())
    library.compress()
    assert ours == library.to_dict()


def test_the_pooled_percentile_is_within_the_digest_error_of_the_exact_one() -> None:
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.summary import merged_percentile
    from e2e_devkit.evaluation.evaluators.batched_replay.clearance import digest

    rng = np.random.default_rng(0)
    samples = [
        np.abs(rng.normal(rng.uniform(0.5, 4), rng.uniform(0.2, 2), rng.integers(50, 600)))
        for _ in range(200)
    ]
    digests = [digest(values) for values in samples]
    pooled = np.concatenate(samples)
    iqr = np.percentile(pooled, 75) - np.percentile(pooled, 25)
    for percentile in (1, 5, 25, 50, 90):
        assert merged_percentile(digests, percentile) == pytest.approx(
            np.percentile(pooled, percentile), abs=1e-3 * iqr
        )


def test_the_pooled_percentile_of_no_or_one_centroid() -> None:
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.summary import merged_percentile
    from e2e_devkit.evaluation.evaluators.batched_replay.clearance import digest

    assert merged_percentile([], 5) == math.inf
    assert merged_percentile([{"centroids": []}], 5) == math.inf
    one = digest(np.array([2.5]))
    assert len(one["centroids"]) == 1
    for percentile in (0, 5, 50, 100):
        assert merged_percentile([one], percentile) == 2.5
    # the same centroid from several routes, and a centroid of many samples
    assert merged_percentile([one, one, digest(np.full(40, 2.5))], 5) == 2.5


def _constant(value: float, count: int) -> dict:
    return {"n": count, "centroids": [{"m": value, "c": float(count)}]}


def test_the_pooled_percentile_does_not_depend_on_the_order_of_the_digests() -> None:
    from itertools import permutations

    from e2e_devkit.evaluation.closed_loop.summary import merged_percentile

    # equal means with unequal weights: (0, 10) and (0, 50) pool into one centroid of 60 samples
    digests = [_constant(0.0, 10), _constant(0.0, 50), _constant(10.0, 10), _constant(11.0, 930)]
    # pooled: 60 zeros at mid-rank 30, 10 tens at 65, 930 elevens at 535; a centroid of equal
    # samples is a point mass the interpolation cannot see, so P5 lands between 0 and 10
    expected = {1: 0.0, 5: 40 / 7, 50: 10 + 435 / 470, 99: 11.0}
    for percentile, value in expected.items():
        answers = {merged_percentile(list(order), percentile) for order in permutations(digests)}
        assert len(answers) == 1
        assert answers.pop() == pytest.approx(value)


def test_the_pooled_percentile_of_repeated_values_is_stable_under_shuffles() -> None:
    pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")
    from e2e_devkit.evaluation.closed_loop.summary import merged_percentile
    from e2e_devkit.evaluation.evaluators.batched_replay.clearance import digest

    rng = np.random.default_rng(1)
    samples = [rng.integers(0, 6, rng.integers(20, 400)).astype(np.float64) for _ in range(60)]
    digests = [digest(values) for values in samples]
    pooled = np.concatenate(samples)
    for percentile in (5, 25, 50):
        first = merged_percentile(digests, percentile)
        for _ in range(20):
            shuffled = [digests[i] for i in rng.permutation(len(digests))]
            assert merged_percentile(shuffled, percentile) == first
        assert abs(first - np.percentile(pooled, percentile)) <= 1.0  # one value step


def test_replay_departure_rate_uses_only_stopped_starts_that_moved_in_the_recording(native):
    """Pool attempts across groups, excluding rolling starts, assisted replay and parked recordings."""
    from e2e_devkit.evaluation.closed_loop.summary import groups_manifest, summarize

    job = SimpleNamespace(entry=Route("0", "replayer", 3))
    recording = native.results["route_speeds"].clone()
    data = {
        **native.results,
        "route_speeds": recording,
        "speed": torch.zeros_like(native.results["speed"]),
        "final_speed": torch.zeros_like(native.results["final_speed"]),
    }
    assert "did_not_depart" not in closed_loop_rows([job], data, 0.1)[0][0]
    recording[:, 0] = 0
    assert "did_not_depart" not in closed_loop_rows(native.jobs, data, 0.1)[0][0]
    stopped, sides = closed_loop_rows([job], data, 0.1)
    assert stopped[0]["did_not_depart"]
    data["speed"][:, 2] = 1.0
    moved, _ = closed_loop_rows([job], data, 0.1)
    assert not moved[0]["did_not_depart"]
    recording.zero_()
    assert "did_not_depart" not in closed_loop_rows([job], data, 0.1)[0][0]
    stopped[0]["passed"] = moved[0]["passed"] = False
    pooled = groups_manifest([summarize(stopped, sides), summarize(moved * 2, sides * 2)])
    assert pooled["n_departure_opportunities"] == 3
    assert pooled["n_did_not_depart"] == 1
    assert pooled["did_not_depart_rate"] == pytest.approx(1 / 3)
    assert groups_manifest([])["did_not_depart_rate"] is None
