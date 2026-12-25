"""evaluate_object_avoidance scores a batch as the per-sample loop it replaced did."""

import json
import math

import numpy as np
import pytest
import torch
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from e2e_devkit.common.timestamps import GRID_TOLERANCE_S
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput
from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    check_spans,
    evaluate_object_avoidance,
    judged_steps,
    observed_limits,
    optional_horizon,
    span_details,
    step_seconds,
)
from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import ObjectAvoidanceEvaluator
from e2e_devkit.evaluation.runtime.artifacts import encode
from e2e_devkit.geometry.boxes import box_clearance, box_corners, ego_box
from tests.fixtures.open_loop import prediction, scene

# The per-sample code the batched metric replaced, to prove it identical.


def _old_minimum_clearance(
    ego_traj: torch.Tensor,
    ego_shape: torch.Tensor,
    future: torch.Tensor,
    agent_shape: torch.Tensor,
    index: int,
    recorded: bool = False,
) -> torch.Tensor:
    if not recorded and not future[..., :4].abs().sum(dim=-1).gt(0).any():
        raise ValueError(f"object_avoidance found no valid neighbor for sample {index}")
    steps = min(ego_traj.shape[1], future.shape[1])
    future = future[:, :steps].to(device=ego_traj.device, dtype=ego_traj.dtype)
    neighbor_valid = future[..., :4].abs().sum(dim=-1).gt(0)
    nonzero_future = neighbor_valid.any(dim=-1)
    if not nonzero_future.any():
        # The recorded neighbours appear only after the judged span: nothing to collide with in it.
        return torch.tensor(torch.nan, device=ego_traj.device, dtype=ego_traj.dtype)
    neighbor_shapes = agent_shape[nonzero_future].to(device=ego_traj.device, dtype=ego_traj.dtype)
    neighbor_shapes = (
        neighbor_shapes[:, :steps] if neighbor_shapes.ndim == 3 else neighbor_shapes[:, None]
    )
    width, length = neighbor_shapes[..., 0], neighbor_shapes[..., 1]
    neighbors = box_corners(future[nonzero_future], torch.zeros_like(length), length, width)
    ego = box_corners(ego_traj[:, :steps, :4], *ego_box(ego_shape.to(ego_traj)))
    clearance = box_clearance(ego[:, None], neighbors[None])
    return clearance.masked_fill(~neighbor_valid[nonzero_future][None], math.inf).min()


@torch.no_grad()
def _old_evaluate_object_avoidance(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 4:
        raise ValueError("ego_trajs must have shape (B, T, D>=4)")
    batch_size = ego_trajs.shape[0]
    horizon = optional_horizon(parameters)
    step_s = step_seconds(data)
    times = data.get("object_times_s")
    limits = None
    if times is None:
        steps = judged_steps(ego_trajs, spans, horizon, step_s=step_s, label="object_avoidance")
        per_sample = steps.tolist()
    else:
        if spans is not None:
            spans = torch.as_tensor(spans, dtype=torch.float64).reshape(-1)
            if len(spans) != batch_size:
                raise ValueError(f"got {len(spans)} spans for {batch_size} samples")
            check_spans(spans)
        limits = observed_limits(spans, horizon, batch_size, step_s)
        window = data.get("object_window_s")
        if window is not None:
            limits = [min(v, w) for v, w in zip(limits, window.reshape(-1).tolist(), strict=True)]
        per_sample = [ego_trajs.shape[1]] * batch_size
    recorded = data.get("neighbor_recorded")
    device, dtype = ego_trajs.device, ego_trajs.dtype
    collision = torch.zeros(batch_size, dtype=torch.bool, device=device)
    clearance = torch.zeros(batch_size, dtype=dtype, device=device)
    success_rate = torch.full((batch_size,), 100.0, dtype=dtype, device=device)
    status = torch.full((batch_size,), 2, dtype=torch.int64, device=device)
    for index in range(batch_size):
        ego = ego_trajs[index : index + 1, : per_sample[index]]
        future = data["neighbor_agents_future"][index]
        sizes = data["agent_shape"][index].to(device=device)
        if times is not None and limits is not None:
            rows = times[index].to(device=device) <= limits[index] + GRID_TOLERANCE_S
            ego, future = ego_trajs[index : index + 1, rows], future[:, rows.to(future.device)]
            if sizes.ndim == 3:
                sizes = sizes[:, rows]
        minimum = _old_minimum_clearance(
            ego,
            data["ego_shape"][index],
            future,
            sizes,
            index,
            recorded=recorded is not None and bool(recorded[index]),
        )
        clearance[index] = minimum
        collision[index] = minimum <= 0.0
        # 2: no recorded neighbour within the judged span
        status[index] = 2 if bool(torch.isnan(minimum)) else 1 if collision[index] else 0
        success_rate[index] = (~collision[index]).to(dtype) * 100.0
    return MetricEvaluation(
        scores={"success_rate_percent": success_rate},
        details={
            "object_avoidance": {
                "collision": collision.to(dtype),
                "min_clearance_m": clearance,
                "status_code": status,
                **(
                    span_details(steps, clearance, step_s=step_s)
                    if limits is None
                    else {"horizon_s": clearance.new_tensor(limits)}
                ),
            }
        },
    )


def _case(
    seed,
    *,
    dtype=torch.float64,
    batch=19,
    neighbours=7,
    steps=30,
    future_steps=36,
    per_step_sizes=False,
    with_times=False,
    recorded=False,
):
    """A ragged batch: neighbours appearing and vanishing at other steps, whole samples without any."""
    rng = np.random.default_rng(seed)
    if with_times:  # the rows of the prediction and of the future are the same rows
        future_steps = steps

    def tensor(values):
        return torch.from_numpy(np.asarray(values)).to(dtype)

    heading = rng.uniform(-3, 3, size=(batch, steps))
    ego = np.stack(
        [
            np.cumsum(rng.normal(0.8, 0.3, size=(batch, steps)), axis=1),
            rng.normal(0, 1.0, size=(batch, steps)),
            np.cos(heading),
            np.sin(heading),
        ],
        axis=-1,
    )
    heading = rng.uniform(-3, 3, size=(batch, neighbours, future_steps))
    future = np.stack(
        [
            rng.normal(8.0, 6.0, size=(batch, neighbours, future_steps)),
            rng.normal(0, 3.0, size=(batch, neighbours, future_steps)),
            np.cos(heading),
            np.sin(heading),
        ],
        axis=-1,
    )
    appears = rng.integers(0, future_steps + 8, size=(batch, neighbours, 1))
    vanishes = appears + rng.integers(1, future_steps, size=(batch, neighbours, 1))
    steps_at = np.arange(future_steps)
    future[~((steps_at >= appears) & (steps_at < vanishes))] = 0.0  # zero padding: not recorded
    future[3] = 0.0  # a sample without any neighbour
    future[11, :, :20] = 0.0  # one whose neighbours appear late
    shapes = rng.uniform(
        0.5, 5.0, size=(batch, neighbours, future_steps if per_step_sizes else 1, 2)
    )
    data = {
        "ego_shape": tensor(
            np.column_stack(
                [
                    rng.uniform(2.5, 3.5, batch),
                    rng.uniform(3.5, 5.0, batch),
                    rng.uniform(1.6, 2.2, batch),
                ]
            )
        ),
        "neighbor_agents_future": tensor(future),
        "agent_shape": tensor(shapes if per_step_sizes else shapes[:, :, 0]),
        "step_s": torch.full((batch,), 0.1, dtype=torch.float64),
    }
    if recorded:
        data["neighbor_recorded"] = torch.from_numpy(rng.random(batch) < 0.5)
        if seed % 2:  # the Scene path hands it over as floats
            data["neighbor_recorded"] = data["neighbor_recorded"].to(torch.float64)
    if with_times:
        grid = np.arange(steps) * 0.1 + rng.uniform(-0.04, 0.04, size=(batch, steps))
        grid[0, 7] = 1.0 + GRID_TOLERANCE_S  # right on a limit
        data["object_times_s"] = tensor(grid)
        data["object_window_s"] = tensor(rng.uniform(1.0, 3.0, size=batch))
    return tensor(ego), data


def _same(new, old):
    assert new.scores.keys() == old.scores.keys() and new.details.keys() == old.details.keys()
    pairs = [(new.scores, old.scores), *[(new.details[k], old.details[k]) for k in old.details]]
    for got, want in pairs:
        assert got.keys() == want.keys()
        for key, value in want.items():
            assert got[key].dtype == value.dtype and got[key].shape == value.shape, key
            assert got[key].device == value.device
            # Bit equality, NaNs included.
            assert torch.equal(got[key].isnan(), value.isnan()), key
            assert torch.equal(got[key].nan_to_num(7.5), value.nan_to_num(7.5)), key


CASES = [
    {},
    {"per_step_sizes": True},
    {"with_times": True},
    {"with_times": True, "per_step_sizes": True, "recorded": True},
    {"recorded": True},
    {"dtype": torch.float32},
    {"dtype": torch.float32, "with_times": True, "per_step_sizes": True},
    {"future_steps": 20},  # fewer recorded steps than predicted
    {"future_steps": 50, "steps": 12},
    {"batch": 12, "neighbours": 1},
]


@pytest.mark.parametrize("settings", CASES, ids=str)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    ("parameters", "spans"),
    [({}, None), ({"horizon_s": 2.0}, None), ({}, "spans"), ({"horizon_s": 1.5}, "spans")],
    ids=["whole", "horizon", "spans", "both"],
)
def test_a_batch_matches_the_per_sample_loop(settings, seed, parameters, spans):
    ego, data = _case(seed, **settings)
    batch = len(ego)
    # Samples with no recorded neighbour at all are refused unless `neighbor_recorded` says so.
    if not settings.get("recorded"):
        data["neighbor_agents_future"][3, 0, 0] = torch.tensor([30.0, 0.0, 1.0, 0.0])
        data["neighbor_agents_future"][11, 0, 25 % data["neighbor_agents_future"].shape[2]] = (
            torch.tensor([20.0, 1.0, 1.0, 0.0])
        )
    else:
        data["neighbor_recorded"][3] = data["neighbor_recorded"][11] = 1
    spans_s = None
    if spans:
        spans_s = torch.linspace(0.5, 2.5, batch, dtype=torch.float64)
        spans_s[::5] = torch.nan
    try:
        expected = _old_evaluate_object_avoidance(ego, data, parameters, spans=spans_s)
    except ValueError as error:
        with pytest.raises(ValueError) as got:
            evaluate_object_avoidance(ego, data, parameters, spans=spans_s)
        assert str(got.value) == str(error)
        return
    result = evaluate_object_avoidance(ego, data, parameters, spans=spans_s)
    _same(result, expected)
    status = result.details["object_avoidance"]["status_code"]
    assert result.details["object_avoidance"]["min_clearance_m"].shape == (batch,) == status.shape


def test_the_batches_cover_every_status_and_collisions():
    ego, data = _case(0)
    data["neighbor_agents_future"][3, 0, 0] = torch.tensor([30.0, 0.0, 1.0, 0.0])
    data["neighbor_agents_future"][11, 0, 25] = torch.tensor([20.0, 1.0, 1.0, 0.0])
    result = evaluate_object_avoidance(ego, data, {"horizon_s": 2.0})
    _same(result, _old_evaluate_object_avoidance(ego, data, {"horizon_s": 2.0}))
    assert set(result.details["object_avoidance"]["status_code"].tolist()) == {0, 1, 2}


def test_the_first_sample_without_a_neighbour_is_refused_by_its_index():
    ego, data = _case(1)
    # Sample 3 holds no recorded neighbour and is not marked recorded.
    with pytest.raises(ValueError, match="no valid neighbor for sample 3") as old:
        _old_evaluate_object_avoidance(ego, data, {})
    with pytest.raises(ValueError) as new:
        evaluate_object_avoidance(ego, data, {})
    assert str(new.value) == str(old.value)
    data["neighbor_agents_future"][3, 0, 0] = torch.tensor([30.0, 0.0, 1.0, 0.0])
    data["neighbor_agents_future"][11] = 0.0
    with pytest.raises(ValueError, match="sample 11"):
        evaluate_object_avoidance(ego, data, {})


def test_an_empty_batch_and_neighbourless_scenes():
    ego, data = _case(2, batch=12, neighbours=2)
    ego, data = ego[4:5], {key: value[4:5] for key, value in data.items()}
    empty_ego = ego[:0]
    empty = {key: value[:0] if key != "step_s" else value for key, value in data.items()}
    _same(
        evaluate_object_avoidance(empty_ego, empty, {}),
        _old_evaluate_object_avoidance(empty_ego, empty, {}),
    )
    # Every neighbour column zero but marked recorded elsewhere: nothing measured.
    data["neighbor_agents_future"][:] = 0.0
    data["neighbor_recorded"] = torch.ones(1, dtype=torch.bool)
    result = evaluate_object_avoidance(ego, data, {})
    _same(result, _old_evaluate_object_avoidance(ego, data, {}))
    assert result.details["object_avoidance"]["status_code"].tolist() == [2]
    none = {**data, "neighbor_agents_future": data["neighbor_agents_future"][:, :0]}
    none["agent_shape"] = none["agent_shape"][:, :0]
    _same(evaluate_object_avoidance(ego, none, {}), _old_evaluate_object_avoidance(ego, none, {}))


@pytest.mark.parametrize("chunk", [1, 5, 1000])
def test_chunks_of_neighbour_boxes_do_not_change_the_result(monkeypatch, chunk):
    from e2e_devkit.evaluation.evaluators.behavior import metrics

    monkeypatch.setattr(metrics, "CHUNK", chunk)
    ego, data = _case(4, with_times=True, per_step_sizes=True, recorded=True)
    data["neighbor_recorded"][:] = 1
    _same(
        evaluate_object_avoidance(ego, data, {"horizon_s": 2.0}),
        _old_evaluate_object_avoidance(ego, data, {"horizon_s": 2.0}),
    )


def test_a_prediction_that_is_not_a_number_is_unmeasured_as_before():
    ego, data = _case(5, recorded=True)
    data["neighbor_recorded"][:] = 1
    ego[5, 10] = torch.nan  # one sample's step
    ego[6] = torch.nan  # one whole sample
    data["neighbor_agents_future"][7, :, 4] = torch.nan  # unrecorded steps of another
    result = evaluate_object_avoidance(ego, data, {})
    _same(result, _old_evaluate_object_avoidance(ego, data, {}))
    assert result.details["object_avoidance"]["status_code"][[5, 6]].tolist() == [2, 2]


def test_object_times_that_do_not_match_the_neighbour_rows_are_refused():
    """A clock per neighbour row: a mismatched one is an error, never truncated silently."""
    ego = torch.zeros(1, 5, 4)
    ego[..., 2] = 1.0
    data = {
        "step_s": torch.tensor(0.1),
        "ego_shape": torch.tensor([[4.0, 2.0]]),
        "neighbor_agents_future": torch.ones(1, 1, 5, 4),
        "agent_shape": torch.ones(1, 1, 2),
        "object_times_s": torch.zeros(1, 4),
    }
    with pytest.raises(ValueError, match="one time per neighbour row"):
        evaluate_object_avoidance(ego, data, {})
    # Fewer neighbour rows than predicted steps, each with its time: refused as before.
    data["neighbor_agents_future"] = torch.ones(1, 1, 4, 4)
    with pytest.raises(ValueError, match="one time per neighbour row"):
        evaluate_object_avoidance(ego, data, {})


def test_an_integer_clock_with_no_time_limit_is_judged_on_every_row():
    """No span, horizon or window: the limit is infinite, which an integer clock compares as a float."""
    ego = torch.zeros(1, 1, 4, dtype=torch.float64)
    ego[..., 2] = 1.0
    neighbour = torch.zeros(1, 1, 1, 4, dtype=torch.float64)
    neighbour[..., 0], neighbour[..., 2] = 10.0, 1.0
    data = {
        "step_s": torch.tensor([0.1], dtype=torch.float64),
        "ego_shape": torch.tensor([[3.0, 4.5, 1.8]], dtype=torch.float64),
        "neighbor_agents_future": neighbour,
        "agent_shape": torch.tensor([[[4.0, 2.0]]], dtype=torch.float64),
        "object_times_s": torch.tensor([[1]]),
    }
    result = evaluate_object_avoidance(ego, data, {})
    assert result.scores["success_rate_percent"].tolist() == [100.0]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_scenes_with_their_own_neighbours_and_clocks_are_scored_in_one_call_as_each_alone(device):
    """The Scenes of one batch differ in how many neighbours they record, in the clocks and the
    number of their observed rows, and one records its neighbour only after the 3 s span."""

    def recorded(offset_ns, boxes, first=0):
        """A Scene with `boxes` parked `(x, y)`, seen from row `first` on, each row `offset_ns` late."""
        value = scene()
        value.annotations = ObjectSequence.from_frames(
            [
                Objects(
                    boxes=BoxObjects(
                        positions=np.array([[x, y, 0.0] for x, y in boxes]),
                        headings=np.zeros(count),
                        dimensions=np.tile([2.0, 4.0, 2.0], (count, 1)),
                    )
                    if count
                    else None,
                    timestamp_ns=int(t) + offset_ns,
                )
                for row, t in enumerate(value.timestamps_ns)
                for count in [len(boxes) if row >= first else 0]
            ]
        )
        return value

    scenes = [
        recorded(0, [(8.0, 0.5)]),
        recorded(30_000_000, [(20.0, 3.5), (12.0, -2.2), (40.0, 0.0)]),
        recorded(-20_000_000, [(6.0, 0.0), (15.0, 3.0)], first=80),
    ]
    inputs = [
        EvaluatorInput(planning_scene=value, planner_output=prediction(speed), span_s=span)
        for value in scenes
        for speed in (0.0, 1.0, 6.0)
        for span in (None, 3.0)
    ]
    evaluator = ObjectAvoidanceEvaluator(device=device)
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    calls = []
    evaluator.function = lambda *args, **kwargs: (
        calls.append(1) or evaluate_object_avoidance(*args, **kwargs)
    )
    results = evaluator.evaluate_batch(inputs)
    assert [json.dumps(encode(result), sort_keys=True) for result in results] == expected
    assert len(calls) == 2  # one per grid: the 8 s horizon and the 3 s span
    details = [r.diagnostics["object_avoidance"]["details"]["object_avoidance"] for r in results]
    assert {detail["status_code"] for detail in details} == {0, 1, 2}
