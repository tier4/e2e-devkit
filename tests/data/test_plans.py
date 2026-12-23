"""data.plans: plans resampled together are the plans resampled one by one."""

import numpy as np
import pytest
import torch
from t4scene import PlanningOutput

from e2e_devkit.data.plans import past_record, plan_horizon_ns, resample_plan, resample_plans
from tests.fixtures.plans import one_by_one


def random_plans(seed, *, tensors=False):
    """Plans of ragged candidate counts, lengths, intervals and dtypes, with wrapping yaws."""
    rng = np.random.default_rng(seed)
    plans = []
    for case in range(23):
        candidates = int(rng.integers(1, 5))
        poses = int(rng.integers(8, 90))
        interval_ns = int(rng.choice([50_000_000, 100_000_000, 200_000_000]))
        values = np.cumsum(rng.normal(size=(candidates, poses, 3)) * [1.0, 1.0, 1.5], axis=1)
        if case % 5 == 0:
            values = values.astype(np.float32)
        if tensors and case % 2:
            values = torch.from_numpy(values)
        plans.append(
            PlanningOutput(
                int(rng.integers(0, 10**9)),
                interval_ns,
                values,
                scores=None if case % 3 else rng.normal(size=candidates),
                turn_indicator=None if case % 4 else case,
            )
        )
    return plans


def assert_same_plan(new, old):
    assert new.timestamp_ns == old.timestamp_ns and new.interval_ns == old.interval_ns
    assert new.scores is old.scores and new.turn_indicator == old.turn_indicator
    assert type(new.poses) is type(old.poses)
    assert new.poses.dtype == old.poses.dtype and new.poses.shape == old.poses.shape
    if torch.is_tensor(new.poses):
        assert new.poses.device == old.poses.device
        assert torch.equal(new.poses, old.poses)
    else:
        assert new.poses.tobytes() == old.poses.tobytes()


@pytest.mark.parametrize("tensors", [False, True])
@pytest.mark.parametrize("interval_ns", [100_000_000, 50_000_000])
@pytest.mark.parametrize("seed", range(4))
def test_plans_resampled_together_are_the_plans_resampled_one_by_one(seed, interval_ns, tensors):
    plans = [
        p for p in random_plans(seed, tensors=tensors) if plan_horizon_ns(p) >= 6 * interval_ns
    ]
    for count in (3, 6, 8):
        fitting = [p for p in plans if count * interval_ns <= plan_horizon_ns(p)]
        together = resample_plans(fitting, count, interval_ns)
        assert len(together) == len(fitting) > 3
        for new, plan in zip(together, fitting, strict=True):
            assert_same_plan(new, one_by_one(plan, count, interval_ns))
            assert_same_plan(new, resample_plan(plan, count, interval_ns))


def test_a_plan_already_on_the_grid_is_returned_as_it_is():
    plans = [p for p in random_plans(7) if p.interval_ns == 100_000_000]
    count = min(p.poses.shape[1] for p in plans)
    together = resample_plans(plans, count, 100_000_000)
    assert sum(new is plan for new, plan in zip(together, plans, strict=True)) >= 1
    for new, plan in zip(together, plans, strict=True):
        assert (new is plan) == (plan.poses.shape[1] == count)
        assert_same_plan(new, one_by_one(plan, count, 100_000_000))


@pytest.mark.parametrize("extrapolate", [False, True])
def test_a_grid_beyond_a_plan_is_refused_as_before_unless_extrapolating(extrapolate):
    plans = random_plans(3)
    short = min(plans, key=plan_horizon_ns)
    count = plan_horizon_ns(short) // 100_000_000 + 5
    if extrapolate:
        for new, plan in zip(
            resample_plans(plans, count, 100_000_000, extrapolate=True), plans, strict=True
        ):
            assert_same_plan(new, one_by_one(plan, count, 100_000_000, extrapolate=True))
        return
    expected = next(
        p for p in plans if count * 100_000_000 > plan_horizon_ns(p)
    )  # the first plan alone that is refused
    with pytest.raises(ValueError) as old:
        one_by_one(expected, count, 100_000_000)
    with pytest.raises(ValueError) as new:
        resample_plans(plans, count, 100_000_000)
    assert str(new.value) == str(old.value)


def test_no_plans_are_no_plans():
    assert resample_plans([], 5, 100_000_000) == []


def test_resampling_together_keeps_each_tensor_plan_in_the_graph():
    first = torch.tensor([[[0.0, 0.0, 0.1], [1.0, 0.0, 0.2], [2.0, 0.0, 0.3]]], requires_grad=True)
    second = torch.tensor([[[0.0, 1.0, 0.1], [1.0, 1.0, 0.2], [2.0, 2.0, 0.3]]], requires_grad=True)
    plans = [PlanningOutput(0, 200_000_000, first), PlanningOutput(1, 200_000_000, second)]
    together = resample_plans(plans, 6, 100_000_000)
    (together[0].poses.sum() + 2 * together[1].poses.sum()).backward()
    for tensor, plan, scale in ((first, plans[0], 1.0), (second, plans[1], 2.0)):
        alone = plan.poses.detach().clone().requires_grad_()
        resample_plan(PlanningOutput(0, 200_000_000, alone), 6, 100_000_000).poses.sum().backward()
        assert torch.equal(tensor.grad, alone.grad * scale)


def test_batch_keeps_optional_targets_for_all_candidates():
    poses = np.zeros((2, 2, 3))
    targets = np.array([[1.0, 3.0], [5.0, 9.0]])
    a = PlanningOutput(
        0,
        200_000_000,
        poses,
        longitudinal_velocity_mps=targets,
        acceleration_mps2=-targets,
        front_wheel_angle_rad=targets / 10,
    )
    b = PlanningOutput(1, 200_000_000, poses)
    x, y = resample_plans([a, b], 4, 100_000_000)
    expected = np.array([[1.0, 1.0, 2.0, 3.0], [5.0, 5.0, 7.0, 9.0]])
    np.testing.assert_allclose(x.longitudinal_velocity_mps, expected)
    np.testing.assert_allclose(x.acceleration_mps2, -expected)
    np.testing.assert_allclose(x.front_wheel_angle_rad, expected / 10)
    assert y.longitudinal_velocity_mps is None


def test_a_time_is_past_the_record_beyond_one_rounding_step():
    """``0.1 * 3`` is one float step above ``0.3`` and names the same recorded time."""
    assert 0.1 * 3 > 0.3
    assert not past_record(0.1 * 3, 0.3)
    assert past_record(0.31, 0.3)
    assert past_record(np.array([0.2, 0.3, 0.4]), 0.3).tolist() == [False, False, True]
