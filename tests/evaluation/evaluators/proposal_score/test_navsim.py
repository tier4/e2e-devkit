"""NAVSIM metric versions and selection, extended comfort on plan pairs, and the comfort verdicts of NAVSIM's own code."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, TurnIndicator

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.comfort import (
    ego_is_comfortable_torch,
    extended_comfort_torch,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    NAVSIM_V1_METRICS,
    NAVSIM_V2_METRICS,
    NavSimScoringError,
    T4NavSimResult,
    T4NavSimScorerConfig,
    required_navsim_metric_names,
    resolve_navsim_metric_names,
)
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.transforms import to_world
from e2e_devkit.sim.proposals.enums import StateIndex
from tests.fixtures import pdms_reference as reference


def test_pdm_versions_are_the_only_metric_versions():
    assert T4NavSimScorerConfig(version="v1").version == "v1"
    assert T4NavSimScorerConfig(version="v2").version == "v2"
    with pytest.raises(ValueError, match="version"):
        T4NavSimScorerConfig(version="t4")


def test_metric_selection_preserves_order_and_adds_only_internal_dependencies():
    assert resolve_navsim_metric_names("v1") == NAVSIM_V1_METRICS
    assert resolve_navsim_metric_names("v2", ("score", "ego_progress")) == (
        "score",
        "ego_progress",
    )
    assert required_navsim_metric_names("v2", ("score",)) == frozenset(NAVSIM_V2_METRICS)

    config = T4NavSimScorerConfig(
        version="v2",
        metric_names=("score", "ego_progress"),
        device="cpu",
    )
    assert config.metric_names == ("score", "ego_progress")
    assert config.selected_metric_names == ("score", "ego_progress")

    result = T4NavSimResult("v2", {"score": 0.4, "ego_progress": 0.8})
    assert result.metric_names == ("score", "ego_progress")
    assert result.values == {"score": 0.4, "ego_progress": 0.8}
    with pytest.raises(NavSimScoringError, match="was not requested"):
        _ = result.value("history_comfort")


def test_unavailable_components_remain_nan_through_results_and_human_filter():
    from e2e_devkit.evaluation.evaluators.proposal_score.scorer import _apply_human_filter

    raw = {"driving_direction_compliance": float("nan")}
    result = T4NavSimResult("v2", raw)
    assert np.isnan(result.values["driving_direction_compliance"])
    assert np.isnan(
        _apply_human_filter(raw, {"driving_direction_compliance": 0})[
            "driving_direction_compliance"
        ]
    )
    for invalid in (float("inf"), float("-inf"), True, "nan"):
        with pytest.raises(ValueError):
            T4NavSimResult("v2", {"driving_direction_compliance": invalid})


def test_unavailable_component_keeps_its_weight_when_scored_as_passing():
    scorer = T4NavSimScorer(T4NavSimScorerConfig(version="v1", device="cpu"))
    values = {
        "no_at_fault_collisions": 1.0,
        "drivable_area_compliance": 1.0,
        "ego_progress": float("nan"),
        "time_to_collision_within_bound": 0.0,
        "history_comfort": 1.0,
    }
    assert scorer._aggregate(values, None) == pytest.approx(7.0 / 12.0)
    assert np.isnan(values["ego_progress"])


def test_metric_selection_rejects_unknown_duplicate_and_version_specific_names():
    with pytest.raises(ValueError, match="unknown metrics"):
        resolve_navsim_metric_names("v2", ("not_a_metric",))
    with pytest.raises(ValueError, match="duplicates"):
        resolve_navsim_metric_names("v2", ("score", "score"))
    with pytest.raises(ValueError, match="unknown metrics"):
        resolve_navsim_metric_names("v1", ("extended_comfort",))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extended_comfort_is_invariant_to_the_frame_of_each_plan(dtype):
    steps = torch.arange(50, dtype=dtype)
    previous = torch.zeros((2, 50, 11), dtype=dtype)
    previous[..., StateIndex.X] = steps
    previous[..., StateIndex.ACCELERATION_X] = 0.5
    previous[..., StateIndex.HEADING] = steps * 0.02
    current = previous.clone()
    current[1, :, StateIndex.HEADING] = steps * 0.2
    expected = torch.tensor([1.0, 0.0], dtype=dtype)
    torch.testing.assert_close(extended_comfort_torch(previous, current, 0.1, 5), expected)

    def reexpress(states, yaw, x, y):
        rotated = states.clone()
        xy = slice(StateIndex.X, StateIndex.Y + 1)
        rotated[..., xy] = to_world(states[..., xy], states.new_tensor([x, y]), yaw_to_cos_sin(yaw))
        heading = states[..., StateIndex.HEADING] + yaw
        rotated[..., StateIndex.HEADING] = torch.atan2(heading.sin(), heading.cos())
        return rotated

    old_frame = reexpress(previous, torch.tensor(-1.6, dtype=dtype), -100, 20)
    new_frame = reexpress(current, torch.tensor(2.8, dtype=dtype), 100, -30)
    torch.testing.assert_close(extended_comfort_torch(old_frame, new_frame, 0.1, 5), expected)


def test_extended_comfort_scores_a_pair_of_consecutive_plans():
    """The branch that had been unreachable, exercised end to end.

    Two identical plans one cycle apart are perfectly consistent, so the score
    is 1; a plan that swings sideways against its predecessor is not.
    """
    import numpy as np

    from tests.fixtures.pdms_reference import (
        extended_comfort_navsim,
    )

    dt = 0.1
    steps = 40

    def poses(x, y, heading):
        # The reference takes [x, y, cos, sin], not (x, y, heading).
        return np.column_stack([x, y, np.cos(heading), np.sin(heading)])

    x = np.linspace(0.5, 20.0, steps)
    straight = poses(x, np.zeros(steps), np.zeros(steps))
    same = extended_comfort_navsim(straight, straight, dt=dt, observation_interval=0.5)
    assert same == pytest.approx(1.0)

    lateral = np.linspace(0.0, 6.0, steps) ** 2 / 6.0
    swerve = poses(x, lateral, np.gradient(lateral, x))
    differing = extended_comfort_navsim(straight, swerve, dt=dt, observation_interval=0.5)
    assert 0.0 <= differing <= 1.0
    assert differing < same


class TestLaneChangeExemption:
    """The mask's alignment and widening, which nothing else would catch.

    Off by one sample here silently exempts a drifting frame or convicts a
    signalled one, and the aggregate moves by too little to notice.
    """

    @staticmethod
    def _mask(values, pre=0.0, post=0.0, interval=0.1):
        from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
            lane_change_exempt,
        )

        return lane_change_exempt(np.asarray(values), interval, pre, post).astype(int).tolist()

    def test_unknown_is_not_disabled(self):
        # Public UNKNOWN leaves exemption undecidable; DISABLED explicitly denies it.
        assert self._mask([0, 1, 2, 3]) == [None, 0, 1, 1]

    def test_known_signal_overrides_unknown_grace(self):
        assert self._mask([1, 0, 1, 2], pre=0.1, post=0.1) == [None, None, 1, 1]

    def test_grace_widens_both_ways_by_its_own_amount(self):
        assert self._mask([1, 1, 1, 2, 1, 1, 1], pre=0.2, post=0.1) == [0, 1, 1, 1, 1, 0, 0]

    def test_no_signal_exempts_nothing(self):
        assert self._mask([1] * 5, pre=1.0, post=1.0) == [0] * 5

    def test_entry_t_is_the_scored_pose_t(self):
        from e2e_devkit.evaluation.evaluators.proposal_score.scene_reference import (
            indicators_with_current,
        )

        scene = T4Scene(
            scene_metadata=SceneMetadata("indicators"),
            timestamps_ns=np.arange(5, dtype=np.int64) * 100_000_000,
            current_index=0,
            ego=EgoSequence(
                turn_indicators=np.array([TurnIndicator.LEFT, *([TurnIndicator.DISABLED] * 4)])
            ),
        )
        indicators = indicators_with_current(scene)
        assert indicators.tolist() == [2, 1, 1, 1, 1]
        assert self._mask(indicators) == [1, 0, 0, 0, 0]


def test_extended_comfort_matches_the_navsim_reference_on_noisy_plan_pairs():
    """The torch kernel gives the NumPy reference's verdict, on pairs that fail it and pairs that pass."""
    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.comfort import (
        extended_comfort_torch,
    )
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.arrays import float64
    from tests.fixtures.pdms_reference import extended_comfort_navsim, simulate_poses

    rng = np.random.default_rng(0)
    dt, shift, wheel_base, speed = 0.1, 5, 2.79, 6.0
    verdicts = []
    for noise in (0.0, 0.002, 0.01, 0.05, 0.2, 0.5) * 4:
        x = speed * dt * np.arange(41)
        base = np.stack([x, 0.3 * np.sin(x / 8), 0.03 * np.cos(x / 8)], axis=-1)
        previous = base + rng.normal(0, noise, base.shape)
        current = base + rng.normal(0, noise, base.shape)
        expected = extended_comfort_navsim(
            xy_yaw_to_xy_cos_sin(float64(previous)).numpy(),
            xy_yaw_to_xy_cos_sin(float64(current)).numpy(),
            dt,
            observation_interval=shift * dt,
            initial_velocity=(speed, speed),
        )
        states = [
            torch.as_tensor(simulate_poses(plan[None], np.array([speed]), wheel_base, dt)[0])
            for plan in (previous, current)
        ]
        verdicts.append((expected, float(extended_comfort_torch(states[0], states[1], dt, shift))))
    assert all(expected == actual for expected, actual in verdicts)
    assert {expected for expected, _ in verdicts} == {0.0, 1.0}


# The six verdicts of NAVSIM's own ``ego_is_comfortable`` (tags v1.1 and v2.2) on states of
# ``_comfort_states``. Their angular rates are zero, so v2's move to the box centre changes nothing.
NAVSIM_COMFORT = [
    # wave, pulse, pulse rows, lateral, turn, v1.1, v2
    (1.0, 0, 0, 1.0, 0.1, "111111", "111111"),
    (3.0, 0, 0, 1.0, 0.1, "111111", "011011"),
    (5.0, 0, 0, 1.0, 0.1, "011111", "010011"),
    (0, -5.0, 6, 0, 0, "111111", "011011"),
    (0, -6.0, 4, 0, 0, "111111", "011111"),
    (0, -3.0, 8, 0, 0, "111111", "111111"),
    (0, -3.0, 3, 0, 0, "111111", "111111"),
    (0, 4.0, 5, 0, 0, "111111", "011111"),
    (0, 2.0, 12, 0, 0, "111111", "111111"),
    (0, -9.0, 10, 0, 0, "011011", "010011"),
    (0, 0, 0, 4.0, 0, "111111", "110111"),
    (0, 0, 0, 5.5, 0, "101111", "100111"),
    (0, 0, 0, 8.0, 0, "101111", "100111"),
    (0, 0, 0, 0, 0.3, "111111", "111111"),
    (0, 0, 0, 0, 0.46, "111100", "111100"),
    (0, 0, 0, 0, 0.6, "111100", "111100"),
    (2.0, -2.0, 4, 3.0, 0.2, "111111", "111011"),
    (0.5, 0, 0, 0.5, 0, "111111", "111111"),
]


def _comfort_states(wave, pulse, rows, lateral, turn):
    """4 s at 10 Hz: a longitudinal wave with one square pulse, a lateral wave and a weaving heading."""
    times = np.arange(41) * 0.1
    states = np.zeros((41, reference.STATE_SIZE))
    states[:, reference.STATE_ACC_X] = wave * np.sin(1.5 * times)
    states[15 : 15 + rows, reference.STATE_ACC_X] += pulse
    states[:, reference.STATE_ACC_Y] = lateral * np.cos(2.0 * times)
    states[:, reference.STATE_HEADING] = turn * np.sin(2.0 * times)
    return states, times


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_comfort_gives_the_verdicts_of_navsims_own_code(version):
    states, times = zip(*(_comfort_states(*row[:5]) for row in NAVSIM_COMFORT), strict=True)
    expected = [[flag == "1" for flag in row[5 + (version == "v2")]] for row in NAVSIM_COMFORT]
    batch = np.stack(states)
    actual = ego_is_comfortable_torch(torch.as_tensor(batch), torch.as_tensor(times[0]), version)
    np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(reference.ego_is_comfortable(batch, times[0], version), expected)
