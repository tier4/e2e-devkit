"""What separates PDMS v1 from EPDMS v2, and proof that both still compute.

The two versions share every component metric, every backend and the vendored
formula module; ``v1`` even reports ``driving_direction_compliance``,
``traffic_light_compliance`` and ``lane_keeping`` -- it just does not aggregate
them.  Five things actually differ: the aggregation partition, extended
comfort, the human-penalty default, how ``history_comfort`` is reduced, and
the poses that time to collision projects from.

Before this file only v2 was ever computed.  ``version="v1"`` appeared in the
suite three times and every one of them checked a string: that the config
accepts it, that it resolves a metric name list, that it rejects
``extended_comfort``.  No test scored anything with it, on either backend --
while v1 carries its own ``history_comfort`` reduction on CPU and three more
branches in the GPU backend.  ``--version v1`` is advertised on two CLIs, so those numbers are a supported output; this file is
what makes that true rather than claimed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from t4scene import PlanningOutput
from t4scene.data.ego import planar_pose_3d
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence
from t4scene.data.traffic_light import SignalState, TrafficLightSequence
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.evaluators.proposal_score.constants import PDM_HORIZON_FRAMES
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    NAVSIM_AGGREGATION,
    T4NavSimScorerConfig,
)
from tests.fixtures.maps import lights, scene_with_native_map
from tests.fixtures.plans import plan_of, recorded_future

# Component values for a plan that infringes nothing.  Cases below override one
# or two entries, which is what isolates a version's response to that metric.
PERFECT: dict[str, float] = {
    "no_at_fault_collisions": 1.0,
    "drivable_area_compliance": 1.0,
    "driving_direction_compliance": 1.0,
    "traffic_light_compliance": 1.0,
    "ego_progress": 1.0,
    "time_to_collision_within_bound": 1.0,
    "lane_keeping": 1.0,
    "history_comfort": 1.0,
}

#: ``(label, component overrides, v1 score, v2 score)``.
#:
#: v1 PDMS   = NC*DAC           * (5*EP + 5*TTC          + 2*HC) / 12
#: v2 EPDMS  = NC*DAC*DDC*TLC   * (5*EP + 5*TTC + 2*LK   + 2*HC) / 14
#:
#: The first two infraction rows are the reason a v1 number and a v2 number can
#: never be compared: running a red light or driving the wrong way is FATAL to
#: v2 and completely invisible to v1, which still returns a perfect score.
AGGREGATION_GOLDEN: tuple[tuple[str, dict[str, float], float, float], ...] = (
    ("no infraction", {}, 1.0, 1.0),
    ("ran a red light", {"traffic_light_compliance": 0.0}, 1.0, 0.0),
    ("drove the wrong way", {"driving_direction_compliance": 0.0}, 1.0, 0.0),
    ("left its lane", {"lane_keeping": 0.0}, 1.0, 6.0 / 7.0),
    ("half the progress", {"ego_progress": 0.5}, 19.0 / 24.0, 23.0 / 28.0),
    ("uncomfortable", {"history_comfort": 0.0}, 5.0 / 6.0, 6.0 / 7.0),
    ("collided", {"no_at_fault_collisions": 0.0}, 0.0, 0.0),
    ("left the drivable area", {"drivable_area_compliance": 0.0}, 0.0, 0.0),
    (
        "a red light and a lane departure",
        {"traffic_light_compliance": 0.5, "lane_keeping": 0.5},
        1.0,
        6.5 / 14.0,
    ),
)


def _aggregate(version: str, values: dict[str, float], extended: float | None = None) -> float:
    scorer = T4NavSimScorer(T4NavSimScorerConfig(version=version, device="cpu"))
    return scorer._aggregate(values, extended)


@pytest.mark.parametrize("label,overrides,expected_v1,expected_v2", AGGREGATION_GOLDEN)
def test_the_two_aggregations_match_their_published_formulas(
    label, overrides, expected_v1, expected_v2
):
    """Golden values for both partitions, computed by hand from the weights.

    ``NAVSIM_AGGREGATION`` is the one place the partition is written down and a
    single edit there moves a metric between groups.  That is the point of the
    table -- and the reason it needs a golden outside itself, or the test would
    only assert that the table equals itself.
    """
    values = {**PERFECT, **overrides}
    assert _aggregate("v1", values) == pytest.approx(expected_v1), f"v1 {label}"
    assert _aggregate("v2", values) == pytest.approx(expected_v2), f"v2 {label}"


def test_v1_is_blind_to_the_infractions_v2_treats_as_fatal():
    """Stated on its own because it is the headline incomparability.

    Both versions COMPUTE ``traffic_light_compliance`` and
    ``driving_direction_compliance`` -- they are in the shared component set and
    both versions report them -- so this is a property of the aggregation, not
    of what was measured.
    """
    for metric in ("traffic_light_compliance", "driving_direction_compliance"):
        values = {**PERFECT, metric: 0.0}
        assert _aggregate("v1", values) == pytest.approx(1.0)
        assert _aggregate("v2", values) == pytest.approx(0.0)
        assert metric not in NAVSIM_AGGREGATION["v1"].dependencies
        assert metric in NAVSIM_AGGREGATION["v2"].multiplicative


def test_extended_comfort_enters_only_the_v2_denominator():
    """v2's extended term is weighted only over the windows that have it."""
    assert _aggregate("v2", PERFECT, extended=None) == pytest.approx(1.0)
    assert _aggregate("v2", PERFECT, extended=1.0) == pytest.approx(1.0)
    # 14 of 16 weight at 1.0, the extended 2 at 0.0.
    assert _aggregate("v2", PERFECT, extended=0.0) == pytest.approx(14.0 / 16.0)
    assert NAVSIM_AGGREGATION["v1"].extended is None


def test_the_human_penalty_filter_is_a_v2_capability_not_a_v2_default():
    """Asking v1 for it is an error, not a no-op.

    Both scorers gate the filter on ``version == "v2"`` as well as on the flag,
    so ``human_penalty_filter=True`` on v1 used to do nothing while
    ``use_human_filter`` reported ``True`` -- a knob that validates, reads back
    as on, and changes no number.  ``require_extended_comfort`` already rejects
    the same way, so this closes the odd one out.
    """
    assert T4NavSimScorerConfig(version="v2").use_human_filter is True
    assert T4NavSimScorerConfig(version="v1").use_human_filter is False
    assert T4NavSimScorerConfig(version="v2", human_penalty_filter=False).use_human_filter is False
    # Turning it off on v1 is what v1 already does; turning it on is not v1.
    assert T4NavSimScorerConfig(version="v1", human_penalty_filter=False).use_human_filter is False
    with pytest.raises(ValueError, match="human_penalty_filter"):
        T4NavSimScorerConfig(version="v1", human_penalty_filter=True)


def _plan(scene, lateral_offset_m: float = 0.0) -> PlanningOutput:
    """The recorded human future, optionally pushed sideways."""
    human = recorded_future(scene, PDM_HORIZON_FRAMES, 0.1)
    poses = np.asarray(human, dtype=np.float32).copy()
    poses[:, 1] += lateral_offset_m
    return plan_of(poses)


def test_the_human_filter_moves_components_not_just_the_score():
    """v2 cancels a penalty the recorded human also incurs; v1 has no such filter.

    The human drives at 5 m/s and brakes to a stop just behind a standing car: no contact, but a
    time to collision under the bound. The same plan then differs in the component between the
    versions, not only in the aggregation.
    """
    scene = scene_with_native_map()
    rows = len(scene.timestamps_ns)
    times = (np.arange(rows) - scene.current_index) * 0.1
    braking = np.clip(times - 2.4, 0, 5 / 3.5)
    poses = scene.ego.poses.copy()
    poses[:, 0] = 5 * np.minimum(times, 2.4) + 5 * braking - 3.5 / 2 * braking**2
    scene.ego.poses_3d = planar_pose_3d(poses)
    # Green, or the filter would also cancel the red light that this human runs.
    light = int(scene.traffic_lights.at(0).group_ids[0])
    scene.traffic_lights = TrafficLightSequence.from_frames(
        [lights(light, SignalState.GREEN)] * rows
    )
    plan = _plan(scene)
    ego_front = plan.poses[0][-1][0] + scene.ego.shape.base_link_to_front
    car = Objects(
        boxes=BoxObjects(
            positions=np.array([[ego_front + 0.4 + 4.0 / 2, 0.0, 0.0]]),
            dimensions=np.array([[2.0, 4.0, 1.5]]),
            headings=np.zeros(1),
            velocities=np.zeros((1, 2)),
            labels=np.array([PerceptionLabelV1.CAR]),
            track_ids=("car",),
        )
    )
    scene.annotations = ObjectSequence.from_frames([car] * rows)

    def score(version, **settings):
        config = T4NavSimScorerConfig(version=version, device="cpu", **settings)
        return T4NavSimScorer(config).score(plan, scene).values

    raw, filtered, v1 = score("v2", human_penalty_filter=False), score("v2"), score("v1")
    ttc = "time_to_collision_within_bound"
    assert raw["no_at_fault_collisions"] == 1.0
    assert (raw[ttc], filtered[ttc], v1[ttc]) == (0.0, 1.0, 0.0)
    assert {k for k in raw if raw[k] != pytest.approx(filtered[k], nan_ok=True)} == {ttc, "score"}


@pytest.mark.data
class TestVersionsOnARealWindow:
    """Both versions, end to end, on a scene off the disk.

    The synthetic tests above pin the formula; these pin that the whole v1 path
    -- component metrics, its own ``history_comfort`` reduction, the aggregation
    -- runs and produces a number, which is exactly what nothing checked.
    """

    def test_v1_scores_a_real_window(self, scene):
        result = T4NavSimScorer(T4NavSimScorerConfig(version="v1", device="cpu")).score(
            _plan(scene), scene
        )
        assert set(result.values) == set(result.metric_names)
        # v1 exposes the shared component set and no extended comfort.
        assert "extended_comfort" not in result.values
        for name, value in result.values.items():
            assert 0.0 <= value <= 1.0, f"{name}={value}"
        # The recorded human plan should not be driving out of its own lane.
        assert result.values["drivable_area_compliance"] == pytest.approx(1.0)

    def test_the_versions_share_the_components_once_the_filter_is_held_fixed(self, scene):
        """The component metrics are one implementation; two things move them.

        A version flag inside a metric would be a leak, so this pins that there
        is none -- but only after neutralising the two differences that are
        deliberate: v2's human-penalty filter, which rewrites component values
        rather than the aggregation, and ``history_comfort``, which v1 reduces
        over the plan alone.  With the filter off on both, every remaining
        component must match exactly.
        """
        plan = _plan(scene)
        v1 = T4NavSimScorer(T4NavSimScorerConfig(version="v1", device="cpu")).score(plan, scene)
        v2 = T4NavSimScorer(
            T4NavSimScorerConfig(version="v2", device="cpu", human_penalty_filter=False)
        ).score(plan, scene)

        shared = (set(v1.values) & set(v2.values)) - {"score", "history_comfort"}
        assert shared, "the versions should share the component metrics"
        for name in sorted(shared):
            assert v1.values[name] == pytest.approx(v2.values[name]), name
        for result in (v1, v2):
            assert 0.0 <= result.values["history_comfort"] <= 1.0

    def test_v1_aggregates_from_its_own_components(self, scene):
        """The reported ``score`` is the v1 partition of the reported values."""
        result = T4NavSimScorer(T4NavSimScorerConfig(version="v1", device="cpu")).score(
            _plan(scene), scene
        )
        assert result.values["score"] == pytest.approx(_aggregate("v1", dict(result.values)))


@pytest.mark.gpu
@pytest.mark.data
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_cpu_and_gpu_backends_agree_on_a_real_window(scene, version):
    """The GPU backend is a rewrite, not a port, and v1 has three branches in it.

    Neither version had a CPU/GPU comparison before this. float32 on the GPU
    against float64 on the CPU is why the tolerance is loose; the point is that
    the two backends compute the same metric, not the same bits.
    """
    if not torch.cuda.is_available():  # pragma: no cover - the marker handles it
        pytest.skip("CUDA is required")

    plan = _plan(scene)
    cpu = T4NavSimScorer(T4NavSimScorerConfig(version=version, device="cpu")).score(plan, scene)
    gpu = T4NavSimScorer(T4NavSimScorerConfig(version=version, device="cuda")).score(plan, scene)

    assert set(cpu.values) == set(gpu.values)
    for name in sorted(cpu.values):
        assert cpu.values[name] == pytest.approx(gpu.values[name], abs=1e-6), name
