"""A finished rollout judged by the episode PDM's contact rule, and the checks and joins every recorded/executed evaluator shares."""

import numpy as np
import pytest
import torch
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.closed_loop.judging import RowScene, judge_rollout
from e2e_devkit.evaluation.closed_loop.recorded import aligned_execution
from e2e_devkit.evaluation.contacts.collisions import ContactKind
from tests.fixtures.margin import RIGHT, SHAPE, TICKS, ego_poses, road, road_user, scene

ROLLOUT_TICKS = 12

DT = 0.1


def _rollouts(
    cars: list[tuple[float, float, float, float]],
    ticks: int = ROLLOUT_TICKS,
    ego_y: float = 0.0,
    category: PerceptionLabelV1 = PerceptionLabelV1.CAR,
) -> dict[str, torch.Tensor]:
    """The ego drives +x at 5 m/s along `ego_y`; each road user (4.5 x 1.8 m, of `category`) starts
    at `(x, y)` and drives at `(vx, vy)`, heading where it drives (+x when parked).
    """
    count = len(cars)
    pose = torch.zeros(1, ticks, 4)
    pose[..., 0] = 0.5 * torch.arange(ticks)
    pose[..., 1] = ego_y
    pose[..., 2] = 1.0
    start = torch.tensor([[x, y] for x, y, _, _ in cars])
    velocity = torch.tensor([[vx, vy] for _, _, vx, vy in cars])
    moving = velocity.norm(dim=-1, keepdim=True) > 0
    unit = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    heading = torch.where(moving, unit, torch.tensor([1.0, 0.0]))
    agent = torch.zeros(1, ticks, count, 4)
    agent[..., :2] = start + velocity * DT * torch.arange(ticks)[:, None, None]
    agent[..., 2:] = heading
    return {
        "active": torch.ones(1, ticks, dtype=torch.bool),
        "pose": pose,
        "speed": torch.full((1, ticks), 5.0),
        "frame": torch.zeros(1, ticks, dtype=torch.long),
        "vehicle": torch.tensor([[3.8, 4.8, 1.8, 2.7, 0.0]]),
        "agent_pose": agent,
        "agent_size": torch.tensor([1.8, 4.5]).expand(1, ticks, count, 2),
        "agent_velocity": velocity.expand(1, ticks, count, 2),
        "agent_present": torch.ones(1, ticks, count, dtype=torch.bool),
        "agent_id": torch.arange(1, count + 1).expand(1, ticks, count),
        "agent_category": torch.full((1, ticks, count), int(category) + 1),
        "ground": torch.zeros(1, ticks),
    }


def _rollout(agent_x: float, agent_speed: float) -> dict[str, torch.Tensor]:
    """The ego drives +x at 5 m/s; one car sits at `agent_x` and drives at `agent_speed` along +x."""
    return _rollouts([(agent_x, 0.0, agent_speed, 0.0)])


def test_driving_into_a_parked_car_is_the_egos_fault_on_the_tick_of_the_contact() -> None:
    out = judge_rollout(_rollout(agent_x=10.0, agent_speed=0.0), DT, [None])
    # The front bumper reaches the car's rear edge (7.75 m) at 0.5 m * 8 ticks + 3.8 m.
    assert out["contact"][0].nonzero().flatten().tolist() == [8]
    assert out["at_fault"][0].nonzero().flatten().tolist() == [8]
    assert bool(out["ttc_violation"][0])


def test_an_oncoming_vehicle_into_the_ego_in_its_lane_is_not_its_fault() -> None:
    """On the two-lane road (the ego's lane is y in [-3.5, 0]), a road user comes the other way at
    y = -0.9, inside the ego's lane: a car is excused, a pedestrian is not."""
    row = RowScene(
        scene(ego_poses(lateral=lambda t: np.full_like(t, RIGHT)), map_data=road()),
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
    )
    oncoming = [(20.0, -0.9, -5.0, 0.0)]
    car = judge_rollout(_rollouts(oncoming, ticks=30, ego_y=RIGHT), DT, [row])
    assert car["contact"][0].any() and not car["at_fault"][0].any()
    assert _kinds(car) == ["EXEMPT"]
    walker = _rollouts(oncoming, ticks=30, ego_y=RIGHT, category=PerceptionLabelV1.PEDESTRIAN)
    assert judge_rollout(walker, DT, [row])["at_fault"][0].any()


def test_a_track_of_mixed_categories_is_judged_as_its_most_frequent_kind() -> None:
    """As the evaluators read it (``object_kinds.track_kinds``): seen as a car on one tick and a
    pedestrian on the others it is a pedestrian, at fault; the other way round, a car, excused."""
    row = RowScene(
        scene(ego_poses(lateral=lambda t: np.full_like(t, RIGHT)), map_data=road()),
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
    )
    oncoming = [(20.0, -0.9, -5.0, 0.0)]
    mostly_walker = _rollouts(
        oncoming, ticks=30, ego_y=RIGHT, category=PerceptionLabelV1.PEDESTRIAN
    )
    mostly_walker["agent_category"][0, 0] = int(PerceptionLabelV1.CAR) + 1
    assert judge_rollout(mostly_walker, DT, [row])["at_fault"][0].any()
    mostly_car = _rollouts(oncoming, ticks=30, ego_y=RIGHT)
    mostly_car["agent_category"][0, 0] = int(PerceptionLabelV1.PEDESTRIAN) + 1
    assert _kinds(judge_rollout(mostly_car, DT, [row])) == ["EXEMPT"]


def test_a_car_driving_into_the_rear_is_not_the_egos_fault() -> None:
    out = judge_rollout(_rollout(agent_x=-8.0, agent_speed=12.0), DT, [None])
    assert out["contact"][0].any() and not out["at_fault"][0].any()


def test_every_tick_of_an_overlap_carries_the_verdict_of_its_first_contact() -> None:
    """The ego keeps driving into the parked car after touching it on tick 8, and a faster car
    drives through its rear: each overlapping tick has the kind and fault of that track's first
    contact, and a tick without an overlap has none.
    """
    parked = judge_rollout(_rollout(agent_x=10.0, agent_speed=0.0), DT, [None])
    overlapping = parked["overlap_kind"][0] != ContactKind.NONE
    assert overlapping.nonzero().flatten().tolist() == list(range(8, ROLLOUT_TICKS))
    assert (parked["overlap_kind"][0, 8:] == ContactKind.TRACK_STOPPED).all()
    assert parked["overlap_at_fault"][0].tolist() == overlapping.tolist()
    rear = judge_rollout(_rollout(agent_x=-8.0, agent_speed=12.0), DT, [None])
    touched = rear["overlap_kind"][0] != ContactKind.NONE
    assert touched.any() and (rear["overlap_kind"][0, touched] == ContactKind.REAR).all()
    assert not rear["overlap_at_fault"][0].any()


REAR = (-8.0, 0.0, 12.0, 0.0)
FRONT = (12.0, 0.0, 1.0, 0.0)


def _kinds(out: dict[str, torch.Tensor]) -> list[str]:
    ticks = out["contact"][0].nonzero().flatten()
    return [ContactKind(int(kind)).name for kind in out["contact_kind"][0, ticks]]


def test_each_contact_tick_has_one_kind_and_the_kinds_count_the_contacts() -> None:
    """A car into the rear, one crossing into the side and the ego into a slower car ahead, on three
    ticks.
    """
    out = judge_rollout(_rollouts([REAR, (7.4, -12.0, 0.0, 8.0), FRONT], ticks=30), DT, [None])
    assert _kinds(out) == ["REAR", "LATERAL", "FRONT"]
    assert int((out["contact_kind"][0] != ContactKind.NONE).sum()) == int(out["contact"][0].sum())


def test_two_first_contacts_on_one_tick_name_the_at_fault_one() -> None:
    """A car into the rear and one into the side on the same tick: the tick counts once, as the at-
    fault lateral contact, whichever track comes first.
    """
    for cars in ([REAR, (5.4, -8.0, 0.0, 8.0)], [(5.4, -8.0, 0.0, 8.0), REAR]):
        out = judge_rollout(_rollouts(cars, ticks=30), DT, [None])
        assert out["contact"][0].nonzero().flatten().tolist() == [7]
        assert _kinds(out) == ["LATERAL"]


def test_two_at_fault_first_contacts_on_one_tick_name_the_lowest_track() -> None:
    """The ego into a parked car and a car crossing into its side on the same tick, both the ego's
    fault: the first track names the tick.
    """
    parked, side = (9.3, 0.0, 0.0, 0.0), (5.4, -8.0, 0.0, 8.0)
    for cars, kind in (([parked, side], "TRACK_STOPPED"), ([side, parked], "LATERAL")):
        out = judge_rollout(_rollouts(cars, ticks=30), DT, [None])
        assert out["contact"][0].nonzero().flatten().tolist() == [7]
        assert out["at_fault"][0].nonzero().flatten().tolist() == [7]
        assert _kinds(out) == [kind]


def test_a_car_far_away_is_no_contact_and_no_near_collision() -> None:
    out = judge_rollout(_rollout(agent_x=80.0, agent_speed=0.0), DT, [None])
    assert not out["contact"].any() and not out["ttc_violation"].any()


CAR = PerceptionLabelV1.CAR


ALIASES = {"new": "old"}  # the recording's join: one road user whose tracker switched IDs


def run(old_until, new_from=10):
    """A Scene of a car ahead whose ID switches from "old" to "new" (rows ``new_from`` on)."""
    ticks = np.arange(TICKS)
    x = 20.0 + 5.0 * 0.1 * ticks
    old = road_user("old", CAR, x[:old_until], RIGHT, ticks=ticks[:old_until])
    new = road_user("new", CAR, x[new_from:] + 0.5, RIGHT, ticks=ticks[new_from:])
    return scene(ego_poses(), [old, new])


def track_ids(scene_, row):
    return scene_.annotations.at(row).boxes.track_ids


def test_a_run_that_keeps_the_trackers_switch_row_is_joined():
    # The recording lost the switch frame (old ends on row 9, new starts on row 10); the run
    # kept it, so row 10 has both IDs: the later one stays, under the recording's owner.
    recorded, executed = run(old_until=10), run(old_until=11)
    assert track_ids(executed, 10) == ("old", "new")
    joined, dropped = aligned_execution(recorded, executed, ALIASES, SHAPE, what="margin")
    assert track_ids(joined, 10) == ("old",) and dropped == (("old", 10),)
    assert joined.annotations.at(10).boxes.positions[0, 0] == pytest.approx(25.5)


def test_a_run_with_the_later_ids_lone_early_row_is_joined():
    # The run shows "new" once on row 10, a row before "old" ends (row 11), and again from
    # row 14: the lone row goes, and "old" keeps rows 10 and 11 under the owner.
    ticks = np.arange(TICKS)
    x = 20.0 + 5.0 * 0.1 * ticks
    later = np.r_[10, 14:TICKS]
    executed = scene(
        ego_poses(),
        [
            road_user("old", CAR, x[:12], RIGHT, ticks=ticks[:12]),
            road_user("new", CAR, x[later] + 0.5, RIGHT, ticks=later),
        ],
    )
    assert track_ids(executed, 10) == ("old", "new")
    joined, dropped = aligned_execution(run(old_until=10), executed, ALIASES, SHAPE, what="margin")
    assert track_ids(joined, 10) == ("old",) and dropped == (("new", 10),)
    assert joined.annotations.at(10).boxes.positions[0, 0] == pytest.approx(25.0)


def test_a_longer_overlap_is_still_refused():
    recorded, executed = run(old_until=10), run(old_until=12)
    with pytest.raises(ValueError, match="same Scene row"):
        aligned_execution(recorded, executed, ALIASES, SHAPE, what="margin")


def test_long_rollout_bounds_track_history_and_preserves_priority(monkeypatch):
    """Changing slots and a later at-fault track must not change first contacts or TTC."""
    from e2e_devkit.evaluation.closed_loop import judging

    ticks = 30
    data = _rollouts([REAR, (5.4, -8.0, 0.0, 8.0), FRONT], ticks=ticks)
    data["agent_id"] = data["agent_id"].clone()
    data["agent_id"][0, 16:, 1] = torch.arange(100, 100 + ticks - 16)
    for name, tensor in data.items():
        if name.startswith("agent_"):
            data[name] = tensor.clone()
            data[name][:, 5::2] = tensor[:, 5::2].flip(2)
    expected = judge_rollout(data, DT, [None])
    assert expected["at_fault"][0, 7] and expected["ttc_violation"][0]
    monkeypatch.setattr(judging, "TRACK_CELLS_PER_BATCH", ticks)
    score = judging.episode_contacts

    def bounded(scene, ego, road, **kwargs):
        """Fail if scoring materializes more than one track timeline at once."""
        assert road.valid.numel() <= ticks
        return score(scene, ego, road, **kwargs)

    monkeypatch.setattr(judging, "episode_contacts", bounded)
    actual = judge_rollout(data, DT, [None])
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key


def test_stationary_ego_still_detects_contact_without_a_ttc_violation():
    """A stopped ego can be hit by traffic, but has no qualifying projection."""
    data = _rollout(agent_x=-8.0, agent_speed=12.0)
    data["speed"].zero_()
    data["pose"][..., 0] = 0
    out = judge_rollout(data, DT, [None])
    assert out["contact"].any()
    assert not out["at_fault"].any() and not out["ttc_violation"].any()
