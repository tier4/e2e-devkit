"""The yielding verdict of measured crossings: PET and entry-gap lines per road-user type."""

import copy
import dataclasses
import pickle

import pytest
import torch

from e2e_devkit.evaluation.contacts.conflict import CrossingOrder, Crossings
from e2e_devkit.evaluation.evaluators.yield_crossing.verdict import (
    Measure,
    Unjudged,
    YieldLines,
    judge_crossings,
)
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

PEDESTRIAN, BICYCLE, VEHICLE = (
    int(TrackedObjectType.PEDESTRIAN),
    int(TrackedObjectType.BICYCLE),
    int(TrackedObjectType.VEHICLE),
)
SPEEDS = torch.full((1, 91), 5.0, dtype=torch.float64)


def crossings(order, exit_tick=-1, entry_tick=-1, ego_zone=(-1, -1), road_zone=(-1, -1)):
    """One road user (B = A = 1) with the given order and ticks."""

    def one(value):
        return torch.tensor([[value]])

    return Crossings(
        order=one(int(order)),
        shared_cells=one(12),
        zone_cells=one(10),
        exit_tick=one(exit_tick),
        entry_tick=one(entry_tick),
        pet_cell_xy=torch.zeros(1, 1, 2, dtype=torch.float64),
        ego_zone_ticks=torch.tensor([[ego_zone]]),
        road_user_zone_ticks=torch.tensor([[road_zone]]),
    )


PEDESTRIAN_FIRST = crossings(CrossingOrder.ROAD_USER_FIRST, 52, 62, (62, 70), (40, 52))
EGO_FIRST = crossings(CrossingOrder.EGO_FIRST, 27, 46, (19, 27), (46, 52))


def judge(crossing, kind, lines=None, speeds=SPEEDS):
    return judge_crossings(crossing, torch.tensor([[kind]]), speeds, interval_s=0.1, lines=lines)


def test_pet_one_second_fails_the_pedestrian_line_and_passes_the_car_line():
    verdict = judge(PEDESTRIAN_FIRST, PEDESTRIAN)
    assert verdict.measure.item() == Measure.PET
    assert (verdict.value_s.item(), verdict.line_s.item()) == (pytest.approx(1.0), 1.3)
    assert verdict.judged.item() and not verdict.passed.item()
    assert verdict.unjudged.item() == Unjudged.JUDGED
    assert not judge(PEDESTRIAN_FIRST, BICYCLE).passed.item()
    assert judge(PEDESTRIAN_FIRST, VEHICLE).passed.item()


def test_values_are_ticks_times_the_interval_unrounded():
    verdict = judge(crossings(CrossingOrder.ROAD_USER_FIRST, 50, 63), PEDESTRIAN)
    assert verdict.value_s.item() == 13 * 0.1  # 1.3000000000000003, not rounded
    assert verdict.passed.item()  # the line comparison absorbs the float noise


def test_lines_are_inclusive():
    lines = YieldLines(pet_s={"pedestrian": 1.0}, entry_gap_s=2.7)
    assert judge(PEDESTRIAN_FIRST, PEDESTRIAN, lines).passed.item()
    assert judge(EGO_FIRST, BICYCLE, lines).passed.item()


def test_ego_first_is_judged_on_the_entry_gap_not_the_pet():
    verdict = judge(EGO_FIRST, BICYCLE)
    assert verdict.measure.item() == Measure.ENTRY_GAP
    assert (verdict.value_s.item(), verdict.line_s.item()) == (pytest.approx(2.7), 2.4)
    assert verdict.passed.item()
    assert not judge(EGO_FIRST, VEHICLE, YieldLines(entry_gap_s=3.0)).passed.item()


def test_ego_first_while_nearly_stopped_gives_no_verdict():
    speeds = SPEEDS.clone()
    speeds[0, 27] = 0.4  # the tick the ego leaves the deciding cell
    verdict = judge(EGO_FIRST, PEDESTRIAN, YieldLines(entry_gap_s=10.0), speeds)
    assert verdict.measure.item() == Measure.ENTRY_GAP
    assert not verdict.judged.item() and not verdict.passed.item()
    assert verdict.unjudged.item() == Unjudged.EGO_NEARLY_STOPPED


def test_an_unknown_ego_speed_gives_no_verdict():
    speeds = SPEEDS.clone()
    speeds[0, 27] = float("nan")
    verdict = judge(EGO_FIRST, PEDESTRIAN, speeds=speeds)
    assert not verdict.judged.item() and verdict.unjudged.item() == Unjudged.EGO_NEARLY_STOPPED


def test_float32_speeds_are_judged_in_float64():
    # At 0.02 s ticks, 60 ticks against the 1.2 s line: a float32 product falls short of it.
    pet = crossings(CrossingOrder.ROAD_USER_FIRST, 40, 100)
    verdict = judge_crossings(pet, torch.tensor([[BICYCLE]]), SPEEDS.float(), interval_s=0.02)
    assert verdict.value_s.dtype == torch.float64 and verdict.passed.item()


@pytest.mark.parametrize(
    ("order", "reason"),
    [
        (CrossingOrder.NONE, Unjudged.NO_SHARED_CELL),
        (CrossingOrder.NO_CROSSING, Unjudged.NO_CROSSING),
    ],
)
def test_no_crossing_gives_no_verdict(order, reason):
    verdict = judge(crossings(order), VEHICLE)
    assert verdict.measure.item() == Measure.NONE and verdict.value_s.isnan().item()
    assert not verdict.judged.item() and verdict.unjudged.item() == reason


def test_a_subset_of_types_or_an_added_type_needs_no_code_change():
    only_pedestrians = YieldLines(pet_s={TrackedObjectType.PEDESTRIAN: 1.3})
    verdict = judge(PEDESTRIAN_FIRST, VEHICLE, only_pedestrians)
    assert not verdict.judged.item() and verdict.unjudged.item() == Unjudged.NO_LINE
    with_objects = YieldLines(pet_s={"pedestrian": 1.3, "generic_object": 0.5})
    assert judge(
        PEDESTRIAN_FIRST, int(TrackedObjectType.GENERIC_OBJECT), with_objects
    ).passed.item()
    assert judge(
        EGO_FIRST, VEHICLE, only_pedestrians
    ).judged.item()  # one entry-gap line for every type


def test_judges_a_whole_batch_at_once():
    batch = Crossings(
        **{
            name: torch.cat([getattr(PEDESTRIAN_FIRST, name), getattr(EGO_FIRST, name)], dim=1)
            for name in PEDESTRIAN_FIRST.__dataclass_fields__
        }
    )
    verdict = judge_crossings(batch, torch.tensor([[PEDESTRIAN, BICYCLE]]), SPEEDS, interval_s=0.1)
    assert verdict.measure.tolist() == [[Measure.PET, Measure.ENTRY_GAP]]
    assert verdict.passed.tolist() == [[False, True]]


@pytest.mark.parametrize(
    "lines",
    [
        {"pet_s": {"animal": 2.0}},
        {"pet_s": {"pedestrian": -1.0}},
        {"pet_s": [("pedestrian", 1.0)]},
        {"entry_gap_s": float("nan")},
        {"standstill_mps": True},
    ],
)
def test_rejects_invalid_lines(lines):
    with pytest.raises(ValueError):
        YieldLines(**lines)


def test_rejects_a_non_positive_interval():
    with pytest.raises(ValueError, match="interval_s"):
        judge_crossings(PEDESTRIAN_FIRST, torch.tensor([[PEDESTRIAN]]), SPEEDS, interval_s=0.0)


def test_the_ego_at_exactly_the_stopped_speed_is_judged():
    def at_exit(speed):
        speeds = SPEEDS.clone()
        speeds[0, 27] = speed  # EGO_FIRST leaves the deciding cell on tick 27
        return judge(EGO_FIRST, VEHICLE, speeds=speeds)

    assert at_exit(0.5).judged.item()
    assert at_exit(0.5 - 1e-6).unjudged.item() == Unjudged.EGO_NEARLY_STOPPED


def test_rejects_types_and_speeds_off_the_crossings_axes():
    batch = Crossings(
        **{
            name: torch.cat([getattr(PEDESTRIAN_FIRST, name), getattr(EGO_FIRST, name)], dim=1)
            for name in PEDESTRIAN_FIRST.__dataclass_fields__
        }
    )
    with pytest.raises(ValueError, match="types must be"):
        judge_crossings(batch, torch.tensor([[PEDESTRIAN]]), SPEEDS, interval_s=0.1)
    for speeds in (SPEEDS[:, :27], SPEEDS[0], SPEEDS.expand(2, -1)):  # tick 27 is read
        with pytest.raises(ValueError, match="ego_speeds_mps"):
            judge(EGO_FIRST, VEHICLE, speeds=speeds)


def test_lines_pickle_copy_and_hash_like_other_configs():
    lines = YieldLines(pet_s={"pedestrian": 1.3, "vehicle": 1.0}, entry_gap_s=2.0)
    assert pickle.loads(pickle.dumps(lines)) == lines
    assert copy.deepcopy(lines) == lines
    assert dataclasses.asdict(lines)["pet_s"] == {
        TrackedObjectType.PEDESTRIAN: 1.3,
        TrackedObjectType.VEHICLE: 1.0,
    }
    same = YieldLines(pet_s={TrackedObjectType.VEHICLE: 1.0, "pedestrian": 1.3}, entry_gap_s=2.0)
    assert same == lines and hash(same) == hash(lines)
