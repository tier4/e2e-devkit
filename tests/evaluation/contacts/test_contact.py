"""Inputs of the at-fault rule: lanes linked along the map, area flags, fitted speeds, the rear exception."""

import math
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.contacts.collisions import ContactKind
from e2e_devkit.evaluation.contacts.contact import (
    EpisodeContacts,
    contact_text,
    episode_contacts,
    from_behind,
    oncoming_vehicles,
)
from e2e_devkit.evaluation.contacts.lane_layout import LaneLayout
from e2e_devkit.evaluation.contacts.road_users import (
    EgoTensors,
    RoadUsers,
    scene_ego,
    scene_road_users,
    scene_step_s,
)
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import box_corners
from e2e_devkit.geometry.transforms import planar_matrix
from e2e_devkit.sim.kinematics import fitted_speeds
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType
from tests.fixtures.executed_scenes import DT, TICKS, executed, road_user
from tests.fixtures.margin import DT as MARGIN_DT
from tests.fixtures.margin import LEFT, RIGHT, TWO_WAY
from tests.fixtures.margin import TICKS as MARGIN_TICKS
from tests.fixtures.margin import ego_poses as margin_ego_poses
from tests.fixtures.margin import road_user as margin_road_user
from tests.fixtures.margin import scene as margin_scene

IDENTITY = np.array([0.0, 0.0, 1.0, 0.0])
MARGIN_T = np.arange(MARGIN_TICKS) * MARGIN_DT
# A 4 m x 1.95 m ego posed at its rear axle, 1 m behind its centre.
CENTRE_OFFSET, LENGTH, WIDTH, REAR_BUMPER = 1.0, 4.0, 1.95, -1.0


def two_lane_road(shared=True):
    """Two side-by-side lanes along +x (y in [-3.5, 0] and [0, 3.5]), each split at x = 0.

    With `shared`, the two lanelets of a lane share their bound points at x = 0, as
    in Lanelet2 maps; without it they only end at the same coordinates.
    """
    ids = iter(range(1, 1000))
    native = LaneletMap()
    for y_left, y_right in ((0.0, -3.5), (3.5, 0.0)):
        middle = {y: Point3d(next(ids), 0.0, y, 0) for y in (y_left, y_right)}
        for x0, x1 in ((-50.0, 0.0), (0.0, 50.0)):

            def bound(y, x0=x0, x1=x1, middle=middle):
                start = middle[y] if shared and x0 == 0.0 else Point3d(next(ids), x0, y, 0)
                end = middle[y] if shared and x1 == 0.0 else Point3d(next(ids), x1, y, 0)
                return LineString3d(next(ids), [start, end])

            lane = Lanelet(next(ids), bound(y_left), bound(y_right))
            lane.attributes["subtype"] = "road"
            native.add(lane)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


def lanes(scene_origin=IDENTITY, shared=True):
    scene = SimpleNamespace(
        map=two_lane_road(shared), global_origin_3d=planar_matrix(float64(scene_origin)).numpy()
    )
    return LaneLayout(scene)


def ego_box(x, y, yaw=0.0):
    pose = torch.tensor([[x, y, math.cos(yaw), math.sin(yaw)]], dtype=torch.float64)
    one = torch.ones(1, dtype=torch.float64)
    return box_corners(pose, CENTRE_OFFSET * one, LENGTH * one, WIDTH * one).numpy()


def flags(layout, x, y):
    straddles, off_road = layout.flags(ego_box(x, y))
    return bool(straddles[0]), bool(off_road[0])


def test_consecutive_lanelets_share_their_end_points():
    layout = lanes()
    assert sorted(len(after) for after in layout.successors.values()) == [0, 0, 1, 1]
    assert flags(layout, -1.0, -1.75) == (False, False)  # across the seam at x = 0


def test_ends_that_only_meet_are_not_linked():
    layout = lanes(shared=False)
    assert all(not after for after in layout.successors.values())
    assert flags(layout, -1.0, -1.75) == (True, False)


def test_side_by_side_lanes_straddle_and_a_corner_outside_is_off_the_road():
    layout = lanes()
    assert flags(layout, 10.0, 0.0) == (True, False)
    assert flags(layout, 10.0, -3.2) == (False, True)
    straddles, off_road = layout.flags(np.concatenate([ego_box(10.0, 0.0), ego_box(10.0, -1.75)]))
    assert straddles.tolist() == [True, False] and off_road.tolist() == [False, False]


def test_scene_coordinates_are_registered_to_the_map():
    # The Scene origin lies 30 m along map +x: Scene x = -30 is map x = 0.
    layout = lanes(np.array([30.0, 0.0, 1.0, 0.0]))
    assert flags(layout, -30.0, -1.75) == (False, False)
    assert flags(layout, 25.0, -1.75) == (False, True)


def test_fitted_speeds_fit_the_valid_ticks_in_the_window():
    ticks = torch.arange(20, dtype=torch.float64)
    xy = torch.zeros(20, 2, 2, dtype=torch.float64)
    xy[:, 0, 0] = 2.0 * ticks * 0.1  # 2 m/s along x
    xy[:, 1, 1] = -3.0 * ticks * 0.1  # 3 m/s along -y, seen on ticks 0-1 and 18-19 only
    valid = torch.ones(20, 2, dtype=torch.bool)
    valid[2:18, 1] = False
    speeds, _ = fitted_speeds(xy, valid, half_window_rows=5, interval_s=0.1)
    assert speeds[:, 0].tolist() == pytest.approx([2.0] * 20)
    assert speeds[0, 1].item() == pytest.approx(3.0)
    assert speeds[10, 1].item() == 0.0  # no valid tick within the window
    assert speeds[6, 1].item() == 0.0  # one valid tick in the window (tick 1)


def test_from_behind_needs_the_rear_bumper_and_the_ego_heading():
    ego = EgoTensors(
        poses=torch.zeros(1, 3, dtype=torch.float64),
        corners=torch.zeros(1, 4, 2, dtype=torch.float64),
        speeds=torch.zeros(1, dtype=torch.float64),
        states=torch.zeros(1, 11, dtype=torch.float64),
        rear_bumper_m=REAR_BUMPER,
    )
    xy = torch.tensor([[[-2.6, 1.6], [-0.5, 1.6], [-2.6, 1.6], [-2.6, 1.6]]], dtype=torch.float64)
    yaw = torch.tensor([[0.3, 0.0, math.pi / 2, 2 * math.pi - 0.3]], dtype=torch.float64)
    road = RoadUsers(
        track_ids=("a", "b", "c", "d"),
        types=torch.zeros(4, dtype=torch.long),
        xy=xy,
        yaw=yaw,
        corners=torch.zeros(1, 4, 4, 2, dtype=torch.float64),
        valid=torch.ones(1, 4, dtype=torch.bool),
    )
    assert from_behind(ego, road, rear_heading_deg=45.0).tolist() == [[True, False, False, True]]
    assert from_behind(ego, road, rear_heading_deg=10.0).tolist() == [[False, False, False, False]]


def test_an_oncoming_vehicle_heads_and_moves_against_the_ego():
    ego = EgoTensors(
        poses=torch.zeros(1, 3, dtype=torch.float64),
        corners=torch.zeros(1, 4, 2, dtype=torch.float64),
        speeds=torch.full((1,), 5.0, dtype=torch.float64),
        states=torch.zeros(1, 11, dtype=torch.float64),
        rear_bumper_m=REAR_BUMPER,
    )
    # a: an oncoming vehicle; b: one standing; c: one going the ego's way; d: an oncoming
    # pedestrian; e: one without a fitted velocity on the row; f: one facing the ego, reversing
    # away; g: a parked one whose box jitters, fitted at 0.4 m/s towards the ego.
    vehicle, pedestrian = int(TrackedObjectType.VEHICLE), int(TrackedObjectType.PEDESTRIAN)
    road = RoadUsers(
        track_ids=tuple("abcdefg"),
        types=torch.tensor([vehicle, vehicle, vehicle, pedestrian, vehicle, vehicle, vehicle]),
        xy=torch.zeros(1, 7, 2, dtype=torch.float64),
        yaw=torch.tensor(
            [[math.pi, math.pi, 0.0, math.pi, math.pi, math.pi, math.pi]], dtype=torch.float64
        ),
        corners=torch.zeros(1, 7, 4, 2, dtype=torch.float64),
        valid=torch.ones(1, 7, dtype=torch.bool),
    )
    speeds = torch.tensor([[5.0, 0.0, 5.0, 1.5, 5.0, 2.0, 0.4]], dtype=torch.float64)
    vx = torch.tensor([-5.0, 0.0, 5.0, -1.5, 0.0, 2.0, -0.4], dtype=torch.float64)
    velocities = torch.stack([vx, torch.zeros_like(vx)], dim=-1)[None]
    fitted = torch.tensor([[True, True, True, True, False, True, True]])
    mask = oncoming_vehicles(
        ego, road, speeds, velocities, fitted, oncoming_heading_deg=120.0, min_mps=1.0
    )
    assert mask.tolist() == [[True] + [False] * 6]


def with_turn_lanelet():
    """``TWO_WAY`` (the right lane, y in [-3.5, 0], runs +x; the left one, [0, 3.5], runs -x) and a
    3 m wide lanelet turning at 45 deg from the right lane across the left one, centred on
    y = x - 2."""
    ids = iter(range(1, 1000))
    native = LaneletMap()

    def lanelet(left, right):
        bounds = [
            LineString3d(next(ids), [Point3d(next(ids), x, y, 0) for x, y in line])
            for line in (left, right)
        ]
        lane = Lanelet(next(ids), *bounds)
        lane.attributes["subtype"] = "road"
        native.add(lane)

    lanelet([(-100.0, 0.0), (300.0, 0.0)], [(-100.0, -3.5), (300.0, -3.5)])
    lanelet([(300.0, 0.0), (-100.0, 0.0)], [(300.0, 3.5), (-100.0, 3.5)])
    side = 1.5 / math.sqrt(2.0)
    ends = [(-8.0, -10.0), (12.0, 10.0)]  # on y = x - 2
    lanelet([(x - side, y + side) for x, y in ends], [(x + side, y - side) for x, y in ends])
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


def first_contact(scene):
    cpu = torch.device("cpu")
    ego, road = scene_ego(scene, cpu), scene_road_users(scene, min_side_m=0.1, device=cpu)
    contacts = episode_contacts(scene, ego, road, interval_s=scene_step_s(scene))
    assert bool(contacts.contact[0])
    return ContactKind(int(contacts.kind[0])), bool(contacts.at_fault[0]), contacts.text(0)


def oncoming_car(y, vx=-5.0, x0=20.0, yaw=math.pi, category=PerceptionLabelV1.CAR):
    return margin_road_user("car", category, x0 + vx * MARGIN_T, y, yaw=yaw)


def test_an_oncoming_vehicle_that_left_its_lane_into_an_ego_in_its_own_is_not_its_fault():
    in_its_lane = margin_ego_poses(lateral=lambda t: np.full_like(t, RIGHT))
    # Wholly in the ego's lane, and across the centre line: it left its own lane.
    for y in (-0.9, -0.5):
        scene = margin_scene(in_its_lane, [oncoming_car(y)], map_data=TWO_WAY)
        assert first_contact(scene) == (ContactKind.EXEMPT, False, "oncoming, the ego in its lane")
    # The NC rule as it is: the ego wholly in the opposing lane, head on with a car in that lane.
    opposing = margin_ego_poses(lateral=lambda t: np.full_like(t, LEFT))
    scene = margin_scene(opposing, [oncoming_car(LEFT)], map_data=TWO_WAY)
    assert first_contact(scene)[:2] == (ContactKind.FRONT, True)
    # A car facing the ego but reversing away from it, a pedestrian, a standing car: never excused.
    away = margin_scene(in_its_lane, [oncoming_car(-0.9, vx=2.0, x0=12.0)], map_data=TWO_WAY)
    assert first_contact(away)[:2] == (ContactKind.FRONT, True)
    walker = oncoming_car(-1.2, vx=-1.5, category=PerceptionLabelV1.PEDESTRIAN)
    assert first_contact(margin_scene(in_its_lane, [walker], map_data=TWO_WAY))[:2] == (
        ContactKind.FRONT,
        True,
    )
    # A car parked in the ego's lane, its box jittering at 0.4 m/s towards the ego: not excused.
    jittering = oncoming_car(-0.9, vx=-0.4, x0=12.0)
    assert first_contact(margin_scene(in_its_lane, [jittering], map_data=TWO_WAY))[:2] == (
        ContactKind.FRONT,
        True,
    )
    standing = oncoming_car(-0.9, vx=0.0)
    assert first_contact(margin_scene(in_its_lane, [standing], map_data=TWO_WAY))[:2] == (
        ContactKind.TRACK_STOPPED,
        True,
    )


def test_an_ego_turning_across_a_car_in_its_own_lane_is_at_fault():
    # The ego turns at 45 deg inside its turn lanelet, across the left lane, at 5 m/s; a car
    # drives -x in the left lane (135 deg off the ego): the ego reaches into the car's lane.
    along = 5.0 * MARGIN_T
    centre = np.column_stack([-3.0 + along / math.sqrt(2.0), -5.0 + along / math.sqrt(2.0)])
    poses = np.column_stack([centre - 1.0 / math.sqrt(2.0), np.full(len(MARGIN_T), math.pi / 4)])
    for y in (LEFT, 0.6):  # in its lane, and 0.3 m over the centre line, where the ego turns
        scene = margin_scene(poses, [oncoming_car(y, x0=14.0)], map_data=with_turn_lanelet())
        kind, at_fault, _ = first_contact(scene)
        assert kind == ContactKind.FRONT and at_fault, y


def test_contact_text_names_every_wording_of_a_contact():
    def side(**flags):
        return contact_text(ContactKind.LATERAL, **flags)

    assert side(straddles=False, off_road=False) == "side, in its lane"
    assert side(straddles=True, off_road=False) == "side, straddling lanes"
    assert side(straddles=False, off_road=True) == "side, off the road"
    assert side(straddles=True, off_road=True) == "side, straddling lanes"
    # On an excused row straddling is no fault: only being off the road is named as one.
    assert side(straddles=False, off_road=False, excused=True) == "side, in its lane"
    assert side(straddles=True, off_road=False, excused=True) == (
        "side, straddling lanes on the recorded path"
    )
    assert side(straddles=False, off_road=True, excused=True) == "side, off the road"
    assert side(straddles=True, off_road=True, excused=True) == "side, off the road"
    others = {
        ContactKind.EGO_STOPPED: "ego stopped",
        ContactKind.TRACK_STOPPED: "road user stopped",
        ContactKind.REAR: "from behind",
        ContactKind.FRONT: "front",
        ContactKind.EXEMPT: "from behind",
    }
    for kind, words in others.items():
        assert contact_text(kind, straddles=True, off_road=True, excused=True) == words
    exempt = contact_text(ContactKind.EXEMPT, straddles=False, off_road=False, oncoming=True)
    assert exempt == "oncoming, the ego in its lane"


def drifting_car():
    """The yielding test's car alongside, drifting into the ego while the ego straddles lanes."""
    t = np.arange(TICKS) * DT
    car = road_user("car", PerceptionLabelV1.CAR, -23.55 + 5.0 * t, 1.75 - 0.3 * t, 0.0, 4.5, 1.8)
    return executed(objects=[car], lateral=1.0)


def test_episode_contacts_can_excuse_straddling_on_some_rows():
    scene = drifting_car()
    cpu = torch.device("cpu")
    ego, road = scene_ego(scene, cpu), scene_road_users(scene, min_side_m=0.1, device=cpu)
    interval = scene_step_s(scene)
    judged = episode_contacts(scene, ego, road, interval_s=interval)
    assert bool(judged.contact[0]) and bool(judged.at_fault[0])
    assert judged.text(0) == "side, straddling lanes"
    # One array type: area flags, excused mask and fit mask are bool tensors on the ego's device.
    for flags in (judged.straddles, judged.off_road, judged.excused, judged.fitted):
        assert flags.dtype == torch.bool and flags.device == ego.corners.device
    # The speeds the rule used, and the rows on which they have a fit (0.5 s either side).
    speeds, fitted = fitted_speeds(road.xy, road.valid, half_window_rows=5, interval_s=interval)
    assert torch.equal(judged.speeds, speeds) and torch.equal(judged.fitted, fitted)
    # The mask counts per row: only the row of the contact decides its fault.
    row = torch.zeros(TICKS, dtype=torch.bool)
    row[int(judged.tick[0])] = True
    following = episode_contacts(scene, ego, road, interval_s=interval, excused=row)
    assert int(following.tick[0]) == int(judged.tick[0]) and not bool(following.at_fault[0])
    assert following.text(0) == "side, straddling lanes on the recorded path"
    elsewhere = episode_contacts(scene, ego, road, interval_s=interval, excused=~row)
    assert bool(elsewhere.at_fault[0]) and elsewhere.text(0) == "side, straddling lanes"
    row[:] = False  # the stored mask is a copy, unchanged by the caller's later edits
    assert following.text(0) == "side, straddling lanes on the recorded path"
    with pytest.raises(ValueError, match="speed_half_window_s"):
        episode_contacts(scene, ego, road, interval_s=interval, speed_half_window_s=0.01)
    # Wrong shapes fail up front rather than broadcast: one row would excuse every row.
    wrong = (torch.ones(1, dtype=torch.bool), torch.ones(TICKS), np.ones(TICKS, dtype=bool))
    for mask in wrong:
        with pytest.raises(ValueError, match="excused must be a bool mask"):
            episode_contacts(scene, ego, road, interval_s=interval, excused=mask)
    one_row = replace(
        road, xy=road.xy[:1], yaw=road.yaw[:1], corners=road.corners[:1], valid=road.valid[:1]
    )
    with pytest.raises(ValueError, match="road users must have the ego's"):
        episode_contacts(scene, ego, one_row, interval_s=interval)


def test_a_road_user_without_a_contact_has_no_tick_and_no_text():
    # A car standing 60 m to the side of the ego's path never touches it.
    car = road_user("car", PerceptionLabelV1.CAR, 0.0, 60.0, 0.0, 4.5, 1.8)
    scene = executed(objects=[car])
    cpu = torch.device("cpu")
    ego, road = scene_ego(scene, cpu), scene_road_users(scene, min_side_m=0.1, device=cpu)
    contacts = episode_contacts(scene, ego, road, interval_s=scene_step_s(scene))
    assert not bool(contacts.contact[0])
    assert int(contacts.tick[0]) == -1 and int(contacts.kind[0]) == ContactKind.NONE
    with pytest.raises(ValueError, match="road user 0 has no contact"):
        contacts.text(0)
    with pytest.raises(IndexError, match="no road user column -1"):
        contacts.text(-1)


def test_text_reads_the_flags_on_the_row_of_the_contact():
    on_row_1 = torch.tensor([False, True, False])
    contacts = EpisodeContacts(
        contact=torch.tensor([True, True]),
        tick=torch.tensor([1, 0]),
        kind=torch.tensor([int(ContactKind.LATERAL)] * 2),
        at_fault=torch.tensor([True, False]),
        straddles=on_row_1,
        off_road=on_row_1,
        excused=on_row_1,
        speeds=torch.zeros(3, 2, dtype=torch.float64),
        fitted=torch.ones(3, 2, dtype=torch.bool),
        touching=torch.zeros(3, 2, dtype=torch.bool),
        oncoming=torch.zeros(3, 2, dtype=torch.bool),
    )
    assert contacts.text(0) == "side, off the road"  # row 1: straddling (excused), off the road
    assert contacts.text(1) == "side, in its lane"  # row 0: no flag


@pytest.mark.gpu
def test_episode_contacts_on_cuda_match_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    scene = drifting_car()
    interval = scene_step_s(scene)
    cpu = torch.device("cpu")
    plain = episode_contacts(
        scene,
        scene_ego(scene, cpu),
        scene_road_users(scene, min_side_m=0.1, device=cpu),
        interval_s=interval,
    )
    excused = torch.zeros(TICKS, dtype=torch.bool)  # a CPU mask, also for the CUDA run
    excused[int(plain.tick[0])] = True
    runs = []
    for device in (cpu, torch.device("cuda")):
        ego, road = scene_ego(scene, device), scene_road_users(scene, min_side_m=0.1, device=device)
        runs.append(episode_contacts(scene, ego, road, interval_s=interval, excused=excused))
    on_cpu, on_cuda = runs
    assert not bool(on_cpu.at_fault[0])  # the mask changed the verdict
    for field in fields(EpisodeContacts):
        value = getattr(on_cuda, field.name)
        assert value.device.type == "cuda", field.name
        if value.is_floating_point():  # the speed fit sums in another order on CUDA
            torch.testing.assert_close(
                value.cpu(), getattr(on_cpu, field.name), rtol=0, atol=1e-9, msg=field.name
            )
        else:
            assert torch.equal(value.cpu(), getattr(on_cpu, field.name)), field.name
