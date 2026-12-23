"""Target rules on synthetic recorded drives, one scenario per rule.

The picker reads a recording whose short track gaps are already joined in the data
layer; the synthetic drives below have no broken tracks unless a test splits one.
"""

import math

import numpy as np
import pytest
import torch
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.contacts.track_pieces import (
    JoinRules,
    StitchRules,
    find_kept_track_joins,
)
from e2e_devkit.evaluation.evaluators.yield_crossing import targets as targets_module
from e2e_devkit.evaluation.evaluators.yield_crossing.targets import (
    SCENE_KINDS,
    TargetRules,
    map_crosswalks,
    pick_targets,
)
from tests.evaluation.evaluators.yield_crossing.scenes import (
    DT,
    TICKS,
    crossing,
    driving,
    road_user,
    scene,
    waiting,
)
from tests.fixtures.objects import stitch_scene_tracks

CAR, PED, BIKE = PerceptionLabelV1.CAR, PerceptionLabelV1.PEDESTRIAN, PerceptionLabelV1.BICYCLE


def box(x0, y0, x1, y1):
    """A rectangle's ring in the map's coordinates."""
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


CROSSWALK = box(9.0, -6.0, 11.0, 6.0)


def car_across(track_id, x, at_s, heading=math.pi / 2, speed=8.0):
    """A car crossing y = 0 at x along `heading`, at at_s seconds, seen within 30 m of there."""
    ticks = np.arange(TICKS)
    near = np.abs(ticks * DT - at_s) * speed <= 30.0
    start = np.array([x, 0.0]) - speed * at_s * np.array([math.cos(heading), math.sin(heading)])
    return crossing(track_id, CAR, ticks[near], *start, speed, 4.5, 1.8, heading)


def pick(front, objects, kind="vehicle_yield", crosswalks=(), **options):
    return pick_targets(
        scene(front, objects), kind=kind, crosswalks=list(crosswalks), **options
    ).reasons


def test_final_is_the_last_to_clear_before_the_human():
    # Both cross before the human; "late" is also within 3 m of it (vru), "early" is not.
    early = crossing("early", PED, range(TICKS), 10.0, -1.05, 1.0, 0.45, 0.45)
    late = crossing("late", PED, range(TICKS), 10.0, -4.05, 1.0, 0.45, 0.45)
    picked = pick(driving(), [early, late], kind="pedestrian_yield")
    assert picked == {"late": ("final", "vru")}
    # A road user needs min_kept_ticks rows to be measured at all.
    unseen = TargetRules(min_kept_ticks=TICKS + 1)
    assert pick(driving(), [early, late], kind="pedestrian_yield", rules=unseen) == {}


def test_the_final_road_user_is_seen_inside_the_window():
    # x crosses at 3 s; y is first seen at 7 s, the end of the window, and crosses
    # at 9.5 s, still before the human (13 s at x = 30 m). y cannot be a target,
    # so the final road user is x.
    x = car_across("x", 10.0, 3.0)
    y = car_across("y", 30.0, 9.5)
    y = (*y[:2], y[2][y[2] >= 70], *(v[y[2] >= 70] for v in y[3:6]), *y[6:])
    picked = pick_targets(
        scene(waiting(), [x, y]), kind="vehicle_yield", window_rows=70, crosswalks=[]
    )
    assert picked.final_track_id == "x" and picked.reasons == {"x": ("final",)}


def test_the_final_road_user_falls_back_to_the_smallest_pet():
    # Nobody crosses before the human; it passes the spot of two pedestrians first,
    # reached 1 s and 2 s after it left: the final road user is the one with 1 s.
    def walker(name, x, enters_s):
        return crossing(name, PED, range(TICKS), x, -1.2 - enters_s, 1.0, 0.45, 0.45)

    walkers = [walker("later", 12.0, 9.0), walker("sooner", 10.0, 8.0)]
    picked = pick_targets(scene(driving(), walkers), kind="pedestrian_yield", crosswalks=[])
    assert picked.final_track_id == "sooner" and picked.reasons == {"sooner": ("final",)}


def test_a_final_road_user_too_short_to_keep_is_not_reported():
    # A pedestrian runs across the human's lane in 0.7 s, well before the human
    # gets there: rule 1 picks it, and the drop of road users seen for less than
    # min_track_s removes it again.
    runner = crossing("runner", PED, range(30, 37), 10.0, -1.05 - 3.0 * 3.0, 3.0, 0.45, 0.45)
    picked = pick_targets(scene(driving(), [runner]), kind="pedestrian_yield", crosswalks=[])
    assert picked.target_track_ids == () and picked.final_track_id is None


def test_the_final_road_user_is_of_the_scenes_kind():
    # A car crosses at 3 s and a pedestrian at about 6 s, both before the human drives on at 8 s.
    car = car_across("car", 10.0, 3.0)
    walker = crossing("walker", PED, range(TICKS), 10.0, -6.0, 1.0, 0.45, 0.45)
    recorded = scene(waiting(), [car, walker])
    for kind, final in (("vehicle_yield", "car"), ("pedestrian_yield", "walker")):
        assert pick_targets(recorded, kind=kind, crosswalks=[]).final_track_id == final


def test_cars_crossing_close_in_front_of_the_waiting_human_are_near_cars():
    cars = [car_across(f"c{s}", 10.0, s) for s in (3.0, 5.0, 7.0)]
    far = car_across("far", 30.0, 4.0)
    picked = pick(waiting(), [*cars, far])
    assert picked == {"c7.0": ("final",), "c3.0": ("near_car",), "c5.0": ("near_car",)}
    assert pick(waiting(), cars, rules=TargetRules(near_car_m=3.0)) == {"c7.0": ("final",)}
    # A car that is close inside the window but crosses after it is not one.
    assert pick(waiting(), cars, window_rows=47) == {"c7.0": ("final",), "c3.0": ("near_car",)}


def test_oncoming_cars_that_crossed_before_the_human_are_targets():
    final = car_across("final", 10.0, 7.0)
    oncoming = car_across("oncoming", 15.0, 4.0, heading=math.radians(160.0))
    picked = pick(waiting(), [final, oncoming], rules=TargetRules(near_car_m=0.0))
    assert picked == {"final": ("final",), "oncoming": ("ov",)}
    # Its heading only counts within oncoming_range_m of the human; it stays 4.4 m away.
    out_of_range = TargetRules(near_car_m=0.0, oncoming_range_m=3.0)
    assert pick(waiting(), [final, oncoming], rules=out_of_range) == {"final": ("final",)}


def test_oncoming_is_read_where_the_road_user_first_moves():
    # A car waits beside the road facing the human, turns on the spot and then drives
    # across at a right angle: where it moves, it is not oncoming.
    final = car_across("final", 10.0, 7.0)
    ticks = np.arange(120)
    y = np.where(ticks < 20, -20.0, -20.0 + 8.0 * (ticks - 20) * DT)
    yaw = np.where(ticks < 10, math.pi, math.pi / 2)
    turner = road_user("turner", CAR, ticks, 10.0, y, yaw, 4.5, 1.8)
    picked = pick(waiting(), [final, turner], rules=TargetRules(near_car_m=0.0))
    assert picked == {"final": ("final",)}


def test_pedestrians_crossing_on_the_humans_crosswalk_are_targets():
    final = car_across("final", 10.0, 7.0)
    walker = crossing("walker", PED, range(TICKS), 10.0, -6.0, 1.5, 0.45, 0.45)
    assert pick(waiting(), [final, walker], crosswalks=[CROSSWALK])["walker"] == ("vru",)
    assert "walker" not in pick(waiting(), [final, walker])
    # A crosswalk the human's path does not cross does not count, though the walker uses it.
    aside = box(9.0, 7.0, 11.0, 9.0)
    assert "walker" not in pick(waiting(), [final, walker], crosswalks=[aside])


def test_a_pedestrian_the_human_passes_within_half_a_metre_is_a_target():
    final = car_across("final", 10.0, 7.0)
    standing = road_user("standing", PED, range(TICKS), 12.0, -1.6, 0.0, 0.45, 0.45)
    assert pick(waiting(), [final, standing])["standing"] == ("near_pedestrian",)
    tighter = TargetRules(near_pedestrian_m=0.3)
    assert "standing" not in pick(waiting(), [final, standing], rules=tighter)


def test_a_car_driving_beside_a_vehicle_target_is_a_target():
    final = car_across("final", 10.0, 7.0)
    beside = car_across("beside", 13.5, 6.9)
    picked = pick(waiting(), [final, beside])
    assert picked == {"final": ("final",), "beside": ("side_car",)}
    assert pick(waiting(), [final, beside], rules=TargetRules(side_car_m=1.0)) == {
        "final": ("final",)
    }


def test_pedestrians_walking_with_a_target_on_the_crosswalk_are_targets():
    lead = crossing("lead", PED, range(TICKS), 10.0, -4.8, 1.2, 0.45, 0.45)
    ticks = np.arange(40, 81)
    with_lead = crossing("with", PED, ticks, 10.5, 2.0 - 1.2 * 4.0, 1.2, 0.45, 0.45)
    against = crossing("against", PED, ticks, 10.5, 6.8 + 1.2 * 4.0, 1.2, 0.45, 0.45, -math.pi / 2)
    later = crossing("later", PED, ticks + 50, 10.5, 2.0 - 1.2 * 9.0, 1.2, 0.45, 0.45)
    picked = pick(
        driving(),
        [lead, with_lead, against, later],
        kind="pedestrian_yield",
        crosswalks=[CROSSWALK],
    )
    assert picked == {"lead": ("final", "vru"), "with": ("same_direction",)}
    # Both walk at 1.2 m/s: slower than either speed line, nobody walks with anybody.
    for rules in (
        TargetRules(same_direction_min_mps=1.5),
        TargetRules(same_direction_lead_min_mps=1.5),
    ):
        slower = pick(
            driving(),
            [lead, with_lead],
            kind="pedestrian_yield",
            crosswalks=[CROSSWALK],
            rules=rules,
        )
        assert slower == {"lead": ("final", "vru")}


def test_blips_and_road_users_seen_only_after_the_window_are_dropped():
    late = crossing("late", PED, range(25, TICKS), 10.0, -4.05, 1.0, 0.45, 0.45)
    blip = road_user("blip", PED, range(40, 49), 12.0, -1.6, 0.0, 0.45, 0.45)
    picked = pick(driving(), [late, blip], kind="pedestrian_yield")
    assert picked == {"late": ("final", "vru")}
    assert pick(driving(), [late], kind="pedestrian_yield", window_rows=20) == {}


def test_a_piece_too_short_to_be_a_road_user_is_not_picked_for_being_close():
    # Rules 5, 6 and 8 leave out a piece seen for less than min_track_s, even when a
    # later piece would join it and make it long enough.
    final = car_across("final", 10.0, 7.0)
    # 0.4 m beside the passing human for 0.8 s; seen again when the human has gone.
    beside = road_user("beside", PED, range(94, 102), 12.0, -1.6, 0.0, 0.45, 0.45)
    there = road_user("there", PED, range(117, 150), 12.0, -1.6, 0.0, 0.45, 0.45)
    assert pick(waiting(), [final, beside, there]) == {"final": ("final",)}
    whole = road_user("beside", PED, range(94, 150), 12.0, -1.6, 0.0, 0.45, 0.45)
    assert pick(waiting(), [final, whole])["beside"] == ("near_pedestrian",)
    # Reaching the crosswalk 2 s after the human left, seen for 0.9 s and again later.
    early = car_across("final", 20.0, 3.0)
    walk = crossing("walker", PED, range(TICKS), 10.0, -1.2 - 9.0, 1.0, 0.45, 0.45)

    def rows(name, ticks):
        keep = np.isin(walk[2], ticks)
        return (name, walk[1], walk[2][keep], *(v[keep] for v in walk[3:6]), *walk[6:])

    pieces = [rows("walker", range(86, 95)), rows("later", range(110, TICKS))]
    assert pick(driving(), [early, *pieces], crosswalks=[CROSSWALK]) == {"final": ("final",)}
    # Walking with the lead for 0.8 s, and seen again when the lead has long passed.
    lead = crossing("lead", PED, range(TICKS), 10.0, -4.8, 1.2, 0.45, 0.45)
    short = crossing("short", PED, np.arange(44, 52), 10.5, 2.0 - 1.2 * 4.0, 1.2, 0.45, 0.45)
    more = crossing("more", PED, np.arange(70, 100), 10.5, 2.0 - 1.2 * 4.0, 1.2, 0.45, 0.45)
    walking = pick(driving(), [lead, short, more], kind="pedestrian_yield", crosswalks=[CROSSWALK])
    assert walking == {"lead": ("final", "vru")}


def crosswalk_map(origin_x=0.0, turned=False):
    """A map whose one lanelet is a crosswalk over x in [9, 11] m, registered origin_x m along the Scene's x.

    With `turned`, the map's axes are a quarter turn from the Scene's (map (x, y)
    lies at (-y, x) of the Scene) and the crosswalk is drawn where it lands on
    the same ground.
    """
    ids = iter(range(1, 100))

    def bound(x):
        ends = [(-6.0, -x), (6.0, -x)] if turned else [(x, -6.0), (x, 6.0)]
        return LineString3d(next(ids), [Point3d(next(ids), *end, 0) for end in ends])

    walk = Lanelet(next(ids), bound(9.0), bound(11.0))
    walk.attributes["subtype"] = "crosswalk"
    native = LaneletMap()
    native.add(walk)
    yaw = np.pi / 2 if turned else 0.0
    return MapData(
        native, global_origin=np.array([origin_x, 0.0, yaw]), scope="full", has_elevation=False
    )


def test_crosswalks_come_from_the_scenes_map_where_it_is_registered():
    final = car_across("final", 10.0, 7.0)

    def picked(walker_x, origin_x, turned=False):
        walker = crossing("walker", PED, range(TICKS), walker_x, -6.0, 1.5, 0.45, 0.45)
        recorded = scene(waiting(), [final, walker], map_data=crosswalk_map(origin_x, turned))
        return pick_targets(recorded, kind="vehicle_yield").reasons

    assert picked(10.0, 0.0)["walker"] == ("vru",)
    # Registered 5 m further along x, the crosswalk lies at 14-16 m of the Scene.
    assert "walker" not in picked(10.0, 5.0)
    assert picked(15.0, 5.0)["walker"] == ("vru",)
    # A map whose axes are turned against the Scene's.
    assert picked(10.0, 0.0, turned=True)["walker"] == ("vru",)
    assert "walker" not in picked(15.0, 0.0, turned=True)
    # Crosswalks given by the caller are in the map's coordinates too.
    walker = crossing("walker", PED, range(TICKS), 15.0, -6.0, 1.5, 0.45, 0.45)
    recorded = scene(waiting(), [final, walker], map_data=crosswalk_map(5.0))
    given = pick_targets(recorded, kind="vehicle_yield", crosswalks=[CROSSWALK])
    assert given.reasons["walker"] == ("vru",)


def test_only_crosswalk_lanelets_with_an_area_are_read():
    native = LaneletMap()
    ids = iter(range(1, 100))

    def lanelet(left_x, right_x, subtype):
        def bound(x):
            return LineString3d(next(ids), [Point3d(next(ids), x, y, 0) for y in (-6.0, 6.0)])

        lane = Lanelet(next(ids), bound(left_x), bound(right_x))
        lane.attributes["subtype"] = subtype
        native.add(lane)
        return lane

    lanelet(9.0, 11.0, "crosswalk")
    lanelet(20.0, 20.0, "crosswalk")  # both bounds on one line: no ground covered
    lanelet(30.0, 33.0, "road")
    crossed = lanelet(40.0, 42.0, "crosswalk")  # its right bound drawn backwards: a bow-tie
    crossed.rightBound = LineString3d(
        next(ids), [Point3d(next(ids), 42.0, y, 0) for y in (6.0, -6.0)]
    )
    data = MapData(native, scope="local", has_elevation=True)
    vertices, counts = map_crosswalks(data)
    assert map_crosswalks(data)[0] is vertices
    assert counts.tolist() == [4, 4]
    assert sorted(sorted(polygon[:, 0].tolist()) for polygon in vertices) == [
        [9.0, 9.0, 11.0, 11.0],
        [40.0, 40.0, 42.0, 42.0],
    ]


def test_a_crosswalk_without_a_pedestrian_or_bicycle_in_the_window_is_never_on():
    final = car_across("final", 10.0, 7.0)
    recorded = scene(waiting(), [final], map_data=crosswalk_map(0.0))
    assert pick_targets(recorded, kind="vehicle_yield").reasons == {"final": ("final",)}
    # A walker seen only after the window: the crosswalk test has nobody to measure.
    late = crossing("late", PED, range(130, TICKS), 10.0, -6.0, 1.5, 0.45, 0.45)
    recorded = scene(waiting(), [final, late], map_data=crosswalk_map(0.0))
    assert "late" not in pick_targets(recorded, kind="vehicle_yield", window_rows=120).reasons


def test_crosswalks_and_the_window_are_checked():
    recorded = scene(waiting(), [car_across("car", 10.0, 7.0)])
    with pytest.raises(ValueError, match="rings"):
        pick_targets(recorded, kind="vehicle_yield", crosswalks=[[(9.0, -6.0), (11.0, 6.0)]])
    # The window holds at least two rows, as RecordedYieldEpisode's does.
    for rows in (1, TICKS + 1):
        with pytest.raises(ValueError, match="window_rows"):
            pick_targets(recorded, kind="vehicle_yield", window_rows=rows, crosswalks=[])
    assert pick_targets(recorded, kind="vehicle_yield", window_rows=2, crosswalks=[])


def test_rejects_unknown_scene_kinds_and_rules():
    assert set(SCENE_KINDS) == {"vehicle_yield", "pedestrian_yield"}
    with pytest.raises(ValueError, match="kind"):
        pick_targets(scene(driving()), kind="lane_change")
    with pytest.raises(ValueError, match="device"):
        pick_targets(scene(driving()), kind="vehicle_yield", device="tpu")
    empty = pick_targets(scene(driving()), kind="vehicle_yield", crosswalks=[])
    assert empty.target_track_ids == () and empty.final_track_id is None
    assert pick_targets(scene(driving()), kind="vehicle_yield").target_track_ids == ()
    with pytest.raises(ValueError):
        TargetRules(near_car_m=-1.0)
    with pytest.raises(ValueError):
        TargetRules(min_kept_ticks=0)
    with pytest.raises(ValueError, match="stitch"):
        TargetRules(stitch={"gap_s": 0.5})
    with pytest.raises(ValueError, match="join"):
        TargetRules(join={"gap_s": 3.0})
    with pytest.raises(ValueError, match="rules"):
        pick_targets(scene(driving()), kind="vehicle_yield", rules={"near_m": 3.0})
    with pytest.raises(ValueError, match="velocity_half_window_s"):
        pick_targets(
            scene(driving()), kind="vehicle_yield", rules=TargetRules(velocity_half_window_s=0.04)
        )
    for rows in (TICKS + 1, 0, 47.5, True):
        with pytest.raises(ValueError, match="window_rows"):
            pick_targets(scene(driving()), kind="vehicle_yield", window_rows=rows)


def test_a_car_closest_at_the_start_of_the_window_is_not_a_near_car():
    # Already crossing right in front of the human at 0 s; closest about 0.4 s in.
    final = car_across("final", 10.0, 7.0)
    early = car_across("early", -2.0, 0.0)
    assert pick(waiting(), [final, early]) == {"final": ("final",)}
    assert pick(waiting(), [final, early], rules=TargetRules(approach_s=0.0)) == {
        "final": ("final",),
        "early": ("near_car",),
    }


def test_pedestrians_reaching_the_crosswalk_soon_after_the_human_left_are_targets():
    # The human leaves the pedestrian's cells at about 7.0 s.
    final = car_across("final", 20.0, 3.0)

    def walker(enters_s):  # first touches the human's lane at enters_s
        return crossing("walker", PED, range(TICKS), 10.0, -1.2 - enters_s, 1.0, 0.45, 0.45)

    soon = pick(driving(), [final, walker(9.0)], crosswalks=[CROSSWALK])
    assert soon == {"final": ("final",), "walker": ("right_after",)}
    late = pick(driving(), [final, walker(12.0)], crosswalks=[CROSSWALK])
    assert "walker" not in late
    elsewhere = pick(driving(), [final, walker(9.0)])
    assert "walker" not in elsewhere
    assert "walker" not in pick(
        driving(), [final, walker(9.0)], crosswalks=[CROSSWALK], rules=TargetRules(after_pet_s=1.0)
    )


def test_rows_where_a_box_sits_on_the_humans_car_are_left_out():
    # A bicycle crosses 4.8 m in front of the waiting human: before it, but too far
    # for the vru rule (3 m). For half a second the tracker puts its box on the
    # human's own car. That is a perception ghost, not a close pass.
    final = car_across("final", 10.0, 7.0)
    track_id, category, ticks, x, y, *rest = crossing(
        "bike", BIKE, range(TICKS), 10.0, -20.0, 4.0, 1.8, 0.45
    )
    ghost = (ticks >= 20) & (ticks < 25)
    jumped = (track_id, category, ticks, np.where(ghost, 3.0, x), np.where(ghost, 0.0, y), *rest)
    assert pick(waiting(), [final, jumped]) == {"final": ("final",)}
    # Really passing within 3 m does make it a target.
    close = crossing("bike", BIKE, range(TICKS), 7.0, -20.0, 4.0, 1.8, 0.45)
    assert pick(waiting(), [final, close])["bike"] == ("vru",)


def test_a_target_seen_as_two_pieces_is_one_road_user():
    # The final car's track breaks for two ticks while it crosses in front of the human.
    whole = car_across("car", 10.0, 7.0)
    ticks = whole[2]
    first, second = ticks < 68, ticks > 69
    pieces = [
        ("a", whole[1], ticks[first], *(v[first] for v in whole[3:6]), *whole[6:]),
        ("b", whole[1], ticks[second], *(v[second] for v in whole[3:6]), *whole[6:]),
    ]
    recorded = scene(waiting(), pieces)
    # The data layer joins the short gap first (the earliest piece names the road user);
    # the picker then sees one car and has nothing left to join.
    picked = pick_targets(stitch_scene_tracks(recorded), kind="vehicle_yield", crosswalks=[])
    assert picked.target_track_ids == ("a",) and picked.final_track_id == "a"
    assert dict(picked.track_aliases) == {}
    reference = picked.reference(np.array([[-10.0, 0.0], [60.0, 0.0]]), ignored_track_ids=["z"])
    assert reference.target_track_ids == ("a",) and reference.ignored_track_ids == ("z",)
    # Unstitched, each piece is picked by a rule of its own, and two targets never join:
    # the short gap is the data layer's to join, before picking.
    later = pick_targets(recorded, kind="vehicle_yield", crosswalks=[])
    assert later.reasons == {"a": ("near_car",), "b": ("final",)}
    assert dict(later.track_aliases) == {}
    # The thresholds for the pieces are part of the rules: with no gap allowed they stay two.
    apart = TargetRules(join=JoinRules(gap_s=0.1))
    unjoined = pick_targets(
        stitch_scene_tracks(recorded, rules=StitchRules(gap_s=0.1)),
        kind="vehicle_yield",
        crosswalks=[],
        rules=apart,
    )
    assert dict(unjoined.track_aliases) == {} and unjoined.final_track_id == "b"


def test_a_short_target_counts_with_the_pieces_joined_to_it():
    # A pedestrian is seen for 0.8 s in the human's lane, lost for 1.5 s (too long
    # to stitch), and seen again walking on. Alone the first piece is a blip
    # (under min_track_s); joined with the second it is one road user.
    seen = crossing("t", PED, range(30, 38), 10.0, -3.5, 1.0, 0.45, 0.45)
    again = crossing("p", PED, range(53, 91), 10.0, -3.5, 1.0, 0.45, 0.45)
    picked = pick_targets(scene(driving(), [seen, again]), kind="pedestrian_yield", crosswalks=[])
    assert picked.target_track_ids == ("t",) and dict(picked.track_aliases) == {"p": "t"}
    # When the later part is itself two pieces, the data layer stitches them first and
    # the stitched road user joins the target.
    p = crossing("p", PED, range(53, 71), 10.0, -3.5, 1.0, 0.45, 0.45)
    q = crossing("q", PED, range(73, 91), 10.0, -3.5, 1.0, 0.45, 0.45)
    stitched = stitch_scene_tracks(scene(driving(), [seen, p, q]))
    two = pick_targets(stitched, kind="pedestrian_yield", crosswalks=[])
    assert two.target_track_ids == ("t",) and dict(two.track_aliases) == {"p": "t"}
    alone = pick_targets(scene(driving(), [seen]), kind="pedestrian_yield", crosswalks=[])
    assert alone.target_track_ids == ()


def test_a_pick_dropped_as_too_short_keeps_none_of_its_joins():
    # The same two pieces, with a minimum track length the joined road user does not
    # reach: it is dropped, and its join with it, so the recording and the runs keep
    # its pieces as the data layer left them.
    seen = crossing("t", PED, range(30, 38), 10.0, -3.5, 1.0, 0.45, 0.45)
    again = crossing("p", PED, range(53, 91), 10.0, -3.5, 1.0, 0.45, 0.45)
    recorded = scene(driving(), [seen, again])
    assert find_kept_track_joins(recorded, ("t",)) == {"p": "t"}
    longer = TargetRules(min_track_s=5.0)
    picked = pick_targets(recorded, kind="pedestrian_yield", crosswalks=[], rules=longer)
    assert picked.target_track_ids == () and dict(picked.track_aliases) == {}


def test_ignored_road_users_are_left_out_of_every_rule():
    # Two pedestrians cross before the human; "late" is rule 1's pick and within 3 m.
    early = crossing("early", PED, range(TICKS), 10.0, -1.05, 1.0, 0.45, 0.45)
    late = crossing("late", PED, range(TICKS), 10.0, -4.05, 1.0, 0.45, 0.45)
    recorded = scene(driving(), [early, late])
    assert pick(driving(), [early, late], kind="pedestrian_yield") == {"late": ("final", "vru")}
    without = pick_targets(
        recorded, kind="pedestrian_yield", crosswalks=[], ignored_track_ids=["late"]
    )
    # Ignoring the final road user leaves the earlier one as the last to leave.
    assert without.reasons == {"early": ("final",)} and without.final_track_id == "early"
    with pytest.raises(ValueError, match="ignored_track_ids"):
        pick_targets(recorded, kind="pedestrian_yield", crosswalks=[], ignored_track_ids=[""])


@pytest.mark.gpu
def test_cuda_picks_the_cpu_targets(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    devices, measure = [], targets_module.measure_crossings

    def watched(ego_corners, *args, **kwargs):
        devices.append(ego_corners.device.type)
        return measure(ego_corners, *args, **kwargs)

    monkeypatch.setattr(targets_module, "measure_crossings", watched)
    whole = car_across("car", 10.0, 7.0)
    first, second = whole[2] < 68, whole[2] > 69
    split = [
        (name, whole[1], whole[2][rows], *(v[rows] for v in whole[3:6]), *whole[6:])
        for name, rows in (("a", first), ("b", second))
    ]
    lead = crossing("lead", PED, range(TICKS), 10.0, -4.8, 1.2, 0.45, 0.45)
    with_lead = crossing("with", PED, np.arange(40, 81), 10.5, 2.0 - 1.2 * 4.0, 1.2, 0.45, 0.45)
    cases = [
        (
            waiting(),
            [*split, car_across("beside", 13.5, 6.9)],
            "vehicle_yield",
            [],
        ),  # pieces, side car
        (waiting(), [car_across(f"c{s}", 10.0, s) for s in (3.0, 5.0, 7.0)], "vehicle_yield", []),
        (
            driving(),
            [lead, with_lead],
            "pedestrian_yield",
            [CROSSWALK],
        ),  # crosswalk, same direction
    ]
    for front, objects, kind, crosswalks in cases:
        picks = [
            pick_targets(scene(front, objects), kind=kind, crosswalks=crosswalks, device=device)
            for device in ("cpu", "cuda")
        ]
        assert picks[0].reasons and picks[1] == picks[0]
    assert devices == ["cpu", "cuda"] * len(cases)  # The cuda device really ran on CUDA.
