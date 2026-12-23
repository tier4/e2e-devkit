"""What `LaneLayout` reads of the map is built once per native map; what registers the Scene stays per layout."""

from dataclasses import replace

import numpy as np
import shapely
import torch
from shapely.geometry import Polygon

from e2e_devkit.evaluation.contacts.lane_layout import LaneLayout
from e2e_devkit.geometry.boxes import ego_shape_corners
from e2e_devkit.maps.lanes import lane_successors
from tests.fixtures.margin import SHAPE, ego_poses, scene, seamed_road


def _old_flags(layout, corners):
    """`LaneLayout.flags` as it was read tick by tick, one index query and one `covers` per lane."""
    native = layout._native(corners)
    points = shapely.points(native)
    off_road = ~shapely.covers(layout.queries.drivable, points).all(axis=1)
    straddles = np.zeros(len(native), dtype=bool)
    for tick, (box, box_points) in enumerate(zip(native, points, strict=True)):
        touched = [
            layout.ids[int(i)]
            for i in layout.index.query(Polygon(box))
            if shapely.covers(layout.polygons[layout.ids[int(i)]], box_points).any()
        ]
        if len(touched) > 1:
            straddles[tick] = not any(
                shapely.covers(chain, box_points).all()
                for lane_id in touched
                for chain in layout.chains(lane_id)
            )
    return straddles, off_road


def test_registrations_of_one_map_share_its_lanes_and_keep_their_own_frame():
    data = seamed_road(crossing=True)
    shifted = replace(
        data,
        global_origin_3d=np.array(
            [[0.0, -1.0, 0.0, 30.0], [1.0, 0.0, 0.0, -8.0], [0, 0, 1, 0], [0, 0, 0, 1.0]]
        ),
    )
    first = LaneLayout(scene(ego_poses(x0=-40.0), map_data=data))
    again = LaneLayout(scene(ego_poses(x0=-40.0), map_data=data))
    other = LaneLayout(scene(ego_poses(x0=-40.0), map_data=shifted))
    for layout in (again, other):
        assert layout.index is first.index and layout.polygons is first.polygons
        assert layout.successors is first.successors and layout.ids == first.ids
    assert np.allclose(first.to_map, np.eye(4)) and not np.allclose(other.to_map, first.to_map)
    # What each episode rebuilt before: the same lanes, polygons, successors and predecessors.
    assert list(first.ids) == list(first.queries.lane_ids)
    assert first.polygons == dict(zip(first.ids, first.queries.lane_polygons, strict=True))
    assert first.successors == lane_successors(data)
    assert first.predecessors == {
        i: [lane for lane, after in first.successors.items() if i in after] for i in first.ids
    }
    assert any(first.predecessors.values()) and first.predecessors == other.predecessors


def test_flags_of_all_ticks_equal_those_read_tick_by_tick():
    layout = LaneLayout(scene(ego_poses(x0=-40.0), map_data=seamed_road(crossing=True)))
    rng = np.random.default_rng(5)
    count = 300
    poses = np.column_stack(
        (rng.uniform(-8, 8, count), rng.uniform(-6, 9, count), rng.uniform(-np.pi, np.pi, count))
    )
    corners = ego_shape_corners(torch.tensor(poses), SHAPE).numpy()
    straddles, off_road = layout.flags(corners)
    want_straddles, want_off = _old_flags(layout, corners)
    assert straddles.tolist() == want_straddles.tolist()
    assert off_road.tolist() == want_off.tolist()
    assert 20 < straddles.sum() < count - 20 and 20 < off_road.sum() < count - 20
