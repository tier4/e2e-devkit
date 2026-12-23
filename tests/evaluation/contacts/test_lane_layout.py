"""The lane queries shared by the closed-loop evaluators and the contact rule: a lane grown
along a drive's path, and whether a box lies in a lane running its way."""

import math

import numpy as np
import pytest
import torch

from e2e_devkit.evaluation.contacts.lane_layout import LaneLayout, PathLaneLayout
from e2e_devkit.geometry.boxes import ego_shape_corners
from tests.fixtures.margin import (
    LEFT,
    RIGHT,
    SHAPE,
    TICKS,
    TWO_WAY,
    ego_poses,
    scene,
    seamed_road,
)


def start(layout: PathLaneLayout, box, path, **options):
    """The lane one box `(4, 2)` starts in (``start_lanes`` of that box alone)."""
    (lane,) = layout.start_lanes(np.asarray(box)[None], path, **options)
    return lane


def held(layout: PathLaneLayout, boxes, lane) -> list[bool]:
    """Whether `lane` holds each box `(N, 4, 2)` (``inside`` of that lane alone)."""
    return layout.inside(torch.as_tensor(np.asarray(boxes)), [lane])[0].tolist()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_the_lane_of_a_later_box_grows_back_along_the_path(device):
    # seamed_road(): each lane is two lanelets meeting at x = 0. From x = -40 m the drive leaves
    # the right lane for the left one at 2-4 s and ends past the seam (x = 5 m).
    poses = ego_poses(x0=-40.0)
    layout = PathLaneLayout(scene(poses, map_data=seamed_road()))
    corners = ego_shape_corners(torch.tensor(poses), SHAPE).to(device)
    (lane,) = layout.start_lanes(
        corners[-1:].cpu().numpy(), poses[:, :2], reach_m=4.0, tolerance_m=0.1
    )
    assert lane is not None
    # Wholly in the left lane from row 35 (x = -22.5 m, before the seam) to the end.
    assert layout.inside(corners, [lane])[0].tolist() == [False] * 35 + [True] * (TICKS - 35)
    # Grown along the last half metre of the path only, the lane stops at the seam (4.5 m > reach).
    near = start(layout, corners[-1].cpu().numpy(), poses[-2:, :2], reach_m=4.0, tolerance_m=0.1)
    assert near is not None and not layout.inside(corners[35:36], [near])[0, 0]
    assert layout.inside(corners, [lane]).device == corners.device


def test_the_share_of_a_box_in_a_lane_refuses_a_clockwise_box():
    # The last box of the lane change lies wholly in the left lane; given clockwise, its signed
    # area is negative, which would read as a share of 0.
    poses = ego_poses(x0=-40.0)
    layout = PathLaneLayout(scene(poses, map_data=seamed_road()))
    corners = ego_shape_corners(torch.tensor(poses), SHAPE)[-1:]
    lane = start(layout, corners[0].numpy(), poses[:, :2], reach_m=4.0, tolerance_m=0.1)
    assert layout.share_inside(corners, lane).item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="counter-clockwise"):
        layout.share_inside(corners.flip(-2), lane)


def test_every_box_at_once_finds_the_lanes_of_each_box_alone():
    # The lane change of the first test: start_lanes of every row equals each row's own call.
    poses = ego_poses(x0=-40.0)
    layout = PathLaneLayout(scene(poses, map_data=seamed_road()))
    corners = ego_shape_corners(torch.tensor(poses), SHAPE).numpy()
    options = {"reach_m": 4.0, "tolerance_m": 0.1}
    together = layout.start_lanes(corners, poses[:, :2], **options)
    alone = [start(layout, box, poses[:, :2], **options) for box in corners]
    assert [lane is None for lane in together] == [lane is None for lane in alone]
    assert 0 < sum(lane is None for lane in alone) < len(alone)  # some rows straddle the line
    assert all(a is None or a.equals(b) for a, b in zip(together, alone, strict=True))


def test_lanes_running_the_egos_way():
    class Registered:
        map = TWO_WAY
        global_origin_3d = np.eye(4)

    layout = LaneLayout(Registered())

    def box(x, y):
        return np.array(
            [[x + 3.0, y + 1.0], [x - 1.0, y + 1.0], [x - 1.0, y - 1.0], [x + 3.0, y - 1.0]]
        )

    corners = np.stack([box(0.0, RIGHT), box(0.0, LEFT), box(0.0, 0.0), box(0.0, RIGHT)])
    yaw = np.array([0.0, 0.0, 0.0, math.pi])
    assert layout.same_way(corners, yaw, tolerance_m=0.1).tolist() == [True, False, False, False]
    # 2.5 cm over the lane line: in its lane within the tolerance, as for the start lane.
    over = box(0.0, -0.975)[None]
    assert layout.same_way(over, [0.0], tolerance_m=0.1).tolist() == [True]
    assert layout.same_way(over, [0.0], tolerance_m=0.0).tolist() == [False]


def test_a_box_centre_on_a_lanelet_seam_lies_in_a_lane_running_its_way():
    layout = LaneLayout(scene(ego_poses(), map_data=seamed_road()))

    def ego_box(x, y):  # the ego's box centred at (x, y), heading +x
        pose = torch.tensor([[x - 1.0, y, 0.0]], dtype=torch.float64)  # rear axle 1 m behind
        return ego_shape_corners(pose, SHAPE).numpy()

    for offset in (-1e-6, 0.0, 1e-6):  # on the seam of the right lane's two lanelets, and beside it
        assert layout.same_way(ego_box(offset, RIGHT), [0.0], tolerance_m=0.1).tolist() == [True]
    across = layout.same_way(ego_box(0.0, 0.0), [0.0], tolerance_m=0.1)
    assert across.tolist() == [False]  # across the lane line


def test_a_box_reaching_into_a_lane_running_a_way():
    class Registered:
        map = TWO_WAY
        global_origin_3d = np.eye(4)

    layout = LaneLayout(Registered())

    def box(y):  # 4 m x 2 m, centred at (1, y)
        return np.array([[3.0, y + 1.0], [-1.0, y + 1.0], [-1.0, y - 1.0], [3.0, y - 1.0]])

    # In the right lane (+x); across the centre line; 2.5 cm over it.
    corners = np.stack([box(RIGHT), box(0.0), box(-0.975)])
    against = [math.pi] * 3  # the left lane runs -x
    assert layout.enters_way(corners, against, tolerance_m=0.1).tolist() == [False, True, False]
    assert layout.enters_way(corners, against, tolerance_m=0.0).tolist() == [False, True, True]
    assert layout.enters_way(corners, [0.0] * 3, tolerance_m=0.1).tolist() == [True, True, True]
