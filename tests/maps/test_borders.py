"""The road-border segments and their heights per registration of one native map."""

from dataclasses import replace

import numpy as np
import torch
from lanelet2.core import LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import matrix_points
from e2e_devkit.maps.borders import border_heights, border_lines, border_segments
from e2e_devkit.maps.frames import origin_matrix, project_points


def _map(*lines):
    native, ids = LaneletMap(), iter(range(1, 1000))
    for kind, line in lines:
        border = LineString3d(next(ids), [Point3d(next(ids), *p) for p in line])
        border.attributes["type"] = kind
        native.add(border)
    return MapData(lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=True)


def _segments(data):
    """The segments as read before they were shared per map: every one rebuilt from the lines."""
    lines = [line[:, :2] for line in border_lines(data)]
    native = np.concatenate([np.stack((line[:-1], line[1:]), 1) for line in lines])
    flat = np.concatenate((native.reshape(-1, 2), np.zeros((len(native) * 2, 1))), 1)
    return float64(project_points(float64(flat), float64(origin_matrix(data)))).reshape(-1, 2, 2)


def _heights(data):
    lines = border_lines(data)
    middles = np.concatenate([(line[:-1] + line[1:]) / 2 for line in lines])
    return matrix_points(float64(middles), float64(origin_matrix(data)))[:, 2]


def test_each_registration_of_one_map_gets_its_own_border_frame():
    data = _map(
        ("road_border", [(0, 0, 0.5), (10, 1, 0.7), (20, 3, 1.0)]),
        ("curbstone", [(0, 5, 0.1), (8, 5, 0.2)]),
        ("lane_thin", [(0, 9, 0.0), (8, 9, 0.0)]),
    )
    tilted = np.array(
        [[0.6, -0.8, 0.0, 40.0], [0.8, 0.6, 0.0, -7.0], [0.0, 0.0, 1.0, 2.5], [0, 0, 0, 1.0]]
    )
    for registered in (data, replace(data, global_origin_3d=tilted)):
        assert torch.equal(border_segments(registered), _segments(registered))
        assert torch.equal(border_heights(registered), _heights(registered))
    assert not torch.equal(
        border_segments(data), border_segments(replace(data, global_origin_3d=tilted))
    )


def test_a_map_without_borders_has_no_segments():
    data = _map(("lane_thin", [(0, 9, 0.0), (8, 9, 0.0)]))
    assert border_segments(data).shape == (0, 2, 2)
    assert border_heights(data).shape == (0,)
