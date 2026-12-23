"""Projected-map registration requires an observed coordinate origin."""

from dataclasses import replace

import numpy as np
import pytest

from e2e_devkit.maps.frames import attach_projected_map
from tests.fixtures.maps import scene_with_native_map


def test_projected_map_without_either_origin_is_rejected():
    scene = scene_with_native_map()
    geometry = replace(scene.map, global_origin_3d=None, global_origin=None)
    scene = replace(scene, map=None, global_origin_3d=None)
    with pytest.raises(ValueError, match="origin on the Scene or map"):
        attach_projected_map(scene, geometry)
    assert scene.map is None and geometry.global_origin_3d is None


def test_projected_map_uses_the_scene_origin_without_mutating_the_map():
    scene = scene_with_native_map()
    geometry = replace(scene.map, global_origin_3d=None, global_origin=None)
    registered = attach_projected_map(replace(scene, map=None), geometry)
    np.testing.assert_array_equal(registered.global_origin_3d, scene.global_origin_3d)
    np.testing.assert_array_equal(registered.map.global_origin_3d, scene.global_origin_3d)
    assert geometry.global_origin_3d is None


def test_projected_map_uses_the_map_origin_when_the_scene_has_none():
    scene = scene_with_native_map()
    geometry = scene.map
    registered = attach_projected_map(replace(scene, map=None, global_origin_3d=None), geometry)
    assert registered.map is geometry
    np.testing.assert_array_equal(registered.global_origin_3d, geometry.global_origin_3d)


def test_projected_map_preserves_both_known_origins():
    scene = scene_with_native_map()
    registered = attach_projected_map(replace(scene, map=None), scene.map)
    assert registered.map is scene.map
    np.testing.assert_array_equal(registered.global_origin_3d, scene.global_origin_3d)
    np.testing.assert_array_equal(registered.map.global_origin_3d, scene.map.global_origin_3d)


def test_projected_map_accepts_an_explicit_planar_map_origin():
    scene = scene_with_native_map()
    geometry = replace(scene.map, global_origin_3d=None, global_origin=np.array([7.0, 9.0, 0.0]))
    registered = attach_projected_map(replace(scene, map=None, global_origin_3d=None), geometry)
    expected = np.eye(4)
    expected[:2, 3] = [7.0, 9.0]
    np.testing.assert_array_equal(registered.global_origin_3d, expected)
    assert registered.map is geometry
