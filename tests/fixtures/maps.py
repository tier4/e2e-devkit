"""Lanelet2 maps and map-bearing Scenes shared by map, scoring and serialization tests."""

import lanelet2
import numpy as np
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, TrafficLight
from t4scene.data.map import MapData
from t4scene.data.route import RouteSequence
from t4scene.data.traffic_light import (
    SignalShape,
    SignalState,
    SignalStatus,
    TrafficLights,
    TrafficLightSequence,
)


def native_road():
    core = lanelet2.core

    def point(identity, x, y):
        return core.Point3d(identity, x, y, 3)

    left = core.LineString3d(
        10, [point(1, 100, 102), point(2, 120, 102)], core.AttributeMap({"type": "line_thin"})
    )
    right = core.LineString3d(
        11, [point(3, 100, 98), point(4, 120, 98)], core.AttributeMap({"type": "line_thin"})
    )
    lane = core.Lanelet(20, left, right, core.AttributeMap({"subtype": "road"}))
    center = core.LineString3d(12, [point(5, 100, 100), point(6, 120, 100.5)])
    lane.centerline = center
    stop = core.LineString3d(13, [point(7, 109, 98), point(8, 109, 102)])
    bulb = core.LineString3d(14, [point(9, 150, 103), point(15, 150, 104)])
    light = core.TrafficLight(30, core.AttributeMap(), [bulb], stop)
    lane.addRegulatoryElement(light)
    native = core.LaneletMap()
    native.add(lane)
    native.add(point(40, 108, 100))
    return native


def road():
    n = iter(range(1, 100))

    def line(xy):
        return LineString3d(
            next(n), [Point3d(next(n), x, y, 0) for x, y in xy], {"type": "line_thin"}
        )

    left = line([(-20, 3), (30, 3)])
    right = line([(-20, -3), (30, -3)])
    lane = Lanelet(next(n), left, right)
    lane.attributes["subtype"] = "road"
    lane.attributes["turn_direction"] = "straight"
    stop = line([(0, -3), (0, 3)])
    bulb = line([(0, 4), (0, 5)])
    light = TrafficLight(next(n), {"subtype": "traffic_light"}, [bulb], stop)
    lane.addRegulatoryElement(light)
    m = LaneletMap()
    m.add(lane)
    return MapData(m, scope="full", has_elevation=True, global_origin_3d=np.eye(4)), lane, light


def lights(group, color=SignalState.RED):
    return TrafficLights(
        group_ids=np.array([group], dtype=np.int64),
        element_offsets=np.array([0, 1]),
        element_colors=np.array([color]),
        element_shapes=np.array([SignalShape.CIRCLE]),
        element_statuses=np.array([SignalStatus.ON]),
    )


def scene_with_native_map():
    from t4scene import SceneMetadata, T4Scene
    from t4scene.data.ego import EgoSequence, EgoShape
    from t4scene.data.route import RouteData, RouteSegment

    data, lane, light = road()
    count, current = 71, 10
    times = np.arange(count, dtype=np.int64) * 100_000_000
    positions = np.zeros((count, 3))
    positions[:, 0] = (np.arange(count) - current) * 0.5
    shape = EgoShape(
        length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=3.0, base_link_to_rear_axle=0.0
    )
    scene_to_world = np.eye(4)
    scene_to_world[0, 3] = -10.0
    return T4Scene(
        SceneMetadata("native"),
        times,
        current,
        ego=EgoSequence.from_planar(
            poses=positions, velocities=np.tile([5.0, 0.0], (count, 1)), shape=shape
        ),
        map=data,
        routes=RouteSequence(
            [RouteData([RouteSegment([lane.id], preferred_lane_id=lane.id)], timestamp_ns=0)],
            np.zeros(count, dtype=np.int64),
        ),
        traffic_lights=TrafficLightSequence.from_frames([lights(light.id)] * count),
        global_origin_3d=scene_to_world,
    )


def write_lane_map(path, lanes, *, length=60.0, half_width=1.75, speeds=None, lights=None):
    """A Lanelet2 file as a map store keeps one (every node's local coordinates in
    ``local_x`` / ``local_y``): straight lanes along +x between curbstones, going straight.

    :param lanes: ``{lanelet id: (x of its start, y of its centre)}``.
    :param speeds: ``{lanelet id: speed limit in km/h}``; by default every lane has
        28.8 km/h, 8 m/s through the stored km/h -> mph -> m/s conversion.
    :param lights: ``{lanelet id: signal group}`` for the lanes a light controls.
    """
    from pathlib import Path

    from lanelet2.core import AttributeMap

    ids = iter(range(10_000, 1_000_000))

    def line(xy, **attributes):
        points = [Point3d(next(ids), float(x), float(y), 0.0) for x, y in xy]
        return LineString3d(next(ids), points, AttributeMap(attributes))

    speeds = dict.fromkeys(lanes, "28.8") if speeds is None else speeds
    native = LaneletMap()
    for lane, (x0, y) in lanes.items():
        attributes = {"subtype": "road", "turn_direction": "straight"}
        if lane in speeds:
            attributes["speed_limit"] = str(speeds[lane])
        lanelet = Lanelet(
            lane,
            line([(x0, y + half_width), (x0 + length, y + half_width)], type="curbstone"),
            line([(x0, y - half_width), (x0 + length, y - half_width)], type="curbstone"),
            AttributeMap(attributes),
        )
        if lane in (lights or {}):
            end = x0 + length
            bulbs = line([(end + 5, y + 4), (end + 5, y + 5)])
            stop = line([(end, y - half_width), (end, y + half_width)])
            lanelet.addRegulatoryElement(TrafficLight(lights[lane], AttributeMap(), [bulbs], stop))
        native.add(lanelet)
    for point in native.pointLayer:
        point.attributes["local_x"] = str(point.x)
        point.attributes["local_y"] = str(point.y)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    projector = lanelet2.projection.MercatorProjector(lanelet2.io.Origin(0, 0))
    assert not lanelet2.io.writeRobust(str(path), native, projector)
    return path


def detection_area_osm() -> bytes:
    """An Autoware OSM (local coordinates) of one lane with a ``detection_area`` rule, which
    stock Lanelet2 does not know."""
    nodes = {1: (0, 1), 2: (10, 1), 3: (0, -1), 4: (10, -1), 5: (0, 0), 6: (10, 0)}
    nodes |= {40: (2, 3), 41: (4, 3), 42: (3, 4)}
    lines = ['<osm version="0.6">']
    for id, (x, y) in nodes.items():
        lines.append(
            f'<node id="{id}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
            f'<tag k="local_y" v="{y}"/></node>'
        )
    for id, refs in {10: (1, 2), 11: (3, 4), 12: (5, 6), 13: (40, 41, 42, 40)}.items():
        nds = "".join(f'<nd ref="{r}"/>' for r in refs)
        kind = "detection_area" if id == 13 else "line_thin"
        lines.append(f'<way id="{id}">{nds}<tag k="type" v="{kind}"/><tag k="area" v="yes"/></way>')
    lines.append(
        '<relation id="20"><member type="way" ref="10" role="left"/>'
        '<member type="way" ref="11" role="right"/>'
        '<member type="relation" ref="30" role="regulatory_element"/>'
        '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/><tag k="location" v="urban"/>'
        '<tag k="one_way" v="yes"/></relation>'
    )
    lines.append(
        '<relation id="30"><member type="way" ref="12" role="ref_line"/>'
        '<member type="way" ref="13" role="refers"/>'
        '<tag k="type" v="regulatory_element"/><tag k="subtype" v="detection_area"/></relation>'
    )
    lines.append("</osm>")
    return "\n".join(lines).encode()
