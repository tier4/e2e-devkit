"""The layers of a rendered frame, one visual element each, drawn in ascending `z`.

They are the map, agents, ego, plan, recorded ego, goal, distance lines, notes and header.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image

from e2e_devkit.geometry.boxes import box_corners, ego_box
from e2e_devkit.geometry.transforms import pose_to_local, to_local, to_world, unit
from e2e_devkit.viz.render import style
from e2e_devkit.viz.render.canvas import PilCanvas
from e2e_devkit.viz.render.payload import (
    FramePayload,
    LaneSet,
    PolySet,
    readout_line,
    stride_steps,
    valid_steps,
)
from e2e_devkit.viz.render.style import Fill, Font, Marker, Pen, RenderOptions

CIRCLE_ANGLES = torch.linspace(0, 2 * torch.pi, 33, dtype=torch.float64)[:-1]
CIRCLE = torch.stack((CIRCLE_ANGLES.cos(), CIRCLE_ANGLES.sin()), -1)


class Layer(Protocol):
    """One visual element of a frame."""

    @property
    def z(self) -> int:
        """Draw order, ascending."""
        ...

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the element of `payload` on `canvas`."""
        ...


def polylines_of(
    points: torch.Tensor, valid: torch.Tensor, point_valid: torch.Tensor
) -> list[torch.Tensor]:
    """The rows of points `(K, P, 2)` that hold at least two points, trimmed to their valid points."""
    rows = torch.nonzero(valid & (point_valid.sum(dim=1) >= 2)).flatten().tolist()
    return [points[row][point_valid[row]] for row in rows]


def lane_polylines(lanes: LaneSet, side: str) -> list[torch.Tensor]:
    """The centre, left or right polylines of the lanes."""
    points = {"center": lanes.center, "left": lanes.left, "right": lanes.right}[side]
    return polylines_of(points, lanes.valid, lanes.point_valid)


def poly_polylines(polys: PolySet) -> list[torch.Tensor]:
    """The polylines of a polyline set."""
    return polylines_of(polys.points, polys.valid, polys.point_valid)


def by_color(colors: list[str]) -> dict[str, list[int]]:
    """Row indices grouped by colour, so a layer draws one call per colour."""
    groups: dict[str, list[int]] = {}
    for index, color in enumerate(colors):
        groups.setdefault(color, []).append(index)
    return groups


def ego_corners(poses: torch.Tensor, shape: tuple[float, float, float]) -> torch.Tensor:
    """The ego box corners `(..., 4, 2)` on base_link poses `(..., 4)`.

    `shape` is `[base_link_to_front, length, width]`.
    """
    return box_corners(poses, *ego_box(torch.tensor(shape, dtype=torch.float64)))


def trajectory(payload: FramePayload, source: str) -> torch.Tensor | None:
    """The named ego trajectory `(T, 4)` trimmed to its valid steps, None without one."""
    poses = getattr(payload, source, None)
    if poses is None or len(poses) == 0:
        return None
    keep = valid_steps(poses)
    return poses[keep] if keep.any() else None


def valid_runs(poses: torch.Tensor) -> list[torch.Tensor]:
    """The XY points `(n, 2)` of each run of consecutive valid steps of poses `(T, 4)`."""
    keep = (valid_steps(poses) & poses[:, :2].isfinite().all(-1)).long()
    pad = torch.zeros(1, dtype=torch.long)
    edges = torch.nonzero(torch.diff(torch.cat((pad, keep, pad)))).flatten().tolist()
    return [poses[start:stop, :2] for start, stop in zip(edges[::2], edges[1::2], strict=True)]


@dataclass(frozen=True)
class IntersectionLayer:
    """Intersection areas, filled."""

    z: int = 4

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Fill every intersection ring."""
        canvas.polygons(
            poly_polylines(payload.intersection_areas), None, Fill(style.INTERSECTION, 0.18)
        )


@dataclass(frozen=True)
class CrosswalkLayer:
    """Crosswalks, filled and outlined."""

    z: int = 6

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Fill and outline every crosswalk ring."""
        canvas.polygons(
            poly_polylines(payload.crosswalks),
            Pen(style.CROSSWALK, 0.8, 0.6),
            Fill(style.CROSSWALK, 0.2),
        )


@dataclass(frozen=True)
class LaneCenterLayer:
    """Lane centre lines."""

    z: int = 10

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw every lane centre."""
        canvas.polylines(lane_polylines(payload.lanes, "center"), Pen(style.LANE_CENTER, 0.6, 0.7))


@dataclass(frozen=True)
class LaneBorderLayer:
    """Lane boundaries.

    They are the map's own boundary lines when the payload carries them, else the lane rows' sides.
    """

    z: int = 12

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw both boundaries of every lane."""
        if payload.lane_boundaries is not None:
            lines = poly_polylines(payload.lane_boundaries)
        else:
            lines = lane_polylines(payload.lanes, "left") + lane_polylines(payload.lanes, "right")
        canvas.polylines(lines, Pen(style.LANE_BORDER, 1.1, 0.8))


@dataclass(frozen=True)
class RouteLineLayer:
    """Route lane centre lines."""

    z: int = 14

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw every route lane centre."""
        canvas.polylines(lane_polylines(payload.route, "center"), Pen(style.ROUTE, 2.5, 0.7))


@dataclass(frozen=True)
class LitLaneLayer:
    """Lane centres coloured by the traffic light that governs them."""

    z: int = 16

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the centre of every lit lane in its light's colour."""
        lanes = payload.lanes
        if lanes.light is None:
            return
        drawable = lanes.valid & (lanes.point_valid.sum(dim=1) >= 2)
        for state, color in style.TRAFFIC_LIGHT.items():
            rows = torch.nonzero(drawable & (lanes.light == state)).flatten().tolist()
            canvas.polylines(
                [lanes.center[row][lanes.point_valid[row]] for row in rows], Pen(color, 2.5, 0.85)
            )


@dataclass(frozen=True)
class RoadBorderLayer:
    """Road borders."""

    z: int = 18

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw every road border."""
        canvas.polylines(poly_polylines(payload.road_borders), Pen(style.ROAD_BORDER, 2.0, 0.9))


@dataclass(frozen=True)
class StopLineLayer:
    """Stop lines."""

    z: int = 19

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw every stop line."""
        canvas.polylines(poly_polylines(payload.stop_lines), Pen(style.STOP_LINE, 1.5, 0.9))


@dataclass(frozen=True)
class AgentTrailLayer:
    """Agent histories, dashed in each agent's colour."""

    z: int = 30

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the valid history of every agent with more than one step."""
        agents = payload.agents
        keep = agents.step_valid
        for color, indices in by_color(agents.colors).items():
            rows = [i for i in indices if keep[i].sum() > 1]
            canvas.polylines(
                [agents.history[i][keep[i], :2] for i in rows],
                Pen(color, 0.9, alpha=0.5, dash="dash"),
            )


@dataclass(frozen=True)
class AgentBoxLayer:
    """Agent boxes centred on their poses, round agents as circles."""

    z: int = 40

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Fill and outline every agent box or circle."""
        agents = payload.agents
        if len(agents.slots) == 0:
            return
        shapes = list(
            box_corners(
                agents.current, torch.zeros_like(agents.length), agents.length, agents.width
            )
        )
        if agents.round is not None:
            for i in torch.nonzero(agents.round).flatten().tolist():
                shapes[i] = agents.current[i, :2] + agents.length[i] / 2.0 * CIRCLE
        for color, rows in by_color(agents.colors).items():
            canvas.polygons([shapes[i] for i in rows], Pen(color, 1.0), Fill(color, 0.55))


@dataclass(frozen=True)
class ObjectPolygonLayer:
    """Objects observed as footprint polygons instead of boxes."""

    z: int = 40

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Fill and outline every object footprint."""
        canvas.polygons(
            poly_polylines(payload.object_polygons),
            Pen(style.OBJECT, 1.0),
            Fill(style.OBJECT, 0.55),
        )


@dataclass(frozen=True)
class AgentArrowLayer:
    """Agent heading arrows."""

    z: int = 41

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw an arrow of the agent's length, at least 2.5 m, along every known agent heading."""
        agents = payload.agents
        if len(agents.slots) == 0:
            return
        current = agents.current
        tips = torch.stack((agents.length.clamp(min=2.5), torch.zeros_like(agents.length)), -1)
        heads = to_world(tips, current[:, :2], unit(current[:, 2:4]))
        known = agents.oriented
        for color, rows in by_color(agents.colors).items():
            rows = rows if known is None else [i for i in rows if known[i]]
            if rows:
                canvas.arrows(current[rows, :2], heads[rows], Pen(color, 1.2))


@dataclass(frozen=True)
class FootprintLayer:
    """Ego footprints every `stride` steps of a trajectory and at its end, the last one stronger.

    Without an ego shape the trajectory is drawn as a line.
    """

    source: str = "ego_plan"
    color: str = style.EGO_PLAN
    filled: bool = True
    stride: int = 10
    z: int = 48

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the footprints of the trajectory."""
        poses = trajectory(payload, self.source)
        steps = [] if poses is None else stride_steps(len(poses), self.stride)
        if poses is None or not steps:
            return
        if payload.ego_shape is None:
            canvas.polylines(
                valid_runs(getattr(payload, self.source)), Pen(self.color, 1.5, alpha=0.8)
            )
            return
        corners = ego_corners(poses[steps], payload.ego_shape)
        for rows, alpha, width_px in ((slice(0, -1), 0.12, 0.6), (slice(-1, None), 0.35, 1.0)):
            chosen = list(corners[rows])
            canvas.polygons(
                chosen,
                Pen(self.color, width_px, alpha=min(1.0, alpha + 0.4)),
                Fill(self.color, alpha) if self.filled else None,
            )


@dataclass(frozen=True)
class EgoPlanLayer:
    """The plan in force, a line with a marker every third step."""

    z: int = 50

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the plan."""
        poses = trajectory(payload, "ego_plan")
        if poses is None:
            return
        canvas.polylines([poses[:, :2]], Pen(style.EGO_PLAN, 1.8, alpha=0.6))
        canvas.markers(poses[::3, :2], Marker(2.0, style.EGO_PLAN))


@dataclass(frozen=True)
class RecordedEgoLayer:
    """The served recorded ego pose, drawn hollow."""

    z: int = 58

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Outline the ego box on the recorded pose."""
        if payload.recorded_ego is None or payload.ego_shape is None:
            return
        corners = ego_corners(payload.recorded_ego, payload.ego_shape)
        canvas.polygons([corners], Pen(style.RECORDED_EGO, 1.5, alpha=0.9), None)


@dataclass(frozen=True)
class EgoBoxLayer:
    """The live ego box from `[base_link_to_front, length, width]` and its heading arrow.

    Without a shape only the arrow is drawn.
    """

    z: int = 60

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Fill the ego box and draw its heading."""
        ego = payload.ego
        pose = torch.tensor([ego.x, ego.y, ego.cos, ego.sin], dtype=torch.float64)
        length = 0.0
        if payload.ego_shape is not None:
            length = payload.ego_shape[1]
            corners = ego_corners(pose, payload.ego_shape)
            canvas.polygons([corners], Pen(style.EGO, 2.0), Fill(style.EGO, 0.85))
        tip = torch.tensor([max(length, 2.5), 0.0], dtype=torch.float64)
        head = to_world(tip, pose[:2], unit(pose[2:4]))
        canvas.arrows(pose[None, :2], head[None], Pen(style.EGO, 1.6))


@dataclass(frozen=True)
class TrailLayer:
    """A world path `(K, 4)` an ego has driven, drawn as a line in `color`."""

    poses: torch.Tensor
    color: str
    z: int = 57

    def local(self, origin: torch.Tensor) -> TrailLayer:
        """The layer with its path in the frame of the `origin` pose `(4,)`."""
        return replace(self, poses=pose_to_local(self.poses, origin))

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the path."""
        if len(self.poses) > 1:
            canvas.polylines([self.poses[:, :2]], Pen(self.color, 2.0, alpha=0.75))


@dataclass(frozen=True)
class GhostEgoLayer:
    """Another rollout's ego over the scene, named `label`.

    The ego box at its world pose `(4,)` is outlined dashed and lightly filled in `color`.
    """

    pose: torch.Tensor
    label: str
    color: str = style.GHOST_EGO
    z: int = 61

    def local(self, origin: torch.Tensor) -> GhostEgoLayer:
        """The layer with its pose in the frame of the `origin` pose `(4,)`."""
        return replace(self, pose=pose_to_local(self.pose, origin))

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Outline the ghost box and name it."""
        if payload.ego_shape is None:
            canvas.markers(self.pose[None, :2], Marker(6.0, self.color, edge="#ffffff"))
        else:
            corners = ego_corners(self.pose, payload.ego_shape)
            canvas.polygons([corners], Pen(self.color, 2.5, dash="dash"), Fill(self.color, 0.25))
        canvas.text(
            self.pose[None, :2], [self.label], Font(9, self.color, boxed=self.color), "mb", (0, -16)
        )


@dataclass(frozen=True)
class EventMarkerLayer:
    """Where events happened.

    Each world point `(N, 2)` gets a star and its label, both in its colour.
    """

    points: torch.Tensor
    labels: tuple[str, ...]
    colors: tuple[str, ...]
    z: int = 66

    def local(self, origin: torch.Tensor) -> EventMarkerLayer:
        """The layer with its points in the frame of the `origin` pose `(4,)`."""
        return replace(self, points=to_local(self.points, origin[:2], unit(origin[2:4])))

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Star and label every event."""
        for point, label, color in zip(self.points, self.labels, self.colors, strict=True):
            canvas.markers(point[None], Marker(10.0, color, symbol="star", edge="#ffffff"))
            canvas.text(point[None], [label], Font(9, color, boxed=color), "lb", (9, -9))


@dataclass(frozen=True)
class PathLayer:
    """A path of points `(N, 2+)` in the payload's axes as a line in `color`.

    A ring marks the last point and, when `marker_every` is set, a dot marks every that many
    points. Missing points break the line.
    """

    points: torch.Tensor
    color: str
    width: float = 2.0
    dash: str | None = None
    marker_every: int = 0
    z: int = 52

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the path."""
        xy = self.points[:, :2].double()
        runs = valid_runs(torch.cat((xy, torch.ones(len(xy), 1), torch.zeros(len(xy), 1)), -1))
        canvas.polylines(runs, Pen(self.color, self.width, 0.9, self.dash))
        for run in runs:
            if self.marker_every:
                canvas.markers(run[:: self.marker_every], Marker(2.0, self.color))
        if runs:
            canvas.markers(runs[-1][-1:], Marker(4.0, "#ffffff", edge=self.color))


@dataclass(frozen=True)
class LidarLayer:
    """The LiDAR returns `(N, 2)` in the plot frame, one dot each."""

    points: torch.Tensor
    z: int = 3

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the points."""
        canvas.dots(self.points, style.LIDAR, 0.8)


@dataclass(frozen=True)
class LegendLayer:
    """Colour-keyed `(label, colour)` entries boxed at the top right of the plot."""

    entries: tuple[tuple[str, str], ...]
    z: int = 89

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Write the legend."""
        canvas.legend(self.entries)


@dataclass(frozen=True)
class TitleLayer:
    """Title lines above the viewport, with no ego readout."""

    lines: tuple[str, ...]
    z: int = 90

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Write the lines."""
        canvas.header(self.lines)


@dataclass(frozen=True)
class GoalLayer:
    """The goal, a star with its heading."""

    z: int = 62

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw the goal star and arrow."""
        goal = payload.goal
        if goal is None:
            return
        canvas.markers(goal[None, :2], Marker(9.0, style.GOAL, symbol="star", edge="#000000"))
        tip = torch.tensor([3.0, 0.0], dtype=torch.float64)
        head = to_world(tip, goal[:2], unit(goal[2:4]))
        canvas.arrows(goal[None, :2], head[None], Pen(style.GOAL, 2.0))


@dataclass(frozen=True)
class DistanceLineLayer:
    """The labelled point pairs of the measured distances, dashed with the value beside the line."""

    z: int = 70

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Draw every distance line with its label."""
        for label, (start, end) in payload.distance_lines.items():
            color = style.NEIGHBOR_LINE if label.startswith("agent") else style.DISTANCE_LINE
            pair = torch.stack((start, end))
            canvas.polylines([pair], Pen(color, 1.5, alpha=0.8, dash="dash"))
            canvas.markers(pair, Marker(2.5, color, edge="#ffffff"))
            along = pair[1] - pair[0]
            normal = torch.stack((-along[1], along[0]))
            normal = normal / max(float(torch.hypot(normal[0], normal[1])), 1e-6)
            canvas.text(
                (pair.mean(dim=0) + 1.2 * normal)[None], [label], Font(8, color, boxed=color)
            )


@dataclass(frozen=True)
class NotesLayer:
    """The payload's notes, boxed at the top left of the plot."""

    z: int = 88

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Write the notes."""
        canvas.panel(payload.notes)


@dataclass(frozen=True)
class HeaderLayer:
    """The title and the ego readout above the viewport."""

    z: int = 90

    def draw(self, payload: FramePayload, canvas: PilCanvas) -> None:
        """Write the header lines."""
        lines = [payload.title] if payload.title else []
        canvas.header([*lines, readout_line(payload.ego, payload.goal)])


SIM_LAYERS: tuple[Layer, ...] = (
    IntersectionLayer(),
    CrosswalkLayer(),
    LaneCenterLayer(),
    LaneBorderLayer(),
    RouteLineLayer(),
    LitLaneLayer(),
    RoadBorderLayer(),
    StopLineLayer(),
    AgentTrailLayer(),
    AgentBoxLayer(),
    ObjectPolygonLayer(),
    AgentArrowLayer(),
    FootprintLayer(),
    EgoPlanLayer(),
    FootprintLayer(source="recorded_future", color=style.RECORDED_EGO, filled=False),
    EgoBoxLayer(),
    RecordedEgoLayer(),
    GoalLayer(),
    DistanceLineLayer(),
    NotesLayer(),
    HeaderLayer(),
)


def render_image(
    payload: FramePayload,
    layers: tuple[Layer, ...] = SIM_LAYERS,
    options: RenderOptions | None = None,
) -> Image.Image:
    """Draw the layers of `payload` in ascending `z` as a page image."""
    resolved = options or RenderOptions(view_half_m=payload.view_half_m)
    canvas = PilCanvas(payload, resolved)
    for layer in sorted(layers, key=lambda layer: layer.z):
        layer.draw(payload, canvas)
    canvas.finish()
    return canvas.output()


def render_png(
    payload: FramePayload,
    path: str | Path,
    layers: tuple[Layer, ...] = SIM_LAYERS,
    options: RenderOptions | None = None,
) -> None:
    """Draw the layers of `payload` in ascending `z` and write the PNG."""
    render_image(payload, layers, options).save(str(path), compress_level=1)
