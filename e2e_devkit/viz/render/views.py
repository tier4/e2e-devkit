"""The pictures of a T4 window as RGB arrays.

They are the BEV, a prediction against the recorded future, a closed-loop tick, and the front
camera beside the BEV. All of them are drawn by the PIL renderer of this package from
`scene_payload`, so one palette and one set of layers serve the training logger, the CLI and the
evaluation case images.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from t4scene import PlanningOutput, T4Scene
from t4scene.data.array_ops import to_numpy

from e2e_devkit.data.plans import anchor_ego_pose, validate_scene_sampling
from e2e_devkit.data.scene_pose import scene_center_pose
from e2e_devkit.geometry.angles import cos_sin_to_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import ego_shape_row
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world, to_world
from e2e_devkit.viz.render import style
from e2e_devkit.viz.render.camera import camera_panel
from e2e_devkit.viz.render.layers import (
    SIM_LAYERS,
    EventMarkerLayer,
    GhostEgoLayer,
    HeaderLayer,
    LegendLayer,
    LidarLayer,
    PathLayer,
    TitleLayer,
    TrailLayer,
    render_image,
)
from e2e_devkit.viz.render.payload import EgoReadout
from e2e_devkit.viz.render.scene import anchor_poses, recorded_future, scene_payload, view_pose
from e2e_devkit.viz.trajectory import (
    numpy_render_scene,
    recorded_poses,
    require_current_ego_centered,
)

Array = NDArray[np.float64]
Image8 = NDArray[np.uint8]
LIDAR_Z_RANGE = (-1.5, 3.0)
MAX_LIDAR_POINTS = 60_000
TITLE_WRAP = 70
TITLE_LINES = 3


def goal_is_absent(goal: Array | None) -> bool:
    """Whether a legacy `(x, y, cos, sin)` goal encodes no destination: `None` or four zeros.

    A real goal, one at the ego origin included, carries a unit heading.
    """
    return goal is None or not np.asarray(goal).any()


def describe_scene(scene: T4Scene) -> str:
    """A one-line caption identifying a window: its id, the ego speed and the agent count."""
    status = scene.current_frame.ego_status
    parts = [scene.scene_metadata.scene_id]
    if status is not None and status.ego_velocity is not None:
        velocity: np.ndarray = np.ma.asarray(status.ego_velocity, dtype=float).filled(np.nan)
        if np.isfinite(velocity).all():
            parts.append(f"{np.linalg.norm(velocity):.1f} m/s")
    if scene.current_frame.annotations is not None:
        parts.append(f"{len(scene.current_frame.annotations)} agents")
    return "  |  ".join(parts)


def camera_future(scene: T4Scene) -> Array | None:
    """The recorded ego future as poses `(T, 3)` `[x, y, yaw]` in the anchor frame.

    Unrecorded rows are dropped. Returns None when no row is recorded.
    """
    poses = recorded_future(scene)
    if poses is None:
        return None
    local = poses.numpy()
    local = local[np.isfinite(local).all(axis=1)]
    if not len(local):
        return None
    return np.column_stack([local[:, :2], cos_sin_to_yaw(float64(local[:, 2:4])).numpy()])


def _selected(scene: T4Scene, plan: PlanningOutput | None) -> np.ndarray | None:
    """The selected candidate of the plan `(T, 3)` as float64 CPU poses.

    The plan must be on the sampling of the window's rows.

    :raises ValueError: when the plan's interval is not the window's.
    """
    if plan is None:
        return None
    validate_scene_sampling(scene, int(plan.interval_ns))
    return np.asarray(to_numpy(plan.poses[0], detach=True), dtype=np.float64)


def _ego_width(scene: T4Scene) -> float:
    """The ego width of the Scene's current frame, which a drawn plan's ribbon is as wide as."""
    status = scene.current_frame.ego_status
    row = ego_shape_row(None if status is None else status.ego_shape)
    if row is None:
        raise ValueError("drawing a plan needs the ego's length, width and base_link_to_rear_axle")
    return row[2]


def _image(image: Image.Image, size: int | None = None) -> Image8:
    """A page image as RGB, resized to a square of `size` pixels when given."""
    if size is not None and size != image.width:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image.convert("RGB"))


def _wrapped(title: str) -> tuple[str, ...]:
    """The title in at most `TITLE_LINES` lines of the header's width."""
    return tuple(textwrap.wrap(title, TITLE_WRAP)[:TITLE_LINES])


def _in_view(points: torch.Tensor, ego: EgoReadout) -> torch.Tensor:
    """Ego-frame points `(..., 2)` in the axes of the payload whose ego is `ego`."""
    return to_world(
        points,
        torch.tensor([ego.x, ego.y], dtype=torch.float64),
        torch.tensor([ego.cos, ego.sin], dtype=torch.float64),
    )


def _lidar_points(scene: T4Scene, half: float, ego: EgoReadout) -> torch.Tensor | None:
    """The current sweep's XY in the axes of the payload whose ego is `ego`, subsampled.

    Only points inside the viewport and the height band are kept: ground returns far below the
    road and canopy far above only add noise to a top-down view.
    """
    lidar = scene.current_frame.lidar
    if lidar is None or lidar.lidar_pc is None:
        return None
    points = np.ma.asarray(lidar.lidar_pc, dtype=np.float64).filled(np.nan)
    xy = _in_view(torch.from_numpy(points[:, :2]), ego).numpy()
    keep = np.isfinite(points[:, :3]).all(axis=1)
    keep &= (np.abs(xy) <= half).all(axis=1)
    keep &= (points[:, 2] > LIDAR_Z_RANGE[0]) & (points[:, 2] < LIDAR_Z_RANGE[1])
    xy = xy[keep]
    if len(xy) > MAX_LIDAR_POINTS:
        xy = xy[np.linspace(0, len(xy) - 1, MAX_LIDAR_POINTS).astype(int)]
    return torch.from_numpy(xy)


def bev_image(
    scene: T4Scene,
    plans: Mapping[str, PlanningOutput | None] | None = None,
    *,
    view_half_m: float = style.OPEN_LOOP_VIEW_HALF_M,
    title: str | None = None,
    lidar: bool = False,
    size: int | None = None,
    north_up: bool = False,
    outlines: Sequence[np.ndarray] = (),
) -> Image8:
    """The bird's-eye view of a window, as an RGB array.

    It shows the map with route and lights, the boxes and their history, the ego with its past
    path, the recorded future, the goal and the `plans`, over `view_half_m` around the ego.
    `plans` maps a model's label to its ego-frame plan, None for a model that skipped this window.
    The ego faces right, or with `north_up` the view is in the map's axes with north up. `lidar`
    adds the current sweep. `outlines` are rings `(K, 2)` in the recording's axes drawn in red, to
    mark what a picture is about.

    One plan is drawn as the ego's plan; several are drawn as lines in `style.SERIES` colours
    under a legend.
    """
    scene = numpy_render_scene(scene)
    poses = {label: _selected(scene, plan) for label, plan in (plans or {}).items()}
    payload = scene_payload(
        scene,
        next(iter(poses.values())) if len(poses) == 1 else None,
        title=describe_scene(scene) if title is None else title,
        view_half_m=view_half_m,
        north_up=north_up,
    )
    layers = SIM_LAYERS
    history = recorded_poses(scene, slice(None, scene.current_index + 1))
    if history is not None:
        local = anchor_poses(history[:, :3], view_pose(scene, north_up))
        layers += (PathLayer(local[:, :2], style.HISTORY, 1.5, "dash"),)
    points = _lidar_points(scene, view_half_m, payload.ego) if lidar else None
    if points is not None:
        layers += (LidarLayer(points),)
    for ring in outlines:
        closed = np.concatenate([ring, ring[:1]])
        local = anchor_poses(
            np.column_stack([closed, np.zeros(len(closed))]), view_pose(scene, north_up)
        )
        layers += (PathLayer(local[:, :2], style.NEIGHBOR_LINE, 3.5, z=60),)
    if len(poses) > 1:
        entries = [("Recorded future", style.RECORDED_EGO)]
        for index, (label, plan) in enumerate(poses.items()):
            color = style.SERIES[index % len(style.SERIES)]  # past four models the colours repeat
            entries.append((label, color))
            if plan is not None:
                xy = _in_view(torch.as_tensor(plan[:, :2]), payload.ego)
                layers += (PathLayer(xy, color, 2.5),)
        layers += (LegendLayer(tuple(entries)),)
    return _image(render_image(payload, layers), size)


def rollout_bev(
    scene: T4Scene,
    rollouts: Mapping[str, tuple[torch.Tensor, float, torch.Tensor]],
    *,
    view_half_m: float = style.OPEN_LOOP_VIEW_HALF_M,
    title: str = "",
    size: int | None = None,
) -> Image8:
    """The bird's-eye view of one closed-loop tick, on the recorded window `scene` served there.

    Each rollout label maps to the ego's driven poses up to this tick `(K, 4)` in the recording's
    axes, its speed now and its collision points `(N, 2)`.

    The first rollout is drawn as the ego, the others as ghost egos. Each leaves its driven trail
    and a star where it collided, over the recorded ego outlined hollow.
    """
    scene = numpy_render_scene(scene)
    origin = pose_to_world(
        xy_yaw_to_xy_cos_sin(float64(anchor_ego_pose(scene))), float64(scene_center_pose(scene))
    )
    (first, (poses, speed, _)), *others = rollouts.items()
    ego = pose_to_local(poses[-1], origin).tolist()
    # The view is around the simulated ego, but the payload is read around the recorded one.
    reach = view_half_m + max(abs(ego[0]), abs(ego[1]))
    payload = scene_payload(scene, None, title=title, view_half_m=reach)
    payload = replace(
        payload,
        ego=replace(payload.ego, x=ego[0], y=ego[1], cos=ego[2], sin=ego[3], speed=speed),
        recorded_ego=float64([0.0, 0.0, 1.0, 0.0]),
        view_half_m=view_half_m,
    )
    colors = {first: style.EGO} | {
        label: style.SERIES[index % len(style.SERIES)] for index, (label, _) in enumerate(others)
    }
    layers = SIM_LAYERS
    points, names = [], []
    for label, (driven, _, collided) in rollouts.items():
        layers += (TrailLayer(driven, colors[label]).local(origin),)
        if label != first:
            layers += (GhostEgoLayer(driven[-1], label, colors[label]).local(origin),)
        points.append(collided)
        names += [label] * len(collided)
    hits = torch.cat(points)
    if len(hits):
        layers += (
            EventMarkerLayer(
                hits, tuple(f"{name} collision" for name in names), tuple(colors[n] for n in names)
            ).local(origin),
        )
    layers += (LegendLayer((*colors.items(), ("Recorded ego", style.RECORDED_EGO))),)
    return _image(render_image(payload, layers), size)


def prediction_bev(
    ground_truth: Array | None,
    prediction: Array | None,
    *,
    scene: T4Scene,
    history: Array | None = None,
    goal_pose: Array | None = None,
    view_half_m: float = style.OPEN_LOOP_VIEW_HALF_M,
    title: str = "",
) -> Image8:
    """A model prediction against the recorded future, both ego-frame `[T, >=2]` arrays.

    They are drawn over the map, route, signals and boxes of the `scene`, its ego box included. A
    one-row window is enough.

    `history` is the ego's past path and `goal_pose` a legacy `(x, y, cos, sin)` goal, drawn unless absent.

    :raises ValueError: when a trajectory is not finite `[T, >=2]`.
    """
    payload = scene_payload(numpy_render_scene(scene), None, view_half_m=view_half_m)
    if goal_pose is not None:
        goal = (
            None if goal_is_absent(goal_pose) else torch.as_tensor(goal_pose, dtype=torch.float64)
        )
        payload = replace(payload, goal=goal)
    layers = tuple(layer for layer in SIM_LAYERS if not isinstance(layer, HeaderLayer))
    layers += (TitleLayer(_wrapped(title)),)
    if history is not None:
        layers += (
            PathLayer(torch.as_tensor(np.asarray(history)[:, :2]), style.HISTORY, 1.5, "dash"),
        )
    entries = []
    for values, label, color, dash in (
        (ground_truth, "Recorded future", style.RECORDED_EGO, "dash"),
        (prediction, "Model prediction", style.SERIES[0], None),
    ):
        if values is None:
            continue
        xy = np.asarray(values, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy[:, :2]).all():
            raise ValueError(f"{label} must be finite [T, >=2] coordinates")
        stride = max(1, len(xy) // 8)
        origin = np.vstack(([0.0, 0.0], xy[:, :2]))
        layers += (PathLayer(torch.from_numpy(origin), color, 2.5, dash, stride),)
        entries.append((label, color))
    layers += (LegendLayer(tuple(entries)),)
    return _image(render_image(payload, layers))


def _pad(image: Image.Image, width: int, height: int) -> Image.Image:
    """The image at the top left of a black `width` by `height` cell."""
    cell = Image.new("RGB", (width, height))
    cell.paste(image, (0, 0))
    return cell


def front_frame(
    scene: T4Scene,
    predictions: Mapping[str, PlanningOutput | None],
    camera: str,
    *,
    height: int,
    view_half_m: float,
    camera_size: tuple[int, int] | None = None,
    captions: Mapping[str, str] = {},
) -> Image8:
    """One video frame of a window, as an RGB array.

    On the left is the BEV with the LiDAR sweep. Then follows one panel of the `camera` channel
    per model, with the recorded future and that model's plan projected onto the road. A model
    that skipped this window keeps its panel, captioned so. Without models there is one panel of
    the recorded future alone.

    `captions` gives a model's panel caption instead of its label. `camera_size` is the channel's
    stored `(width, height)`, which keeps the panel of a missing frame the size of the decoded
    ones.

    :raises ValueError: when the window carries no decoded camera, or not the named one.
    """
    scene = numpy_render_scene(scene)
    frame = scene.current_frame
    cameras = frame.cameras
    if cameras is None or camera not in cameras:
        raise ValueError(
            f"camera {camera!r} was not decoded for this window; decoded: "
            f"{None if cameras is None else cameras.names}"
        )
    require_current_ego_centered(scene)
    poses = {label: _selected(scene, plan) for label, plan in predictions.items()}
    width = None if all(plan is None for plan in poses.values()) else _ego_width(scene)
    future = camera_future(scene)
    title = f"{scene.scene_metadata.scene_id[:8]}  frame {frame.frame_index:04d}"
    bev = bev_image(
        scene, predictions, view_half_m=view_half_m, title=title, lidar=True, size=height
    )

    def panel(plan: np.ndarray | None, caption: str | None) -> Image8:
        return camera_panel(
            cameras[camera],
            height,
            future=future,
            plan=plan,
            vehicle_width=width,
            caption=caption,
            missing_size=camera_size,
        )

    if not poses:
        panels = [panel(None, None)]
    else:
        panels = [
            panel(plan, f"{label}   (no plan)" if plan is None else captions.get(label, label))
            for label, plan in poses.items()
        ]
    return np.hstack([bev, *panels])
