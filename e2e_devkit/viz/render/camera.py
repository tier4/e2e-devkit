"""Camera panels: a stored camera image with the plan, the recorded future and the 3D boxes projected into it.

The frames are the ones the data loader decodes, so a panel shows the pixels the model saw. A
point goes from ego to camera as `p_cam = (p_ego - camera2ego_translation) @ camera2ego_rotation`
(`viz.render.camera_projection`). The boxes drawn are the camera's own time-corrected set when it
carries one: the camera channels of a frame are captured after the LiDAR sweep, so at urban speed
a LiDAR-time box lands up to about a metre off its object in the image.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from t4scene.data.camera import Camera
from t4scene.data.objects import Objects

from e2e_devkit.data.annotations import annotations_to_boxes, to_t4_boxes
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import box_corners_3d
from e2e_devkit.viz.render import style
from e2e_devkit.viz.render.camera_projection import project_to_image
from e2e_devkit.viz.render.canvas import SUPERSAMPLE, font, rgb, text
from e2e_devkit.viz.render.scene import OBJECT_CLASS

Array = NDArray[np.float64]
WHITE = (255, 255, 255)
RIBBON_ALPHA = 0.45
#: Edges of a 3D box over the corner order of `geometry.boxes.box_corners_3d`.
BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
CLASS_COLORS = {
    style.VEHICLE_CLASS: style.VEHICLES[0],
    style.PEDESTRIAN_CLASS: style.PEDESTRIAN,
    style.BICYCLE_CLASS: style.BICYCLE,
}


def temporal_colors(count: int) -> list[tuple[int, int, int]]:
    """A green, yellow, red gradient over `count` steps: now to the horizon."""
    colors = []
    for t in np.linspace(0.0, 1.0, count):
        colors.append(
            (int(255 * t * 2), 255, 0) if t < 0.5 else (255, int(255 * (1 - (t - 0.5) * 2)), 0)
        )
    return colors


def box_corners_t4(position: Array, dimensions: Array, heading: float) -> Array:
    """The eight corners `(8, 3)` of a T4 box row: centre XYZ, `[width, length, height]` and yaw in radians."""
    x, y, z = float64(position)
    width, length, height = float64(dimensions)
    turn = yaw_to_cos_sin(float64(heading))
    pose = torch.stack((x, y, turn[0], turn[1]))
    return box_corners_3d(pose, z, length, width, height).numpy()


def ground_points(poses: Array) -> Array:
    """Trajectory poses `(T, >=2)` as points `(T, 3)` on the road surface."""
    xy = np.asarray(poses, dtype=np.float64)[:, :2]
    return np.column_stack([xy, np.zeros(len(xy))])


def poses_in_view(camera: Camera, poses: Array, scale: float, shape: tuple[int, ...]) -> int:
    """How many of a trajectory's poses land inside a panel of `shape`.

    The panel is drawn at `scale` panel pixels per source pixel. A camera mounted high and well
    forward of the ego origin sees none of the first seconds of a slow plan.
    """
    pixels, valid = project_to_image(camera, ground_points(poses))
    pixels = pixels * scale
    inside = (
        valid
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < shape[1])
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < shape[0])
    )
    return int(inside.sum())


def _label(
    draw: ImageDraw.ImageDraw, xy: tuple[float, float], value: str, size: int, anchor: str
) -> None:
    """White text on a dark edge, readable over any image."""
    face = font(size)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        text(draw, (xy[0] + dx, xy[1] + dy), value, face, (0, 0, 0, 255), anchor)
    text(draw, xy, value, face, (*WHITE, 255), anchor)


def camera_panel(
    camera: Camera,
    height: int,
    *,
    future: Array | None = None,
    plan: Array | None = None,
    annotations: Objects | None = None,
    ego_pose: Array | None = None,
    vehicle_width: float | None = None,
    caption: str | None = None,
    missing_size: tuple[int, int] | None = None,
) -> NDArray[np.uint8]:
    """One camera panel `(height, W, 3)` of the image with overlays.

    The overlays are the 3D boxes of `annotations`, the recorded `future` as a white line with
    dots, the `plan` as a vehicle-wide ribbon in a green to red gradient over time, and a bottom
    `caption`. The camera's own time-corrected boxes replace `annotations` when it has them.
    `annotations` are in the Scene's axes with `ego_pose` the body pose in them, or already in
    the body axes when `ego_pose` is None. Trajectories are ego-frame poses `(T, >=2)`; the
    ribbon needs the headings.

    A missing frame is a panel of the channel's stored `missing_size` `(width, height)`, so every
    panel of one video has the size of the decoded ones. Without a size it is 16:9.
    """
    s = SUPERSAMPLE
    if camera.image is None:
        width = (
            round(missing_size[0] * height / missing_size[1]) if missing_size else height * 16 // 9
        )
        base = Image.new("RGB", (width, height))
        scale = 1.0
    else:
        source_height, source_width = camera.image.shape[:2]
        scale = height / source_height
        base = Image.fromarray(np.asarray(camera.image)).resize(
            (round(source_width * scale), height)
        )
    width = base.width
    overlay = Image.new("RGBA", (width * s, height * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    notes = []
    if camera.image is None:
        notes.append("no image")
    elif not camera.is_calibrated:
        notes.append("calibration unavailable")
    else:

        def pixel(points: Array) -> Array:
            return points * (scale * s)

        boxes = annotations if camera.annotations is None else camera.annotations
        _boxes(draw, camera, boxes, ego_pose, pixel, (width * s, height * s), s)
        if future is not None:
            _future(draw, camera, future, pixel, s)
        if plan is not None:
            if vehicle_width is None:
                raise ValueError("drawing a plan needs the ego width")
            _ribbon(draw, camera, plan, pixel, vehicle_width)
        shown = plan if plan is not None else future
        if shown is not None and not poses_in_view(camera, shown, scale, (height, width)):
            # This rig's view does not contain the plan; unsaid, the panel reads as a model that planned nothing.
            notes.append("plan outside this view")
    for index, note in enumerate(notes):
        _label(draw, (14 * s, (24 + 28 * index) * s), note, 16 * s, "lm")
    if caption:
        _label(draw, (14 * s, (height - 18) * s), caption, 18 * s, "lm")
    shaded = overlay.reduce(s)
    return np.asarray(Image.alpha_composite(base.convert("RGBA"), shaded).convert("RGB"))


def _boxes(
    draw: ImageDraw.ImageDraw,
    camera: Camera,
    annotations: Objects | None,
    ego_pose: Array | None,
    pixel: Callable[[Array], Array],
    size: tuple[int, int],
    s: int,
) -> None:
    """Wireframes of the boxes whose every corner is in front of the pinhole and which meet the image.

    A box straddling the image plane projects to stray lines across the frame, so it is skipped,
    not clipped.
    """
    if annotations is None:
        return
    boxes = annotations_to_boxes(annotations)
    if boxes.positions is None or boxes.dimensions is None or boxes.headings is None:
        return
    rows = to_t4_boxes(boxes, ego_pose, dtype=np.float64)
    positions, dimensions, headings = rows[:, :3], rows[:, 3:6], rows[:, 6]
    labels = [0] * len(positions) if boxes.labels is None else np.ma.filled(boxes.labels, 0)
    for position, extent, heading, label in zip(
        positions, dimensions, headings, labels, strict=True
    ):
        if not (np.isfinite(position).all() and np.isfinite(extent).all() and np.isfinite(heading)):
            continue
        if np.any(extent <= 0):
            continue
        pixels, valid = project_to_image(camera, box_corners_t4(position, extent, heading))
        pixels = pixel(pixels)
        if not valid.all() or (pixels.max(0) < 0).any() or (pixels.min(0) > size).any():
            continue
        color = (*rgb(CLASS_COLORS[OBJECT_CLASS.get(int(label), style.VEHICLE_CLASS)]), 255)
        for start, end in BOX_EDGES:
            draw.line([tuple(pixels[start]), tuple(pixels[end])], fill=color, width=round(1.4 * s))


def _future(
    draw: ImageDraw.ImageDraw,
    camera: Camera,
    poses: Array,
    pixel: Callable[[Array], Array],
    s: int,
) -> None:
    """The recorded future from the ego origin as a white line with a dot on each pose.

    A segment with an end behind the camera is not drawn.
    """
    xy = np.vstack([[0.0, 0.0], np.asarray(poses, dtype=np.float64)[:, :2]])
    pixels, valid = project_to_image(camera, ground_points(xy))
    pixels = pixel(pixels)
    for a in range(len(pixels) - 1):
        if valid[a] and valid[a + 1]:
            draw.line([tuple(pixels[a]), tuple(pixels[a + 1])], fill=(*WHITE, 255), width=2 * s)
    for (x, y), visible in zip(pixels.tolist(), valid, strict=True):
        if visible:
            draw.ellipse([x - 2 * s, y - 2 * s, x + 2 * s, y + 2 * s], fill=(*WHITE, 255))


def _ribbon(
    draw: ImageDraw.ImageDraw,
    camera: Camera,
    poses: Array,
    pixel: Callable[[Array], Array],
    vehicle_width: float,
) -> None:
    """A plan as a vehicle-wide ribbon on the road, its quads coloured by time, translucent over the image."""
    poses = np.asarray(poses, dtype=np.float64)
    xy = np.vstack([[0.0, 0.0], poses[:, :2]])
    yaw = np.concatenate([[0.0], poses[:, 2]])
    heading = yaw_to_cos_sin(float64(yaw)).numpy()
    normal = np.column_stack([-heading[:, 1], heading[:, 0]]) * (vehicle_width / 2)
    left, left_ok = project_to_image(camera, ground_points(xy + normal))
    right, right_ok = project_to_image(camera, ground_points(xy - normal))
    left, right = pixel(left), pixel(right)
    ok = left_ok & right_ok
    colors = temporal_colors(len(xy))
    fill = round(255 * RIBBON_ALPHA)
    for a in range(len(xy) - 1):
        if ok[a] and ok[a + 1]:
            quad = [tuple(p) for p in (left[a], left[a + 1], right[a + 1], right[a])]
            draw.polygon(quad, fill=(*colors[a + 1], fill))
