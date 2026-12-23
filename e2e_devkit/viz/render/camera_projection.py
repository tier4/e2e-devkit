"""Project calibrated T4Scene camera observations into image coordinates."""

from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt
from t4scene.data.array_ops import to_numpy
from t4scene.data.camera import Camera


def project_with_distortion(
    points_camera: npt.NDArray[np.floating],
    intrinsics: npt.NDArray[np.floating],
    distortion: Optional[npt.NDArray[np.floating]] = None,
) -> npt.NDArray[np.float64]:
    """Project camera-frame points to pixels, applying the OpenCV distortion model.

    Coefficients follow OpenCV's order, with 4, 5, 8, 12 or 14 entries:
    ``(k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, tau_x, tau_y]]]])``.

    Distortion is applied to normalised coordinates before the intrinsics.

    :param points_camera: ``[N, 3]`` in camera coordinates.
    :param intrinsics: ``[3, 3]`` matrix.
    :param distortion: coefficients, or ``None``/all-zero for a pure pinhole.
    :return: ``[N, 2]`` pixel coordinates. Rows with ``Z <= 0`` are meaningless and
        must be masked by the caller.
    """
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    depth = np.where(np.abs(points[:, 2]) < 1e-12, 1e-12, points[:, 2])
    x, y = points[:, 0] / depth, points[:, 1] / depth

    if distortion is not None and np.any(np.abs(np.asarray(distortion, np.float64)) > 0):
        coefficients = np.zeros(14, dtype=np.float64)
        given = np.asarray(distortion, dtype=np.float64).reshape(-1)
        coefficients[: given.size] = given
        k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y = coefficients

        r2 = x * x + y * y
        radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
        xy = x * y
        x_d = x * radial + 2 * p1 * xy + p2 * (r2 + 2 * x * x) + s1 * r2 + s2 * r2**2
        y_d = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * xy + s3 * r2 + s4 * r2**2

        if tau_x != 0.0 or tau_y != 0.0:
            cx, sx = np.cos(tau_x), np.sin(tau_x)
            cy, sy = np.cos(tau_y), np.sin(tau_y)
            # OpenCV's sensor tilt uses R_y @ R_x.
            rotation = np.array([[cy, sy * sx, -sy * cx], [0, cx, sx], [sy, -cy * sx, cy * cx]])
            r13, r23, r33 = rotation[0, 2], rotation[1, 2], rotation[2, 2]
            tilt = np.array([[r33, 0, -r13], [0, r33, -r23], [0, 0, 1]]) @ rotation
            tilted = tilt @ np.vstack([x_d, y_d, np.ones_like(x_d)])
            x_d, y_d = tilted[0] / tilted[2], tilted[1] / tilted[2]
        x, y = x_d, y_d

    homogeneous = np.stack([x, y, np.ones_like(x)], axis=-1) @ matrix.T
    return homogeneous[:, :2]


def ego_to_camera(camera: Camera, points: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """
    Transform ego-frame points into this camera's frame.
    :param points: ``[N, 3]`` in ego (base_link) coordinates.
    :return: ``[N, 3]`` in camera coordinates; ``z > 0`` is in front.
    :raises ValueError: when the view carries no calibration.
    """
    if not camera.is_calibrated:
        raise ValueError(f"camera {camera.name!r} has no calibration to project with")
    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rotation = np.asarray(camera.camera2ego_rotation, dtype=np.float64)
    translation = np.asarray(camera.camera2ego_translation, dtype=np.float64).reshape(3)
    # camera2ego is camera -> ego, so the inverse is a transpose and a shift.
    return (values - translation) @ rotation


def project_to_image(
    camera: Camera,
    points: npt.NDArray[np.floating],
    min_depth: float = 0.5,
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """
    Project ego-frame points onto this camera's image plane.
    :param points: ``[N, 3]`` in ego (base_link) coordinates.
    :param min_depth: points closer than this are dropped, since a point at
        or behind the pinhole projects to a meaningless pixel rather than to
        no pixel.
    :return: ``([N, 2]`` pixel coordinates, ``[N]`` validity mask``)``.  The
        pixel array is full length with invalid rows left unspecified, so a
        caller can index it with the mask without re-aligning.
    """
    camera_points = ego_to_camera(camera, points)
    depth = camera_points[:, 2]
    valid = depth > float(min_depth)

    pixels = np.zeros((camera_points.shape[0], 2), dtype=np.float64)
    if valid.any():
        pixels[valid] = project_with_distortion(
            camera_points[valid],
            np.asarray(camera.intrinsics, dtype=np.float64),
            to_numpy(camera.distortion, detach=True, copy_arrays=False),
        )
        valid &= np.isfinite(pixels).all(axis=1)
        pixels[~valid] = 0.0
    return pixels, valid
