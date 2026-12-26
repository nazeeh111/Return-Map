"""T_world_camera uses right, down, forward axes, column vectors and metres."""

import cv2
import numpy as np


def transform(pose, xyz):
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def inverse(pose):
    out = np.eye(4)
    out[:3, :3] = pose[:3, :3].T
    out[:3, 3] = -out[:3, :3] @ pose[:3, 3]
    return out


def rigid(pose):
    p = np.asarray(pose, dtype="<f8")
    if (
        p.shape != (4, 4)
        or not np.isfinite(p).all()
        or not np.allclose(p[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-5)
        or abs(np.linalg.det(p[:3, :3]) - 1) > 1e-5
    ):
        raise ValueError("expected a finite rigid 4x4 pose")
    return p


def angle(pose):
    return float(np.arccos(np.clip((np.trace(pose[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)))


def fraction(delta, w):
    """Interpolate a rigid world correction with shortest-arc SO(3) and linear translation."""
    out = np.eye(4)
    out[:3, :3] = cv2.Rodrigues(cv2.Rodrigues(delta[:3, :3])[0] * w)[0]
    out[:3, 3] = delta[:3, 3] * w
    return out


def project(camera, points):
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = points[:, :2] * [camera.fx, camera.fy] / points[:, 2:] + [camera.cx, camera.cy]
    valid = (
        (points[:, 2] > 0.01)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width - 0.5)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height - 0.5)
    )
    return uv, valid
