"""Direct alignment after independent global verification, on one already selected page.

Minimize intensity and range residuals at a subset of stored Gaussian centres.
The update is local in SE(3). There are no per-page optimizer buffers or persistent fields.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import angle, inverse


def _gather(channel, uv):
    return (
        cv2.remap(channel, uv.reshape(1, -1, 2), None, cv2.INTER_LINEAR).ravel().astype(np.float32)
    )


def _gradient(channel, uv):
    step = np.array([1.0, 0.0], np.float32)
    dx = (_gather(channel, uv + step) - _gather(channel, uv - step)) * 0.5
    dy = (_gather(channel, uv + step[::-1]) - _gather(channel, uv - step[::-1])) * 0.5
    return dx, dy


def _range_terms(obs, uv, z):
    measured = _gather(obs.depth, uv)
    dx, dy = _gradient(obs.depth, uv)
    # Avoid differentiating through occlusion boundaries and missing measurements.
    diff = measured - z
    stable = (
        (np.abs(dx) < measured * 0.04) & (np.abs(dy) < measured * 0.04) & (np.abs(diff) < 0.057 * z)
    )
    weight = (75 if obs.camera.baseline else 480) / np.maximum(z, 0.5)
    return diff, weight, stable, dx, dy


def _update(obs, uv, jac, residual, xyz, rotation, ranges):
    # J = image gradient times projection Jacobian. Estimate a six-parameter
    # increment using robust weights and damped normal equations.
    dx, dy = _gradient(obs.grey, uv)
    j = jac[:, 0] * dx[:, None] + jac[:, 1] * dy[:, None]
    weights = np.minimum(1, 10 / (0.001 + np.abs(residual)))
    weights *= np.minimum(1, 22 / (0.1 + np.hypot(dx, dy)))
    if (weights > 0.15).sum() < 80:
        return None
    jt = (j * weights[:, None]).T
    normal = jt @ j
    rhs = -jt @ residual
    diff, scale, stable, dzdx, dzdy = ranges
    if stable.sum() >= 80:
        # The measured depth changes with the projected pixel. Expected camera
        # depth also changes with rotation and translation along the z axis.
        dr = cv2.Rodrigues(rotation)[1][:, 6:9]
        depth_j = jac[stable, 0] * dzdx[stable, None] + jac[stable, 1] * dzdy[stable, None]
        depth_j[:, :3] -= xyz[stable] @ dr.T
        depth_j[:, 5] -= 1
        depth_j *= scale[stable, None]
        v = diff[stable] * scale[stable]
        depth_jt = (depth_j * np.minimum(1, 6 / (0.0001 + np.abs(v)))[:, None]).T
        normal += depth_jt @ depth_j
        rhs -= depth_jt @ v
    diag = normal.diagonal()
    if np.min(diag) < 1e-4:
        return None
    return np.linalg.solve(normal + np.diag(diag * 0.00025), rhs)


def align(obs, pose, data, cfg):
    """Return the best bounded proposal, or the verified seed if there is no improvement."""
    limit = min(1024, cfg.plan["optimization"] // 1440)
    if len(data) < 96 or limit < 96:
        return pose
    # A constant stride can repeatedly hit the same columns of a gridded surface.
    # Stratify across the full page and vary the within-bin position deterministically.
    if len(data) > limit:
        i = np.arange(limit)
        phase = np.remainder(i * 0.6180339887498949, 1.0)
        sample = data[((i + phase) * (len(data) / limit)).astype(int)]
    else:
        sample = data
    active = sample[sample["observations"] > sample["conflicts"]]
    if len(active) < 80:
        return pose
    xyz = active["xyz"].astype(np.float64)
    shade = active["rgb"].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    cam = obs.camera
    tcw = inverse(pose)
    rotation = cv2.Rodrigues(tcw[:3, :3])[0].ravel()
    translation = tcw[:3, 3].copy()
    best, minimum = pose, np.inf
    for iteration in range(5):
        uv, jac = cv2.projectPoints(xyz, rotation, translation, cam.K, None)
        uv = uv[:, 0].astype(np.float32)
        matrix = cv2.Rodrigues(rotation)[0]
        z = xyz @ matrix[2] + translation[2]
        ids = np.flatnonzero(
            (z > 0.2)
            & (uv[:, 0] > 2)
            & (uv[:, 0] < cam.width - 3)
            & (uv[:, 1] > 2)
            & (uv[:, 1] < cam.height - 3)
        )
        col, row = np.rint(uv[ids]).astype(int).T
        measured = obs.depth[row, col]
        dz = np.abs(measured - z[ids])
        ids = ids[(measured > 0) & (dz < 0.054 + z[ids] * (0.14 if cam.baseline else 0.047))]
        if len(ids) < 80:
            break
        xy = uv[ids]
        residual = _gather(obs.grey, xy) - shade[ids]
        residual -= np.median(residual)
        ranges = _range_terms(obs, xy, z[ids])
        diff, scale, stable = ranges[:3]
        loss = np.mean(np.minimum(np.abs(residual), 30))
        if stable.sum() >= 80:
            loss += 0.45 * np.mean(np.minimum(np.abs(diff[stable] * scale[stable]), 25))
        current = np.eye(4)
        current[:3, :3], current[:3, 3] = matrix, translation
        proposal = inverse(current)
        delta = tcw @ proposal
        if angle(delta) > 0.045 or np.linalg.norm(delta[:3, 3]) > (0.5 if cam.baseline else 0.065):
            break
        if loss < minimum - 0.02:
            minimum = loss
            if iteration:
                best = proposal
        elif loss > minimum + 0.07:
            break
        if iteration >= 4:
            break
        projection = jac.reshape(len(uv), 2, -1)[ids, :, :6]
        del jac
        try:
            step = _update(obs, xy, projection, residual, xyz[ids], rotation, ranges)
        except np.linalg.LinAlgError:
            break
        if step is None or not np.isfinite(step).all():
            break
        rotation += step[:3]
        translation += step[3:]
    return best
