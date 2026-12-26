"""Metric isotropic Gaussian samples with a bounded, depth-tested CPU renderer."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import inverse, project, transform
from .model import SPLAT


def _initial_color(obs, y, x, filtered):
    """Prefilter RGB only inside a patch of measured, depth-compatible samples."""
    color = obs.rgb[y, x]
    if filtered and len(color):
        kernel = np.ones((3, 3), np.uint8)
        near = cv2.erode(obs.depth, kernel)[y, x]
        far = cv2.dilate(obs.depth, kernel)[y, x]
        tolerance = 0.04 + near * (0.14 if obs.camera.baseline else 0.05)
        interior = (near > 0) & (far - near < tolerance)
        low = cv2.GaussianBlur(obs.rgb, (3, 3), 0.9, borderType=cv2.BORDER_REPLICATE)
        color[interior] = low[y[interior], x[interior]]
    return color


def build(obs, cfg, coarse_only=False):
    if cfg.policy == "sparse":
        return np.empty(0, SPLAT), np.empty(0, SPLAT)
    depth = obs.depth
    h, w = depth.shape
    quota = cfg.splats
    if coarse_only:
        quota //= 4
    step = int(np.ceil(np.sqrt(w * h / quota)))
    # One measurement per sampled pixel. Invalid range leaves a hole.
    y, x = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    z = depth[y, x]
    keep = z > 0
    if keep.sum() > quota:
        # The rounded grid can exceed the exact cap on non-square sensors.
        ids = np.flatnonzero(keep)
        keep.flat[ids[np.linspace(0, len(ids) - 1, len(ids) - quota, dtype=int)]] = False
    y, x, z = y[keep], x[keep], z[keep]
    points = np.zeros(len(z), SPLAT)
    points["xyz"] = obs.camera.unproject(np.column_stack((x, y)), z)
    points["rgb"] = _initial_color(obs, y, x, cfg.filter_color and not coarse_only)
    points["sigma"] = step * 0.52 * z / obs.camera.fx
    points["alpha"] = 230
    points["observations"] = 1
    if cfg.policy == "prune" and len(points):
        # Discard the least textured half permanently, independent of revisit likelihood.
        grad = np.abs(cv2.Laplacian(obs.grey, cv2.CV_32F))
        keep = np.sort(np.argsort(-grad[y, x], kind="stable")[: len(points) // 2])
        points = points[keep]
    if cfg.policy == "compact":
        # Quantize local coordinates rather than distant world coordinates.
        points = points.astype(cfg.splat_dtype)
    return (np.empty(0, cfg.splat_dtype), points) if coarse_only else (points, reduce_level(points))


def reduce_level(points):
    """Spatial bins in image order. Alternate phases to avoid sampling only one column."""
    ids = np.arange(len(points) // 4)
    coarse = points[4 * ids + ((ids * 37 + ids // 7) % 4)]
    coarse["sigma"] *= 1.75
    return coarse


def fuse(points, obs, local):
    """One capped running color/position update per supporting ray. Retain contrary evidence."""
    if not len(points):
        return points, 0
    projected = transform(inverse(local), points["xyz"])
    uv, mask = project(obs.camera, projected)
    ids = np.flatnonzero(mask)
    x, y = np.rint(uv[ids]).astype(int).T
    seen = obs.depth[y, x]
    expected = projected[ids, 2]
    diff = abs(seen - expected)
    tolerance = 0.04 + expected * (0.1 if obs.camera.baseline else 0.035)
    good = (seen > 0) & (diff < tolerance)
    bad = (seen > 0) & (diff > 2 * tolerance)
    out = points.copy()
    conflicts = ids[bad]
    out["conflicts"][conflicts] = np.minimum(points["conflicts"][conflicts].astype(int) + 1, 255)
    supported = ids[good]
    weight = 1 / (np.minimum(15, points["observations"][supported]).astype(np.float32) + 1)
    new = obs.rgb[y[good], x[good]].astype(np.float32)
    old = points["rgb"][supported]
    out["rgb"][supported] = np.rint(old + (new - old) * weight[:, None])
    rays = projected[supported] * (seen[good] / expected[good])[:, None]
    target = transform(local, rays)
    prev = points["xyz"][supported]
    out["xyz"][supported] = prev + (target - prev) * (0.25 * weight[:, None])
    out["observations"][supported] = np.minimum(
        points["observations"][supported].astype(int) + 1, 255
    )
    return out, len(conflicts)


@dataclass
class Render:
    rgb: np.ndarray
    depth: np.ndarray
    measured: np.ndarray
    uncertainty: np.ndarray

    def compare(self, obs):
        truth = obs.depth > 0
        common = self.measured & truth
        coverage = float(common.sum() / max(1, truth.sum()))
        result = {
            "coverage": coverage,
            "pixels": int(common.sum()),
            "psnr_db": None,
            "depth_rmse_m": None,
        }
        if common.any():
            error = self.rgb[common].astype(np.float32) - obs.rgb[common]
            mse = float(np.mean(error**2))
            result.update(
                psnr_db=float(10 * np.log10(255**2 / max(mse, 1e-6))),
                depth_rmse_m=float(np.sqrt(np.mean((self.depth[common] - obs.depth[common]) ** 2))),
            )
        return result


def render(camera, camera_pose, pages):
    """Render a stream of (page pose, splats) in finite Gaussian footprints.

    Keep the nearest surface per pixel. Bin projected sigma before Gaussian filtering.
    Uncovered pixels carry an explicit mask and zero range.
    """
    w, h = camera.width, camera.height
    size = w * h
    zbuf = np.full(size, np.inf, np.float32)
    sigma = np.zeros(size, np.float32)
    values = np.zeros((size, 6), np.float32)
    view = inverse(camera_pose)
    for world, points in pages:
        if not len(points):
            continue
        xyz = transform(view @ world, points["xyz"])
        uv, valid = project(camera, xyz)
        idx = np.flatnonzero(valid)
        x, y = np.rint(uv[idx]).astype(int).T
        pixels = y * w + x
        z = xyz[idx, 2].astype(np.float32)
        np.minimum.at(zbuf, pixels, z)
        nearest = z == zbuf[pixels]
        loc = pixels[nearest]
        hits = points[idx[nearest]]
        sigma[loc] = hits["sigma"] * camera.fx / z[nearest]
        values[loc, :3] = hits["rgb"]
        values[loc, 3] = z[nearest]
        values[loc, 4] = (hits["conflicts"].astype(float) + 1) / (
            hits["observations"].astype(float) + hits["conflicts"] + 1
        )
        values[loc, 5] = hits["alpha"] / 255.0
    values[:, :5] *= values[:, 5:]
    accum = np.zeros((h, w, 6), np.float32)
    for low, high, s in [(0, 1.6, 1.2), (1.6, 3.2, 2.35), (3.2, np.inf, 4.2)]:
        select = (sigma > low) & (sigma <= high)
        if not select.any():
            continue
        layer = np.zeros_like(values)
        layer[select] = values[select]
        k = 2 * int(np.ceil(2 * s)) + 1
        filtered = cv2.GaussianBlur(
            layer.reshape(h, w, 6), (k, k), s, borderType=cv2.BORDER_CONSTANT
        )
        filtered *= s * s
        accum += filtered
        del layer, filtered
    alpha = accum[:, :, 5]
    mask = alpha > 0.012
    accum[:, :, :5] /= np.maximum(alpha[:, :, None], 0.012)
    accum[~mask] = 0.0
    return Render(
        np.rint(accum[:, :, :3]).clip(0, 255).astype(np.uint8),
        accum[:, :, 3].copy(),
        mask,
        np.where(mask, accum[:, :, 4], 1.0).astype(np.float32),
    )
