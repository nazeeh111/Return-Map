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
    supplemental: np.ndarray | None = None

    def compare(self, obs):
        truth = obs.depth > 0
        common = self.measured & truth
        pixels = int(np.count_nonzero(common))
        result = {
            "coverage": pixels / max(1, int(np.count_nonzero(truth))),
            "pixels": pixels,
            "psnr_db": None,
            "depth_rmse_m": None,
        }
        if pixels:
            # Accumulate squared errors on the mask without gathering image-sized copies.
            mask = common.view(np.uint8)
            mse = cv2.norm(self.rgb, obs.rgb, cv2.NORM_L2SQR, mask) / (3 * pixels)
            depth = cv2.norm(self.depth, obs.depth, cv2.NORM_L2SQR, mask) / pixels
            result.update(
                psnr_db=float(10 * np.log10(255**2 / max(mse, 1e-6))),
                depth_rmse_m=float(np.sqrt(depth)),
            )
        return result


def _filter_bands(values, sigma, width, height, rows=48):
    """Accumulate Gaussian footprints in strips with a full kernel halo.

    Scratch holds at most one strip and its halo, even when a page covers
    the whole camera. Each output pixel receives the same three bins once.
    """
    flat = values.reshape(-1, 6)
    scale = sigma.ravel()
    output = np.zeros((height, width, 6), np.float32)
    scratch = None
    applied = False
    for low, high, spread in ((0, 1.6, 1.2), (1.6, 3.2, 2.35), (3.2, np.inf, 4.2)):
        selected = np.flatnonzero((scale > low) & (scale <= high))
        if not len(selected):
            continue
        radius = int(np.ceil(2 * spread))
        side = 2 * radius + 1
        if not applied:
            # The first nonempty layer can go straight into the output.
            output.reshape(-1, 6)[selected] = flat[selected]
            cv2.GaussianBlur(
                output, (side, side), spread, dst=output, borderType=cv2.BORDER_CONSTANT
            )
            output *= spread * spread
            applied = True
            continue
        if scratch is None:
            scratch = np.empty((min(height, rows + 18), width, 6), dtype=np.float32)
        for start in range(0, height, rows):
            end = min(height, start + rows)
            top, bottom = max(0, start - radius), min(height, end + radius)
            # The selected centre indices are sorted in row-major order.
            first, last = selected.searchsorted((top * width, bottom * width))
            if first == last:
                continue
            ids = selected[first:last]
            layer = scratch[: bottom - top]
            layer.fill(0)
            layer.reshape(-1, 6)[ids - top * width] = flat[ids]
            cv2.GaussianBlur(layer, (side, side), spread, dst=layer, borderType=cv2.BORDER_CONSTANT)
            core = layer[start - top : end - top]
            core *= spread * spread
            output[start:end] += core
    return output


def render(camera, camera_pose, pages):
    """Render a stream of (page pose, splats) in finite Gaussian footprints.

    Keep the nearest surface per pixel. Bin projected sigma before Gaussian filtering.
    Uncovered pixels carry an explicit mask and zero range.
    """
    return _render_rows(camera, camera_pose, pages, 0, camera.height)


def _render_rows(camera, camera_pose, pages, top, bottom):
    """Project against the original camera, then crop in integer pixel coordinates."""
    w, h = camera.width, bottom - top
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
        if top or bottom != camera.height:
            keep = (y >= top) & (y < bottom)
            x, y, idx = x[keep], y[keep] - top, idx[keep]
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
    del zbuf
    accum = _filter_bands(values, sigma, w, h)
    del values, sigma
    alpha = accum[:, :, 5]
    mask = alpha > 0.012
    np.maximum(alpha, 0.012, out=alpha)
    accum[:, :, :5] /= alpha[:, :, None]
    accum[~mask] = 0.0
    colors = accum[:, :, :3]
    np.rint(colors, out=colors)
    np.clip(colors, 0, 255, out=colors)
    return Render(
        colors.astype(np.uint8),
        accum[:, :, 3].copy(),
        mask,
        np.where(mask, accum[:, :, 4], 1.0).astype(np.float32),
    )


def _windows(camera):
    step = min(80, max(8, camera.height // 3))
    for start in range(0, camera.height, step):
        end = min(camera.height, start + step)
        # The widest Gaussian has radius nine. Include its entire halo.
        top, bottom = max(0, start - 9), min(camera.height, end + 9)
        core = slice(start - top, end - top)
        yield top, bottom, core, slice(start, end)


def render_page(camera, pose, points):
    """Render one verified payload with one output and a small Gaussian working strip."""
    shape = (camera.height, camera.width)
    result = Render(
        np.empty((*shape, 3), np.uint8),
        np.empty(shape, np.float32),
        np.empty(shape, bool),
        np.empty(shape, np.float32),
    )
    for top, bottom, core, region in _windows(camera):
        part = _render_rows(camera, pose, ((np.eye(4), points),), top, bottom)
        result.rgb[region] = part.rgb[core]
        result.depth[region] = part.depth[core]
        result.measured[region] = part.measured[core]
        result.uncertainty[region] = part.uncertainty[core]
        del part
    return result


def extend(camera, pose, image, world, points):
    """Fill gaps using one adjacent page without touching existing support.

    Validate against the matched page alone. Stage colors and ranges in
    blank cells until the whole-page depth check passes. The measured
    mask stays unchanged until a candidate has been verified.
    """
    if image.supplemental is None:
        image.supplemental = np.zeros_like(image.measured)
    base_size = np.count_nonzero(image.measured) - np.count_nonzero(image.supplemental)
    common = consistent = 0
    for top, bottom, core, region in _windows(camera):
        part = _render_rows(camera, pose, ((world, points),), top, bottom)
        overlap = image.measured[region] & ~image.supplemental[region] & part.measured[core]
        ref = image.depth[region][overlap]
        error = np.abs(ref - part.depth[core][overlap])
        common += len(ref)
        consistent += int(
            np.count_nonzero(error < 0.06 + ref * (0.16 if camera.baseline else 0.06))
        )
        fill = ~image.measured[region] & part.measured[core]
        image.depth[region][fill] = part.depth[core][fill]
        image.rgb[region][fill] = part.rgb[core][fill]
        image.uncertainty[region][fill] = np.maximum(0.5, part.uncertainty[core][fill])
        del part
    overlap = common / max(1, base_size)
    agreement = consistent / max(1, common)
    added = ~image.measured & (image.depth > 0)
    pixels = 0
    if common >= 32 and overlap >= 0.15 and agreement >= 0.70:
        image.measured[added] = True
        image.supplemental[added] = True
        pixels = int(np.count_nonzero(added))
    else:
        image.depth[added] = 0
        image.uncertainty[added] = 1
        image.rgb[added] = 0
    return {"overlap": overlap, "agreement": agreement, "pixels": pixels}
