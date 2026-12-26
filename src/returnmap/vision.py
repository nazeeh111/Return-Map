"""Causal RGB-D / stereo front end. Only pixel observations cross this boundary."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import angle, inverse, project, transform
from .model import ANCHOR, Camera, Config, Frame

GRID = (32, 24)
SIGNATURE = (16, 12)
PROBE = np.dtype([("z", "<f4"), ("grey", "u1")])


@dataclass
class Observation:
    camera: Camera
    rgb: np.ndarray
    grey: np.ndarray
    depth: np.ndarray
    uv: np.ndarray
    features: np.ndarray
    responses: np.ndarray
    signature: np.ndarray
    probe: np.ndarray

    @property
    def nbytes(self):
        return sum(x.nbytes for x in vars(self).values() if isinstance(x, np.ndarray))


@dataclass
class Estimate:
    # Current camera in the reference camera's coordinate system.
    pose: np.ndarray
    inliers: int
    tried: int
    median_px: float
    conflict: float = 0.0
    overlap: float = 0.0
    support: float = 0.0
    occluded: float = 0.0
    missing: float = 0.0
    projected: bool = False
    background: bool = False

    @property
    def score(self):
        return (
            self.inliers * (1 - self.conflict) * (0.5 + self.support) / (1 + self.median_px * 0.25)
        )


def grey(rgb):
    return rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def stereo_depth(left, right, camera):
    """Positive disparity on a rectified pair, in the working camera's pixel units."""
    n = max(16, min(96, (camera.width // 48) * 16))
    match = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=n,
        blockSize=5,
        P1=8 * 25,
        P2=32 * 25,
        uniquenessRatio=9,
        speckleWindowSize=50,
        speckleRange=2,
        disp12MaxDiff=1,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )
    d = match.compute(left, right).astype(np.float32) / 16
    return np.divide(camera.fx * camera.baseline, d, out=np.zeros_like(d), where=d >= 1.0)


def _stereo_landmarks(left, right, uv, z, camera):
    """Correct sparse disparities only where a subpixel patch agrees with stereo."""
    # Preserve the separate dense evidence used by the probe and renderer.
    k = camera.fx * camera.baseline
    start = k / z
    target = uv.copy()
    target[:, 0] -= start
    measured, ok, err = cv2.calcOpticalFlowPyrLK(
        left,
        right,
        uv,
        target,
        winSize=(11, 11),
        maxLevel=0,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.01),
    )
    if measured is None:
        return z
    d = uv[:, 0] - measured[:, 0]
    good = (
        (ok.ravel() == 1)
        & (err.ravel() < 16)
        & (np.abs(measured[:, 1] - uv[:, 1]) < 0.5)
        & (np.abs(d - start) < 1)
        & (d >= 1)
        & (measured[:, 0] >= 0)
    )
    out = z.copy()
    out[good] = k / d[good]
    return out


def observe(frame: Frame, cfg: Config):
    frame.validate(cfg.input_pixels)
    cam = frame.camera
    factor = min(cfg.width / cam.width, cfg.height / cam.height, 1.0)
    size = round(cam.width * factor), round(cam.height * factor)
    camera = cam.resized(*size)
    color = cv2.resize(frame.rgb, size, interpolation=cv2.INTER_AREA)
    mono = grey(color)
    if frame.right is not None:
        right = cv2.resize(grey(frame.right), size, interpolation=cv2.INTER_AREA)
        depth = stereo_depth(mono, right, camera)
    else:
        depth = cv2.resize(frame.depth, size, interpolation=cv2.INTER_NEAREST_EXACT)
    good = np.isfinite(depth) & (depth > cfg.near) & (depth < cfg.far)
    depth[~good] = 0
    if color.ndim == 2:
        color = cv2.cvtColor(color, cv2.COLOR_GRAY2RGB)
    extractor = cv2.ORB_create(
        nfeatures=cfg.features, fastThreshold=9, edgeThreshold=16, patchSize=31, nlevels=6
    )
    keys, desc = extractor.detectAndCompute(mono, good.astype(np.uint8) * 255)
    uv = np.array([p.pt for p in keys], np.float32).reshape((-1, 2))
    response = np.array([p.response for p in keys], np.float32)
    x, y = np.rint(uv).astype(int).T
    valid = depth[y, x] > 0
    feat = np.empty(valid.sum(), ANCHOR)
    if len(feat):
        feat["desc"] = desc[valid]
        ranges = depth[y[valid], x[valid]]
        if cfg.stereo_flow and frame.right is not None:
            good_z = _stereo_landmarks(mono, right, uv[valid], ranges, camera)
            ranges = np.where((good_z > cfg.near) & (good_z < cfg.far), good_z, ranges)
        feat["xyz"] = camera.unproject(uv[valid], ranges)
    tiny = cv2.resize(mono, SIGNATURE, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    tiny -= tiny.mean()
    tiny /= max(1.0, np.linalg.norm(tiny))
    probe = np.empty(GRID[::-1], PROBE)
    probe["z"] = cv2.resize(depth, GRID, interpolation=cv2.INTER_NEAREST_EXACT)
    probe["grey"] = cv2.resize(mono, GRID, interpolation=cv2.INTER_AREA)
    return Observation(camera, color, mono, depth, uv[valid], feat, response[valid], tiny, probe)


def choose_anchors(obs, cfg, rivals=()):
    """Use equal slots per policy. Penalize descriptors repeated in earlier rival views."""
    feat = obs.features
    if len(feat) <= cfg.anchors:
        return feat.copy()
    order = np.argsort(-obs.responses, kind="stable")
    if cfg.policy == "paging":
        return feat[order[: cfg.anchors]]
    quality = np.empty(len(order), np.float32)
    quality[order] = np.linspace(1, 0, len(order))
    if cfg.policy == "distinct":
        distances = np.full(len(feat), 100.0, np.float32)
        for other in rivals:
            if len(other):
                matches = cv2.BFMatcher(cv2.NORM_HAMMING).match(feat["desc"], other["desc"])
                for m in matches:
                    distances[m.queryIdx] = min(distances[m.queryIdx], m.distance)
        quality += 1.5 * np.clip((distances - 20.0) / 55.0, 0.0, 1.0)
    # Round-robin selection across a 6 x 4 grid keeps support away from one small logo.
    cells = (obs.uv * [6 / obs.camera.width, 4 / obs.camera.height]).astype(int)
    buckets = cells[:, 0] + 6 * cells[:, 1]
    rank = np.empty(len(feat), int)
    counts = [0] * 24
    for i in np.argsort(-quality, kind="stable"):
        rank[i] = counts[buckets[i]]
        counts[buckets[i]] += 1
    return feat[np.lexsort((-quality, rank))[: cfg.anchors]]


def _robust_stereo(xyz, uv, camera, r, t):
    """At most four reweighted updates on the initial temporal PnP inliers."""
    # Use one Cauchy weight per track, in the pixel units of optical flow.
    # The Jacobian returned by OpenCV has rvec, tvec in its first 6 columns.
    x = np.ascontiguousarray(xyz, dtype=np.float64)
    obs = np.asarray(uv, dtype=np.float64)
    param = np.r_[r.ravel(), t.ravel()]
    best = param
    cost = float("inf")
    for i in range(5):
        pixels, jacobian = cv2.projectPoints(x, param[:3], param[3:], camera.K, None)
        delta = obs - pixels.reshape(-1, 2)
        squared = np.sum(delta * delta, axis=1) / (0.7**2)
        trial = float(np.log1p(squared).sum())
        if not trial < cost:
            break
        best, cost = param, trial
        if i == 4:
            break
        weights = np.repeat(1 / (1 + squared), 2)
        jacobian = jacobian[:, :6]
        jt = jacobian.T * weights
        try:
            step = np.linalg.solve(jt @ jacobian + np.eye(6) * 1e-6, jt @ delta.ravel())
        except np.linalg.LinAlgError:
            break
        if (
            not np.isfinite(step).all()
            or np.linalg.norm(step[:3]) > 0.05
            or np.linalg.norm(step[3:]) > 0.5
        ):
            break
        param = param + step
    return best[:3].reshape(3, 1), best[3:].reshape(3, 1)


def solve(xyz, uv, camera, minimum, *, robust=False):
    if len(uv) < minimum:
        return None
    xyz = np.ascontiguousarray(xyz, np.float32)
    uv = np.ascontiguousarray(uv, np.float32)
    try:
        ok, r, t, ids = cv2.solvePnPRansac(
            xyz,
            uv,
            camera.K,
            None,
            iterationsCount=120,
            reprojectionError=3.0,
            confidence=0.998,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or ids is None or len(ids) < max(minimum, len(uv) * 0.32):
            return None
        index = ids.ravel()
        r, t = cv2.solvePnPRefineLM(xyz[index], uv[index], camera.K, None, r, t)
        if robust:
            r, t = _robust_stereo(xyz[index], uv[index], camera, r, t)
        tcw = np.eye(4)
        tcw[:3, :3] = cv2.Rodrigues(r)[0]
        tcw[:3, 3] = t.ravel()
    except cv2.error:
        return None
    if not np.isfinite(tcw).all():
        return None
    pred, visible = project(camera, transform(tcw, xyz[index]))
    errors = np.linalg.norm(pred - uv[index], axis=1)
    keep = visible & (errors <= 3.0)
    if keep.sum() < minimum:
        return None
    extent = np.ptp(uv[index][keep], axis=0)
    if np.any(extent < np.array([camera.width, camera.height]) * 0.12):
        return None
    return Estimate(inverse(tcw), int(keep.sum()), len(uv), float(np.median(errors[keep])))


def track(previous, current, cfg):
    """Sparse optical flow with a forward/backward check and robust metric PnP."""
    if previous.camera != current.camera or len(previous.features) < cfg.min_inliers:
        return None
    uv, xyz = previous.uv, previous.features["xyz"]
    # Span the detector's pyramid for odometry. Keep all extracted features for recognition.
    count = max(384, cfg.min_inliers)
    if len(uv) > count:
        subset = np.linspace(0, len(uv) - 1, count, dtype=int)
        uv, xyz = uv[subset], xyz[subset]
    opts = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
    }
    nxt, ok, err = cv2.calcOpticalFlowPyrLK(previous.grey, current.grey, uv, None, **opts)
    if nxt is None:
        return None
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(current.grey, previous.grey, nxt, None, **opts)
    if back is None:
        return None
    keep = (
        (ok.ravel() == 1)
        & (ok2.ravel() == 1)
        & (err.ravel() < 32)
        & (np.linalg.norm(back - uv, axis=1) < 1.5)
    )
    # Estimate on the far half when the current image has enough support.
    if cfg.background_flow and not current.camera.baseline and keep.sum() >= 2 * cfg.min_inliers:
        distant = keep & (xyz[:, 2] >= np.median(xyz[keep, 2]))
        fit = solve(xyz[distant], nxt[distant], current.camera, cfg.min_inliers)
        if fit is not None and angle(fit.pose) < 0.8:
            fit.background = True
            return fit
    estimate = solve(
        xyz[keep],
        nxt[keep],
        current.camera,
        cfg.min_inliers,
        robust=cfg.stereo_flow and current.camera.baseline > 0,
    )
    if estimate and angle(estimate.pose) < 0.8:
        return estimate
    return None


def compare(ref, ref_camera, obs, estimate):
    """Challenge the fitted pose with depth samples independent of the sparse solver."""
    z = ref["z"].ravel()
    y, x = np.nonzero(ref["z"] > 0)
    if not len(x):
        return
    uv = (np.column_stack([x, y]) + 0.5) * [
        ref_camera.width / GRID[0],
        ref_camera.height / GRID[1],
    ] - 0.5
    xyz = ref_camera.unproject(uv, z[z > 0])
    now = transform(inverse(estimate.pose), xyz)
    uv, inside = project(obs.camera, now)
    if not inside.any():
        return
    i, j = np.rint(uv[inside]).astype(int).T
    seen = obs.depth[j, i]
    expected = now[inside, 2]
    visible = seen > 0
    estimate.overlap = float(visible.sum() / len(x))
    if visible.any():
        dz = np.abs(seen[visible] - expected[visible])
        tol = 0.06 + expected[visible] * (0.16 if obs.camera.baseline else 0.06)
        estimate.conflict = float(np.mean(dz > tol))
        # A closer surface can hide the reference. A longer ray would have to
        # pass through it, which directly contradicts the projected geometry.
        delta = seen[visible] - expected[visible]
        estimate.occluded = float(np.mean(delta < -tol))
        estimate.missing = float(np.mean(delta > tol))
        # Blur only at probe resolution to reduce dependence on subpixel offsets.
        low = obs.probe["grey"]
        col = np.clip((i * GRID[0] / obs.camera.width).astype(int), 0, GRID[0] - 1)
        row = np.clip((j * GRID[1] / obs.camera.height).astype(int), 0, GRID[1] - 1)
        dgrey = np.abs(low[row, col].astype(float) - ref["grey"][y, x][inside])
        estimate.support = float(np.mean((dgrey[visible] < 38) & (dz <= tol)))


def _expand(seed, mutual, anchors, obs, minimum):
    """Use the seed for correspondence search only. The full quota still applies."""
    pairs = [(m.queryIdx, m.trainIdx) for m, _ in mutual if m.distance <= 80]
    if len(pairs) < minimum:
        return None
    i, j = np.array(pairs).T
    xyz = transform(inverse(seed.pose), anchors["xyz"][i])
    uv, inside = project(obs.camera, xyz)
    error = np.linalg.norm(uv - obs.uv[j], axis=1)
    dz = np.abs(xyz[:, 2] - obs.features["xyz"][j, 2])
    depth_tol = 0.06 + xyz[:, 2] * (0.16 if obs.camera.baseline else 0.06)
    keep = inside & (error < 4.0) & (dz < depth_tol)
    return solve(anchors["xyz"][i[keep]], obs.uv[j[keep]], obs.camera, minimum)


def _projected_fit(seed, anchors, obs, minimum):
    """Recover locally distinctive matches when the global ratio test is too strict.

    Only used for a small anchor quota after a valid seed. Test one projected
    landmark at a time, without allocating an anchors-by-features mask.
    """
    xyz = transform(inverse(seed.pose), anchors["xyz"])
    uv, inside = project(obs.camera, xyz)
    if inside.sum() < minimum:
        return None
    tolerance = 0.06 + xyz[:, 2] * (0.16 if obs.camera.baseline else 0.06)
    candidates = []
    for i in np.flatnonzero(inside):
        error = obs.uv - uv[i]
        close = np.flatnonzero(
            (error[:, 0] ** 2 + error[:, 1] ** 2 < 4.5**2)
            & (np.abs(obs.features["xyz"][:, 2] - xyz[i, 2]) < tolerance[i])
        )
        if len(close):
            distance, index = min(
                (cv2.norm(anchors["desc"][i], obs.features["desc"][j], cv2.NORM_HAMMING), j)
                for j in close
            )
            if distance <= 72:
                candidates.append((distance, i, index))
    # One vote per landmark and one per observation. Refit the full model,
    # including image extent and inlier count, before testing the depth grid.
    pairs = {}
    for _, i, j in sorted(candidates):
        pairs.setdefault(j, i)
    if len(pairs) < minimum:
        return None
    fit = solve(anchors["xyz"][list(pairs.values())], obs.uv[list(pairs)], obs.camera, minimum)
    if fit is not None:
        fit.projected = True
    return fit


def match(anchors, ref_camera, probe, obs, cfg, *, guided=False):
    """Mutual descriptor matching, a ratio test, then independent geometry verification."""
    if min(len(anchors), len(obs.features)) < cfg.min_inliers:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    a, b = anchors["desc"], obs.features["desc"]
    pairs = bf.knnMatch(a, b, k=2)
    reverse = {m.queryIdx: m.trainIdx for m in bf.match(b, a)}
    mutual = [(m, n) for m, n in pairs if reverse.get(m.trainIdx) == m.queryIdx]
    good = [
        (m.queryIdx, m.trainIdx)
        for m, n in mutual
        if m.distance < 0.8 * n.distance and m.distance <= 68
    ]
    minimum = max(8, cfg.min_inliers // 2) if guided else cfg.min_inliers
    if len(good) < minimum:
        return None
    i, j = np.array(good).T
    estimate = solve(anchors["xyz"][i], obs.uv[j], obs.camera, minimum)
    if guided and estimate is not None:
        seed = estimate
        estimate = _expand(seed, mutual, anchors, obs, cfg.min_inliers)
        if estimate is None and cfg.anchors <= 64:
            estimate = _projected_fit(seed, anchors, obs, cfg.min_inliers)
    if estimate is not None:
        compare(probe, ref_camera, obs, estimate)
    return estimate
