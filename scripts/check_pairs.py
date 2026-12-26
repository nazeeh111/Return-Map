"""Offline audit of two KITTI 09 returns and two adjacent controls.

Cross-check seeding poses against raw-resolution SIFT tracks. This diagnostic
cannot relabel a trajectory or produce a replacement reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from align_returns import catalog
from score import pose_error, reference

from returnmap import Store
from returnmap.geometry import inverse, project, transform
from returnmap.recording import kitti


def features(image):
    if image.ndim != 2:
        raise ValueError("use the rectified grey pairs")
    points, descriptors = cv2.SIFT_create(nfeatures=2400).detectAndCompute(image, None)
    return np.array([key.pt for key in points]), descriptors


def links(a, b):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(b, a)}
    return {
        m.queryIdx: m.trainIdx
        for m, n in matcher.knnMatch(a, b, k=2)
        if m.distance < 0.75 * n.distance and reverse[m.trainIdx] == m.queryIdx
    }


def correspondences(pair, later):
    camera = pair.camera
    uv, left = features(pair.rgb)
    stereo, right = features(pair.right)
    targets, other = features(later.rgb)
    side, forward = links(left, right), links(left, other)
    ids = sorted(side.keys() & forward.keys())
    x = uv[ids]
    y = stereo[[side[i] for i in ids]]
    goal = targets[[forward[i] for i in ids]]
    disparity = x[:, 0] - y[:, 0]
    good = (abs(x[:, 1] - y[:, 1]) < 1.0) & (disparity > camera.fx * camera.baseline / 70)
    xyz = camera.unproject(x[good], camera.fx * camera.baseline / disparity[good])
    if len(xyz) < 8:
        raise ValueError("insufficient independent stereo correspondences")
    return xyz, goal[good]


def errors(camera, points, pixels, local):
    uv, inside = project(camera, transform(inverse(local), points))
    residual = np.linalg.norm(uv - pixels, axis=1)
    return {
        "correspondences": len(residual),
        "in_image": int(inside.sum()),
        "within_5px": int((inside & (residual <= 5)).sum()),
        "median_pixel_error": float(np.median(residual)),
    }


def check(root, poses_file, directory):
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )["kitti"]
    if hashlib.sha256(poses_file.read_bytes()).hexdigest() != expected["reference_sha256"]:
        raise ValueError("unrecognized pose reference")
    saved = json.loads((directory / "scores.json").read_text())
    if saved["route"] != "kitti" or saved["identity"]["input_sha256"] != expected["input_sha256"]:
        raise ValueError("use the primary KITTI retention result")
    with Store(directory / "common.rmap", readonly=True) as store:
        created, _, stop = catalog(store)
    rows = json.loads((directory / "balanced.json").read_text())
    predictions = [r for r in rows if r["input"] >= stop and r["page"] and not r["source"]]
    poses = reference("kitti", poses_file, [])
    results = []
    for row in predictions:
        start, end = created[row["page"]], row["input"]
        origin = next(islice(kitti(root), start, None)).decode()
        example = {"page": row["page"], "origin": start, "input": end}
        for index in (start + 1, end):
            sample = next(islice(kitti(root), index, None)).decode()
            xyz, pixels = correspondences(origin, sample)
            truth = inverse(poses[start]) @ poses[index]
            control = errors(origin.camera, xyz, pixels, truth)
            if index == end:
                t, a = pose_error(row["local"], truth)
                example.update(
                    reference=control,
                    accepted=errors(origin.camera, xyz, pixels, np.asarray(row["local"])),
                    translation_error_m=t,
                    rotation_error_deg=a,
                )
            else:
                example["adjacent_reference"] = control
        results.append(example)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("retention", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    data = check(args.source, args.reference, args.retention)
    with args.output.open("x") as out:
        out.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(data, allow_nan=False))
