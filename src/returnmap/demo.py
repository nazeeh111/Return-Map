"""An original procedural station concourse, for repeatable failure and recovery checks."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .geometry import angle
from .mapper import Mapper, locate
from .model import Camera, Config, Frame
from .store import Store

CAMERA = Camera(320, 240, 249.0, 249.0, 159.5, 119.5)
DEMO_CONFIG = Config(
    width=320,
    height=240,
    input_pixels=320 * 240,
    pages=2,
    interval=4,
    search_every=4,
    splats=6400,
    anchors=144,
    features=820,
    memory_mib=32,
)


@lru_cache(maxsize=4)
def _tile(seed):
    rng = np.random.default_rng(seed)
    image = np.zeros((420, 660, 3), np.uint8)
    image[:] = [207, 208, 193]
    for x in range(0, 660, 44):
        cv2.line(image, (x, 0), (x, 419), (151, 160, 155), 2)
    for y in range(0, 420, 28):
        cv2.line(image, (0, y), (659, y), (157, 167, 164), 1)
    image[330:] = [32, 79, 90]
    image[327:334] = [250, 167, 56]
    image[:52] = [49, 74, 84]
    for x in (18, 465):
        cv2.rectangle(image, (x, 100), (x + 173, 278), (33, 56, 66), -1)
        cv2.rectangle(image, (x + 6, 107), (x + 167, 272), (240, 223, 179), -1)
        for _ in range(36):
            a, b = rng.integers([x + 15, 116], [x + 155, 256])
            c = [(24, 65, 77), (180, 77, 51), (26, 117, 109)][rng.integers(3)]
            cv2.rectangle(
                image, (a, b), (a + int(rng.integers(3, 16)), b + int(rng.integers(3, 15))), c, -1
            )
    cv2.rectangle(image, (210, 85), (450, 174), (26, 61, 66), -1)
    cv2.putText(
        image, "EXIT  4", (218, 149), cv2.FONT_HERSHEY_DUPLEX, 1.65, (251, 219, 140), 3, cv2.LINE_AA
    )
    noise = rng.normal(0, 9, (*image.shape[:2], 1))
    return (image + noise).clip(0, 255).astype(np.uint8)


def station(x=0.0, time=0.0, *, wrong=False, seed=21, stereo=False):
    """Translate a calibrated camera along a tiled wall with foreground kiosks and floor."""
    cam = CAMERA
    u, v = np.meshgrid(
        np.arange(cam.width, dtype=np.float32), np.arange(cam.height, dtype=np.float32)
    )
    rx, ry = (u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy
    depth = np.full(u.shape, 4.5, np.float32)
    X, Y = x + rx * depth, ry * depth
    wall = _tile(seed)
    rgb = wall[
        np.clip(((Y + 2.1) * 100).astype(int), 0, 419), ((X + 3.3) * 100).astype(int) % 660
    ].copy()
    floor = Y > 1.26
    distance = 1.26 / np.maximum(ry, 0.001)
    plane_x = x + rx * distance
    fc = np.where((np.floor(plane_x * 2) + np.floor(distance * 2)) % 2, 121, 151)
    rgb[floor] = np.stack([fc - 15, fc, fc - 5], axis=2)[floor]
    depth[floor] = distance[floor]
    rgb[(np.abs(distance - 3.1) < 0.07) & floor] = [242, 164, 53]
    for center, height, width, z, paint in [
        (-1.48, 1.93, 0.42, 3.25, [36, 116, 119]),
        (0.1, 1.45, 0.62, 3.45, [185, 74, 39]),
        (1.68, 2.59, 0.27, 3.64, [43, 88, 91]),
        (3.12, 2.18, 0.69, 3.74, [193, 103, 48]),
        (4.47, 1.75, 0.53, 3.28, [51, 105, 128]),
        (6.45, 1.42, 0.65, 3.46, [41, 122, 126]),
    ]:
        xx, yy = x + rx * z - center, ry * z + height - 1.26
        mask = (np.abs(xx) < width / 2) & (yy >= 0) & (yy < height) & (depth > z)
        depth[mask] = z
        rgb[mask] = paint
        rgb[mask & (yy < 0.07)] = [247, 194, 98]
        rgb[mask & (np.abs(xx) < width * 0.37) & (yy > 0.18) & (yy < 0.45)] = [24, 42, 57]
        for j in range(4):
            rgb[mask & (np.abs(xx) < width * 0.25) & (np.abs(yy - 0.55 - j * 0.08) < 0.012)] = [
                232,
                211,
                165,
            ]
        rgb[mask & (yy > height - 0.1)] = [39, 56, 58]
    if wrong:
        # A similarly decorated concourse with a recessed wall. The texture is deliberately
        # almost identical, so appearance-only retrieval ought to propose this decoy.
        alcove = (u > 50) & (u < 258) & (v > 38) & (v < 151)
        depth[alcove] += 1.15
        rgb[alcove] = (rgb[alcove].astype(float) * 0.95).astype(np.uint8)
        rgb[46:61, 132:172] = [50, 123, 117]
    if stereo:
        baseline = 0.105
        # For the stereo decoy, a 1.6x larger replica projects an almost identical
        # left image but has a smaller disparity at the same physical baseline.
        displacement = baseline / (1.6 if wrong else 1.0)
        right = station(x + displacement, time, wrong=wrong, seed=seed).rgb
        return Frame(time, replace(cam, baseline=baseline), rgb, right=right)
    # Missing return from a reflective panel is never replaced with background depth.
    depth[(u < 36) & (v < 72)] = 0
    return Frame(time, cam, rgb, depth=depth)


def journey(seed=21, stereo=False):
    for i in range(46):
        yield station(i * 0.12, i / 10, seed=seed, stereo=stereo)


def probes(seed=21, stereo=False):
    blank = station(5.4, 4.7, seed=seed, stereo=stereo)
    if stereo:
        yield replace(blank, rgb=np.zeros_like(blank.rgb), right=np.zeros_like(blank.right))
    else:
        yield replace(blank, depth=np.zeros_like(blank.depth))
    yield station(0.018, 4.8, wrong=True, seed=seed, stereo=stereo)
    yield station(0.037, 4.9, seed=seed, stereo=stereo)


def record(destination, *, stereo=False, seed=21, challenge=False):
    from itertools import chain

    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = directory / "journey.jsonl"
    with manifest.open("x") as out:
        data = journey(seed, stereo)
        if challenge:
            data = chain(data, probes(seed, stereo))
        for i, frame in enumerate(data):
            if i == 0:
                print(
                    json.dumps(
                        {
                            "format": "return-map/1",
                            "camera": asdict(frame.camera),
                            "depth_scale": 1000.0,
                        }
                    ),
                    file=out,
                )
            row = {"time": frame.time, "rgb": f"rgb-{i:04}.png"}
            other = "right" if stereo else "depth"
            row[other] = f"{other}-{i:04}.png"
            images = (
                frame.rgb[:, :, ::-1],
                frame.right[:, :, ::-1]
                if stereo
                else np.rint(frame.depth * 1000).astype(np.uint16),
            )
            for key, im in zip(("rgb", other), images):
                if not cv2.imwrite(str(directory / row[key]), im):
                    raise OSError("could not encode demo frames")
            print(json.dumps(row), file=out)
    return manifest


def demo(path, *, policy="balanced", seed=21, stereo=False):
    """Simulate travel, eviction, sensor dropout, decoy and a slightly displaced revisit."""
    if Path(path).exists():
        raise FileExistsError(path)
    cfg = replace(DEMO_CONFIG, policy=policy)
    with Mapper(path, cfg) as mapper:
        for i, frame in enumerate(journey(seed, stereo)):
            report = mapper.process(frame, evaluate=i % 6 == 0)
            if i == 0:
                mapper.store.annotate(report["page"], [0.10, 0.37, 3.45], "Ticket kiosk")
        cold = 1 not in mapper.cache and mapper.evictions > 0
        lost, wrong, revisit = (
            mapper.process(test, evaluate=True) for test in probes(seed, stereo)
        )
        evictions = mapper.evictions
    restart = locate(path, station(0.055, 0.0, seed=seed, stereo=stereo))
    with Store(path, readonly=True) as store:
        check = store.check()

    def close_to(result, x):
        if result["pose"] is None:
            return False
        pose = np.array(result["pose"])
        return np.linalg.norm(pose[:3, 3] - [x, 0.0, 0.0]) < 0.12 and angle(pose) < 0.1

    passed = (
        cold
        and lost["status"] == "lost"
        and wrong["pose"] is None
        and revisit["status"] == "relocalized"
        and revisit["cold"]
        and revisit["page"] == restart["page"] == 1
        and close_to(revisit, 0.037)
        and close_to(restart, 0.055)
    )
    return {
        "passed": bool(passed),
        "sensor": "stereo" if stereo else "rgbd",
        "integrity": check,
        "evictions": evictions,
        "origin_evicted": cold,
        "dropout": lost["status"],
        "decoy": wrong["reason"],
        "return": revisit,
        "restart": restart,
    }
