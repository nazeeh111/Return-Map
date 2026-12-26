"""Streaming readers for local, calibrated recordings. No reference pose input."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .model import Camera, Frame


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"recording path escapes its root: {name}")
    return path


def png_size(path):
    # Refuse oversized inputs before invoking the image decoder.
    with path.open("rb") as src:
        header = src.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"expected PNG: {path}")
    return struct.unpack(">II", header[16:])


def jpeg_size(path):
    """Read only the marker headers up to the first baseline or progressive frame."""
    with path.open("rb") as src:
        if src.read(2) != b"\xff\xd8":
            raise ValueError(f"expected JPEG: {path}")
        while src.tell() < 1 << 20:
            if src.read(1) != b"\xff":
                break
            marker = src.read(1)
            while marker == b"\xff" and src.tell() < 1 << 20:
                marker = src.read(1)
            if not marker or marker[0] in (0xD9, 0xDA):
                break
            if marker[0] in (0x01, *range(0xD0, 0xD8)):
                continue
            size = int.from_bytes(src.read(2), "big")
            if size < 2:
                break
            if marker[0] in (0xC0, 0xC1, 0xC2):
                header = src.read(6)
                if (
                    len(header) != 6
                    or header[0] != 8
                    or header[5] not in (1, 3)
                    or size != 8 + 3 * header[5]
                ):
                    break
                height, width = struct.unpack(">HH", header[1:5])
                return width, height
            src.seek(size - 2, 1)
    raise ValueError(f"invalid or unsupported JPEG header: {path}")


@dataclass(frozen=True)
class Sample:
    time: float
    camera: Camera
    image: Path
    other: Path
    depth_scale: float | None = None

    def decode(self, pixel_limit=1_310_720):
        cam = self.camera
        if cam.width * cam.height > pixel_limit:
            raise ValueError("input exceeds configured pixel limit")
        for path in (self.image, self.other):
            color_input = path == self.image or self.depth_scale is None
            jpeg = color_input and path.suffix.lower() in (".jpg", ".jpeg")
            if (jpeg_size(path) if jpeg else png_size(path)) != (cam.width, cam.height):
                raise ValueError(f"mismatched camera and sensor dimensions: {path}")

        def color(path):
            im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if im is None or im.dtype != np.uint8 or (im.ndim != 2 and im.shape[2] != 3):
                raise ValueError(f"expected 8-bit RGB or greyscale: {path}")
            return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

        rgb = color(self.image)
        if self.depth_scale is None:
            frame = Frame(self.time, cam, rgb, right=color(self.other))
        else:
            if not 0 < self.depth_scale < math.inf:
                raise ValueError("invalid depth scale")
            raw = cv2.imread(str(self.other), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
                raise ValueError(f"expected 16-bit depth: {self.other}")
            frame = Frame(
                self.time, cam, rgb, depth=raw.astype(np.float32) / float(self.depth_scale)
            )
        frame.validate(pixel_limit)
        return frame


def manifest(path):
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream, "{}"))
        if header.get("format") != "return-map/1":
            raise ValueError("expected return-map/1 recording")
        camera = Camera(**header["camera"])
        for line in stream:
            row = json.loads(line)
            if ("depth" in row) == ("right" in row):
                raise ValueError("each sample needs exactly one depth or right PNG")
            other = "right" if "right" in row else "depth"
            scale = float(header["depth_scale"]) if other == "depth" else None
            yield Sample(
                float(row["time"]),
                camera,
                inside(path.parent, row["rgb"]),
                inside(path.parent, row[other]),
                scale,
            )


def _registered_sequence(root, directory, suffix, first):
    # Use the camera convention for these two VGA recordings. A manifest can
    # supply a different calibration or recorded timestamps for other cameras.
    camera = Camera(640, 480, 525.0, 525.0, 319.5, 239.5)
    i = first
    while True:
        color = root / directory / f"{i:06}{suffix}"
        depth = root / "depth" / f"{i:06}.png"
        a, b = color.is_file(), depth.is_file()
        if a != b:
            raise ValueError(f"incomplete color/depth pair at {i}")
        if not a:
            if i == first:
                raise FileNotFoundError(color)
            for parent, ext in ((color.parent, suffix), (depth.parent, ".png")):
                if any(p.stem.isdigit() and int(p.stem) > i for p in parent.glob("*" + ext)):
                    raise ValueError(f"gap in recording at {i}")
            return
        yield Sample((i - first) / 30, camera, color, depth, 1000.0)
        i += 1


def lounge(root):
    return _registered_sequence(root, "color", ".png", 1)


def bedroom(root):
    return _registered_sequence(root, "image", ".jpg", 0)


def kitti(root):
    projections = {}
    with (root / "calib.txt").open() as calib:
        for line in calib:
            if line.startswith(("P0:", "P1:")):
                projections[line[:2]] = np.array(line.split()[1:], float).reshape(3, 4)
    p, q = projections["P0"], projections["P1"]
    if not np.allclose(p[:, :3], q[:, :3]) or not np.allclose(p[1:, 3], q[1:, 3]):
        raise ValueError("expected rectified P0/P1 with identical intrinsics")
    extent = png_size(root / "image_0" / "000000.png")
    cam = Camera(*extent, p[0, 0], p[1, 1], p[0, 2], p[1, 2], (p[0, 3] - q[0, 3]) / p[0, 0])
    with (root / "times.txt").open() as timestamps:
        for i, line in enumerate(timestamps):
            name = f"{i:06}.png"
            yield Sample(float(line), cam, root / "image_0" / name, root / "image_1" / name)


def karlsruhe(root):
    """Rectified Karlsruhe drive using the cropped P1_roi and P2_roi matrices."""
    calibration = root.with_name(root.name + "_calib.txt")
    projections = {}
    with calibration.open() as calib:
        for line in calib:
            if line.startswith(("P1_roi:", "P2_roi:")):
                projections[line[:2]] = np.array(line.split()[1:], float).reshape(3, 4)
    p, q = projections["P1"], projections["P2"]
    if not np.allclose(p[:, :3], q[:, :3]):
        raise ValueError("expected identical rectified intrinsics")
    extent = png_size(root / "I1_000000.png")
    camera = Camera(*extent, p[0, 0], p[1, 1], p[0, 2], p[1, 2], (p[0, 3] - q[0, 3]) / p[0, 0])
    for i in range(1000000):
        a, b = root / f"I1_{i:06}.png", root / f"I2_{i:06}.png"
        if not a.exists() and not b.exists():
            if any(int(p.stem[3:]) > i for p in root.glob("I[12]_*.png") if p.stem[3:].isdigit()):
                raise ValueError(f"gap in recording at {i}")
            return
        if not a.is_file() or not b.is_file():
            raise ValueError(f"incomplete pair at {i}")
        # Nominal 10 Hz. Keep all navigation data, including insdata.txt, out of the mapper.
        yield Sample(i / 10, camera, a, b)


def tum(root, camera=None, tolerance=0.02):
    """Chronological, one-to-one association. Publish only after both readings exist."""
    camera = camera or Camera(640, 480, 525.0, 525.0, 319.5, 239.5)

    def entries(path):
        with path.open() as stream:
            previous = -math.inf
            for line in stream:
                if line.strip() and not line.lstrip().startswith("#"):
                    t, name = line.strip().split(maxsplit=1)
                    t = float(t)
                    if not previous < t < math.inf:
                        raise ValueError("unsorted or invalid timestamp")
                    previous = t
                    yield t, inside(root, name)

    colors, depths = entries(root / "rgb.txt"), entries(root / "depth.txt")
    a, b = next(colors, None), next(depths, None)
    while a and b:
        if abs(a[0] - b[0]) <= tolerance:
            yield Sample(max(a[0], b[0]), camera, a[1], b[1], 5000.0)
            a, b = next(colors, None), next(depths, None)
        elif a[0] < b[0]:
            a = next(colors, None)
        else:
            b = next(depths, None)


def samples(source):
    path = Path(source)
    if path.is_file():
        reader = manifest(path)
    elif (path / "calib.txt").is_file():
        reader = kitti(path)
    elif (path / "I1_000000.png").is_file():
        reader = karlsruhe(path)
    elif (path / "rgb.txt").is_file():
        reader = tum(path)
    elif (path / "image").is_dir() and (path / "depth").is_dir():
        reader = bedroom(path)
    elif (path / "color").is_dir():
        reader = lounge(path)
    else:
        raise ValueError("expected JSONL, TUM, Lounge, Bedroom, Karlsruhe or KITTI recording")
    previous = -math.inf
    for item in reader:
        if not previous < item.time < math.inf:
            raise ValueError("nonmonotonic recording timestamps")
        previous = item.time
        yield item
    if previous == -math.inf:
        raise ValueError("empty recording")


def frames(source, pixel_limit=1_310_720):
    for sample in samples(source):
        yield sample.decode(pixel_limit)
