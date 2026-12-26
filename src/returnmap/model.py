"""Public input types, resource limits, and the coordinate convention."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

MIB = 1 << 20
# Fixed little-endian on-disk layouts. No deserialization of executable objects.
ANCHOR = np.dtype([("xyz", "<f4", 3), ("desc", "u1", 32)])


def _splat_layout(precision):
    return np.dtype(
        [
            ("xyz", precision, 3),
            ("rgb", "u1", 3),
            ("alpha", "u1"),
            ("sigma", precision),
            ("observations", "u1"),
            ("conflicts", "u1"),
        ]
    )


SPLAT = _splat_layout("<f4")
COMPACT_SPLAT = _splat_layout("<f2")
POLICIES = ("balanced", "distinct", "paging", "prune", "compact", "sparse", "refined", "guided")


@dataclass(frozen=True)
class Camera:
    """Rectified pinhole intrinsics in pixels. Positive baseline in metres for stereo."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float = 0.0

    def __post_init__(self):
        if any(type(x) is not int or x < 48 for x in (self.width, self.height)):
            raise ValueError("camera dimensions must be integers of at least 48")
        if not all(map(math.isfinite, (self.fx, self.fy, self.cx, self.cy, self.baseline))):
            raise ValueError("nonfinite calibration")
        if min(self.fx, self.fy) <= 0 or self.baseline < 0:
            raise ValueError("invalid focal length or baseline")
        if not (0 <= self.cx < self.width and 0 <= self.cy < self.height):
            raise ValueError("principal point outside the image")

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def resized(self, width, height):
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
        )

    def unproject(self, pixels, z):
        rays = (pixels - [self.cx, self.cy]) / [self.fx, self.fy]
        return np.column_stack((rays * z[:, None], z)).astype(np.float32)


@dataclass(frozen=True)
class Frame:
    """One timestamp in seconds, RGB8 or grey8, and aligned float32 metres OR right image."""

    time: float
    camera: Camera
    rgb: np.ndarray
    depth: np.ndarray | None = None
    right: np.ndarray | None = None

    def validate(self, pixel_limit):
        if not math.isfinite(self.time):
            raise ValueError("timestamp must be finite")
        shape = self.camera.height, self.camera.width
        if math.prod(shape) > pixel_limit:
            raise ValueError("input exceeds configured pixel limit")
        if (self.depth is None) == (self.right is None):
            raise ValueError("supply either registered depth or rectified right image")
        for image in [self.rgb] + ([] if self.right is None else [self.right]):
            if image.dtype != np.uint8 or image.shape not in (shape, shape + (3,)):
                raise ValueError("expected grey8 or RGB8 at calibrated resolution")
        if self.depth is not None and (self.depth.dtype != np.float32 or self.depth.shape != shape):
            raise ValueError("expected registered float32 depth in metres")
        if self.right is not None and self.camera.baseline <= 0:
            raise ValueError("stereo requires a positive baseline")

    @property
    def nbytes(self):
        """Bytes of the two sensor arrays, excluding Python objects."""
        other = self.depth if self.depth is not None else self.right
        return self.rgb.nbytes + other.nbytes

    def copy(self):
        return replace(
            self,
            rgb=self.rgb.copy(),
            depth=None if self.depth is None else self.depth.copy(),
            right=None if self.right is None else self.right.copy(),
        )


@dataclass(frozen=True)
class Config:
    policy: str = "balanced"
    memory_mib: int = 96
    disk_mib: int = 1024
    input_pixels: int = 1_310_720
    width: int = 480
    height: int = 360
    queue: int = 2
    pages: int = 3
    features: int = 1000
    anchors: int = 240
    splats: int = 8192
    interval: int = 12
    search_every: int = 6
    candidates: int = 6
    min_inliers: int = 14
    near: float = 0.15
    far: float = 70.0
    latency_ms: float = 100.0
    filter_color: bool = False
    background_flow: bool = False
    stereo_flow: bool = False

    def __post_init__(self):
        if type(self.stereo_flow) is not bool:
            raise ValueError("stereo_flow must be boolean")
        if type(self.background_flow) is not bool:
            raise ValueError("background_flow must be boolean")
        if type(self.filter_color) is not bool:
            raise ValueError("filter_color must be boolean")
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy}")
        for key in (
            "memory_mib",
            "disk_mib",
            "input_pixels",
            "width",
            "height",
            "queue",
            "pages",
            "features",
            "anchors",
            "splats",
            "interval",
            "search_every",
            "candidates",
            "min_inliers",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"invalid {key}")
        if not 8 <= self.min_inliers <= self.anchors <= self.features <= 8192:
            raise ValueError("require 8 <= min_inliers <= anchors <= features <= 8192")
        if min(self.width, self.height) < 96 or self.splats < 64 or self.splats > 262144:
            raise ValueError("invalid working resolution or splat quota")
        if not (0 < self.near < self.far <= 1e4 and 0 < self.latency_ms < math.inf):
            raise ValueError("invalid depth range or latency target")
        if self.disk_mib < 2 or self.candidates > 64 or self.pages > 1024:
            raise ValueError("invalid disk limit, candidate count or page count")
        if self.plan["total"] > self.memory_mib * MIB:
            raise ValueError(f"working reservations need {math.ceil(self.plan['total'] / MIB)} MiB")

    @property
    def splat_dtype(self):
        return COMPACT_SPLAT if self.policy == "compact" else SPLAT

    @classmethod
    def fit(cls, *, memory_mib=96, **settings):
        """Reduce working resolution to fit reservations without changing submitted frames."""
        desired = cls(memory_mib=max(2**30, memory_mib), **settings)
        plan = desired.plan
        if plan["total"] <= memory_mib * MIB:
            return replace(desired, memory_mib=memory_mib)
        # Binary search the largest admissible integer dimensions at this aspect ratio.
        lo, hi = 1, desired.width
        result = None
        while lo <= hi:
            w = (lo + hi) // 2
            h = round(w * desired.height / desired.width)
            if min(w, h) < 96:
                lo = w + 1
                continue
            trial = replace(desired, width=w, height=h)
            if trial.plan["total"] <= memory_mib * MIB:
                result = trial
                lo = w + 1
            else:
                hi = w - 1
        if result is None:
            raise ValueError("cannot fit input, queue and minimum working set in memory budget")
        return replace(result, memory_mib=memory_mib)

    @property
    def plan(self):
        """Reservations in bytes. Native workspace is estimated. Also measure OS peak RSS."""
        px = self.width * self.height
        limits = {
            "ingress_decode": self.input_pixels * 10,
            "queue": self.input_pixels * 7 * self.queue,
            "preprocessing": px * 100,
            "tracking_keyframes": px * 16 + self.features * 224,
            "localization": self.anchors * ANCHOR.itemsize * 4 + 256 * 1024,
            "optimization": self.features * 512 + self.splats * 128,
            "resident_appearance": self.pages * self.splats * self.splat_dtype.itemsize,
            "render": px * 160 + self.splats * 256,
            "storage_io": 2 * MIB + self.splats * self.splat_dtype.itemsize * 3,
        }
        return dict(limits, total=sum(limits.values()))


def disk_bytes(path):
    return sum(
        p.stat().st_size
        for suffix in ("", "-wal", "-shm", "-journal")
        if (p := Path(str(path) + suffix)).exists()
    )


def peak_rss():
    """Process high-water mark in bytes, including the interpreter and native libraries."""
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value) * (1 if sys.platform == "darwin" else 1024)
