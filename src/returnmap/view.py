"""Bounded snapshot for the offline viewer. Streaming PLY and trajectory exports."""

from __future__ import annotations

import base64
import csv
import html
import math
from importlib.resources import files
from itertools import islice
from pathlib import Path

import numpy as np

from .geometry import transform
from .model import SPLAT, disk_bytes
from .store import Store, decode, pack


def _pages(store, stride=1):
    for page, blob in store.db.execute(
        "SELECT id,world FROM poses WHERE (id-1)%?=0 ORDER BY id", (stride,)
    ):
        points = store.level(page)
        if not len(points):
            points = store.level(page, 1)
        yield page, decode(blob), points


def export_ply(store, destination):
    """Write one page at a time in corrected world coordinates, including conflict counts."""
    with Path(destination).open("xb") as stream:
        n = (
            store.scalar("""SELECT coalesce(sum(CASE WHEN length(a.data)>0 THEN length(a.data)
                            ELSE length(b.data) END),0) FROM appearance a JOIN appearance b
                            ON a.id=b.id WHERE a.level=0 AND b.level=1""")
            // store.cfg.splat_dtype.itemsize
        )
        stream.write(
            f"""ply
format binary_little_endian 1.0
comment Return Map, world coordinates in metres
element vertex {n}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar alpha
property float sigma
property uchar observations
property uchar conflicts
end_header
""".encode()
        )
        for _, world, points in _pages(store):
            vertex = points.astype(SPLAT)
            vertex["xyz"] = transform(world, points["xyz"])
            stream.write(vertex.tobytes())


def export_csv(store, destination):
    with Path(destination).open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["frame", "segment", "time", "page", "status"]
            + [f"t{i}{j}" for i in range(3) for j in range(4)]
        )
        for row in store.trajectory():
            pose = np.array(row["pose"])[:3].ravel().tolist() if row["pose"] else [""] * 12
            writer.writerow([row[k] for k in ("frame", "segment", "time", "page", "status")] + pose)


def snapshot(store, *, max_points=54000, max_frames=4096):
    """Small independent display budget. Never include raw recordings or feature descriptors."""
    if not 1 <= max_points <= 150000 or not 2 <= max_frames <= 10000:
        raise ValueError("invalid snapshot budget")
    frames = store.scalar("SELECT count(*) FROM events")
    pages = store.scalar("SELECT count(*) FROM poses")
    stride = max(1, math.ceil(frames / (max_frames - 1)))
    events = []
    for row in store.trajectory(stride=stride):
        event = {
            k: row.get(k)
            for k in (
                "frame",
                "time",
                "page",
                "status",
                "reason",
                "evicted",
                "cold",
                "created",
                "observed",
                "support_mask",
                "camera",
                "inliers",
                "uncertainty",
                "conflict",
                "conflicts",
                "backlog",
                "wait_ms",
                "compute_ms",
                "pressure",
                "dropped",
                "resident_pages",
                "resident_ids",
                "coarse_ids",
                "evidence",
                "alignment",
                "rival",
                "searched",
                "appearance_bytes",
                "fidelity",
                "candidate_rejected",
                "correction",
                "segment",
            )
        }
        event["pose"] = np.round(row["pose"], 7).ravel().tolist() if row["pose"] else None
        events.append(event)
    spacing = max(1, math.ceil(pages / max_points))
    per_page = max_points // max(1, math.ceil(pages / spacing))
    cloud = np.empty((max_points, 9), "<f4")
    cursor = 0
    page_ranges = []
    for page, world, points in _pages(store, spacing):
        if len(points) > per_page:
            points = points[np.linspace(0, len(points) - 1, per_page, dtype=int)]
        size = len(points)
        if size:
            created = store.scalar("SELECT created FROM poses WHERE id=?", (page,))
            page_ranges.append([page, cursor, size, created])
        part = cloud[cursor : cursor + size]
        part[:, :3] = transform(world, points["xyz"])
        part[:, 3:6] = points["rgb"]
        part[:, 6] = points["sigma"]
        part[:, 7] = points["observations"]
        part[:, 8] = points["conflicts"]
        cursor += size
    cfg = store.cfg
    return {
        "name": store.path.stem,
        "pages": pages,
        "frames": frames,
        "stride": stride,
        "points": base64.b64encode(cloud[:cursor]).decode("ascii"),
        "events": events,
        "ranges": page_ranges,
        "notes": list(islice(store.annotations(), 128)),
        "capacity": cfg.pages,
        "queue": cfg.queue,
        "policy": cfg.policy,
        "disk": disk_bytes(store.path),
        "disk_mib": cfg.disk_mib,
        "plan": cfg.plan,
        "memory_mib": cfg.memory_mib,
        "latency_ms": cfg.latency_ms,
        "loops": store.scalar("SELECT count(*) FROM corrections"),
    }


def document(payload):
    assets = files("returnmap").joinpath("viewer")

    def read(name):
        return assets.joinpath(name).read_text(encoding="utf-8")

    css = read("map.css")
    for weight in ("Regular", "SemiBold"):
        raw = assets.joinpath(f"PublicSans-{weight}.woff2").read_bytes()
        css = css.replace(f"@@{weight}@@", base64.b64encode(raw).decode("ascii"))
    text = (
        read("index.html")
        .replace("@@CSS@@", css)
        .replace("@@JS@@", read("raster.js") + "\n" + read("map.js"))
    )
    text = text.replace("@@OFL@@", html.escape(read("OFL.txt")))
    # Payload includes user text. Only put escaped JSON in a non-executable script.
    return text.replace("@@DATA@@", pack(payload).replace("<", "\\u003c"))


def export(path, destination, kind=None):
    dest = Path(destination)
    kind = kind or dest.suffix[1:].lower()
    with Store(path, readonly=True) as store:
        if kind == "rmap":
            store.backup(dest)
            return
        store.db.execute("BEGIN")
        if kind == "html":
            content = document(snapshot(store))
            with dest.open("x", encoding="utf-8") as out:
                out.write(content)
        elif kind == "ply":
            export_ply(store, dest)
        elif kind == "csv":
            export_csv(store, dest)
        else:
            raise ValueError("choose .rmap, .ply, .csv or .html")


def serve(path, port=8765):
    """Loopback only. Requests see one committed snapshot and have no write interface."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            with Store(path, readonly=True) as store:
                store.db.execute("BEGIN")
                data = snapshot(store)
            body = document(data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
