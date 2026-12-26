"""Bounded snapshot for the offline viewer. Streaming PLY and trajectory exports."""

from __future__ import annotations

import base64
import csv
import heapq
import html
import math
from importlib.resources import files
from itertools import islice
from pathlib import Path

import numpy as np

from .geometry import transform
from .model import SPLAT, disk_bytes
from .store import Store, decode, new_output, pack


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
    with new_output(destination) as temp, temp.open("wb") as stream:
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
    with new_output(destination) as temp, temp.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["frame", "segment", "time", "page", "status"]
            + [f"t{i}{j}" for i in range(3) for j in range(4)]
        )
        for row in store.trajectory():
            pose = np.array(row["pose"])[:3].ravel().tolist() if row["pose"] else [""] * 12
            writer.writerow([row[k] for k in ("frame", "segment", "time", "page", "status")] + pose)


def _timeline(rows, frames, limit):
    """Preserve interesting receipts and a coarse overview in bounded space.

    At each priority, prefer a grid of multiples of successively smaller powers of
    two. The tie breaker spreads remaining slots along the route. No list of the
    whole trajectory or its page payloads is required.
    """
    if frames <= limit:
        return rows, None
    bins = [[0, 0, 0] for _ in range(limit)]
    selected = []
    previous, segment, last_break = None, None, 0
    for row in rows:
        frame = row["frame"]
        lost = row["status"] == "lost"
        recovered = row["status"] == "relocalized"
        cold = row["cold"] and row["status"] in ("loop", "relocalized")
        boundary = segment != row["segment"]
        if lost or recovered or boundary:
            last_break = frame
        summary = bins[(frame - 1) * limit // frames]
        summary[0] |= int(lost) | (int(cold) << 1)
        summary[1] |= int(row["evicted"] is not None)
        summary[2] = max(summary[2], row["backlog"])
        if frame in (1, frames):
            priority = 6
        elif cold or row["status"] == "loop":
            priority = 5
        elif lost and row.get("evidence") and previous != row["reason"]:
            priority = 4
        elif boundary or recovered or (lost and previous != row["reason"]):
            priority = 3
        elif row["evicted"]:
            priority = 2
        else:
            priority = 1
        rank = (priority, frame & -frame, (frame * 2654435761) % 2**32, frame)
        entry = (rank, last_break, row)
        if len(selected) < limit:
            heapq.heappush(selected, entry)
        elif rank > selected[0][0]:
            heapq.heapreplace(selected, entry)
        previous, segment = row["reason"] if lost else None, row["segment"]
    selected.sort(key=lambda e: e[2]["frame"])
    prior = 0
    for _, marker, row in selected:
        row["break_before"] = prior < marker
        prior = row["frame"]
    return (r for _, _, r in selected), bins


def snapshot(store, *, max_points=54000, max_frames=4096):
    """Small independent display budget. Never include raw recordings or feature descriptors."""
    if not 1 <= max_points <= 150000 or not 2 <= max_frames <= 10000:
        raise ValueError("invalid snapshot budget")
    frames = store.scalar("SELECT count(*) FROM events")
    pages = store.scalar("SELECT count(*) FROM poses")
    rows, activity = _timeline(store.trajectory(), frames, max_frames)
    events = []
    for row in rows:
        event = {
            k: row.get(k)
            for k in (
                "frame",
                "time",
                "break_before",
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
                "depth_warning",
                "motion_support",
                "motion_overlap",
                "motion_nearer",
                "motion_farther",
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
                "guided_checks",
                "appearance_bytes",
                "fidelity",
                "candidate_rejected",
                "correction",
                "segment",
            )
        }
        event["pose"] = np.round(row["pose"], 7).ravel().tolist() if row["pose"] else None
        if row["pose"] and (row.get("correction") or {}).get("before_local"):
            # Express the pre-closure prediction in the same final target
            # frame as the displayed pose. Later world corrections move both.
            predicted = np.asarray(row["correction"]["before_local"])[:3, 3]
            event["prediction"] = np.round(
                transform(store.pose(row["page"]), predicted), 7
            ).tolist()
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
        "stride": 1 if activity is None else None,
        "activity": activity,
        "points": base64.b64encode(cloud[:cursor]).decode("ascii"),
        "events": events,
        "ranges": page_ranges,
        "notes": list(islice(store.annotations(), 128)),
        "capacity": cfg.pages,
        "queue": cfg.queue,
        "policy": cfg.policy,
        "disk": disk_bytes(store.path),
        "disk_mib": cfg.disk_mib,
        "plan": store.reservations,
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
            with new_output(dest) as temp:
                temp.write_text(document(snapshot(store)), encoding="utf-8")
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
