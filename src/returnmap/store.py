"""A single-writer map with independently addressed geometry, poses and annotations."""

from __future__ import annotations

import base64
import hashlib
import heapq
import json
import math
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .geometry import fraction, inverse, rigid, transform
from .model import ANCHOR, MIB, Camera, Config
from .vision import GRID, PROBE, SIGNATURE

APP_ID = 0x524D4150  # RMAP
VERSION = 1
SCHEMA = """
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE poses(id INTEGER PRIMARY KEY, created INTEGER NOT NULL, world BLOB NOT NULL,
                   parent INTEGER REFERENCES poses CHECK(parent < id),
                   revision INTEGER NOT NULL DEFAULT 0);
CREATE INDEX children ON poses(parent);
CREATE TABLE signatures(id INTEGER PRIMARY KEY REFERENCES poses, vector BLOB NOT NULL);
CREATE TABLE landmarks(id INTEGER PRIMARY KEY REFERENCES poses, camera TEXT NOT NULL,
                       anchors BLOB NOT NULL, probe BLOB NOT NULL, checksum BLOB NOT NULL);
CREATE TABLE appearance(id INTEGER NOT NULL REFERENCES poses, level INTEGER NOT NULL,
                        data BLOB NOT NULL, checksum BLOB NOT NULL, PRIMARY KEY(id,level));
CREATE TABLE events(id INTEGER PRIMARY KEY, segment INTEGER NOT NULL, stamp REAL NOT NULL,
                    digest BLOB NOT NULL, page INTEGER REFERENCES poses, local BLOB,
                    report TEXT NOT NULL, UNIQUE(segment,stamp));
CREATE TABLE annotations(id INTEGER PRIMARY KEY, page INTEGER NOT NULL REFERENCES poses,
                         xyz BLOB NOT NULL, label TEXT NOT NULL);
CREATE TABLE corrections(id INTEGER PRIMARY KEY, fixed INTEGER, last INTEGER NOT NULL,
                         delta BLOB NOT NULL, reason TEXT NOT NULL, affected INTEGER NOT NULL);
"""


def pack(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def checksum(*parts):
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        h.update(part)
    return h.digest()


def decode(value):
    return rigid(np.frombuffer(value, "<f8").reshape(4, 4))


def array(blob, dtype, limit):
    if len(blob) > limit * dtype.itemsize or len(blob) % dtype.itemsize:
        raise ValueError("invalid map payload length")
    return np.frombuffer(blob, dtype)


@contextmanager
def new_output(destination):
    """Publish a complete sibling file without replacing a concurrent export."""
    dest = Path(destination)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".return-map-", delete=False) as temp:
        path = Path(temp.name)
    try:
        yield path
        with path.open("r+b") as f:
            os.fsync(f.fileno())
        # An exclusive link also rejects destinations created during rendering.
        os.link(path, dest)
    finally:
        path.unlink(missing_ok=True)


class Store:
    def __init__(self, path, config=None, *, readonly=False, codec=None):
        # A caller-supplied codec has a separate application ID. Neither the database
        # nor its metadata can select code to load.
        self.codec = codec
        app_id = APP_ID if codec is None else codec.application_id
        if (
            type(app_id) is not int
            or not 0 < app_id < 2**31
            or (codec is not None and app_id == APP_ID)
        ):
            raise ValueError("invalid appearance codec identifier")
        self.path = Path(path).resolve()
        exists = self.path.exists()
        if readonly and not exists:
            raise FileNotFoundError(self.path)
        if exists and (not self.path.is_file() or self.path.stat().st_size == 0):
            raise ValueError("refusing to initialize an existing empty or non-regular file")
        if not exists:
            self.cfg = config or Config()
            self.reservations = self._reserve()
        mode = "ro" if readonly else ("rw" if exists else "rwc")
        self.db = sqlite3.connect(
            self.path.as_uri() + "?mode=" + mode, uri=True, isolation_level=None, timeout=5
        )
        self.readonly = readonly
        try:
            self.db.execute("PRAGMA trusted_schema=OFF")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA cache_size=-1024")
            self.db.execute("PRAGMA mmap_size=0")
            if exists:
                if (
                    self.scalar("PRAGMA application_id") != app_id
                    or self.scalar("PRAGMA user_version") != VERSION
                ):
                    raise ValueError("unrecognized map or unsupported schema version")
                stored = Config(
                    **json.loads(self.scalar("SELECT value FROM metadata WHERE key='config'"))
                )
                if config is not None and stored != config:
                    raise ValueError("reopen with the saved map configuration")
                self.cfg = stored
                self.reservations = self._reserve()
            else:
                with self.write():
                    self.db.execute(f"PRAGMA application_id={app_id}")
                    self.db.execute(f"PRAGMA user_version={VERSION}")
                    for stmt in SCHEMA.strip().split(";"):
                        if stmt.strip():
                            self.db.execute(stmt)
                    self.db.execute(
                        "INSERT INTO metadata VALUES('config',?)", (pack(asdict(self.cfg)),)
                    )
            if not readonly:
                self.db.execute("PRAGMA synchronous=FULL")
                # Reserve space for the rollback journal. Never page the entire map into memory.
                page_cap = int(0.45 * self.cfg.disk_mib * MIB) // self.scalar("PRAGMA page_size")
                if self.scalar(f"PRAGMA max_page_count={page_cap}") > page_cap:
                    raise ValueError("existing database exceeds the configured disk limit")
            self.last_event()
        except BaseException:
            self.close()
            raise

    def _reserve(self):
        plan = self.cfg.plan
        if self.codec is not None:
            extra = self.codec.reserve(self.cfg)
            if (
                type(extra) is not int
                or extra < 0
                or plan["total"] + extra > self.cfg.memory_mib * MIB
            ):
                raise ValueError("codec does not fit the configured memory budget")
            plan["codec"] = extra
            plan["total"] += extra
        return plan

    def scalar(self, sql, args=()):
        row = self.db.execute(sql, args).fetchone()
        return row[0] if row else None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.db.close()

    @contextmanager
    def write(self):
        if self.readonly:
            raise ValueError("read-only map")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def last_event(self):
        return self.db.execute(
            "SELECT id,segment,stamp,digest,report FROM events ORDER BY id DESC LIMIT 1"
        ).fetchone()

    def pose(self, page):
        value = self.scalar("SELECT world FROM poses WHERE id=?", (page,))
        if value is None:
            raise KeyError(page)
        return decode(value)

    def new_page(self, frame, world, obs, anchors, fine, coarse, *, parent=None):
        page = self.db.execute(
            "INSERT INTO poses(created,world,parent) VALUES(?,?,?)",
            (frame, rigid(world).tobytes(), parent),
        ).lastrowid
        sig = obs.signature.astype("<f4").tobytes()
        self.db.execute("INSERT INTO signatures VALUES(?,?)", (page, sig))
        cam = pack(asdict(obs.camera))
        a, b = anchors.tobytes(), obs.probe.tobytes()
        self.db.execute(
            "INSERT INTO landmarks VALUES(?,?,?,?,?)",
            (page, cam, a, b, checksum(cam.encode(), a, b)),
        )
        self.set_level(page, 0, fine)
        self.set_level(page, 1, coarse)
        return page

    def set_level(self, page, level, data):
        if data.dtype != self.cfg.splat_dtype or len(data) > self.cfg.splats:
            raise ValueError("appearance quota exceeded")
        if not np.isfinite(data["xyz"]).all() or not np.isfinite(data["sigma"]).all():
            raise ValueError("geometry exceeds selected representation")
        raw = data.tobytes() if self.codec is None else self.codec.encode(data)
        self.db.execute(
            "INSERT OR REPLACE INTO appearance VALUES(?,?,?,?)", (page, level, raw, checksum(raw))
        )

    def level(self, page, level=0):
        row = self.db.execute(
            "SELECT data,checksum FROM appearance WHERE id=? AND level=?", (page, level)
        ).fetchone()
        if row is None:
            raise KeyError((page, level))
        blob, digest = row
        if checksum(blob) != digest:
            raise ValueError(f"corrupt geometry on page {page}")
        if self.codec is not None:
            blob = self.codec.decode(blob, self.cfg.splats)
        points = array(blob, self.cfg.splat_dtype, self.cfg.splats)
        if not np.isfinite(points["xyz"]).all() or not np.isfinite(points["sigma"]).all():
            raise ValueError("invalid geometry")
        return points

    def anchors(self, page):
        row = self.db.execute(
            "SELECT camera,anchors,probe,checksum FROM landmarks WHERE id=?", (page,)
        ).fetchone()
        if row is None:
            raise KeyError(page)
        cam, a, b, digest = row
        if checksum(cam.encode(), a, b) != digest:
            raise ValueError(f"corrupt localization data on page {page}")
        probe = array(b, PROBE, GRID[0] * GRID[1]).reshape(GRID[::-1])
        return array(a, ANCHOR, self.cfg.anchors), Camera(**json.loads(cam)), probe

    def shortlist(self, signature, limit, *, before=None):
        """Exact scan in fixed-size blocks. Memory stays flat, work grows with the catalog."""
        cur = self.db.execute(
            "SELECT id,vector FROM signatures WHERE id<=?",
            (before if before is not None else 2**63 - 1,),
        )
        top = []
        while rows := cur.fetchmany(64):
            block = np.frombuffer(b"".join(r[1] for r in rows), "<f4")
            scores = block.reshape(len(rows), SIGNATURE[0] * SIGNATURE[1]) @ signature
            for row, score in zip(rows, scores):
                item = (float(score), row[0])
                if len(top) < limit:
                    heapq.heappush(top, item)
                elif item > top[0]:
                    heapq.heapreplace(top, item)
        return [page for score, page in sorted(top, reverse=True)]

    def parent(self, page):
        row = self.db.execute("SELECT parent FROM poses WHERE id=?", (page,)).fetchone()
        if row is None:
            raise KeyError(page)
        if row[0] is not None and row[0] >= page:
            raise ValueError("invalid pose ancestry")
        return row[0]

    def common_ancestor(self, a, b):
        """Parent IDs always decrease. Walk the newer endpoint up until paths meet."""
        while a != b:
            if a is None or b is None:
                raise ValueError("disconnected pose trees")
            if a > b:
                a = self.parent(a)
            else:
                b = self.parent(b)
        return a

    def branch(self, root, skip=None):
        """Depth first, using indexed parent links as a stack. Skip the named child subtree."""
        yield root
        page, after = root, 0
        while True:
            child = self.scalar("SELECT min(id) FROM poses WHERE parent=? AND id>?", (page, after))
            if child is None:
                if page == root:
                    return
                after, page = page, self.parent(page)
            elif child == skip:
                after = child
            else:
                yield child
                page, after = child, 0

    def correct(self, last, world, *, fixed=None, reason="manual"):
        """Transform a branch without reading geometry or keeping a map-sized pose table."""
        if not self.db.in_transaction:
            raise RuntimeError("corrections need an open transaction")
        delta = rigid(world) @ inverse(self.pose(last))
        length = 1
        if fixed is not None:
            self.pose(fixed)
            if fixed == last or self.common_ancestor(last, fixed) != fixed:
                raise ValueError("fixed page must be a strict ancestor")
            cursor = last
            length = 0
            while cursor != fixed:
                length += 1
                cursor = self.parent(cursor)
        # Side branches move rigidly with their attachment point. Siblings of the first
        # corrected node keep their independent transforms. Never move the fixed node.
        count = 0
        cursor, skip = last, None
        for step in range(length, 0, -1):
            d = delta if step == length else fraction(delta, step / length)
            for page in self.branch(cursor, skip):
                pose = rigid(d @ self.pose(page))
                self.db.execute(
                    "UPDATE poses SET world=?,revision=revision+1 WHERE id=?",
                    (pose.tobytes(), page),
                )
                count += 1
            skip, cursor = cursor, self.parent(cursor)
        self.db.execute(
            "INSERT INTO corrections(fixed,last,delta,reason,affected) VALUES(?,?,?,?,?)",
            (fixed, last, delta.tobytes(), reason, count),
        )
        return count

    def annotate(self, page, local_xyz, label):
        xyz = np.asarray(local_xyz, "<f8")
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not 0 < len(label) <= 256:
            raise ValueError("invalid annotation")
        with self.write():
            self.pose(page)
            return self.db.execute(
                "INSERT INTO annotations(page,xyz,label) VALUES(?,?,?)",
                (page, xyz.tobytes(), label),
            ).lastrowid

    def annotations(self):
        for row in self.db.execute("""SELECT a.id,page,xyz,label,world FROM annotations a
                                      JOIN poses p ON p.id=a.page ORDER BY a.id"""):
            id_, page, xyz, label, pose = row
            yield {
                "id": id_,
                "page": page,
                "label": label,
                "world": transform(decode(pose), np.frombuffer(xyz, "<f8")).tolist(),
            }

    def trajectory(self, stride=1, after=0):
        cur = self.db.execute(
            """SELECT e.id,segment,stamp,page,local,world,report FROM events e
                                 LEFT JOIN poses p ON e.page=p.id WHERE e.id>? AND
                                 ((e.id-1)%?=0 OR e.id=(SELECT max(id) FROM events)) ORDER BY e.id""",
            (after, stride),
        )
        for frame, seg, stamp, page, local, world, report in cur:
            pose = None if page is None else (decode(world) @ decode(local)).tolist()
            yield dict(
                json.loads(report), frame=frame, segment=seg, time=stamp, page=page, pose=pose
            )

    def backup(self, destination):
        """Publish a consistent standalone SQLite file. Never clobber an existing path."""
        with new_output(destination) as path:
            target = sqlite3.connect(path)
            try:
                self.db.backup(target, pages=128)
            finally:
                target.close()
            with Store(path, readonly=True, codec=self.codec) as copy:
                copy.check()

    def _check_events(self):
        """Validate the durable replay cursor, coordinate links and sensor coverage, in order."""
        previous, last_time, frames = 0, -math.inf, 0
        rows = self.db.execute("""
            SELECT e.id,e.segment,e.stamp,e.digest,e.page,e.local,e.report,p.created
            FROM events e LEFT JOIN poses p ON p.id=e.page ORDER BY e.id""")
        for number, segment, stamp, digest, page, local, report, origin in rows:
            try:
                row = json.loads(report)
                status = row["status"]
                mask = base64.b64decode(row["support_mask"], validate=True)
                if (
                    number != frames + 1
                    or segment < 1
                    or segment < previous
                    or not math.isfinite(stamp)
                    or (segment == previous and stamp <= last_time)
                    or len(digest) != 16
                    or len(mask) != (GRID[0] * GRID[1] + 7) // 8
                    or not 0 <= row["observed"] <= 1
                    or not 0 <= row["resident_pages"] <= self.cfg.pages
                    or status not in ("origin", "tracked", "lost", "relocalized", "loop")
                    or (status == "lost") != (page is None)
                    or (page is None) != (local is None)
                    or (origin is not None and origin > number)
                    or row["created"] != (page if origin == number else None)
                ):
                    raise ValueError("invalid event")
                if local is not None:
                    decode(local)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid receipt at frame {number}") from exc
            previous, last_time, frames = segment, stamp, number
        return frames

    @contextmanager
    def _snapshot(self):
        own_read = not self.db.in_transaction
        if own_read:
            self.db.execute("BEGIN")
        try:
            yield
        finally:
            if own_read:
                self.db.rollback()

    def check(self):
        """Inspect one consistent revision, even if another connection is writing."""
        with self._snapshot():
            return self._check_snapshot()

    def summary(self):
        """Summarize all durable receipts without fetching any appearance or descriptor data.

        "Cold" is a retrieval event. Only an external reference can determine correctness.
        """
        with self._snapshot():
            status = {k: 0 for k in ("origin", "tracked", "loop", "relocalized", "lost")}
            pressure = [0, 0, 0]
            segments = frames = evictions = cold = gap = longest = conflicts = warnings = 0
            page_peak = queued = appearance_peak = renders = 0
            observed = coverage = uncertainty = peak_wait = 0.0
            last = None
            for segment, raw in self.db.execute("SELECT segment,report FROM events ORDER BY id"):
                row = json.loads(raw)
                frames += 1
                if last != segment:
                    segments += 1
                    gap = 0
                    last = segment
                state = row["status"]
                status[state] += 1
                pressure[row["pressure"]] += 1
                gap = gap + 1 if state == "lost" else 0
                longest = max(gap, longest)
                observed += row["observed"]
                if state != "lost":
                    uncertainty += row["uncertainty"]
                peak_wait = max(peak_wait, row["wait_ms"])
                page_peak = max(page_peak, row["resident_pages"])
                queued = max(queued, row["backlog"])
                appearance_peak = max(appearance_peak, row["appearance_bytes"])
                conflicts += row["conflicts"]
                warnings += int(bool(row.get("depth_warning")))
                evictions += int(row["evicted"] is not None)
                cold += int(row["cold"] and row["candidate"] is not None)
                if row["fidelity"] is not None:
                    renders += 1
                    coverage += row["fidelity"]["coverage"]
            posed = frames - status["lost"]
            return {
                "segments": segments,
                "receipts": frames,
                "status": status,
                "posed": posed,
                "longest_loss_frames": longest,
                "evictions": evictions,
                "cold_matches": cold,
                "corrections": self.scalar("SELECT count(*) FROM corrections"),
                "conflicting_depth_updates": conflicts,
                "motion_warnings": warnings,
                "mean_valid_input_fraction": observed / frames if frames else None,
                "mean_pose_uncertainty": uncertainty / posed if posed else None,
                "renders": renders,
                "mean_render_coverage": coverage / renders if renders else None,
                "pressure": dict(zip(("normal", "coarse", "tracking_first"), pressure)),
                "peak_backlog": queued,
                "max_wait_ms": peak_wait,
                "peak_resident_pages": page_peak,
                "peak_appearance_bytes": appearance_peak,
            }

    def _check_snapshot(self):
        if (
            self.scalar("PRAGMA integrity_check") != "ok"
            or self.db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("map integrity check failed")
        frames = self._check_events()
        pages = 0
        rows = self.db.execute("""
            SELECT p.id,p.world,s.vector,e.page FROM poses p
            LEFT JOIN signatures s ON s.id=p.id LEFT JOIN events e ON e.id=p.created
            ORDER BY p.id""")
        for page, pose, vector, origin in rows:
            if page != pages + 1 or origin != page:
                raise ValueError(f"invalid page origin on page {page}")
            decode(pose)
            if vector is None or len(vector) != 4 * SIGNATURE[0] * SIGNATURE[1]:
                raise ValueError(f"missing or invalid signature on page {page}")
            if not np.isfinite(np.frombuffer(vector, "<f4")).all():
                raise ValueError(f"non-finite signature on page {page}")
            anchors, _, probe = self.anchors(page)
            if not np.isfinite(anchors["xyz"]).all() or not np.isfinite(probe["z"]).all():
                raise ValueError(f"invalid range on page {page}")
            for level in (0, 1):
                self.level(page, level)
            pages += 1
        for note in self.annotations():
            if not np.isfinite(note["world"]).all() or not 0 < len(note["label"]) <= 256:
                raise ValueError("invalid annotation")
        for (delta,) in self.db.execute("SELECT delta FROM corrections"):
            decode(delta)
        return {
            "pages": pages,
            "frames": frames,
            "corrections": self.scalar("SELECT count(*) FROM corrections"),
        }
