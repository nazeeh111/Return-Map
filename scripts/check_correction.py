"""Exercise rollback and page-local correction on a copy of an existing dense map."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from returnmap import Mapper, Store, locate_and_render
from returnmap.geometry import inverse, transform
from returnmap.mapper import fingerprint
from returnmap.model import disk_bytes, peak_rss
from returnmap.recording import samples


def digest(store, sql):
    total = hashlib.sha256()
    for row in store.db.execute(sql):
        for item in row:
            total.update(item)
    return total.hexdigest()


def payloads(store):
    return digest(store, "SELECT checksum FROM appearance ORDER BY id,level")


def query_reopened(original, corrected, recording):
    """Relocalize the last page origin in both closed maps, without a motion prior."""
    with Store(original, readonly=True) as db:
        page, stamp, expected = db.db.execute(
            "SELECT poses.id, stamp, digest FROM poses JOIN events ON events.id=poses.created "
            "ORDER BY poses.id DESC LIMIT 1"
        ).fetchone()
        limit = db.cfg.input_pixels
    for index, sample in enumerate(samples(recording)):
        if sample.time == stamp:
            frame = sample.decode(limit)
            if fingerprint(frame) == expected:
                break
    else:
        raise ValueError("recording does not contain the last page origin")

    def view(path):
        cv2.setRNGSeed(42)
        result, image = locate_and_render(path, frame, guided=True)
        if result["page"] != page or image is None or not image.measured.any():
            raise RuntimeError("page origin failed independent verification")
        with Store(path, readonly=True) as db:
            world = db.pose(page)
        signature = hashlib.sha256()
        for plane in (image.rgb, image.depth, image.uncertainty, image.measured):
            signature.update(memoryview(plane))
        return world, np.asarray(result["pose"]), signature.digest(), int(image.measured.sum())

    first, before, old, pixels = view(original)
    second, after, new, count = view(corrected)
    if np.allclose(first, second, rtol=0, atol=1e-9):
        raise RuntimeError("the last page did not move")
    if old != new or pixels != count:
        raise RuntimeError("world correction changed the page-local rendering")
    target = second @ inverse(first) @ before
    np.testing.assert_allclose(after, target, rtol=0, atol=1e-7)
    return {
        "input": index,
        "page": page,
        "pixels": pixels,
        "same_render": True,
        "displacement_m": float(np.linalg.norm(after[:3, 3] - before[:3, 3])),
        "max_matrix_error": float(np.max(np.abs(after - target))),
    }


def run(source, out):
    with Store(source, readonly=True) as original:
        before = original.check()
        if before["pages"] < 3 or original.cfg.policy == "sparse":
            raise ValueError("choose a dense map with at least three pages")
        out.mkdir(parents=True, exist_ok=False)
        target = out / "branch.rmap"
        original.backup(target)
    with Mapper(target) as mapper:
        db = mapper.store
        page = db.scalar("SELECT max(id) FROM poses")
        fixed = db.scalar("SELECT min(id) FROM poses")
        if db.common_ancestor(page, fixed) != fixed:
            raise ValueError("expected one connected map")
        number = db.scalar("SELECT created FROM poses WHERE id=?", (page,))
        row = next(db.trajectory(after=number - 1))
        if row["page"] != page:
            raise ValueError("inconsistent origin frame")
        points = db.level(page, 1)
        local = points["xyz"][len(points) // 2].astype(float)
        del points
        note = db.annotate(page, local, "Test point")
        old_point = transform(db.pose(page), local)
        fixed_pose = db.pose(fixed)
        old_payloads = payloads(db)
        sql = "SELECT world,cast(revision as blob) FROM poses ORDER BY id"
        old_poses = digest(db, sql)
        delta = np.eye(4)
        delta[:3, :3] = cv2.Rodrigues(np.array([0.02, -0.04, 0.01]))[0]
        delta[:3, 3] = [0.25, -0.04, 0.12]
        goal = delta @ db.pose(page)

        # The trigger lives only in this connection to the private copy.
        db.db.execute("""CREATE TEMP TRIGGER verify_rollback AFTER UPDATE OF world ON poses
                       BEGIN SELECT RAISE(ABORT,'intentional rollback'); END""")
        try:
            mapper.correct(page, goal, fixed=fixed)
        except sqlite3.IntegrityError as exc:
            if "intentional rollback" not in str(exc):
                raise
        else:
            raise RuntimeError("expected interrupted update")
        if (
            digest(db, sql) != old_poses
            or db.scalar("SELECT count(*) FROM corrections") != before["corrections"]
        ):
            raise RuntimeError("incomplete rollback")
        db.db.execute("DROP TRIGGER temp.verify_rollback")

        blocked = []

        def permit(action, table, column, database, trigger):
            if action == sqlite3.SQLITE_READ and table in {
                "appearance",
                "landmarks",
                "signatures",
                "events",
                "annotations",
            }:
                blocked.append(table)
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.db.set_authorizer(permit)
        wall = time.perf_counter()
        cpu = time.process_time()
        affected = mapper.correct(page, goal, fixed=fixed)
        cpu_ms = (time.process_time() - cpu) * 1000
        wall_ms = (time.perf_counter() - wall) * 1000
        db.db.set_authorizer(None)
        if mapper.cache or blocked or not affected:
            raise RuntimeError("unexpected payload read or empty correction")

    with Store(target, readonly=True) as store:
        after = store.check()
        if (
            payloads(store) != old_payloads
            or before["pages"] != after["pages"]
            or after["corrections"] != before["corrections"] + 1
        ):
            raise RuntimeError("unexpected map mutation")
        np.testing.assert_allclose(store.pose(fixed), fixed_pose, atol=1e-8)
        np.testing.assert_allclose(store.pose(page), goal, atol=1e-8)
        placed = next(n for n in store.annotations() if n["id"] == note)
        expected = transform(delta, old_point)
        np.testing.assert_allclose(placed["world"], expected, atol=1e-7)
        points = store.level(page, 1)
        now = transform(store.pose(page), points["xyz"][len(points) // 2])
        np.testing.assert_allclose(now, expected, atol=1e-7)
        pose = next(store.trajectory(after=number - 1))["pose"]
        np.testing.assert_allclose(pose, delta @ np.asarray(row["pose"]), atol=1e-7)
        return {
            "frames": after["frames"],
            "pages": after["pages"],
            "affected": affected,
            "blocked_reads": len(blocked),
            "rollback_verified": True,
            "appearance_unchanged": True,
            "note_error_m": float(np.linalg.norm(np.asarray(placed["world"]) - expected)),
            "sample_error_m": float(np.linalg.norm(now - expected)),
            "correction_cpu_ms": cpu_ms,
            "correction_wall_ms": wall_ms,
            "check_peak_rss_bytes": peak_rss(),
            "copy_bytes": disk_bytes(target),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--recording", type=Path, help="verify the last page camera after reopening"
    )
    args = parser.parse_args(argv)
    result = run(args.source, args.out)
    if args.recording is not None:
        result["query"] = query_reopened(args.source, args.out / "branch.rmap", args.recording)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
