"""Validate a stopped writer's last durable effect on a private copy of the map.

Use a quiescent file created by Return Map. Copy the rollback journal too. The
original is read as bytes only. Never use this as a backup tool for a live writer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import cv2

from returnmap import Mapper, Store
from returnmap.recording import samples


def revision(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.digest()


def verify(source, recording, out, *, expected_digest=None):
    def files():
        if any(Path(str(source) + suffix).exists() for suffix in ("-wal", "-shm")):
            raise ValueError("expected a stopped rollback-journal map")
        journal = Path(str(source) + "-journal")
        return {
            suffix: revision(path)
            for suffix, path in (("", source), ("-journal", journal))
            if not suffix or path.exists()
        }

    initial = files()
    out.mkdir(parents=True, exist_ok=False)
    copy = out / "restart.rmap"
    for suffix in initial:
        shutil.copyfile(str(source) + suffix, str(copy) + suffix)
    if files() != initial:
        raise ValueError("source changed during the copy")
    error = None
    try:
        with Store(copy, readonly=True) as db:
            first = db.last_event()
    except sqlite3.OperationalError as exc:
        # A read-only connection cannot roll back a hot journal.
        if "readonly" not in str(exc).lower() and "read-only" not in str(exc).lower():
            raise
        error = getattr(exc, "sqlite_errorname", None)
        first = None

    with Mapper(copy) as writer:
        before = writer.store.check()
        last = writer.store.last_event()
        if not last or (first is not None and first != last):
            raise ValueError("no consistent last receipt")
        cursor = iter(samples(recording))
        item = next((sample for sample in cursor if sample.time >= last[2]), None)
        if item is None or item.time != last[2]:
            raise ValueError("the recording does not contain the last timestamp")
        contents = digest(copy)
        if expected_digest is not None and contents != expected_digest:
            raise RuntimeError("recovery changed the last committed database")
        reply = writer.process(item.decode(writer.cfg.input_pixels))
        if not reply["duplicate"] or writer.last != before["frames"] or digest(copy) != contents:
            raise RuntimeError("retry modified the map")
        following = next(cursor, None)
        if following is None:
            raise ValueError("a later sensor pair is required for this check")
        frame = following.decode(writer.cfg.input_pixels)
        receipt = writer.process(frame)
        if receipt["frame"] != before["frames"] + 1 or receipt["duplicate"]:
            raise RuntimeError("missing next receipt")
    with Mapper(copy) as writer:
        after = writer.store.check()
        if not writer.process(frame)["duplicate"] or after["frames"] != before["frames"] + 1:
            raise RuntimeError("following frame was not committed exactly once")
    if files() != initial:
        raise RuntimeError("unexpected source change")
    return {
        "initial_journal_bytes": initial.get("-journal", (0,))[0],
        "read_only_succeeded": first is not None,
        "read_only_error": error,
        "rollback_byte_identical": True if expected_digest is not None else None,
        "durable_frames": before["frames"],
        "durable_pages": before["pages"],
        "retry_byte_identical": True,
        "next_status": receipt["status"],
        "reopened_frames": after["frames"],
        "next_retry_duplicate": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("map", type=Path)
    p.add_argument("recording", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    result = verify(args.map, args.recording, args.out)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
