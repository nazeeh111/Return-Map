"""Stop a disposable writer during fusion and prove recovery of the committed bytes.

No existing map is accepted. The deliberately interrupted file is left alone,
including its journal. Only a new copy is opened for recovery.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path

import cv2
from check_restart import digest, verify
from identify_inputs import ROUTES, identify
from measure import provenance

from returnmap import Mapper
from returnmap.recording import samples


def _writer(recording, stopped, committed):
    if multiprocessing.parent_process() is None or stopped.exists():
        raise RuntimeError("requires a child process and a new map")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    with Mapper(stopped) as writer:
        cursor = iter(samples(recording))
        for _ in range(committed):
            writer.process(next(cursor).decode(writer.cfg.input_pixels))
        if writer.store.check()["frames"] != committed:
            raise RuntimeError("incomplete prefix")
        stopped.with_suffix(".sha256").write_bytes(digest(stopped))
        # A two-page SQLite cache forces dirty pages to disk before commit.
        # This is a fault injection setting local to this connection.
        db = writer.store.db
        db.execute("PRAGMA cache_size=2")
        db.execute("PRAGMA cache_spill=ON")
        db.create_function("stop_child", 0, lambda: os._exit(37))
        db.execute(
            "CREATE TEMP TRIGGER interrupt AFTER INSERT ON events BEGIN SELECT stop_child(); END"
        )
        writer.process(next(cursor).decode(writer.cfg.input_pixels))
        raise RuntimeError("interruption did not fire")


def exercise(recording, out, committed=17):
    out.mkdir(parents=True, exist_ok=False)
    stopped = out / "stopped.rmap"
    child = multiprocessing.get_context("spawn").Process(
        target=_writer, args=(recording, stopped, committed)
    )
    child.start()
    child.join()
    if child.exitcode != 37:
        raise RuntimeError(f"unexpected child exit {child.exitcode}")
    original = stopped.with_suffix(".sha256").read_bytes()
    if len(original) != 32 or digest(stopped) == original:
        raise RuntimeError("no uncommitted page reached the database")
    result = verify(stopped, recording, out / "copy", expected_digest=original)
    if (
        result["initial_journal_bytes"] <= 512
        or result["read_only_succeeded"]
        or result["read_only_error"] not in (None, "SQLITE_READONLY_ROLLBACK")
        or result["durable_frames"] != committed
    ):
        raise RuntimeError("did not demonstrate hot-journal recovery")
    return dict(result, interrupted_frame=committed + 1, database_changed=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=ROUTES)
    p.add_argument("recording", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    result = provenance()
    result.update(exercise(args.recording, args.out))
    result.update(route=args.route, identity=identify(args.route, args.recording))
    with (args.out / "scores.json").open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
