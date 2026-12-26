"""Replay the eviction challenge through PNG files, then verify the reopened result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from returnmap import Mapper, Store, export, locate
from returnmap.demo import DEMO_CONFIG, record, station
from returnmap.geometry import angle
from returnmap.recording import samples
from returnmap.replay import replay


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_position(pose, x):
    require(pose is not None, "missing pose")
    m = np.asarray(pose)
    require(np.linalg.norm(m[:3, 3] - [x, 0.0, 0.0]) < 0.12 and angle(m) < 0.1, "wrong return pose")


def challenge(target, stereo):
    manifest = record(target / "pairs", stereo=stereo, challenge=True)
    database = target / "station.rmap"
    with (target / "trace.jsonl").open("x") as out:
        result = replay(manifest, database, DEMO_CONFIG, render_every=6, log=out)
    with Store(database, readonly=True) as store:
        rows = list(store.trajectory())
        require(len(rows) == 49 and result["dropped"] == 0, "partial replay")
        first, dropout, wrong, revisit = rows[0], rows[-3], rows[-2], rows[-1]
        earlier = rows[:-3]
        require(all(row["pose"] is not None for row in earlier), "outgoing tracking failure")
        require(any(r["evicted"] == first["page"] for r in earlier), "origin was never evicted")
        require(dropout["pose"] is None, "invented pose after sensor loss")
        require(
            wrong["pose"] is None and wrong["reason"] == "conflict",
            "decoy was not rejected by geometry",
        )
        proof = wrong.get("evidence")
        require(
            proof and proof["inliers"] >= DEMO_CONFIG.min_inliers and proof["page"] == 1,
            "lookalike did not challenge the geometric verifier",
        )
        require(
            first["page"] not in wrong["resident_ids"] and first["page"] in revisit["resident_ids"],
            "unverified query changed residency or the return failed to reload",
        )
        require(revisit["status"] == "relocalized" and revisit["cold"], "no cold recovery")
        require(revisit["page"] == first["page"], "wrong page")
        check_position(revisit["pose"], 0.037)
        require(
            revisit["fidelity"] and revisit["fidelity"]["pixels"] > 0, "missing pre-fusion render"
        )
        require(store.check()["frames"] == 49, "database check failed")
    with Mapper(database) as engine:
        last = None
        for last in samples(manifest):
            pass
        require(
            engine.process(last.decode())["duplicate"] and engine.last == 49,
            "retry changed the map",
        )
        engine.store.annotate(1, [0.1, 0.37, 3.45], "Ticket kiosk")
    reply = locate(database, station(0.055, 0, stereo=stereo))
    check_position(reply["pose"], 0.055)
    require(reply["page"] == 1, "restart chose the wrong page")
    require(
        locate(database, station(0.018, 0, wrong=True, stereo=stereo))["pose"] is None,
        "restart accepted the decoy",
    )
    for extension in ("ply", "csv", "html", "rmap"):
        export(database, target / ("portable." + extension))
    with Store(target / "portable.rmap", readonly=True) as store:
        require(
            store.check()["frames"] == 49 and next(store.annotations())["page"] == 1,
            "portable backup incomplete",
        )
    return {
        "sensor": "stereo" if stereo else "rgbd",
        "frames": len(rows),
        "evictions": result["evictions"],
        "decoy": wrong["reason"],
        "decoy_inliers": proof["inliers"],
        "decoy_depth_conflict": proof["conflict"],
        "return_page": revisit["page"],
        "inliers": revisit["inliers"],
        "restart": reply["status"],
        "fidelity": revisit["fidelity"],
        "peak_rss_bytes": result["peak_rss_bytes"],
        "max_latency_ms": result["max_latency_ms"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--stereo", action="store_true")
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    cv2.ocl.setUseOpenCL(False)
    summary = challenge(args.directory, args.stereo)
    print(json.dumps(summary, indent=2, allow_nan=False))
