"""Matched color ablation. Rebuild both maps from pixels and verify every non-color field."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from align_returns import catalog, compare, evaluate, predict, record_identity
from identify_inputs import identify
from measure import provenance
from retention import prefix
from score import reference

from returnmap import Config, Store

PREFIXES = {"tum": 360, "karlsruhe": 186, "lounge": 1500, "kitti": 796, "bedroom": 1500}


def fingerprint(store):
    """Hash the map structure, poses, anchors, probes and both levels, ignoring only RGB."""
    digest = hashlib.sha256()
    for row in store.db.execute(
        "SELECT id,created,parent,world,revision,vector,camera,anchors,probe FROM poses "
        "JOIN signatures USING(id) JOIN landmarks USING(id) ORDER BY id"
    ):
        digest.update(str(row[:3]).encode())
        digest.update(row[3])
        digest.update(str(row[4]).encode())
        digest.update(row[5])
        digest.update(row[6].encode())
        digest.update(row[7])
        digest.update(row[8])
        for level in (0, 1):
            data = store.level(row[0], level).copy()
            data["rgb"] = 0
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
    return digest.hexdigest()


def worker(path, source, stop, filtered):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    start = time.perf_counter()
    cpu = time.process_time()
    prefix(source, path, Config(filter_color=filtered), stop)
    cpu_ms = 1000 * (time.process_time() - cpu)
    wall_ms = 1000 * (time.perf_counter() - start)
    rows, peak = predict(path, source, 1, False)
    with Store(path, readonly=True) as store:
        return rows, {
            "peak_rss_bytes": peak,
            "prefix_cpu_ms": cpu_ms,
            "prefix_wall_ms": wall_ms,
            "disk_bytes": path.stat().st_size,
            "geometry_and_anchors_sha256": fingerprint(store),
            "anchor_bytes": store.scalar("SELECT sum(length(anchors)) FROM landmarks"),
            "appearance_bytes": store.scalar("SELECT sum(length(data)) FROM appearance"),
        }


def run(args):
    stop = PREFIXES[args.route]
    args.out.mkdir(parents=True, exist_ok=False)
    version = provenance()
    rows, methods = {}, {}
    order = ["filtered", "point"] if args.route in ("tum", "lounge") else ["point", "filtered"]
    for name in order:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            samples, summary = pool.submit(
                worker, args.out / (name + ".rmap"), args.source, stop, name == "filtered"
            ).result()
        (args.out / (name + ".json")).write_text(json.dumps(samples, allow_nan=False))
        rows[name], methods[name] = samples, summary
    for key in ("geometry_and_anchors_sha256", "anchor_bytes", "appearance_bytes"):
        if methods["point"][key] != methods["filtered"][key]:
            raise ValueError(f"unequal map control: {key}")
    for a, b in zip(rows["point"], rows["filtered"], strict=True):
        for field in (
            "input",
            "time",
            "status",
            "page",
            "local",
            "coverage",
            "depth_rmse_m",
            "pixels",
        ):
            if a.get(field) != b.get(field):
                raise ValueError(f"non-color difference on paired query: {field}")
    # Only after both processes exit, check sensor identity and score against the reference.
    identity = identify(args.route, args.source, args.reference)
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )[args.route]
    if any(expected[k] != v for k, v in identity.items()):
        raise ValueError("different input or reference")
    with Store(args.out / "point.rmap", readonly=True) as store:
        created, cold, used = catalog(store)
        timeline = record_identity(store, args.source, used)
    ref = reference(args.route, args.reference, timeline + rows["point"])
    for key, values in rows.items():
        methods[key].update(evaluate(values, created, cold, ref, args.route))
    return {
        **version,
        "route": args.route,
        "prefix_frames": stop,
        "order": order,
        "identity": identity,
        "methods": methods,
        "paired": compare(rows["point"], rows["filtered"], cold),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=PREFIXES)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = run(args)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))
