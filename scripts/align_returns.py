"""Paired verification with and without direct alignment on the same evicted pages.

Use the balanced common.rmap emitted by retention.py. Neither worker receives a
trajectory, held-out answers or the other worker's predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from identify_inputs import KITTI, ROUTES, TUM, identify
from measure import provenance
from score import pose_error, reference, stats

from returnmap import Store
from returnmap.appearance import render
from returnmap.geometry import inverse
from returnmap.mapper import fingerprint, refine_verified, retrieve
from returnmap.model import peak_rss
from returnmap.recording import samples
from returnmap.vision import observe


def catalog(store):
    if store.cfg.policy != "balanced":
        raise ValueError("use a balanced common map from retention.py")
    created, resident = {}, set()
    count = 0
    for row in store.trajectory():
        if row["segment"] != 1:
            raise ValueError("expected a single even-frame prefix")
        count += 1
        if row["created"]:
            created[row["created"]] = 2 * (row["frame"] - 1)
        if row["evicted"]:
            resident.remove(row["evicted"])
        if row["page"]:
            resident.add(row["page"])
        if len(resident) != row["resident_pages"]:
            raise ValueError("cache transitions do not agree with the map")
    cold = set(created) - resident
    if not cold:
        raise ValueError("no evicted page")
    return created, cold, count * 2


def predict(path, source, delta, refine):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    rows = []
    with Store(path, readonly=True) as store:
        created, cold, stop = catalog(store)
        holdout = {created[p] + delta for p in cold if created[p] + delta < stop}
        for i, sample in enumerate(islice(samples(source), stop)):
            if i not in holdout:
                continue
            start = time.perf_counter()
            cpu = time.process_time()
            obs = observe(sample.decode(store.cfg.input_pixels), store.cfg)
            best, status = retrieve(store, obs)
            row = {"input": i, "time": sample.time, "page": None, "status": status}
            if best:
                page, fit, _ = best
                local = fit.pose
                data = store.level(page)
                if refine:
                    tick = time.perf_counter()
                    local, detail = refine_verified(store, obs, page, local, data)
                    row["alignment_ms"] = (time.perf_counter() - tick) * 1000
                    row["applied"] = detail["applied"]
                image = render(obs.camera, local, ((np.eye(4), data),))
                row.update(page=page, local=local.tolist(), **image.compare(obs))
                del image, data
            row["cpu_ms"] = (time.process_time() - cpu) * 1000
            row["latency_ms"] = (time.perf_counter() - start) * 1000
            rows.append(row)
    return rows, peak_rss()


def record_identity(store, source, stop):
    """Outside the timed workers, prove the supplied map is this route's even prefix."""
    ev = store.db.execute("SELECT stamp,digest FROM events ORDER BY id")
    timeline = []
    for i, sample in enumerate(islice(samples(source), stop)):
        if i % 2:
            continue
        stamp, digest = next(ev)
        if stamp != sample.time or fingerprint(sample.decode(store.cfg.input_pixels)) != digest:
            raise ValueError("common map receipts differ from the recorded prefix")
        timeline.append({"time": sample.time, "input": i})
    if len(timeline) * 2 != stop:
        raise ValueError("incomplete common prefix")
    return timeline


def evaluate(rows, created, cold, ref, route):
    accepted = [r for r in rows if r["page"] in cold]
    for row in accepted:
        source = created[row["page"]]
        if source not in ref or row["input"] not in ref or route == "karlsruhe":
            continue
        truth = inverse(ref[source]) @ ref[row["input"]]
        t, a = pose_error(row["local"], truth)
        row.update(
            translation_m=t,
            rotation_deg=a,
            correct=t <= (3 if route in KITTI else 0.25) and a <= 12,
        )
    return {
        "offered": len(rows),
        "refused": sum(not r["page"] for r in rows),
        "warm": sum(bool(r["page"]) and r["page"] not in cold for r in rows),
        "accepted_cold": len(accepted),
        "scored_cold": sum("correct" in r for r in accepted),
        "correct": sum(bool(r.get("correct")) for r in accepted),
        "wrong": sum(r.get("correct") is False for r in accepted),
        "alignment_applied": sum(bool(r.get("applied")) for r in accepted),
        "all_latency_ms": stats(r["latency_ms"] for r in rows),
        **{
            k: stats(r.get(k) for r in accepted)
            for k in (
                "translation_m",
                "rotation_deg",
                "psnr_db",
                "depth_rmse_m",
                "coverage",
                "latency_ms",
                "cpu_ms",
                "alignment_ms",
            )
        },
    }


def compare(plain, aligned, cold):
    if [(r["input"], r["page"]) for r in plain] != [(r["input"], r["page"]) for r in aligned]:
        raise ValueError("different candidate decisions")
    pairs = [(p, q) for p, q in zip(plain, aligned) if p["page"] in cold]
    report = {}
    for key in (
        "translation_m",
        "rotation_deg",
        "psnr_db",
        "depth_rmse_m",
        "coverage",
        "latency_ms",
    ):
        diffs = [
            q[key] - p[key] for p, q in pairs if p.get(key) is not None and q.get(key) is not None
        ]
        if diffs:
            report[key] = {
                "increased": sum(d > 1e-8 for d in diffs),
                "decreased": sum(d < -1e-8 for d in diffs),
                "difference": stats(diffs),
            }
    return report


def run(args):
    if args.delta <= 0 or args.delta % 2 == 0:
        raise ValueError("choose an odd positive offset")
    args.output.mkdir(parents=True, exist_ok=False)
    version = provenance()
    with Store(args.catalog, readonly=True) as store:
        created, cold, stop = catalog(store)
        anchors = store.cfg.anchors
        plan = store.reservations
    rows, peaks = {}, {}
    order = ["seed", "aligned"] if args.route in (*TUM, *KITTI) else ["aligned", "seed"]
    for method in order:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows[method], peaks[method] = pool.submit(
                predict, args.catalog, args.source, args.delta, method == "aligned"
            ).result()
        (args.output / (method + ".json")).write_text(json.dumps(rows[method], allow_nan=False))
    # No scoring information is loaded until both independent predictions have been saved.
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )[args.route]
    identity = identify(args.route, args.source, args.reference)
    if any(expected[k] != v for k, v in identity.items()):
        raise ValueError("input or reference hash mismatch")
    with Store(args.catalog, readonly=True) as store:
        timeline = record_identity(store, args.source, stop)
    ref = reference(args.route, args.reference, timeline + rows["seed"])
    digest = hashlib.sha256()
    with args.catalog.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    methods = {
        key: dict(evaluate(r, created, cold, ref, args.route), peak_rss_bytes=peaks[key])
        for key, r in rows.items()
    }
    return {
        **version,
        "route": args.route,
        "identity": identity,
        "anchors_per_page": anchors,
        "prefix_frames": stop,
        "delta": args.delta,
        "order": order,
        "reservations": plan,
        "shared_map_sha256": digest.hexdigest(),
        "shared_map_bytes": args.catalog.stat().st_size,
        "methods": methods,
        "paired": compare(rows["seed"], rows["aligned"], cold),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=ROUTES)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--delta", type=int, default=1)
    args = p.parse_args()
    summary = run(args)
    (args.output / "scores.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps(summary, allow_nan=False))
