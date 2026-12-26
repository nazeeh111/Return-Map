"""Compare three read-only searches on identical, already evicted 64-anchor pages.

Workers see only sensor images and the frozen map. Every probe starts without
motion state. Record all predictions before reading the separate pose reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2
from align_returns import catalog, record_identity
from delayed import counts, opportunities
from identify_inputs import KITTI, identify
from measure import provenance
from retention import predict, prefix, score
from score import reference, stats
from study import PREFIX, ROOT

from returnmap import Config, Store, vision
from returnmap.model import peak_rss
from returnmap.recording import samples

METHODS = ("balanced", "mutual", "guided")


def run_worker(path, source, method, step):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    # In a fresh process, disable only the added fit to isolate its effect.
    control = (
        patch.object(vision, "_projected_fit", new=lambda *_: None)
        if method == "mutual"
        else nullcontext()
    )
    with Store(path, readonly=True) as db, control:
        created, cold, stop = catalog(db)
        rows = predict(db, source, created, cold, stop, 5, method != "balanced", later_step=step)
    return rows, peak_rss()


def evaluate(rows, created, cold, ref, route, eligible):
    held = [r for r in rows if r["source"]]
    later = [r for r in rows if not r["source"]]
    summary = score(rows, created, cold, ref, route)
    # Capture attribution before scoring the later predictions.
    summary.update(
        second_pass=sum(r["guided"] for r in held),
        projected_verified=sum(r["projected"] for r in held),
        projected_correct=sum(r["projected"] and r.get("correct_cold", False) for r in held),
        held_through_render_ms=stats(r["through_render_ms"] for r in held),
        later_second_pass=sum(r["guided"] for r in later),
        later_projected_verified=sum(r["projected"] for r in later),
    )
    if route != "karlsruhe":
        summary["later"] = counts(later, created, cold, ref, eligible, route in KITTI)
    return summary


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def failed_prefix(route, source, reference_file, catalog_path):
    """Keep a failed prerequisite distinct from a scored retrieval experiment."""
    stop = PREFIX[route]
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[route]
    cfg = Config(anchors=64)
    with Store(catalog_path, readonly=True) as db:
        if db.cfg != cfg:
            raise ValueError("expected the 64-anchor balanced prefix")
        check = db.check()
        summary = db.summary()
        if (
            check["frames"] != stop // 2
            or check["pages"] > cfg.pages
            or summary["evictions"]
            or summary["segments"] != 1
        ):
            raise ValueError("prefix incomplete or contains evictions")
        record_identity(db, source, stop)
    identity = identify(route, source, reference_file)
    if any(expected[k] != v for k, v in identity.items()):
        raise ValueError("wrong recording or reference")
    return {
        "route": route,
        "identity": identity,
        "status": "no_eviction",
        "prefix_frames": stop,
        "anchors_per_page": cfg.anchors,
        "capacity": cfg.pages,
        "receipts": check["frames"],
        "pages": check["pages"],
        "tracked": summary["posed"],
        "lost": summary["status"]["lost"],
        "evictions": summary["evictions"],
        "longest_loss": summary["longest_loss_frames"],
        "queries": 0,
    }


def run(args):
    route = args.route
    stop = PREFIX[route]
    step = 30 if route == "bedroom" else 10
    cfg = Config(anchors=64, background_flow=args.background_flow)
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[route]
    result = provenance()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.catalog
    if path is None:
        path = args.out / "common.rmap"
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        cv2.setRNGSeed(42)
        prefix(args.source, path, cfg, stop)
    before = digest(path)
    with Store(path, readonly=True) as db:
        created, cold, used = catalog(db)
        if used != stop or db.cfg != cfg:
            raise ValueError("requires the balanced 64-anchor prefix")
        result["prefix_summary"] = db.summary()
        result["background_flow"] = cfg.background_flow
        anchors = db.scalar("SELECT sum(length(anchors)) FROM landmarks")
        appearance = db.scalar("SELECT sum(length(data)) FROM appearance")
    held = sorted(created[pid] + 5 for pid in cold if created[pid] + 5 < stop)
    later = list(range(stop, expected["frames"], step))
    order = METHODS[::-1] if route in ("karlsruhe", *KITTI) else METHODS
    rows, peaks = {}, {}
    for method in order:
        print(f"Starting {method}", flush=True)
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            data, peaks[method] = pool.submit(run_worker, path, args.source, method, step).result()
        if [r["input"] for r in data] != held + later:
            raise ValueError("unexpected query schedule")
        (args.out / (method + ".json")).write_text(json.dumps(data, allow_nan=False))
        rows[method] = data
    if digest(path) != before:
        raise RuntimeError("query changed the map")
    # Check the complete feed and prefix before reading any pose labels.
    identity = identify(route, args.source, args.reference)
    if any(expected[k] != v for k, v in identity.items()):
        raise ValueError("wrong recording or reference")
    with Store(path, readonly=True) as db:
        record_identity(db, args.source, stop)
    timeline = [{"input": i, "time": f.time} for i, f in enumerate(samples(args.source))]
    ref = reference(route, args.reference, timeline)
    eligible = (
        None
        if route == "karlsruhe"
        else opportunities(created, cold, ref, set(later), route in KITTI)
    )
    outcomes = {}
    for name, queries in rows.items():
        if any(a["page"] and a["page"] != b["page"] for a, b in zip(rows["balanced"], queries)):
            raise RuntimeError("an accepted first pass changed")
        outcomes[name] = evaluate(queries, created, cold, ref, route, eligible)
        outcomes[name]["peak_rss_bytes"] = peaks[name]
    successes = {
        k: {r["input"] for r in v if r["source"] and r.get("correct_cold")} for k, v in rows.items()
    }
    return dict(
        result,
        route=route,
        identity=identity,
        shared_map_sha256=before,
        prefix_frames=stop,
        delta=5,
        anchors_per_page=64,
        anchor_bytes=anchors,
        appearance_bytes=appearance,
        reservations=cfg.plan,
        cold_pages=len(cold),
        order=order,
        later_step=step,
        later_queries=len(later),
        opportunities=None if eligible is None else len(eligible),
        gained_vs_mutual=len(successes["guided"] - successes["mutual"]),
        lost_vs_mutual=len(successes["mutual"] - successes["guided"]),
        methods=outcomes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=PREFIX)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--catalog", type=Path, help="reuse a 64-slot common.rmap prefix")
    p.add_argument(
        "--check-empty",
        action="store_true",
        help="audit a stopped prefix with no evictions in the existing output directory",
    )
    p.add_argument(
        "--background-flow",
        action="store_true",
        help="use the moving-foreground trial when building the common prefix",
    )
    args = p.parse_args()
    if args.check_empty:
        if args.background_flow:
            p.error("--check-empty is for the original balanced prefix")
        if args.catalog or not (args.out / "common.rmap").is_file():
            p.error("--check-empty needs the prefix output directory and no --catalog")
        result = failed_prefix(args.route, args.source, args.reference, args.out / "common.rmap")
    else:
        result = run(args)
    with (args.out / "scores.json").open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))
