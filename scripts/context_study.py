"""Compare the two public query renderers on one verified 64-anchor catalog.

No worker sees references, query outcomes or future sensor images. Full
predictions stay in the private experiment directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from align_returns import catalog, record_identity
from delayed import opportunities
from identify_inputs import KITTI, identify
from limited import digest
from measure import provenance
from score import pose_error, reference, stats
from study import PREFIX, ROOT, require

from returnmap import Config, Store, locate_and_render
from returnmap.geometry import inverse
from returnmap.model import peak_rss
from returnmap.recording import samples


def primary_digest(image):
    """Hash the original support and all values on that support."""
    mask = image.measured
    if image.supplemental is not None:
        require(not np.any(image.supplemental & ~mask), "unsupported context")
        mask = mask & ~image.supplemental
    checksum = hashlib.sha256(mask.tobytes())
    for field in (image.rgb, image.depth, image.uncertainty):
        checksum.update(field[mask].tobytes())
    return checksum.hexdigest()


def measure(path, source, indices, destination, context):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    with Store(path, readonly=True) as store:
        limit = store.cfg.input_pixels
    with destination.open("x") as out:
        for i, sample in enumerate(samples(source)):
            if i not in indices:
                continue
            start, cpu = time.perf_counter(), time.process_time()
            frame = sample.decode(limit)
            reply, image = locate_and_render(path, frame, guided=True, context=context)
            ms = (time.perf_counter() - start) * 1000
            cpu_ms = (time.process_time() - cpu) * 1000
            del frame
            require(not reply.get("context_interrupted"), "map changed during lookup")
            row = {k: reply[k] for k in ("page", "pose", "status")}
            row.update(input=i, latency_ms=ms, cpu_ms=cpu_ms, read_bytes=0)
            if image is not None:
                extras = reply.get("context", [])
                row.update(
                    checksum=primary_digest(image),
                    primary=reply.get("primary_fidelity", reply["fidelity"]),
                    combined=reply["fidelity"],
                    added=reply.get("supplemental_fidelity"),
                    read_bytes=reply["appearance_bytes"]
                    + sum(a["appearance_bytes"] for a in extras),
                    neighbors=len(extras),
                )
                if context:
                    require(
                        row["neighbors"] <= 2
                        and row["primary"]["pixels"] + row["added"]["pixels"]
                        == row["combined"]["pixels"],
                        "invalid supplement",
                    )
                require(reply["pose"] is not None, "render after refusal")
            else:
                require(reply["pose"] is None, "missing render")
            del image
            print(json.dumps(row, allow_nan=False), file=out)
    return peak_rss()


def check_pairs(rows, indices):
    expected = sorted(indices)
    for arm in rows.values():
        require([r["input"] for r in arm] == expected, "incomplete query schedule")
    for a, b in zip(rows["single"], rows["context"]):
        require(
            all(a.get(k) == b.get(k) for k in ("page", "pose", "status", "checksum", "primary")),
            "changed decision or original surface",
        )
        require(a["read_bytes"] <= b["read_bytes"], "missing matched page")


def classify(rows, store, route, created, cold, poses):
    for row in rows:
        i, page = row["input"], row["page"]
        if page is None:
            row["outcome"] = "refused"
            continue
        if i not in poses or created[page] not in poses:
            row["outcome"] = "unscored"
            continue
        truth = inverse(poses[created[page]]) @ poses[i]
        if route == "karlsruhe":
            valid = np.linalg.norm(truth[:3, 3]) <= 7.0
        else:
            local = inverse(store.pose(page)) @ np.asarray(row["pose"])
            t, a = pose_error(local, truth)
            valid = t <= (3 if route in KITTI else 0.25) and a <= 12
        row["outcome"] = "wrong" if not valid else ("correct_cold" if page in cold else "warm")


def quality(rows, key):
    return {
        metric: stats(r[key][metric] for r in rows)
        for metric in ("coverage", "psnr_db", "depth_rmse_m")
    }


def comparison(rows, indices, eligible):
    arms = {key: [r for r in data if r["input"] in indices] for key, data in rows.items()}
    extended = arms["context"]
    hits = [r for r in extended if r["outcome"] == "correct_cold"]
    result = {
        key: sum(r["outcome"] == key for r in extended)
        for key in ("correct_cold", "refused", "wrong", "unscored", "warm")
    }
    result.update(
        queries=len(indices),
        extra_views=sum(r["added"]["pixels"] > 0 for r in hits),
        eligible=len(eligible),
        eligible_hits=sum(r["input"] in eligible for r in hits),
        original=quality(hits, "primary"),
        extended=quality(hits, "combined"),
        added=quality(hits, "added"),
        coverage_per_query={
            key: sum(r[key]["coverage"] for r in hits) / len(indices)
            for key in ("primary", "combined")
        },
        methods={
            k: {
                "latency_ms": stats(r["latency_ms"] for r in data),
                "cpu_ms": stats(r["cpu_ms"] for r in data),
                "read_bytes": sum(r["read_bytes"] for r in data),
                "neighbor_reads": sum(r.get("neighbors", 0) for r in data),
            }
            for k, data in arms.items()
        },
    )
    return result


def run(args):
    route, path = args.route, args.catalog
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[route]
    meta = provenance()
    before = digest(path)
    with Store(path, readonly=True) as db:
        created, cold, stop = catalog(db)
        require(
            db.cfg == Config(anchors=64, background_flow=route == "walk") and stop == PREFIX[route],
            "wrong balanced prefix",
        )
    held = {created[p] + 5 for p in cold if created[p] + 5 < stop}
    step = 30 if route == "bedroom" else 10
    later = set(range(stop, expected["frames"], step))
    require(held and later, "missing queries")
    args.out.mkdir(parents=True, exist_ok=False)
    order = ["context", "single"] if route in ("karlsruhe", *KITTI) else ["single", "context"]
    peaks = {}
    for arm in order:
        print("Starting", arm, flush=True)
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            peaks[arm] = pool.submit(
                measure,
                path,
                args.source,
                held | later,
                args.out / (arm + ".jsonl"),
                arm == "context",
            ).result()
    require(digest(path) == before, "changed map")
    identity = identify(route, args.source, args.reference)
    require(all(expected[k] == v for k, v in identity.items()), "wrong input or reference")
    rows = {
        k: [json.loads(line) for line in (args.out / (k + ".jsonl")).read_text().splitlines()]
        for k in order
    }
    check_pairs(rows, held | later)
    timeline = [{"input": i, "time": s.time} for i, s in enumerate(samples(args.source))]
    poses = reference(route, args.reference, timeline)
    with Store(path, readonly=True) as db:
        record_identity(db, args.source, stop)
        classify(rows["context"], db, route, created, cold, poses)
    eligible = (
        set()
        if route == "karlsruhe"
        else opportunities(created, cold, poses, later, route in KITTI)
    )
    return dict(
        meta,
        route=route,
        identity=identity,
        prefix_frames=stop,
        shared_map_sha256=before,
        peak_rss_bytes=peaks,
        order=order,
        matched_queries=len(held | later),
        held=comparison(rows, held, set()),
        later=comparison(rows, later, eligible),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=PREFIX)
    for key in ("source", "reference", "catalog", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = run(args)
    with (args.out / "scores.json").open("x") as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(args.route, result["matched_queries"], "paired queries")
