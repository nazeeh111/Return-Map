"""Compare standard and guided relocalization on recorded, chronologically later probes."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from align_returns import catalog, record_identity
from delayed import counts, opportunities
from identify_inputs import identify
from measure import provenance
from retention import predict, prefix
from score import reference, stats

from returnmap import Config, Store
from returnmap.model import peak_rss
from returnmap.recording import samples

# Size of even-frame prefix, spacing of later queries and offset within each interval.
PLANS = {"lounge": (1500, 5, 0), "kitti": (796, 10, 5), "bedroom": (1500, 30, 0)}


def trial(path, source, step, offset, guided):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    with Store(path, readonly=True) as store:
        created, cold, stop = catalog(store)
        rows = predict(store, source, created, cold, stop, 1, guided, later=(step, offset))
    return rows, peak_rss()


def describe(rows, created, cold, ref, outdoor, eligible, peak):
    evaluation = counts(rows, created, cold, ref, eligible, outdoor)
    valid = [r for r in rows if r.get("correct_cold")]
    positions = np.stack([ref[i][:3, 3] for i in created.values()])
    far = [
        r
        for r in rows
        if r["input"] in ref
        and np.min(np.linalg.norm(positions - ref[r["input"]][:3, 3], axis=1))
        > (40 if outdoor else 2)
    ]
    hard = sorted(far, key=lambda r: -r["similarity"])[:20]
    return {
        **evaluation,
        "peak_rss_bytes": peak,
        "second_pass": sum(r["guided"] for r in rows),
        "correct_cold": len(valid),
        "distant_queries": len(far),
        "distant_verified": sum(bool(r["page"]) for r in far),
        "hard_distant_queries": len(hard),
        "hard_distant_verified": sum(bool(r["page"]) for r in hard),
        "retrieval_ms": stats(r["retrieval_ms"] for r in rows),
        "correct_cold_through_render_ms": stats(r["through_render_ms"] for r in valid),
        "coverage_per_query": sum(r["fidelity"]["coverage"] for r in valid) / len(rows),
        **{
            key: stats(r["fidelity"][key] for r in valid)
            for key in ("psnr_db", "coverage", "depth_rmse_m")
        },
    }


def run(args):
    stop, step, offset = PLANS[args.route]
    result = provenance()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    path = args.catalog
    if path is None:
        path = args.out / "common.rmap"
        prefix(args.source, path, Config(policy="balanced"), stop)
    with Store(path, readonly=True) as store:
        created, cold, used = catalog(store)
        if used != stop or store.cfg != Config(policy="balanced"):
            raise ValueError("unexpected prefix length or configuration")
        result["anchor_bytes"] = store.scalar("SELECT sum(length(anchors)) FROM landmarks")
        result["appearance_bytes"] = store.scalar("SELECT sum(length(data)) FROM appearance")
    order = ["balanced", "guided"] if args.route != "kitti" else ["guided", "balanced"]
    rows, peaks = {}, {}
    for key in order:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            data, peaks[key] = pool.submit(
                trial, path, args.source, step, offset, key == "guided"
            ).result()
        (args.out / (key + ".json")).write_text(json.dumps(data, allow_nan=False))
        rows[key] = data

    # Everything below is offline evaluation. No reference or outcome is sent to the workers.
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )[args.route]
    identity = identify(args.route, args.source, args.reference)
    if any(expected[k] != v for k, v in identity.items()):
        raise ValueError("wrong recording or pose reference")
    with Store(path, readonly=True) as store:
        record_identity(store, args.source, stop)
    queries = list(range(stop + offset, expected["frames"], step))
    if any([r["input"] for r in predictions] != queries for predictions in rows.values()):
        raise ValueError("mismatched query schedule")
    if any(a["page"] and a["page"] != b["page"] for a, b in zip(rows["balanced"], rows["guided"])):
        raise ValueError("verified first-pass decision changed")
    timeline = [{"input": i, "time": s.time} for i, s in enumerate(samples(args.source))]
    ref = reference(args.route, args.reference, timeline)
    outdoor = args.route == "kitti"
    eligible = opportunities(created, cold, ref, set(queries), outdoor)
    methods = {
        k: describe(r, created, cold, ref, outdoor, eligible, peaks[k]) for k, r in rows.items()
    }
    # Report the diagnostic views that informed the repair separately.
    diagnosed = {1910, 1920, 1930} if args.route == "lounge" else set()
    for method, values in rows.items():
        methods[method]["diagnosed_recovered"] = sum(
            r["input"] in diagnosed and r.get("correct_cold", False) for r in values
        )
    return dict(
        result,
        route=args.route,
        identity=identity,
        order=order,
        prefix_frames=stop,
        step=step,
        offset=offset,
        later_queries=len(queries),
        opportunities=len(eligible),
        diagnosed_views=len(eligible & diagnosed),
        cold_pages=len(cold),
        methods=methods,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=PLANS)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--catalog", type=Path, help="reuse a matching balanced common.rmap from retention.py"
    )
    args = p.parse_args()
    summary = run(args)
    (args.out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False))
