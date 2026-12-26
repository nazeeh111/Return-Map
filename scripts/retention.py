"""Paired cold queries with a common prefix and strictly identical anchor capacity.

Build on even frames of a prefix. Query odd, withheld neighbours only after eviction.
Score a separate later stream of geographically novel candidates after all predictions.
No reference passes to the mapper, keyframe selector, or recognizer.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from identify_inputs import ROUTES, TUM, identify
from measure import provenance
from score import pose_error, reference, stats

from returnmap import Config, Mapper, Store
from returnmap.appearance import render
from returnmap.geometry import inverse
from returnmap.mapper import retrieve
from returnmap.model import peak_rss
from returnmap.recording import samples
from returnmap.store import checksum
from returnmap.vision import choose_anchors, observe

POLICIES = ("paging", "balanced", "distinct")


def prefix(source, path, cfg, stop):
    # Save which camera observations made it into the common map with odometry only.
    created, evicted = {}, set()
    with Mapper(path, cfg) as mapper:
        for i, item in enumerate(islice(samples(source), stop)):
            if i % 2:
                continue
            report = mapper.process(item.decode(cfg.input_pixels))
            if report["created"]:
                created[report["created"]] = i
            if report["evicted"]:
                evicted.add(report["evicted"])
        cold = evicted - set(mapper.cache)
    if not cold:
        raise ValueError("prefix has no evicted keyframes")
    return created, cold


def change_anchors(store, policy, source, created):
    # Leave every page transform, probe and appearance byte alone. Only replace the selected
    # anchor payload and its integrity code. Earlier IDs are the only eligible rivals.
    cfg = replace(store.cfg, policy=policy)
    timings = []
    indexes = {i: pid for pid, i in created.items()}
    with store.write():
        for i, item in enumerate(islice(samples(source), max(indexes) + 1)):
            if i not in indexes:
                continue
            page = indexes[i]
            obs = observe(item.decode(cfg.input_pixels), cfg)
            start = time.perf_counter()
            rivals = ()
            if policy == "distinct":
                ids = store.shortlist(obs.signature, 2, before=page - 2)
                rivals = (store.anchors(pid)[0] for pid in ids)
            picked = choose_anchors(obs, cfg, rivals)
            timings.append((time.perf_counter() - start) * 1000)
            cam, prior, probe = store.db.execute(
                "SELECT camera,anchors,probe FROM landmarks WHERE id=?", (page,)
            ).fetchone()
            blob = picked.tobytes()
            if len(blob) != len(prior):
                raise ValueError("unequal allocation")
            store.db.execute(
                "UPDATE landmarks SET anchors=?,checksum=? WHERE id=?",
                (blob, checksum(cam.encode(), blob, probe), page),
            )
    return timings


def predict(store, source, created, cold, stop, delta, guided=False, *, later=None, later_step=10):
    held = {created[pid] + delta: pid for pid in sorted(cold) if created[pid] + delta < stop}
    step, offset = later or (later_step, 0)
    if later:
        held = {}
    results = []
    for i, sample in enumerate(samples(source)):
        if i not in held and (i < stop or (i - stop) % step != offset):
            continue
        begin = time.perf_counter()
        obs = observe(sample.decode(store.cfg.input_pixels), store.cfg)
        detail = {}
        best, status = retrieve(store, obs, guided=guided, diagnostics=detail)
        elapsed = (time.perf_counter() - begin) * 1000
        pid = best[0] if best else None
        pred = best[1].pose.tolist() if best else None
        fidelity = None
        if best and (later or i in held):
            # Single-page reload, with no fusion of the withheld measurement.
            data = store.level(pid)
            result = render(obs.camera, best[2], [(store.pose(pid), data)])
            fidelity = result.compare(obs)
            del data, result
        end_ms = (time.perf_counter() - begin) * 1000
        top = store.shortlist(obs.signature, 1)[0]
        vector = store.scalar("SELECT vector FROM signatures WHERE id=?", (top,))
        similarity = float(np.frombuffer(vector, "<f4") @ obs.signature)
        results.append(
            {
                "input": i,
                "time": sample.time,
                "source": held.get(i),
                "page": pid,
                "status": status,
                "guided": bool(detail.get("guided_checks")),
                "projected": bool(pid and best[1].projected),
                "local": pred,
                "retrieval_ms": elapsed,
                "through_render_ms": end_ms,
                "similarity": similarity,
                "fidelity": fidelity,
            }
        )
    return results


def score(rows, created, cold, ref, route):
    indoor = route in (*TUM, "lounge", "bedroom")
    xyz = np.array([ref[i][:3, 3] for i in created.values() if i in ref])
    # Count all predictions. An unmatched timestamp cannot turn a response
    # into a hit, an incorrect pose, or a refusal. Nor can we certify a query
    # far from every mapped page if even one page has no reference.
    missing_origins = len(created) - len(xyz)
    positives = [r for r in rows if r["source"]]
    later = [r for r in rows if not r["source"]]
    comparable = [r for r in later if not missing_origins and r["input"] in ref]
    far = [
        r
        for r in comparable
        if np.min(np.linalg.norm(xyz - ref[r["input"]][:3, 3], axis=1)) > (2.0 if indoor else 40.0)
    ]
    hardest = sorted(far, key=lambda r: -r["similarity"])[:20]
    correct = []
    wrong = warm = unscored = 0
    for r in positives:
        p = r["page"]
        if not p:
            continue
        if r["input"] not in ref or created[p] not in ref:
            unscored += 1
            continue
        truth = inverse(ref[created[p]]) @ ref[r["input"]]
        t, a = pose_error(r["local"], truth)
        if route == "karlsruhe":
            # Navigation frame axes differ. Score selected place only, not the estimated rotation.
            plausible = np.linalg.norm(truth[:3, 3]) <= 7
        else:
            plausible = t <= (0.25 if indoor else 3.0) and a <= 12.0
        if not plausible:
            wrong += 1
        elif p in cold:
            r["correct_cold"] = True
            correct.append(r)
        else:
            warm += 1
    return {
        "withheld": len(positives),
        "correct_cold": len(correct),
        "wrong_accepts": wrong,
        "unscored_accepts": unscored,
        "missing_page_references": missing_origins,
        "distance_unscored": len(later) - len(comparable),
        "warm_choices": warm,
        "abstained": sum(r["page"] is None for r in positives),
        "novel": len(far),
        "novel_accepts": sum(r["page"] is not None for r in far),
        "hard_novel": len(hardest),
        "hard_novel_accepts": sum(r["page"] is not None for r in hardest),
        "held_retrieval_ms": stats(r["retrieval_ms"] for r in positives),
        "later_retrieval_ms": stats(r["retrieval_ms"] for r in later),
        "success_through_render_ms": stats(r["through_render_ms"] for r in correct),
        "coverage_per_withheld": sum(r["fidelity"]["coverage"] for r in correct) / len(positives)
        if positives
        else None,
        "depth_rmse_m": stats(r["fidelity"]["depth_rmse_m"] for r in correct),
        "covered_psnr_db": stats(r["fidelity"]["psnr_db"] for r in correct),
    }


def measure_one(policy, source, out, stop, delta, created, cold, guided):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    target = out / (policy + ".rmap")
    with Store(out / "common.rmap", readonly=True) as common:
        common.backup(target)
    with Store(target) as store:
        selection = change_anchors(store, policy, source, created)
        rows = predict(store, source, created, cold, stop, delta, guided)
        return rows, {
            "anchor_bytes": store.scalar("SELECT sum(length(anchors)) FROM landmarks"),
            "appearance_bytes": store.scalar("SELECT sum(length(data)) FROM appearance"),
            "observation_slots": len(created),
            "selection_ms": stats(selection),
            "peak_rss_bytes": peak_rss(),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=ROUTES)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--delta", type=int, default=1)
    p.add_argument("--anchors", type=int, default=240)
    p.add_argument("--guided", action="store_true", help="allow a second, guided geometric pass")
    args = p.parse_args()
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )[args.route]
    if not 2 <= args.stop < expected["frames"]:
        raise ValueError("prefix must leave observations for later queries")
    version = provenance()
    if args.delta < 1 or args.delta % 2 != 1:
        raise ValueError("holdout must have an odd, positive offset")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = Config(anchors=args.anchors)
    path = args.out / "common.rmap"
    created, cold = prefix(args.source, path, cfg, args.stop)
    predictions = {}
    results = {}
    for policy in POLICIES:
        # A new process per policy keeps other policies' prediction buffers out of peak RSS.
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows, metrics = pool.submit(
                measure_one,
                policy,
                args.source,
                args.out,
                args.stop,
                args.delta,
                created,
                cold,
                args.guided,
            ).result()
        predictions[policy] = rows
        results[policy] = metrics
        (args.out / (policy + ".json")).write_text(json.dumps(rows, allow_nan=False))
    if len({(r["anchor_bytes"], r["appearance_bytes"]) for r in results.values()}) != 1:
        raise ValueError("retained byte counts differ")
    # This is the first read of external poses.
    identity = identify(args.route, args.source, args.reference)
    if any(expected[k] != v for k, v in identity.items()):
        raise ValueError("sensors or reference differ from the pinned recording")
    reference_rows = list(predictions["balanced"])
    for i, sample in enumerate(islice(samples(args.source), args.stop)):
        if i % 2 == 0:
            reference_rows.append({"input": i, "time": sample.time})
    ref = reference(args.route, args.reference, reference_rows)
    for policy, rows in predictions.items():
        results[policy].update(score(rows, created, cold, ref, args.route))
    outcomes = {
        policy: {r["input"] for r in rows if r.get("correct_cold")}
        for policy, rows in predictions.items()
    }
    balanced, distinct = outcomes["balanced"], outcomes["distinct"]
    summary = {
        **version,
        "identity": identity,
        "paired": {
            "both": len(balanced & distinct),
            "balanced_only": len(balanced - distinct),
            "distinct_only": len(distinct - balanced),
            "neither": results["balanced"]["withheld"] - len(balanced | distinct),
        },
        "route": args.route,
        "prefix_frames": args.stop,
        "cold_pages": len(cold),
        "anchors_per_page": args.anchors,
        "delta": args.delta,
        "guided": args.guided,
        "methods": results,
    }
    (args.out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
