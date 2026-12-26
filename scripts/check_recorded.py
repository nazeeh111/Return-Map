"""Reproduce an eviction, lookalike and a real later return on Stanford Lounge.

This is a regression test selected from the recorded results. It is not a blind
estimate. Never publish the resulting map. Probe indices are zero based.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from align_returns import catalog, record_identity
from delayed import opportunities
from identify_inputs import identify
from limited import digest
from measure import provenance
from retention import prefix
from score import pose_error, reference

from returnmap import Config, Live, Store, locate_and_render
from returnmap.geometry import inverse
from returnmap.recording import samples
from returnmap.vision import observe

# The odd neighbour of an evicted page, a true later return, and a distant
# observation with high thumbnail similarity to the first of these pages.
NEIGHBOUR, RETURN, LOOKALIKE = 907, 1925, 2845
STOP = 1500


def predict(path, source):
    before = digest(path)
    with Store(path, readonly=True) as db:
        checked = db.check()
        created, cold, stop = catalog(db)
        if stop != STOP or db.cfg != Config():
            raise ValueError("requires a default, even-input Lounge prefix")
        record_identity(db, source, stop)
        evicted = {row["evicted"] for row in db.trajectory() if row["evicted"]}
        if not cold <= evicted:
            raise RuntimeError("missing eviction history")
    results = {}
    for i, sample in enumerate(samples(source)):
        if i not in (LOOKALIKE, NEIGHBOUR, RETURN):
            continue
        frame = sample.decode()
        # Each call opens a new read-only session, with no previous pose.
        reply, image = locate_and_render(path, frame, guided=True)
        with Store(path, readonly=True) as db:
            signature = observe(frame, db.cfg).signature
            first = db.shortlist(signature, 1)[0]
            vector = db.scalar("SELECT vector FROM signatures WHERE id=?", (first,))
            page = reply["page"]
            result = {
                "input": i,
                "top_thumbnail": first,
                "similarity": float(signature @ np.frombuffer(vector, "<f4")),
                "status": reply["status"],
                "page": page,
                "measured_pixels": 0 if image is None else int(image.measured.sum()),
            }
            if page is None:
                if reply["pose"] is not None or image is not None:
                    raise RuntimeError("a refusal invented a pose or rendered a page")
            else:
                if page not in cold or not result["measured_pixels"]:
                    raise RuntimeError("response did not recover a cold surface")
                result["local"] = inverse(db.pose(page)) @ np.asarray(reply["pose"])
                result["origin"] = created[page]
                result["inliers"] = reply["inliers"]
            results[i] = result
        del frame, image
    if set(results) != {LOOKALIKE, NEIGHBOUR, RETURN} or digest(path) != before:
        raise RuntimeError("incomplete probe set or modified map")
    return checked["frames"], created, cold, results


def verify(poses, created, cold, results):
    wrong, near, later = (results[i] for i in (LOOKALIKE, NEIGHBOUR, RETURN))
    nearest = min(
        np.linalg.norm(poses[LOOKALIKE][:3, 3] - poses[i][:3, 3]) for i in created.values()
    )
    wrong["nearest_reference_m"] = float(nearest)
    if (
        nearest <= 2
        or wrong["page"] is not None
        or wrong["top_thumbnail"] != near["page"]
        or wrong["similarity"] < 0.65
    ):
        raise RuntimeError("lookalike test failed")
    if near.get("origin") != NEIGHBOUR - 1:
        raise RuntimeError("wrong neighbour")
    if RETURN not in opportunities(created, cold, poses, {RETURN}, False):
        raise RuntimeError("no departure and later return")
    for row in (near, later):
        if row["page"] is None:
            raise RuntimeError("missed a known return")
        truth = inverse(poses[row["origin"]]) @ poses[row["input"]]
        t, a = pose_error(row.pop("local"), truth)
        if t > 0.25 or a > 12:
            raise RuntimeError("wrong place or pose")
        row.update(translation_m=t, rotation_deg=a)
    return {"lookalike": wrong, "withheld_neighbour": near, "later_return": later}


def live_segment(path, source, target, expected_page):
    """Rebase two recorded inputs on a fresh clock for a worker regression."""
    before = digest(path)
    with Store(path, readonly=True) as db:
        previous = db.last_event()[0]
        db.backup(target)
    probes = {i: s for i, s in enumerate(samples(source)) if i in (NEIGHBOUR, LOOKALIKE)}
    with Live(target, segment=True) as worker:
        decoy = replace(probes[LOOKALIKE].decode(), time=0.0)
        bad = worker.submit(decoy, evaluate=True).result()
        if bad["status"] != "lost" or bad["pose"] is not None or bad["fidelity"] is not None:
            raise RuntimeError("lookalike created a pose or render in the new stream")
        del decoy
        actual = replace(probes[NEIGHBOUR].decode(), time=0.1)
        good = worker.submit(actual, evaluate=True).result()
        if good["status"] != "relocalized" or good["page"] != expected_page or not good["cold"]:
            raise RuntimeError("new stream did not relocalize to the evicted page")
        if not worker.submit(actual).result()["duplicate"]:
            raise RuntimeError("new stream repeated a commit")
    stats = worker.stats()
    with Live(target) as restarted:
        if not restarted.submit(actual).result()["duplicate"]:
            raise RuntimeError("reopened stream forgot its cursor")
    with Store(target, readonly=True) as db:
        if db.check()["frames"] != previous + 2 or db.summary()["segments"] != 2:
            raise RuntimeError("unexpected segment or receipt count")
    if digest(path) != before or not (
        stats["committed"] == 2
        and stats["cold_matches"] == stats["lost"] == stats["duplicates"] == 1
    ):
        raise RuntimeError("live check changed the catalog or miscounted receipts")
    return {
        "order": [LOOKALIKE, NEIGHBOUR, NEIGHBOUR],
        "page": expected_page,
        "retry_at_restart": True,
        "worker": stats,
    }


def run(source, poses_file, out, existing=None):
    version = provenance()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    out.mkdir(parents=True, exist_ok=False)
    path = existing or out / "common.rmap"
    if existing is None:
        prefix(source, path, Config(), STOP)
    frames, created, cold, predictions = predict(path, source)
    new_stream = live_segment(path, source, out / "live.rmap", predictions[NEIGHBOUR]["page"])
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )["lounge"]
    identity = identify("lounge", source, poses_file)
    if any(expected[k] != value for k, value in identity.items()):
        raise ValueError("different recording or reference")
    poses = reference("lounge", poses_file, [])
    result = dict(
        version,
        identity=identity,
        frames=frames,
        cold_pages=len(cold),
        map_unchanged=True,
        live_segment=new_stream,
        **verify(poses, created, cold, predictions),
    )
    (out / "scores.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--catalog", type=Path, help="reuse the primary balanced common.rmap")
    args = p.parse_args()
    print(json.dumps(run(args.source, args.reference, args.out, args.catalog), allow_nan=False))
