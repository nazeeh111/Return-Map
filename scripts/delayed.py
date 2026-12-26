"""Score real later observations already predicted by retention.py.

This is a retrospective place-opportunity diagnostic. It never opens the mapper for
writing, and never selects sensor inputs or passes reference poses to the recognizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from align_returns import catalog
from identify_inputs import KITTI
from retention import POLICIES
from score import pose_error, reference

from returnmap import Store
from returnmap.geometry import angle, inverse
from returnmap.recording import samples


def opportunities(created, cold, poses, queries, outdoor):
    """Require a real departure and a comparable camera viewing direction."""
    positions = np.array([poses[t][:3, 3] for t in sorted(poses)])
    indexes = np.array(sorted(poses))
    near, far = (6.0, 40.0) if outdoor else (0.4, 2.0)
    eligible = set()
    for page in cold:
        start = created[page]
        if start not in poses:
            continue
        base = poses[start]
        d = np.linalg.norm(positions - base[:3, 3], axis=1)
        away = indexes[(indexes > start) & (d > far)]
        if not len(away):
            continue
        for i in indexes[(indexes > away[0]) & (d <= near)]:
            if i in queries and np.degrees(angle(inverse(base) @ poses[i])) <= 20:
                eligible.add(int(i))
    return eligible


def counts(rows, created, cold, poses, eligible, outdoor):
    correct = incorrect = missed = unscored = accepted = 0
    hits = set()
    for row in rows:
        i, p = row["input"], row["page"]
        if not p:
            missed += int(i in eligible)
            continue
        accepted += 1
        if i not in poses or created[p] not in poses:
            unscored += 1
            continue
        actual = inverse(poses[created[p]]) @ poses[i]
        t, a = pose_error(row["local"], actual)
        if t > (3 if outdoor else 0.25) or a > 12:
            incorrect += 1
        else:
            correct += 1
            row["correct_cold"] = p in cold
            if i in eligible and p in cold:
                hits.add(i)
    return {
        "later_verified": accepted,
        "correct_pose": correct,
        "wrong_pose": incorrect,
        "unscored": unscored,
        "cold_recoveries_on_opportunities": len(hits),
        "refusals_on_opportunities": missed,
    }


def report(directory, source, poses_file):
    summary = json.loads((directory / "scores.json").read_text())
    route = summary["route"]
    if route == "karlsruhe":
        raise ValueError("the departure diagnostic requires a full pose reference")
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )[route]
    if hashlib.sha256(poses_file.read_bytes()).hexdigest() != expected["reference_sha256"]:
        raise ValueError("different reference")
    with Store(directory / "common.rmap", readonly=True) as store:
        created, cold, stop = catalog(store)
    if stop != summary["prefix_frames"] or len(cold) != summary["cold_pages"]:
        raise ValueError("common map does not match the prefix")
    timeline = [{"input": i, "time": sample.time} for i, sample in enumerate(samples(source))]
    if len(timeline) != expected["frames"]:
        raise ValueError("wrong recording length")
    later = list(range(stop, len(timeline), 10))
    predictions = {}
    for policy in POLICIES:
        path = directory / (policy + ".json")
        rows = [r for r in json.loads(path.read_text()) if r["source"] is None]
        if [r["input"] for r in rows] != later or any(
            r["time"] != timeline[r["input"]]["time"] for r in rows
        ):
            raise ValueError("later queries differ")
        predictions[policy] = rows
    poses = reference(route, poses_file, timeline)
    outdoor = route in KITTI
    opportunity = opportunities(created, cold, poses, set(later), outdoor)
    return {
        "route": route,
        "anchors_per_page": summary["anchors_per_page"],
        "prefix_frames": stop,
        "later_queries": len(later),
        "later_with_reference": sum(i in poses for i in later),
        "opportunities": len(opportunity),
        "methods": {
            p: counts(r, created, cold, poses, opportunity, outdoor) for p, r in predictions.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="completed retention run with saved predictions")
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = report(args.run, args.source, args.reference)
    with args.output.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))
