"""Describe a matched prefix of interrupted Bedroom jobs without inferring their ends.

Run offline, only after every worker has stopped. This reads prefix telemetry and
the reference. It never reopens the maps or creates missing run receipts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from common_poses import paired
from identify_inputs import identify
from score import align_rmse, observe_appearance, reference, stats
from study import (
    ENDURANCE,
    INTERRUPTED,
    ROOT,
    SCHEMA,
    file_digest,
    inventory,
    public_fields,
    require,
    validate,
)


def load_rows(path, total):
    """The feeder may emit a refused offer before an older admitted one."""
    with path.open() as src:
        rows = sorted((json.loads(line) for line in src), key=lambda r: r["input"])
    require(0 < len(rows) < total, "expected an interrupted trace")
    for i, row in enumerate(rows):
        require(type(row["input"]) is int and row["input"] == i, "missing or repeated input")
        require(type(row["backlog"]) is int and 0 <= row["backlog"] <= 2, "invalid backlog")
        if row["status"] == "dropped":
            require(row.get("pose") is None, "dropped pose")
            continue
        require(row["time"] == i / 30, "wrong acquisition time")
        require(
            row["status"] in ("origin", "tracked", "relocalized", "loop", "lost"), "invalid status"
        )
        require((row["pose"] is None) == (row["status"] == "lost"), "inconsistent pose")
        for name in ("latency_ms", "wait_ms", "peak_rss_bytes"):
            require(math.isfinite(row[name]) and row[name] >= 0, "invalid telemetry")
        if row["pose"] is not None:
            matrix = np.asarray(row["pose"], float)
            require(matrix.shape == (4, 4) and np.isfinite(matrix).all(), "invalid camera")
    return rows


def summarize(rows, ref, truth, *, sparse_baseline):
    n = len(rows)
    active = [r for r in rows if r["status"] != "dropped"]
    tracked = [r for r in active if r["pose"] is not None]
    require(active, "empty prefix")
    xyz = np.full((n, 3), np.nan)
    for row in tracked:
        xyz[row["input"]] = np.asarray(row["pose"])[:3, 3]
    valid = np.isfinite(xyz[:, 0])
    m = {
        "offered": n,
        "processed": len(active),
        "tracked": len(tracked),
        "lost": len(active) - len(tracked),
        "dropped": n - len(active),
        "scored_poses": len(tracked),
        "online_ate_m": align_rmse(xyz[valid], truth[valid]),
        "peak_waiting": max(r["backlog"] for r in rows),
        "over_deadline": sum(r["latency_ms"] > 100 for r in active),
        "latency_ms": stats(r["latency_ms"] for r in active),
        "queue_wait_ms": stats(r["wait_ms"] for r in active),
        "observed_rss_bytes": max(r["peak_rss_bytes"] for r in active),
    }
    if not sparse_baseline:
        observe_appearance(active, "bedroom", ref, m)
        m["last_disk_bytes"] = active[-1]["disk_bytes"]
        m["evictions"] = sum(bool(r["evicted"]) for r in active)
    return m, xyz


def inspect(folder, source, poses):
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())["bedroom"]
    total = expected["frames"]
    identity = identify("bedroom", source, poses)
    require(dict(identity, frames=total) == expected, "different recording or reference")
    ref = reference("bedroom", poses, [])
    require(len(ref) == total, "missing reference")
    paths = {}
    for cohort in ENDURANCE:
        directory = folder / cohort
        methods = inventory()[cohort][4]
        require(not (directory / "scores.json").exists(), "cohort already scored")
        require({p.name for p in directory.iterdir() if p.is_dir()} == methods, "wrong methods")
        for method in sorted(methods):
            path = directory / method / "trace.jsonl"
            require(not path.with_name("run.json").exists(), "finished worker in prefix")
            with path.open("rb") as f:
                paths[cohort, method] = (path, sum(1 for _ in f), file_digest(path))
    n = min(size for _, size, _ in paths.values())
    truth = np.asarray([ref[i][:3, 3] for i in range(n)])
    out = {}
    for cohort in ENDURANCE:
        _, _, version, hz, methods = inventory()[cohort]
        xy = {}
        runs = []
        for method in sorted(methods):
            path, size, digest = paths[cohort, method]
            rows = load_rows(path, total)
            require(
                len(rows) == size and file_digest(path) == digest, "trace changed while reading"
            )
            metrics, xy[method] = summarize(rows[:n], ref, truth, sparse_baseline=method == "orb2")
            runs.append(
                {"method": method, "rows_logged": size, "trace_sha256": digest, "metrics": metrics}
            )
            del rows
        out[cohort] = {
            "status": "interrupted",
            "planned_revision": version,
            "planned_hz": hz,
            "planned_offers": total,
            "matched_offers": n,
            "data": runs,
            "common_poses": {
                m: paired(xy["balanced"], p, truth) for m, p in xy.items() if m != "balanced"
            },
        }
    public_fields(out)
    return out


def attach(checkpoint, observations):
    """Close this release with 91 scored groups plus two documented interruptions."""
    require(checkpoint["schema"] == SCHEMA, "start with a checkpoint")
    validate(checkpoint, partial=True)
    result = {**checkpoint, "schema": INTERRUPTED, "interruptions": observations}
    validate(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, help="attach only the exact published interruption evidence"
    )
    args = p.parse_args()
    require(not args.output.exists(), "use a new file")
    rows = inspect(args.folder, args.source, args.reference)
    result = attach(json.loads(args.checkpoint.read_text()), rows) if args.checkpoint else rows
    with args.output.open("x") as dst:
        dst.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group, data in rows.items():
        print(group, data["status"], data["matched_offers"], "of", data["planned_offers"])


if __name__ == "__main__":
    main()
