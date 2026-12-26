"""Check whether rounding in reference rotations changes a recorded decision.

Use a local experiment tree with the original predictions. This diagnostic
cannot rescore or modify an input trajectory or map.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from align_returns import catalog
from delayed import opportunities
from identify_inputs import KITTI
from score import normalize_rotation, pose_error, reference
from study import ROOT, inventory

from returnmap import Store
from returnmap.geometry import inverse


def page_origins(root, name, route, kind):
    path = root / name / ("point.rmap" if kind == "color" else "common.rmap")
    if not path.is_file():
        suffix = "-hard" if kind == "limited" or name.endswith("-hard") else ""
        path = root / f"ret-{route}{suffix}" / "common.rmap"
    with Store(path, readonly=True) as db:
        return catalog(db)


def cold_loops(trace):
    origins = {}
    with trace.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("created"):
                origins[row["created"]] = row["input"]
            if row.get("cold") and row.get("candidate"):
                yield origins[row["candidate"]], row["input"], row["match_local"]


def check(root, route, path, *, partial=False):
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[route]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["reference_sha256"]:
        raise ValueError("wrong reference")
    raw = reference(route, path, [], normalize=False)
    projected = {i: normalize_rotation(m) for i, m in raw.items()}
    if len(raw) != expected["frames"]:
        raise ValueError("reference length differs")
    threshold = 3 if route in KITTI else 0.25
    result = {
        "groups": 0,
        "comparisons": 0,
        "max_translation_change_m": 0.0,
        "max_rotation_change_deg": 0.0,
        "changed_labels": 0,
        "changed_opportunities": 0,
    }

    def observe(start, end, local):
        t, a = pose_error(local, inverse(raw[start]) @ raw[end])
        u, b = pose_error(local, inverse(projected[start]) @ projected[end])
        result["comparisons"] += 1
        result["changed_labels"] += int(
            (t <= threshold and a <= 12) != (u <= threshold and b <= 12)
        )
        result["max_translation_change_m"] = max(result["max_translation_change_m"], abs(u - t))
        result["max_rotation_change_deg"] = max(result["max_rotation_change_deg"], abs(b - a))

    for name, (kind, sensor, _, _, _) in inventory().items():
        if sensor != route or kind in ("stereo", "renderer", "restart", "query_memory"):
            continue
        directory = root / name
        scores = directory / "scores.json"
        if partial and not scores.exists():
            continue
        group = json.loads(scores.read_text())
        result["groups"] += 1
        if kind == "journey":
            for run in group:
                if run["method"] == "orb2":
                    continue
                n = 0
                for origin, end, local in cold_loops(directory / run["method"] / "trace.jsonl"):
                    observe(origin, end, local)
                    n += 1
                if n != run["metrics"]["cold_accepted"]:
                    raise ValueError("missing cold responses")
            continue
        if kind == "context":
            path = root / ("limited-" + route) / "common.rmap"
            if not path.is_file():
                path = root / ("ret-" + route + "-hard") / "common.rmap"
            with Store(path, readonly=True) as db:
                created, cold, stop = catalog(db)
                for arm in group["order"]:
                    queries = set()
                    with (directory / (arm + ".jsonl")).open() as f:
                        for line in f:
                            row = json.loads(line)
                            if row["input"] >= stop:
                                queries.add(row["input"])
                            if row["page"]:
                                page = row["page"]
                                observe(
                                    created[page],
                                    row["input"],
                                    inverse(db.pose(page)) @ np.asarray(row["pose"]),
                                )
                old = opportunities(created, cold, raw, queries, route in KITTI)
                new = opportunities(created, cold, projected, queries, route in KITTI)
                result["changed_opportunities"] += len(old ^ new)
            continue
        created, cold, stop = page_origins(root, name, route, kind)
        for method in group["methods"]:
            rows = json.loads((directory / (method + ".json")).read_text())
            for row in rows:
                if row["page"]:
                    observe(created[row["page"]], row["input"], row["local"])
        if kind in ("recovery", "limited", "retention"):
            queries = {row["input"] for row in rows if row["input"] >= stop}
            previous = opportunities(created, cold, raw, queries, route in KITTI)
            current = opportunities(created, cold, projected, queries, route in KITTI)
            result["changed_opportunities"] += len(previous ^ current)
    if not result["groups"]:
        raise ValueError("no completed groups")
    rotations = np.stack([m[:3, :3] for m in raw.values()])
    result["max_reference_defect"] = float(
        np.max(abs(rotations.transpose(0, 2, 1) @ rotations - np.eye(3)))
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("route", choices=("lounge", "bedroom", *KITTI))
    parser.add_argument("reference", type=Path)
    parser.add_argument("--partial", action="store_true", help="include available groups only")
    args = parser.parse_args()
    result = check(args.runs, args.route, args.reference, partial=args.partial)
    print(json.dumps(result, indent=2, allow_nan=False))
