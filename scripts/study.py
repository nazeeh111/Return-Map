"""Collect or audit the recorded-input study. Do not copy traces or camera data."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "return-map/recorded-study/1"
DEV = "4044aba51d2440367e8290ff882d7002bdd09f9f"
MAIN = "1f02ab087acd50a552fb7128ed52a34cf28fcb49"
CODEC = "992b49cea9805c7c26472a04dabac02bc6cd4ffa"
ALIGN = "45a2ed4bab6b5bbf2e2cb57f2784360a8293b4c1"
GUIDED = "92fce161a60660b951f248395180869e9caae213"
LIVE = "6f54c74d817795ec081bb9bf2d411b4726eb8659"
COLOR = "c3b30663da501a9f2d4db7f1c8ccbc17380f7dc4"
INITIAL = "balanced distinct compact paging prune sparse orb2"
LATER = INITIAL + " guided refined spz"
FULL = LATER + " filtered"
ROUTES = ("tum", "karlsruhe", "lounge", "kitti", "bedroom")
FORBIDDEN = {
    "pose",
    "poses",
    "world",
    "local",
    "label",
    "notes",
    "annotations",
    "points",
    "rgb",
    "image",
    "depth",
    "path",
    "trace",
    "support_mask",
    "descriptors",
    "signatures",
}


def inventory():
    """Experiment IDs are the private subdirectory names used during reproduction."""
    result = {}

    def group(name, kind, route, version, hz=None, methods=None):
        result[name] = (kind, route, version, hz, set(methods.split()) if methods else None)

    for route in ("lounge", "kitti"):
        group(route + "-final", "journey", route, COLOR, 0.2, FULL)
        group(route + "-fast", "journey", route, COLOR, 10, FULL)
        group(route + "-unpaced", "journey", route, COLOR, 0, "balanced guided")
        group(route + "-low", "journey", route, MAIN, 0.2, INITIAL)
        group(route + "-codec-low", "journey", route, CODEC, 0.2, "balanced spz")
    group("bedroom-long", "journey", "bedroom", GUIDED, 0.4, LATER)
    group("bedroom-color", "journey", "bedroom", COLOR, 0.4, "balanced filtered")
    group("bedroom-fast", "journey", "bedroom", COLOR, 10, FULL)
    for route in ("tum", "karlsruhe"):
        group(f"dev-{route}-full", "journey", route, MAIN, 0, "balanced")
        group(f"check-{route}", "correction", route, COLOR)
        for mem in (48, 96):
            for mode in ("serial", "burst"):
                group(f"live-{route}-{mem}-{mode}", "live", route, LIVE)
    group("dev-tum-stress", "journey", "tum", DEV, 10, "balanced compact orb2")
    for route in ROUTES:
        dev = route in ("tum", "karlsruhe")
        if route != "bedroom":
            for suffix in ("-dev2" if dev else "", "-hard"):
                group("ret-" + route + suffix, "retention", route, DEV if dev else MAIN)
                group("align-" + route + suffix, "alignment", route, ALIGN)
        if not dev:
            group("recovery-" + route, "recovery", route, GUIDED)
        group("color-" + route, "color", route, COLOR)
    group("stereo-check", "stereo", "kitti", GUIDED)
    return result


def require(ok, note):
    if not ok:
        raise ValueError(note)


def public_fields(data):
    if isinstance(data, dict):
        require(not FORBIDDEN.intersection(data), "possible raw measurement or note")
        for value in data.values():
            public_fields(value)
    elif isinstance(data, list):
        require(len(data) <= 128, "unexpected long array")
        for value in data:
            public_fields(value)
    elif isinstance(data, str):
        require(
            len(data) <= 256
            and not re.search(r"(?:^/|/(?:Users|home)/|[\\]|\.env\b|github_pat_|ghp_)", data),
            "possible private value",
        )
    elif isinstance(data, float):
        require(math.isfinite(data), "non-finite measurement")


def layout(path):
    """SQLite payload bytes, excluding record, index, free page and filesystem overhead."""
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:

        def total(table, expression, condition="1"):
            row = conn.execute(
                f"SELECT coalesce(sum({expression}),0) FROM {table} WHERE {condition}"
            ).fetchone()
            return row[0]

        return {
            "fine": total("appearance", "length(data)", "level=0"),
            "coarse": total("appearance", "length(data)", "level=1"),
            "anchors": total("landmarks", "length(anchors)"),
            "probes_and_calibration": total("landmarks", "length(probe)+length(camera)"),
            "thumbnails": total("signatures", "length(vector)"),
            "page_poses": total("poses", "length(world)"),
            "receipts": total("events", "length(report)+length(digest)+coalesce(length(local),0)"),
        }
    finally:
        conn.close()


def check_journey(runs, expected, version, hz, methods):
    require(len(runs) == len(methods) and {r["method"] for r in runs} == methods, "methods differ")
    require(len({r["source_digest"] for r in runs}) == 1, "mixed engine sources")
    for row in runs:
        m = row["metrics"]
        cfg = row["config"]
        n = expected["frames"]
        require(row["identity"]["input_sha256"] == expected["input_sha256"], "different recording")
        require(
            row["route"] == expected["route"] and row["revision"] == version, "wrong route or build"
        )
        require(
            row["start"] == 0 and row["stride"] == 1 and row["limit"] is None and row["hz"] == hz,
            "schedule mismatch",
        )
        require(m["entire_route"] and m["offered"] == n, "partial trace")
        require(
            m["tracked"] + m["lost"] == m["processed"] == n - m["dropped"],
            "offer accounting mismatch",
        )
        passed = m["tracked"] / n >= 0.9 and m["max_gap_frames"] <= 0.05 * n and m["end_tracked"]
        require(m["completed"] == passed, "completion mismatch")
        require(
            m["latency_ms"]["n"] == m["processed"] and 0 <= m["over_deadline"] <= m["processed"],
            "timing mismatch",
        )
        require(
            m["peak_waiting"] <= cfg["queue"] == 2 and cfg["latency_ms"] == 100,
            "inconsistent queue or target",
        )
        require(
            m["peak_rss_bytes"] > 0 and row["vram_peak_bytes"] is None,
            "unsupported memory measurement",
        )
        if row["method"] == "orb2":
            require(
                "cold_correct" not in m and row["result"]["separate_feeder_peak_bytes"] > 0,
                "missing feeder measurement",
            )
            continue
        require(
            cfg["memory_mib"] == 96 and cfg["anchors"] == 240 and cfg["pages"] == 3,
            "different budget",
        )
        require(
            m["cold_correct"] + m["cold_wrong"] + m["cold_unscored"] == m["cold_accepted"],
            "cold-match totals differ",
        )
        require(
            m["frames"] == m["processed"] and m["peak_resident_pages"] <= cfg["pages"],
            "map mismatch",
        )
        require(
            row["result"]["reservations"]["total"] <= cfg["memory_mib"] * 2**20,
            "reservation overflow",
        )
        sizes = row["payload_bytes"]
        require(
            sizes["fine"] + sizes["coarse"] == m["appearance_disk_bytes"]
            and sizes["anchors"] == m["retained_anchor_bytes"],
            "payload mismatch",
        )
        require(sum(sizes.values()) <= m["map_bytes"], "map bytes too small")


def check_group(name, data, expected):
    kind, route, revision, hz, methods = inventory()[name]
    if kind == "journey":
        return check_journey(data, expected, revision, hz, methods)
    if kind == "stereo":
        require(
            len(data) == 2 and all(r["translation_error_m"] > 3 for r in data),
            "unexpected pair evidence",
        )
        return
    if kind == "correction":
        require(
            data["rollback_verified"]
            and data["appearance_unchanged"]
            and not data["blocked_reads"]
            and 0 < data["affected"] < data["pages"],
            "failed correction check",
        )
        require(
            data["note_error_m"] < 1e-6 and data["sample_error_m"] < 1e-6,
            "world-coordinate mismatch",
        )
        return
    require(data["route"] == route, "wrong route")
    if kind != "retention" or revision != DEV:
        require(data["revision"] == revision, "unexpected revision")
        require(data["identity"]["input_sha256"] == expected["input_sha256"], "wrong input")
        if kind != "live":
            require(
                data["identity"]["reference_sha256"] == expected["reference_sha256"],
                "wrong reference",
            )
    if kind == "live":
        q = data["queue"]
        require(
            q["accepted"] + q["dropped"] == data["offered"] == 64
            and q["closed"]
            and q["waiting"] == 0,
            "incomplete live run",
        )
        require(
            q["peak_queued_bytes"] <= data["reservations"]["queue"]
            and q["peak_waiting"] <= data["config"]["queue"],
            "live limit exceeded",
        )
        require(
            name == f"live-{route}-{data['config']['memory_mib']}-{data['mode']}",
            "wrong worker condition",
        )
        return
    methods = data["methods"]
    if kind in ("alignment", "retention"):
        hard = name.endswith("-hard")
        require(
            (data["anchors_per_page"], data["delta"]) == ((64, 5) if hard else (240, 1)),
            "wrong cold condition",
        )
    if kind == "retention":
        require(set(methods) == {"paging", "balanced", "distinct"}, "incomplete anchor study")
        require(
            len(
                {
                    (r["anchor_bytes"], r["appearance_bytes"], r["withheld"])
                    for r in methods.values()
                }
            )
            == 1,
            "unequal retained costs or queries",
        )
        pairs = data["paired"]
        for key, row in methods.items():
            require(
                row["correct_cold"] + row["warm_choices"] + row["wrong_accepts"] + row["abstained"]
                == row["withheld"],
                "unaccounted query",
            )
            if key != "paging":
                require(
                    pairs["both"] + pairs[key + "_only"] == row["correct_cold"]
                    and sum(pairs.values()) == row["withheld"],
                    "paired count differs",
                )
        if route != "karlsruhe":
            require(
                data["delayed"]["route"] == route
                and data["delayed"]["anchors_per_page"] == data["anchors_per_page"],
                "wrong later probes",
            )
    elif kind in ("alignment", "color"):
        require(
            set(methods) == ({"seed", "aligned"} if kind == "alignment" else {"point", "filtered"}),
            "incomplete pair",
        )
        require(
            len(
                {
                    (r["offered"], r["accepted_cold"], r["warm"], r["refused"])
                    for r in methods.values()
                }
            )
            == 1,
            "cold selections differ",
        )
        if kind == "color":
            require(
                len(
                    {
                        (r["anchor_bytes"], r["appearance_bytes"], r["geometry_and_anchors_sha256"])
                        for r in methods.values()
                    }
                )
                == 1,
                "color ablation changed geometry",
            )
    elif kind == "recovery":
        require(set(methods) == {"balanced", "guided"}, "missing search control")
        for row in methods.values():
            require(
                row["correct_pose"] + row["wrong_pose"] + row["unscored"] == row["later_verified"],
                "unaccounted later match",
            )
            require(
                row["cold_recoveries_on_opportunities"]
                <= data["opportunities"]
                <= data["later_queries"],
                "overcounted returns",
            )


def validate(bundle, *, partial=False):
    public_fields(bundle)
    require(bundle["schema"] == SCHEMA, "unrecognized study")
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())
    require(bundle["inputs"] == expected, "input inventory changed")
    plan = inventory()
    selected = bundle["groups"]
    require(selected and set(selected) <= set(plan), "unknown or missing studies")
    if not partial:
        require(set(plan) == set(selected), f"missing runs: {sorted(set(plan) - set(selected))}")
    for name, group in selected.items():
        kind, route, revision, _, _ = plan[name]
        require(
            (group["kind"], group["route"], group["revision"]) == (kind, route, revision),
            "wrong experiment",
        )
        try:
            check_group(name, group["data"], expected[route])
        except (KeyError, ValueError) as e:
            raise ValueError(f"{name}: {e}") from e


def collect(root, partial=False):
    groups = {}
    for name, (kind, route, version, _, _) in inventory().items():
        file = root / ("ret-kitti/check-pairs.json" if kind == "stereo" else name + "/scores.json")
        if partial and not file.exists():
            continue
        data = json.loads(file.read_text())
        if kind == "journey":
            for row in data:
                method = row["method"]
                if method != "orb2":
                    db = "map.spzdb" if method == "spz" else "map.rmap"
                    row["payload_bytes"] = layout(file.parent / method / db)
        if kind == "retention" and route != "karlsruhe":
            later = file.with_name("delayed.json")
            if partial and not later.exists():
                continue
            data["delayed"] = json.loads(later.read_text())
        groups[name] = {"kind": kind, "route": route, "revision": version, "data": data}
    bundle = {
        "schema": SCHEMA,
        "inputs": json.loads((ROOT / "docs" / "inputs.json").read_text()),
        "groups": groups,
    }
    validate(bundle, partial=partial)
    return bundle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-runs", type=Path)
    source.add_argument("--verify", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--partial",
        action="store_true",
        help="explicitly allow a local preview with missing cohorts",
    )
    args = p.parse_args()
    if args.verify:
        bundle = json.loads(args.verify.read_text())
        validate(bundle, partial=args.partial)
    else:
        if args.out is None:
            p.error("--from-runs needs --out")
        bundle = collect(args.from_runs, args.partial)
        with args.out.open("x") as out:
            out.write(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    print(f"Checked {len(bundle['groups'])} of {len(inventory())} experiment groups.")
