"""Collect or audit the recorded-input study. Do not copy traces or camera data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "return-map/recorded-study/1"
INTERRUPTED = "return-map/interrupted-study/1"
# A final receipt cannot be reconstructed from an interrupted trace. Only the two
# recorded Bedroom interruptions can be described by this separate schema.
ENDURANCE = ("bedroom-long", "bedroom-color")

DEV = "4044aba51d2440367e8290ff882d7002bdd09f9f"
MAIN = "1f02ab087acd50a552fb7128ed52a34cf28fcb49"
CODEC = "992b49cea9805c7c26472a04dabac02bc6cd4ffa"
ALIGN = "45a2ed4bab6b5bbf2e2cb57f2784360a8293b4c1"
GUIDED = "92fce161a60660b951f248395180869e9caae213"
LIVE = "6f54c74d817795ec081bb9bf2d411b4726eb8659"
COLOR = "c3b30663da501a9f2d4db7f1c8ccbc17380f7dc4"
EXTRA = "96846b3cba0f86383e993e635ec573a371bdd7f9"
QUERY = "4ec865d0d0699c62beb824a9fcac15ce8e889362"
CONTEXT = "2d96e3c9f32c0d142ab27cd0291d0c684d28a00d"
STEREO_FLOW = "03c2a5e31a8db6d865488beb78e6afca88d155f7"
INTERRUPTION = "b96f4818fc69327879316a8a81e2d8da68331e03"
MOTION_SCORE = "f84b8f873c755553ef64816431959eceb3ff0cfc"
MOTION = "40ddbef5b0deb7ebff3dcc2a50f1d7dc380bcdba"
LIMITED = "c0fa3df45ae17fd09f8dc0d5f4afad5e332d7f23"
# Recorded by scripts/measure.py at each listed clean Git revision. Pin the
# ordered module digest as well as the commit to reject mixed measurements.
SOURCE_DIGEST = {
    CONTEXT: "137ddf20a358cf034c504b17fd5c6f26601d55b9a5d1b6ffa6f9b28f10444933",
    STEREO_FLOW: "7f4f7b3c473794aa5d7372ccd98dad77c8d3bbc02560432be85488449dba6abe",
    MOTION: "6089d225f37d5524561026a43052dd87fe572b646b694ddc2acb1638f7b3e303",
    EXTRA: "f9931a84f4974af4233ba7675fc7b03d76c70b0793fa547016c7a82d7290c39c",
    LIMITED: "f7edf440bb0ac257705dc544e1ccb85d8756e66380dd52894fed435eb5c20cbd",
    DEV: "1b2aca042b65dc4ce14bed7e4219347e6b5113a0a48093d907d75541e535c453",
    MAIN: "c97743e0554d79c1117c2da362785ceac2c4d258d6a76e905ed5115f0c23f280",
    CODEC: "270c26a6483d8196364e722994e8c2e84fe27fc3e9a364bff9edae5582baf61a",
    ALIGN: "97051fa98fb11655b48607fdcd665a1c80423727894f26bb1e6216dd2bc382b6",
    GUIDED: "2330be298a4d2502c685158cb70c2279eb9758d6f12f4cd69f8060b4eaae992d",
    LIVE: "052a613ffaf5a6246641d7d1ff8cee2d8cadc9ee72a28b9cf54eba3ae33b5f74",
    COLOR: "4b8dd4c64987f6da1e60000cdb2f705a9943402ab2e840244850aed3915e6598",
}
# Scoring-only fix, no change to the mapper or the query code.
SOURCE_DIGEST[MOTION_SCORE] = SOURCE_DIGEST[INTERRUPTION] = SOURCE_DIGEST[MOTION]
PREFIX = {
    "xyz": 398,
    "walk": 432,
    "kitti05": 1380,
    "tum": 360,
    "karlsruhe": 186,
    "lounge": 1500,
    "kitti": 796,
    "bedroom": 1500,
}
RECOVERY = {"lounge": (0, 5), "kitti": (5, 10), "bedroom": (0, 30)}
SCRIPT_ONLY = {"stereo", "correction", "no_eviction"}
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
        group("restart-" + route, "restart", route, INTERRUPTION)
        group(route + "-final", "journey", route, COLOR, 0.2, FULL)
        group(route + "-fast", "journey", route, COLOR, 10, FULL)
        group("render-" + route, "renderer", route, EXTRA)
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
                group("ret-" + route + suffix, "retention", route, MAIN)
                group("align-" + route + suffix, "alignment", route, ALIGN)
        if not dev:
            group("recovery-" + route, "recovery", route, GUIDED)
        group("color-" + route, "color", route, COLOR)
        group("limited-" + route, "limited", route, LIMITED)
    for route in ("xyz", "walk", "kitti05"):
        group(route + "-extra", "journey", route, EXTRA, 0.2, FULL)
        group(route + "-fast", "journey", route, EXTRA, 10, FULL)
        group("limited-" + route, "no_eviction" if route == "walk" else "limited", route, EXTRA)
    # A complete repeat after the original feeder had stopped emitting poses.
    # Keep the primary trial in the overview and both in the per-route results.
    group("kitti05-repeat", "journey", "kitti05", EXTRA, 0.2, FULL)
    group("walk-paced", "journey", "walk", MOTION, 0.2, "balanced background")
    for route in ("walk", "tum", "xyz", "lounge"):
        group(route + "-background", "journey", route, MOTION, 0, "balanced background")
    group("limited-walk-repair", "limited", "walk", MOTION_SCORE)
    for route in ("karlsruhe", "kitti", "kitti05"):
        group(route + "-stereo", "journey", route, STEREO_FLOW, 0, "balanced stereo-flow")
        if route != "karlsruhe":
            group(
                route + "-stereo-paced", "journey", route, STEREO_FLOW, 0.2, "balanced stereo-flow"
            )
    for route in PREFIX:
        group("context-" + route, "context", route, CONTEXT)
    for route in ("lounge", "bedroom", "kitti", "kitti05"):
        group("query-" + route, "query_memory", route, QUERY)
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


def check_source(data, expected, revision, *, reference):
    require(data["revision"] == revision, "unexpected revision")
    require(data["source_digest"] == SOURCE_DIGEST[revision], "unexpected engine source")
    # Timed runners deliberately cannot read the reference. Their offline scorer
    # checks the reference separately before emitting scores.
    identity = {k: v for k, v in expected.items() if k != "frames"}
    if not reference:
        identity["reference_sha256"] = None
    require(data["identity"] == identity, "wrong input or reference")


def check_config(cfg, method, version, memory=96):
    policy = {
        "orb2": "sparse",
        "spz": "balanced",
        "filtered": "balanced",
        "background": "balanced",
        "stereo-flow": "balanced",
    }.get(method, method)
    target = {
        "policy": policy,
        "memory_mib": memory,
        "disk_mib": 1024,
        "input_pixels": 1310720,
        "width": 235 if memory == 48 else 480,
        "height": 176 if memory == 48 else 360,
        "queue": 2,
        "pages": 3,
        "features": 1000,
        "anchors": 240,
        "splats": 8192,
        "interval": 12,
        "search_every": 6,
        "candidates": 6,
        "min_inliers": 14,
        "near": 0.15,
        "far": 70,
        "latency_ms": 100,
    }
    if version == STEREO_FLOW:
        target["stereo_flow"] = method == "stereo-flow"
    if version in (MOTION, STEREO_FLOW):
        target["background_flow"] = method == "background"
    if version in (COLOR, EXTRA, MOTION, STEREO_FLOW):
        target["filter_color"] = method == "filtered"
    require(cfg == target, "wrong method or configuration")


def counts(data, *names):
    require(
        all(type(data[k]) is int and data[k] >= 0 for k in names),
        "counts must be nonnegative integers",
    )


def check_later(data, total, methods):
    require(data["later_queries"] == total, "wrong number of later probes")
    require(set(data["methods"]) == methods, "missing later control")
    counts(data, "opportunities")
    opportunities = data["opportunities"]
    require(opportunities <= total, "overcounted opportunities")
    for row in data["methods"].values():
        counts(
            row,
            "later_verified",
            "correct_pose",
            "wrong_pose",
            "unscored",
            "cold_recoveries_on_opportunities",
            "refusals_on_opportunities",
        )
        require(
            row["correct_pose"] + row["wrong_pose"] + row["unscored"]
            == row["later_verified"]
            <= total,
            "unaccounted later match",
        )
        hits = row["cold_recoveries_on_opportunities"]
        require(
            hits <= row["correct_pose"]
            and hits + row["refusals_on_opportunities"] <= opportunities,
            "overcounted returns",
        )


def check_recovery(data, route, frames):
    offset, step = RECOVERY[route]
    require((data["offset"], data["step"]) == (offset, step), "wrong recovery schedule")
    order = ["guided", "balanced"] if route == "kitti" else ["balanced", "guided"]
    require(data["order"] == order, "wrong recovery order")
    total = len(range(PREFIX[route] + offset, frames, step))
    check_later(data, total, set(order))
    diagnosed = 3 if route == "lounge" else 0
    require(
        data["diagnosed_views"] == diagnosed <= data["opportunities"], "wrong diagnostic subset"
    )
    for name, row in data["methods"].items():
        counts(
            row,
            "correct_cold",
            "diagnosed_recovered",
            "second_pass",
            "distant_queries",
            "distant_verified",
            "hard_distant_queries",
            "hard_distant_verified",
        )
        hits = row["cold_recoveries_on_opportunities"]
        fixed = row["diagnosed_recovered"]
        cold = row["correct_cold"]
        require(
            fixed <= diagnosed
            and fixed <= hits <= cold <= row["correct_pose"]
            and hits - fixed <= data["opportunities"] - diagnosed,
            "diagnosed or cold return count differs",
        )
        require(
            row["hard_distant_verified"]
            <= row["distant_verified"]
            <= row["distant_queries"]
            <= total
            and row["hard_distant_verified"]
            <= row["hard_distant_queries"]
            == min(20, row["distant_queries"])
            and row["distant_verified"] <= row["later_verified"],
            "distant count differs",
        )
        require(
            row["retrieval_ms"]["n"] == total
            and row["second_pass"] <= (0 if name == "balanced" else total),
            "wrong search timing or pass count",
        )
        coverage = row["coverage"]
        require(
            (coverage is None and cold == 0)
            or (coverage is not None and 0 <= coverage["mean"] <= 1 and coverage["n"] == cold > 0),
            "wrong conditional coverage",
        )
        expected = (coverage["mean"] * cold / total) if coverage else 0
        require(
            math.isclose(row["coverage_per_query"], expected, abs_tol=1e-12),
            "wrong all-query coverage",
        )


def check_context(data, route, frames):
    order = ["single", "context"]
    if route in ("karlsruhe", "kitti", "kitti05"):
        order.reverse()
    rss = data["peak_rss_bytes"]
    require(
        data["order"] == order and set(rss) == set(order) and min(rss.values()) > 0,
        "missing context worker",
    )
    held, later = data["held"], data["later"]
    step = 30 if route == "bedroom" else 10
    require(
        re.fullmatch("[0-9a-f]{64}", data["shared_map_sha256"])
        and later["queries"] == len(range(PREFIX[route], frames, step))
        and data["matched_queries"] == held["queries"] + later["queries"]
        and not held["eligible"],
        "incorrect context schedule",
    )
    for rows in (held, later):
        outcomes = ("correct_cold", "wrong", "refused", "unscored", "warm")
        counts(rows, *outcomes, "queries", "extra_views", "eligible", "eligible_hits")
        hits, n = rows["correct_cold"], rows["queries"]
        require(
            sum(rows[key] for key in outcomes) == n > 0
            and rows["extra_views"] <= hits
            and rows["eligible_hits"] <= min(rows["eligible"], hits)
            and rows["eligible"] <= n
            and (route != "karlsruhe" or rows["eligible"] == 0),
            "incorrect context outcomes",
        )
        methods = rows["methods"]
        require(set(methods) == set(order), "missing context control")
        for arm, times in methods.items():
            counts(times, "neighbor_reads", "read_bytes")
            require(
                times["latency_ms"]["n"] == times["cpu_ms"]["n"] == n
                and times["neighbor_reads"] <= (0 if arm == "single" else 2 * (n - rows["refused"]))
                and times["read_bytes"] >= methods["single"]["read_bytes"],
                "incorrect context cost",
            )
        coverage = {}
        for key in ("original", "extended", "added"):
            stats = rows[key]
            covered = stats["coverage"]
            require(
                (not hits and covered is None)
                or (hits and covered["n"] == hits and 0 <= covered["mean"] <= 1),
                "wrong number of covered views",
            )
            coverage[key] = covered["mean"] if covered else 0
            color, depth = stats["psnr_db"], stats["depth_rmse_m"]
            pixels = (color or {}).get("n", 0)
            require(
                pixels == (depth or {}).get("n", 0) <= hits
                and (key != "added" or pixels == rows["extra_views"]),
                "wrong fidelity denominator",
            )
        require(
            math.isclose(
                coverage["original"] + coverage["added"], coverage["extended"], abs_tol=1e-12
            ),
            "overlapping or lost coverage",
        )
        for key, arm in (("original", "primary"), ("extended", "combined")):
            require(
                math.isclose(
                    coverage[key] * hits / n, rows["coverage_per_query"][arm], abs_tol=1e-12
                ),
                "wrong context failure credit",
            )


def match_context(data, original):
    """The rendering comparison must revisit the same balanced map and probes."""
    observed = data["held"]
    guided = original["methods"]["guided"]
    require(
        data["shared_map_sha256"] == original["shared_map_sha256"]
        and observed["queries"] == guided["withheld"]
        and observed["correct_cold"] == guided["correct_cold"]
        and observed["wrong"] == guided["wrong_accepts"]
        and observed["unscored"] == guided.get("unscored_accepts", 0)
        and observed["warm"] == guided["warm_choices"]
        and observed["refused"] == guided["abstained"],
        "context comparison differs from 64-anchor trial",
    )
    later = data["later"]
    if "later" in guided:
        checks = guided["later"]
        require(
            later["eligible"] == original["opportunities"]
            and later["eligible_hits"] == checks["cold_recoveries_on_opportunities"]
            and later["wrong"] == checks["wrong_pose"]
            and later["unscored"] == checks["unscored"]
            and later["queries"] - later["refused"] == checks["later_verified"],
            "later context decisions differ",
        )


def check_restart(data):
    counts(
        data,
        "interrupted_frame",
        "durable_frames",
        "durable_pages",
        "reopened_frames",
        "initial_journal_bytes",
    )
    require(
        data["database_changed"] is True
        and data["initial_journal_bytes"] > 512
        and data["read_only_succeeded"] is False
        and data["read_only_error"] == "SQLITE_READONLY_ROLLBACK"
        and data["rollback_byte_identical"] is True
        and data["retry_byte_identical"] is True
        and data["next_retry_duplicate"] is True
        and 0 < data["durable_pages"] <= data["durable_frames"] == 17
        and data["reopened_frames"] == data["interrupted_frame"] == 18
        and data["next_status"] == "relocalized",
        "insufficient recovery evidence",
    )


def check_motion_prefix(data):
    summary = data["prefix_summary"]
    counts(summary, "receipts", "posed", "motion_warnings", "evictions", "peak_resident_pages")
    status = summary["status"]
    counts(status, "origin", "tracked", "loop", "relocalized", "lost")
    require(
        data["background_flow"] is True
        and summary["segments"] == 1
        and sum(status.values()) == summary["receipts"] == PREFIX["walk"] // 2
        and summary["motion_warnings"] <= summary["posed"] == summary["receipts"] - status["lost"]
        and summary["peak_resident_pages"] == 3
        and 0 < data["cold_pages"] <= summary["evictions"] <= summary["posed"],
        "invalid background-flow prefix",
    )


def check_limited(data, route, frames):
    methods = data["methods"]
    order = ["balanced", "mutual", "guided"]
    if route in ("karlsruhe", "kitti", "kitti05"):
        order.reverse()
    require(data["order"] == order and set(methods) == set(order), "missing limited control")
    step = 30 if route == "bedroom" else 10
    total = len(range(PREFIX[route], frames, step))
    require(
        (data["anchors_per_page"], data["delta"], data["later_step"]) == (64, 5, step)
        and data["later_queries"] == total,
        "wrong limited schedule",
    )
    require(
        re.fullmatch("[0-9a-f]{64}", data["shared_map_sha256"])
        and data["reservations"]["total"] <= 96 * 2**20
        and 0 < data["anchor_bytes"] <= (data["cold_pages"] + 3) * 64 * 44
        and data["appearance_bytes"] > 0,
        "wrong limited budget",
    )
    counts(data, "gained_vs_mutual", "lost_vs_mutual")
    require(
        methods["guided"]["correct_cold"] - methods["mutual"]["correct_cold"]
        == data["gained_vs_mutual"] - data["lost_vs_mutual"],
        "paired limited count differs",
    )
    for k, row in methods.items():
        counts(
            row,
            "withheld",
            "correct_cold",
            "wrong_accepts",
            "warm_choices",
            "abstained",
            "second_pass",
            "projected_verified",
            "projected_correct",
            "later_second_pass",
            "later_projected_verified",
            "novel",
            "novel_accepts",
        )
        if data.get("background_flow"):
            counts(row, "unscored_accepts", "missing_page_references", "distance_unscored")
            require(
                row["missing_page_references"]
                == methods["balanced"]["missing_page_references"]
                <= data["cold_pages"] + 3
                and row["distance_unscored"] == methods["balanced"]["distance_unscored"]
                and row["distance_unscored"] + row["novel"] <= total
                and (not row["missing_page_references"] or row["distance_unscored"] == total),
                "distance needs a complete reference",
            )
        else:
            require(not row.get("unscored_accepts"), "unexpected unscored acceptance")
        require(
            row["correct_cold"]
            + row["wrong_accepts"]
            + row["warm_choices"]
            + row["abstained"]
            + row.get("unscored_accepts", 0)
            == row["withheld"]
            == methods["balanced"]["withheld"]
            > 0
            and row["held_retrieval_ms"]["n"]
            == row["held_through_render_ms"]["n"]
            == row["withheld"]
            and row["novel_accepts"] <= row["novel"] <= total,
            "unaccounted limited query",
        )
        require(
            row["projected_correct"]
            <= row["projected_verified"]
            <= row["second_pass"]
            <= row["withheld"]
            and row["projected_correct"] <= row["correct_cold"]
            and row["later_projected_verified"] <= row["later_second_pass"] <= total
            and (
                k == "guided" or not (row["projected_verified"] or row["later_projected_verified"])
            )
            and (k != "balanced" or not (row["second_pass"] or row["later_second_pass"])),
            "unexpected projected matches",
        )
    if route != "karlsruhe":
        check_later(
            dict(data, methods={k: v["later"] for k, v in methods.items()}), total, set(order)
        )
    else:
        require(
            data["opportunities"] is None and all("later" not in r for r in methods.values()),
            "no reference orientation",
        )


def check_live(data):
    q = data["queue"]
    counts(q, "accepted", "dropped")
    accepted = q["accepted"]
    require(
        accepted + q["dropped"] == data["offered"] == data["decode_ms"]["n"] == 64
        and q["closed"]
        and q["waiting"] == q["active_bytes"] == q["queued_bytes"] == 0,
        "incomplete live run",
    )
    # The frozen worker predates outcome counters. Its runner verifies the
    # number of callbacks against the durable row count after draining.
    require(
        sum(data["pressure"].values()) == accepted > 0
        and all(data[k]["n"] == accepted for k in ("callback_ms", "worker_ms", "wait_ms"))
        and q.get("completed", accepted) == accepted
        and not q.get("failed")
        and not q.get("cancelled"),
        "incomplete worker receipts",
    )
    require(
        q["peak_queued_bytes"] <= data["reservations"]["queue"]
        and q["peak_waiting"] <= data["config"]["queue"]
        and data["reservations"]["total"] <= data["config"]["memory_mib"] * 2**20,
        "live limit exceeded",
    )


def check_journey(runs, expected, version, hz, methods):
    require(len(runs) == len(methods) and {r["method"] for r in runs} == methods, "methods differ")
    for row in runs:
        m = row["metrics"]
        cfg = row["config"]
        n = expected["frames"]
        check_source(row, expected, version, reference=False)
        check_config(cfg, row["method"], version)
        counts(
            m,
            "offered",
            "processed",
            "tracked",
            "lost",
            "dropped",
            "max_gap_frames",
            "over_deadline",
        )
        require(row["route"] == expected["route"], "wrong route")
        require(
            row["render_every"] == (0 if row["method"] == "orb2" else 12), "wrong render schedule"
        )
        require(
            row["start"] == 0 and row["stride"] == 1 and row["limit"] is None and row["hz"] == hz,
            "schedule mismatch",
        )
        require(m["entire_route"] and m["offered"] == n, "partial trace")
        duration = row["duration_s"]
        startup = row["result"]["startup_s"] if row["method"] == "orb2" else 0
        window = (n - 1) / hz if hz else 0
        require(
            math.isfinite(duration)
            and duration > 0
            and math.isfinite(startup)
            and startup >= 0
            and duration >= startup + window,
            "duration cannot contain the measured startup and arrival schedule",
        )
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
            m["peak_rss_bytes"] == row["result"]["peak_rss_bytes"] > 0
            and row["vram_peak_bytes"] is None,
            "unsupported memory measurement",
        )
        if row["method"] == "orb2":
            require(
                "cold_correct" not in m and row["result"]["separate_feeder_peak_bytes"] > 0,
                "missing feeder measurement",
            )
            continue
        if version in (MOTION, STEREO_FLOW):
            counts(m, "motion_warnings")
            require(
                m["motion_warnings"] <= (m["tracked"] if cfg["background_flow"] else 0),
                "unexpected motion warnings",
            )
        counts(m, "cold_correct", "cold_wrong", "cold_unscored", "cold_accepted")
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


def check_query_memory(data, expected):
    identity = {k: v for k, v in expected.items() if k != "frames"}
    identity["reference_sha256"] = None
    require(
        data["identity"] == identity
        and data["route"] == expected["route"]
        and data["revisions"] == {"before": CONTEXT, "after": QUERY}
        and re.fullmatch("[0-9a-f]{64}", data["shared_map_sha256"])
        and set(data["methods"]) == {"single", "context"},
        "different query builds or input",
    )
    accepted = set()
    for arms in data["methods"].values():
        digests = set()
        require(set(arms) == {"before", "after"}, "missing query comparison")
        for rows in arms.values():
            require(len(rows) == 3, "missing query repetition")
            for row in rows:
                counts(row, "n", "accepted", "peak_rss_bytes")
                require(
                    row["n"] == 12
                    and 0 < row["accepted"] <= 12
                    and min(row["peak_rss_bytes"], row["cpu_p50_ms"], row["wall_p50_ms"]) > 0
                    and re.fullmatch("[0-9a-f]{64}", row["sha256"]),
                    "invalid query measurement",
                )
                accepted.add(row["accepted"])
                digests.add(row["sha256"])
        require(len(digests) == 1, "changed query decisions or pixels")
    require(len(accepted) == 1, "changed acceptance count")


def check_renderer(data):
    require(
        data["views_per_run"] == 30
        and data["repetitions"] == 3
        and set(data["methods"]) == {"original", "banded"}
        and re.fullmatch("[0-9a-f]{64}", data["map_sha256"]),
        "missing renderer comparisons",
    )
    builds = {
        "original": (LIMITED, "a5236577add1a55016ca4d50fa3b8aad52a78159110cfec704d31406460f39ca"),
        "banded": (EXTRA, "e459fc29a2fd2d2c477ad338ef847eb48df020b5317868fa190da91e1b26b8c9"),
    }
    digests = set()
    for key, (revision, renderer) in builds.items():
        meta = data["engines"][key]
        require(
            meta["revision"] == revision
            and meta["renderer_sha256"] == renderer
            and len(data["methods"][key]) == 3,
            "unexpected renderer or repetition count",
        )
        for row in data["methods"][key]:
            require(
                row["n"] == 30
                and row["peak_rss_bytes"] > 0
                and min(row["cpu_p50_ms"], row["wall_p50_ms"]) > 0
                and re.fullmatch("[0-9a-f]{64}", row["sha256"]),
                "invalid renderer result",
            )
            digests.add(row["sha256"])
    require(len(digests) == 1, "different rendered pixels or support")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_group(name, data, expected):
    kind, route, revision, hz, methods = inventory()[name]
    if kind == "journey":
        return check_journey(data, expected, revision, hz, methods)
    if kind == "no_eviction":
        counts(data, "tracked", "lost", "pages", "longest_loss", "queries", "receipts", "evictions")
        require(
            data["route"] == route
            and data["identity"] == {k: v for k, v in expected.items() if k != "frames"}
            and data["status"] == "no_eviction"
            and data["anchors_per_page"] == 64
            and data["prefix_frames"] == PREFIX[route] == data["receipts"] * 2
            and data["pages"] <= data["capacity"] == 3
            and data["tracked"] + data["lost"] == data["receipts"]
            and data["longest_loss"] <= data["lost"]
            and data["queries"] == data["evictions"] == 0
            and "methods" not in data,
            "invalid no-eviction diagnostic",
        )
        return
    if kind == "renderer":
        return check_renderer(data)
    if kind == "query_memory":
        return check_query_memory(data, expected)
    if kind == "stereo":
        require(
            [(r["page"], r["origin"], r["input"]) for r in data] == [(1, 0, 1576), (2, 18, 1586)]
            and all(r["translation_error_m"] > 3 for r in data),
            "unexpected pair evidence",
        )
        return
    if kind == "correction":
        require(
            data["frames"] == expected["frames"]
            and data["rollback_verified"]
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
    check_source(data, expected, revision, reference=kind not in ("live", "restart"))
    if kind == "restart":
        return check_restart(data)
    if kind == "live":
        require(
            data["live_module_sha256"]
            == "b7d1c0cff534200f422bc5d1caeff5c00174c6d2b0aa42eda5fdcfdff7877fdb"
            and name == f"live-{route}-{data['config']['memory_mib']}-{data['mode']}",
            "wrong worker condition",
        )
        check_config(data["config"], "balanced", revision, data["config"]["memory_mib"])
        return check_live(data)
    require(data["prefix_frames"] == PREFIX[route], "wrong prefix length")
    if kind == "context":
        return check_context(data, route, expected["frames"])
    require(data.get("guided", False) is False, "unexpected guided mode")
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
        require(set(pairs) == {"both", "neither", "balanced_only", "distinct_only"}, "invalid pair")
        counts(pairs, *pairs)
        for key, row in methods.items():
            counts(row, "correct_cold", "warm_choices", "wrong_accepts", "abstained", "withheld")
            require(
                row["observation_slots"] == data["cold_pages"] + 3
                and row["anchor_bytes"] == 44 * row["observation_slots"] * data["anchors_per_page"]
                and row["withheld"] == data["cold_pages"] > 0,
                "retained slots or query count differs",
            )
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
                and data["delayed"]["anchors_per_page"] == data["anchors_per_page"]
                and data["delayed"]["prefix_frames"] == PREFIX[route],
                "wrong later probes",
            )
            check_later(
                data["delayed"], len(range(PREFIX[route], expected["frames"], 10)), set(methods)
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
        for row in methods.values():
            counts(
                row,
                "accepted_cold",
                "warm",
                "refused",
                "offered",
                "scored_cold",
                "correct",
                "wrong",
            )
            require(
                row["accepted_cold"] + row["warm"] + row["refused"] == row["offered"]
                and row["correct"] + row["wrong"] == row["scored_cold"] <= row["accepted_cold"],
                "unaccounted paired views",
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
        check_recovery(data, route, expected["frames"])
    elif kind == "limited":
        if revision == MOTION_SCORE:
            check_motion_prefix(data)
        else:
            require(not data.get("background_flow"), "unexpected motion repair")
        check_limited(data, route, expected["frames"])


def check_shared(runs, shared):
    metrics = {row["method"]: row["metrics"] for row in runs}
    base = metrics.pop("balanced")
    require(set(shared) == set(metrics), "missing common-pose comparison")
    for name, item in shared.items():
        counts(item, "shared")
        n = item["shared"]
        a, b = base["scored_poses"], metrics[name]["scored_poses"]
        require(max(0, a + b - base["offered"]) <= n <= min(a, b), "impossible shared count")
        for k, original in (("balanced_ate_m", base), ("method_ate_m", metrics[name])):
            err = item[k]
            require(
                (n < 3 and err is None) or (n >= 3 and err is not None and err >= 0),
                "unsupported common-pose error",
            )
            if n >= 3 and n == original["scored_poses"]:
                require(
                    math.isclose(err, original["online_ate_m"], abs_tol=1e-8),
                    "common-pose error differs",
                )


def check_interruptions(blocks, expected):
    """No inferred completion, peak after shutdown, final map, or corrected ATE."""
    require(set(blocks) == set(ENDURANCE), "missing interruption evidence")
    rows = []
    for name in ENDURANCE:
        item = blocks[name]
        _, _, revision, hz, methods = inventory()[name]
        runs = item["data"]
        n = item["matched_offers"]
        require(
            item["status"] == "interrupted"
            and item["planned_hz"] == hz
            and item["planned_revision"] == revision
            and item["planned_offers"] == expected["frames"]
            and n == 8009
            and len(runs) == len(methods)
            and {r["method"] for r in runs} == methods,
            "unexpected interrupted comparison",
        )
        for run in runs:
            counts(run, "rows_logged")
            rows.append(run["rows_logged"])
            m = run["metrics"]
            counts(
                m,
                "offered",
                "tracked",
                "processed",
                "lost",
                "dropped",
                "scored_poses",
                "observed_rss_bytes",
                "peak_waiting",
                "over_deadline",
            )
            require(
                n <= rows[-1] < expected["frames"]
                and n == m["offered"] == m["processed"] + m["dropped"]
                and m["processed"] == m["tracked"] + m["lost"] == m["latency_ms"]["n"]
                and m["tracked"] == m["scored_poses"]
                and m["peak_waiting"] <= 2
                and m["over_deadline"] <= m["processed"]
                and m["observed_rss_bytes"] > 0,
                "interrupted offer accounting mismatch",
            )
            if run["method"] != "orb2":
                counts(
                    m, "cold_correct", "cold_wrong", "cold_accepted", "cold_unscored", "evictions"
                )
                require(
                    m["cold_correct"] + m["cold_wrong"] == m["cold_accepted"] <= m["tracked"]
                    and m["cold_unscored"] == 0
                    and m["peak_resident_pages"] <= 3,
                    "interrupted cold-match mismatch",
                )
        check_shared(runs, item["common_poses"])
    require(min(rows) == 8009, "unequal prefix")
    # This is the only exception to the complete-run inventory. Pin the entire
    # diagnostic including the individual trace hashes and all missing outcomes.
    encoded = json.dumps(blocks, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(
        hashlib.sha256(encoded).hexdigest()
        == "ed8cc2da496682fe84f571d4c507634e2837388538c0176612e3a9fb06510cf1",
        "different interruption evidence",
    )


def validate(bundle, *, partial=False):
    public_fields(bundle)
    interrupted = bundle["schema"] == INTERRUPTED
    require(interrupted or bundle["schema"] == SCHEMA, "unrecognized study")
    keys = {"schema", "inputs", "groups"}
    if interrupted:
        keys.add("interruptions")
    require(set(bundle) == keys, "unexpected study fields")
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())
    require(bundle["inputs"] == expected, "input inventory changed")
    plan = inventory()
    selected = bundle["groups"]
    require(selected and set(selected) <= set(plan), "unknown or missing studies")
    if interrupted:
        require(set(plan) - set(selected) == set(ENDURANCE), "invalid interrupted inventory")
        check_interruptions(bundle["interruptions"], expected["bedroom"])
    elif not partial:
        require(set(plan) == set(selected), f"missing runs: {sorted(set(plan) - set(selected))}")
    for name, group in selected.items():
        kind, route, revision, _, _ = plan[name]
        require(
            (group["kind"], group["route"]) == (kind, route)
            and group["revision"] == (None if kind in SCRIPT_ONLY else revision)
            and group.get("script_revision") == (revision if kind in SCRIPT_ONLY else None),
            "wrong experiment",
        )
        try:
            check_group(name, group["data"], expected[route])
            if "common_poses" in group:
                require(kind == "journey" and len(group["data"]) > 1, "invalid common-pose group")
                check_shared(group["data"], group["common_poses"])
            if kind == "query_memory":
                control = "limited-" + route
                if control in selected:
                    require(
                        group["data"]["shared_map_sha256"]
                        == selected[control]["data"]["shared_map_sha256"],
                        "query memory map differs",
                    )
            if kind == "context":
                control = "limited-walk-repair" if route == "walk" else "limited-" + route
                if control in selected:
                    match_context(group["data"], selected[control]["data"])
        except (KeyError, ValueError, TypeError) as e:
            raise ValueError(f"{name}: {e}") from e


def merge(previous, additional, *, partial=False):
    """Combine disjoint, independently checked trial batches without replaying either."""
    validate(previous, partial=True)
    validate(additional, partial=True)
    require(previous["schema"] == additional["schema"] == SCHEMA, "use the original checkpoints")
    original = previous["groups"]
    extra = additional["groups"]
    overlap = original.keys() & extra.keys()
    require(not overlap, f"refusing to replace recorded groups: {sorted(overlap)}")
    # Keep the canonical order for the report, no matter which batch completed first.
    all_groups = {**original, **extra}
    result = {
        "schema": SCHEMA,
        "inputs": previous["inputs"],
        "groups": {k: all_groups[k] for k in inventory() if k in all_groups},
    }
    # Recheck links between groups that were previously in different batches.
    validate(result, partial=partial)
    return result


def collect(root, partial=False, references=None):
    groups = {}
    inputs = json.loads((ROOT / "docs" / "inputs.json").read_text())
    for name, (kind, route, version, hz, methods) in inventory().items():
        file = root / ("ret-kitti/check-pairs.json" if kind == "stereo" else name + "/scores.json")
        if partial and not file.exists():
            continue
        data = json.loads(file.read_text())
        if kind == "limited" and version == MOTION_SCORE:
            path = file.with_name("common.rmap")
            require(data["shared_map_sha256"] == file_digest(path), "different repaired map")
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                summary = data["prefix_summary"]
                totals = db.execute(
                    "SELECT count(*),count(page),(SELECT count(*) FROM poses) FROM events"
                ).fetchone()
                require(
                    totals == (summary["receipts"], summary["posed"], data["cold_pages"] + 3),
                    "repaired prefix map differs",
                )
        if kind == "no_eviction":
            db = sqlite3.connect(
                file.with_name("common.rmap").resolve().as_uri() + "?mode=ro", uri=True
            )
            try:
                totals = db.execute(
                    "SELECT count(*),count(page),(SELECT count(*) FROM poses) FROM events"
                ).fetchone()
                require(
                    totals == (data["receipts"], data["tracked"], data["pages"]),
                    "prefix map differs",
                )
            finally:
                db.close()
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
        # Some diagnostics lack a revision in their original receipts. Link
        # their reproducer without claiming it was recorded by the run.
        if kind == "renderer":
            path = root / (route + "-unpaced") / "balanced" / "map.rmap"
            require(data["map_sha256"] == file_digest(path), "different renderer map")
            provenance = {"revision": data["engines"]["banded"]["revision"]}
        elif kind == "query_memory":
            provenance = {"revision": data["revisions"]["after"]}
        elif kind in SCRIPT_ONLY:
            provenance = {"revision": None, "script_revision": version}
        else:
            measured = data[0] if kind == "journey" else data
            provenance = {"revision": measured.get("revision")}
        groups[name] = {"kind": kind, "route": route, **provenance, "data": data}
        if kind == "journey" and len(data) > 1 and references and route in references:
            from common_poses import compare

            check_journey(data, inputs[route], version, hz, methods)
            groups[name]["common_poses"] = compare(
                file.parent, data, route, references[route], inputs[route]
            )
    bundle = {
        "schema": SCHEMA,
        "inputs": inputs,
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
        "--extend",
        type=Path,
        metavar="CHECKPOINT",
        help="combine a validated earlier study with distinct new groups from --from-runs",
    )
    p.add_argument(
        "--reference",
        nargs=2,
        metavar=("ROUTE", "FILE"),
        action="append",
        default=[],
        help="rescore the common tracked frames for this route after measurement",
    )
    p.add_argument(
        "--partial",
        action="store_true",
        help="explicitly allow a local preview with missing cohorts",
    )
    args = p.parse_args()
    if args.verify:
        if args.reference or args.extend or args.out:
            p.error("--reference, --extend and --out require --from-runs")
        bundle = json.loads(args.verify.read_text())
        validate(bundle, partial=args.partial)
    else:
        if args.out is None:
            p.error("--from-runs needs --out")
        refs = {k: Path(file) for k, file in args.reference}
        if len(refs) != len(args.reference) or not set(refs) <= set(PREFIX):
            p.error("provide each known reference at most once")
        previous = None
        if args.extend is not None:
            previous = json.loads(args.extend.read_text())
            validate(previous, partial=True)
        bundle = collect(args.from_runs, args.partial or previous is not None, refs)
        if previous is not None:
            bundle = merge(previous, bundle, partial=args.partial)
        with args.out.open("x") as out:
            out.write(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    print(f"Checked {len(bundle['groups'])} of {len(inventory())} scored experiment groups.")
    if bundle["schema"] == INTERRUPTED:
        print("Two 0.4 Hz Bedroom groups interrupted. No journey credit for their prefixes.")
