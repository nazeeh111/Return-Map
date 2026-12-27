"""Render a standalone, sortable HTML report from the verified aggregate study."""

from __future__ import annotations

import argparse
import base64
import json
from html import escape
from pathlib import Path
from statistics import median

from study import ROOT, validate

ROUTES = {
    "tum": "TUM Freiburg 1 RPY",
    "karlsruhe": "Karlsruhe 0019",
    "lounge": "Stanford Lounge",
    "kitti": "KITTI 09",
    "kitti05": "KITTI 05",
    "xyz": "TUM Freiburg 1 XYZ",
    "walk": "TUM Freiburg 3 walking RPY",
    "bedroom": "Redwood Bedroom",
}
NAMES = {
    "background": "Background flow",
    "stereo-flow": "Stereo flow",
    "orb2": "ORB-SLAM2",
    "spz": "SPZ codec",
    "paging": "Response ranking",
    "prune": "Pruning",
    "compact": "Half precision",
    "sparse": "Sparse control",
    "point": "Sample center",
    "filtered": "Filtered color",
    "seed": "Sparse seed",
    "aligned": "Direct alignment",
}
MIB = 2**20


def cell(value, places=None, scale=1):
    if value is None:
        return "<td>—</td>"
    if type(value) is bool:
        return '<td class="yes">Yes</td>' if value else '<td class="no">No</td>'
    if isinstance(value, str):
        return "<td>" + escape(value) + "</td>"
    value *= scale
    digits = 0 if places is None else places
    return f'<td data-n="{value}">{value:,.{digits}f}</td>'


def stat(row, key, places=2, field="mean", scale=1):
    return cell((row.get(key) or {}).get(field), places, scale)


def method(key):
    return cell(NAMES.get(key, key.capitalize()))


def ratio(n, total, other=None):
    if not total:
        return cell(None)
    other = other or 0
    parts = (("good", n), ("lost", other), ("drop", total - n - other))
    bars = "".join(
        f'<i class="{css}" style="width:{value / total * 100:.5f}%"></i>'
        for css, value in parts
        if value
    )
    return f'<td data-n="{n / total}"><span class="range"><span class="stack" aria-hidden="true">{bars}</span><span>{100 * n / total:.1f}%</span></span></td>'


def table(caption, columns, rows):
    head = "".join(f'<th scope="col">{escape(x)}</th>' for x in columns.split("|"))
    body = "".join("<tr>" + "".join(r) + "</tr>" for r in rows)
    return f'<h2>{escape(caption)}</h2><div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def legend(*labels):
    return (
        '<div class="legend">'
        + "".join(
            f'<span><i class="{css}"></i>{escape(text)}</span>'
            for css, text in zip(("good", "lost", "drop"), labels)
        )
        + "</div>"
    )


def journey(name, runs, shared=None):
    hz = runs[0]["hz"]
    n = runs[0]["metrics"]["offered"]
    rate = f"{hz:g} Hz" if hz else "Unpaced"
    note = "Fixed-rate replay" if hz else "Unpaced check"
    if name.endswith("-extra"):
        note = "Additional recording"
    if name == "kitti05-repeat":
        note = "Secondary repeat"
    if name.endswith("-final"):
        note = "After repair"
    if name.endswith("-low"):
        note = "Initial comparison"
    if "codec" in name:
        note = "SPZ control"
    if name.endswith("-color"):
        note = "Color control"
    motion = name.endswith("-background") or name == "walk-paced"
    if motion:
        note = "Background flow"
    stereo = name.endswith(("-stereo", "-stereo-paced"))
    if stereo:
        note = "Stereo motion"
    if hz == 10:
        note = "Stress test"
    title = f"{rate} · {note}"
    summary = f"{n:,} recorded pairs. Completion requires 90% pose coverage, no missing stretch longer than 5% of the journey and a pose on the last offer."
    if hz and hz < 1:
        summary += f" The source was slowed to one pair every {1 / hz:g} seconds."
    body = f"<p>{summary}</p>" + legend("Pose", "Lost", "Dropped")
    if name == "kitti05-repeat":
        body += "<p>A second full run of all eleven methods while the first external tracker was closing. The primary KITTI 05 comparison remains in the overview. Differences in host load, admissions and pressure can change both the map and the trajectory.</p>"
    if motion:
        body += "<p>Walking RPY informed the RGB-D repair. This is a diagnostic comparison. On a motion warning, the tracker reports an uncertain pose and freezes geometry. Check pose error alongside continuity.</p>"
    if stereo:
        body += "<p>Karlsruhe informed the choice of sparse disparity refinement and robust temporal fitting. These are diagnostic reruns on previously examined drives. The dense disparity computation is unchanged.</p>"
    primary = []
    cold = []
    quality = []
    cost = []
    disk = []
    for run in runs:
        key = run["method"]
        label = method(key) if key != "paging" else cell("Plain paging")
        m = run["metrics"]
        other = key == "orb2"
        primary.append(
            [
                label,
                ratio(m["tracked"], n, m["lost"]),
                cell(m["completed"]),
                cell(m["tracked"]),
                cell(m["lost"]),
                cell(m["dropped"]),
                cell(m["online_ate_m"], 3),
                stat(m, "latency_ms", 0, "p95"),
                cell(m["peak_rss_bytes"], 1, 1 / MIB),
                cell(None if other else m["map_bytes"], 1, 1 / MIB),
            ]
        )
        cold.append(
            [
                label,
                cell(run["result"].get("evictions")),
                cell(m.get("cold_correct")),
                cell(m.get("cold_wrong")),
                cell(m.get("cold_unscored")),
                cell(m.get("corrections")),
                stat(m, "loop_before_m", 3),
                stat(m, "loop_after_m", 3),
                cell(m.get("corrected_ate_m"), 3),
            ]
        )
        quality.append(
            [
                label,
                stat(m, "coverage", 0, "n"),
                stat(m, "coverage", 1, scale=100),
                stat(m, "psnr_db"),
                stat(m, "depth_rmse_m", 3),
                stat(m, "cold_coverage", 0, "n"),
                stat(m, "cold_coverage", 1, scale=100),
                stat(m, "cold_psnr_db"),
            ]
        )
        cost.append(
            [
                label,
                cell(m["peak_waiting"]),
                cell(m.get("pressure_frames")),
                *([cell(m["motion_warnings"])] if motion else []),
                cell(m["over_deadline"]),
                stat(m, "latency_ms", 0, "p50"),
                stat(m, "latency_ms", 0, "p99"),
                stat(m, "queue_wait_ms", 0, "p95"),
                stat(m, "cpu_ms", 1),
                cell(run["duration_s"], 0),
            ]
        )
        size = run.get("payload_bytes", {})
        disk.append(
            [label]
            + [
                cell(size.get(k), 2, 1 / MIB)
                for k in (
                    "anchors",
                    "probes_and_calibration",
                    "thumbnails",
                    "fine",
                    "coarse",
                    "receipts",
                )
            ]
            + [cell(m.get("growth_bytes_per_offer"), 1, 1 / 1024)]
        )
    body += table(
        "Journey continuity and cost",
        "Method|Posed|Complete|Tracked|Lost|Dropped|ATE m|p95 ms|RAM MiB|Disk MiB",
        primary,
    )
    if shared:
        scored = {r["method"]: r["metrics"]["scored_poses"] for r in runs}
        body += table(
            "Trajectory error on the same frames",
            "Compared with balanced|Shared / offered|Balanced only|Other only|Balanced m|Other m",
            [
                [
                    method(key),
                    outcome(pair["shared"], n),
                    cell(scored["balanced"] - pair["shared"]),
                    cell(scored[key] - pair["shared"]),
                    cell(pair["balanced_ate_m"], 3),
                    cell(pair["method_ate_m"], 3),
                ]
                for key, pair in shared.items()
            ],
        )
        body += "<p>Each row aligns the two online paths independently to the reference at exactly the same source indices. The subset changes between rows. A small common subset can hide the hardest views. Check the full completion counts above.</p>"
    body += table(
        "Accepted cold returns and loop correction",
        "Method|Evictions|Correct|Wrong|Unscored|Corrections|Before m|After m|Final ATE m",
        cold,
    )
    body += "<p>Before and after are mean translation residuals on scored cold closures. A final corrected trajectory can still drift.</p>"
    body += table(
        "Pre-fusion rendering",
        "Method|Renders|Covered %|PSNR dB|Depth RMSE m|Cold renders|Cold %|Cold dB",
        quality,
    )
    body += table(
        "Latency and pressure",
        "Method|Peak queue|Pressure frames"
        + ("|Motion warnings" if motion else "")
        + "|Over 100 ms|p50 ms|p99 ms|Wait p95 ms|Mean CPU ms|Total s",
        cost,
    )
    body += table(
        "Stored payloads in MiB",
        "Method|Anchors|Keyframes|Thumbnails|Fine|Coarse|Receipts|Disk KiB / offer",
        disk,
    )
    body += "<p>Total storage includes SQLite overhead. Keyframes here are depth and intensity probes with calibration.</p>"
    external = next((r for r in runs if r["method"] == "orb2"), None)
    if external is not None:
        startup = external["result"]["startup_s"]
        feeder = external["result"]["separate_feeder_peak_bytes"] / MIB
        body += (
            "<p><b>ORB-SLAM2</b> runs with no map limit. Its RAM peak includes the vocabulary. "
            f"The separate input process peaked at {feeder:,.2f} MiB. Startup took {startup:,.1f} s."
        )
        if hz:
            window = (n - 1) / hz
            outside = external["duration_s"] - startup - window
            body += (
                f" After subtracting startup and the {window:,.1f} s between the first and last "
                f"scheduled offers, {outside:,.1f} s remain. This includes setup, final processing "
                "and shutdown. Per-frame latency ends when a pose or loss is returned."
            )
        body += "</p>"
    return "Journeys", title, body


def retention(data):
    methods = data["methods"]
    base = methods["balanced"]
    n = base["withheld"]
    title = f"{data['anchors_per_page']} anchors · offset {data['delta']}"
    body = f"<p>{n:,} withheld views from a prefix of {data['prefix_frames']:,} inputs. Each policy had {base['anchor_bytes']:,} anchor bytes and {base['appearance_bytes']:,} appearance bytes. No motion prior.</p>"
    if data["route"] == "karlsruhe":
        body += "<p>Karlsruhe uses a 7 m proximity check only. No orientation reference is available.</p>"
    body += legend("Correct cold", "Warm choice", "Wrong or refused")
    body += table(
        "Withheld neighbors",
        "Selection|Cold hit rate|Correct|Wrong|Warm|Refused|Query coverage %|PSNR dB|Search p95 ms|RAM MiB",
        [
            [
                method(k),
                ratio(r["correct_cold"], n, r["warm_choices"]),
                cell(r["correct_cold"]),
                cell(r["wrong_accepts"]),
                cell(r["warm_choices"]),
                cell(r["abstained"]),
                cell(r["coverage_per_withheld"], 2, 100),
                stat(r, "covered_psnr_db"),
                stat(r, "held_retrieval_ms", 0, "p95"),
                cell(r["peak_rss_bytes"], 1, 1 / MIB),
            ]
            for k, r in methods.items()
        ],
    )
    pairs = data["paired"]
    body += f"<p>Balanced only {pairs['balanced_only']} · Distinct only {pairs['distinct_only']} · Both {pairs['both']} · Neither {pairs['neither']}. Coverage credits zero for failures.</p>"
    body += table(
        "Cost and distant probes",
        "Selection|Mean selection ms|Through render p95 ms|Distant|Accepted|Hardest|Accepted in hardest",
        [
            [
                method(k),
                stat(r, "selection_ms", 2),
                stat(r, "success_through_render_ms", 0, "p95"),
                cell(r["novel"]),
                cell(r["novel_accepts"]),
                cell(r["hard_novel"]),
                cell(r["hard_novel_accepts"]),
            ]
            for k, r in methods.items()
        ],
    )
    if "delayed" in data:
        delayed = data["delayed"]
        body += table(
            "Chronologically later views",
            "Selection|Queries|Verified|Correct pose|Wrong pose|Unscored|Opportunities|Cold recoveries",
            [
                [
                    method(k),
                    cell(delayed["later_queries"]),
                    cell(r["later_verified"]),
                    cell(r["correct_pose"]),
                    cell(r["wrong_pose"]),
                    cell(r["unscored"]),
                    cell(delayed["opportunities"]),
                    cell(r["cold_recoveries_on_opportunities"]),
                ]
                for k, r in delayed["methods"].items()
            ],
        )
        body += "<p>Opportunities require a spatial departure and a comparable direction of view. Adjacent inputs can describe the same visit. Zero opportunities provide no recall estimate.</p>"
    return "Anchors", title, body


def outcome(n, total):
    if not total:
        return cell(None)
    return f'<td data-n="{n / total}">{n}/{total}</td>'


def recovery(data):
    body = f"<p>{data['later_queries']} queries on a frozen map after a prefix of {data['prefix_frames']:,} inputs. {data['opportunities']} views met the departure and return rule.</p>"
    if data["diagnosed_views"]:
        body += "<p>Three adjacent Lounge views motivated the repair. They appear in this rerun. They are one physical approach and cannot establish independent generalization.</p>"
    body += table(
        "Search outcomes",
        "Method|Second passes|Verified|Wrong pose|Opportunity hits|Distant accepts|Distant probes|p95 ms|RAM MiB",
        [
            [
                method(k),
                cell(r["second_pass"]),
                cell(r["later_verified"]),
                cell(r["wrong_pose"]),
                cell(r["cold_recoveries_on_opportunities"]),
                cell(r["distant_verified"]),
                cell(r["distant_queries"]),
                stat(r, "retrieval_ms", 0, "p95"),
                cell(r["peak_rss_bytes"], 1, 1 / MIB),
            ]
            for k, r in data["methods"].items()
        ],
    )
    if data["diagnosed_views"]:
        diagnosed = data["diagnosed_views"]
        body += table(
            "Opportunity hits by prior exposure",
            "Method|Diagnostic views|Other eligible views|All eligible views",
            [
                [
                    method(k),
                    outcome(r["diagnosed_recovered"], diagnosed),
                    outcome(
                        r["cold_recoveries_on_opportunities"] - r["diagnosed_recovered"],
                        data["opportunities"] - diagnosed,
                    ),
                    outcome(r["cold_recoveries_on_opportunities"], data["opportunities"]),
                ]
                for k, r in data["methods"].items()
            ],
        )
    body += table(
        "Rendering after retrieval",
        "Method|Correct cold|Through render p95 ms|Coverage on correct cold %|Coverage per query %|PSNR dB|Depth RMSE m",
        [
            [
                method(k),
                cell(r["correct_cold"]),
                stat(r, "correct_cold_through_render_ms", 0, "p95"),
                stat(r, "coverage", 1, scale=100),
                cell(r["coverage_per_query"], 2, 100),
                stat(r, "psnr_db"),
                stat(r, "depth_rmse_m", 3),
            ]
            for k, r in data["methods"].items()
        ],
    )
    body += "<p>Coverage per query gives zero credit to every refusal, warm match and incorrect or unscored pose. The other rendering statistics use only correct cold responses. All figures describe the same query images used for localization.</p>"
    return "Recovery", "Guided search", body


def limited(data):
    rows = data["methods"]
    n = rows["balanced"]["withheld"]
    body = f"<p>{n} withheld neighbors five frames from the page origin. The three searches use the same {data['anchor_bytes']:,} anchor bytes and {data['appearance_bytes']:,} appearance bytes. Mutual is the guided search with local projection disabled.</p>"
    if data["route"] == "karlsruhe":
        body += "<p>Only the selected place is scored, within 7 m. No attitude reference is available.</p>"
    body += table(
        "After eviction",
        "Method|Correct cold|Wrong|Unscored|Warm|Refused|Projected fits|Correct projected|Coverage per query %|PSNR dB|p95 ms|RAM MiB",
        [
            [
                method(k),
                outcome(r["correct_cold"], n),
                cell(r["wrong_accepts"]),
                cell(r.get("unscored_accepts", 0)),
                cell(r["warm_choices"]),
                cell(r["abstained"]),
                cell(r["projected_verified"]),
                cell(r["projected_correct"]),
                cell(r["coverage_per_withheld"], 2, 100),
                stat(r, "covered_psnr_db"),
                stat(r, "held_through_render_ms", 0, "p95"),
                cell(r["peak_rss_bytes"], 1, 1 / MIB),
            ]
            for k, r in rows.items()
        ],
    )
    body += f"<p>Projection gained {data['gained_vs_mutual']} and lost {data['lost_vs_mutual']} correct cold views. Coverage gives failures zero credit. PSNR uses successful cold views. Latency includes decoding, search and any rendering.</p>"
    body += table(
        "Later probes",
        "Method|Queries|Distant|Distant accepts|Verified|Wrong pose|Opportunity hits|Search p95 ms",
        [
            [
                method(k),
                cell(data["later_queries"]),
                cell(None if r.get("distance_unscored") == data["later_queries"] else r["novel"]),
                cell(
                    None
                    if r.get("distance_unscored") == data["later_queries"]
                    else r["novel_accepts"]
                ),
                cell(r.get("later", {}).get("later_verified")),
                cell(r.get("later", {}).get("wrong_pose")),
                outcome(r["later"]["cold_recoveries_on_opportunities"], data["opportunities"])
                if "later" in r
                else cell(None),
                stat(r, "later_retrieval_ms", 0, "p95"),
            ]
            for k, r in rows.items()
        ],
    )
    if data.get("background_flow"):
        prefix = data["prefix_summary"]
        baseline = rows["balanced"]
        if baseline.get("missing_page_references"):
            body += f"<p>The 30 ms timestamp rule left {baseline['missing_page_references']} page origin without a reference pose. Matches to that origin remain unscored. No distance to the entire map can be certified on {baseline['distance_unscored']} later queries. Opportunity counts use only observed reference poses.</p>"
        body = (
            f"<p>Diagnostic rerun with background flow. The original prefix tracked 18 of 216 frames and never evicted a page. This prefix tracked {prefix['posed']} of {prefix['receipts']} frames, with {prefix['motion_warnings']} warning frames and {prefix['evictions']} evictions. All three search methods use the same rebuilt map.</p>"
            + body
        )
        return "Recovery", "64 anchors · motion repair", body
    return "Recovery", "64 anchors · local projection", body


def context(data):
    body = f"<p>Two independent workers opened the same 64-anchor map for {data['matched_queries']:,} paired guided queries. Decisions, poses and all original measured pixels matched. The additional region contains measurements from adjacent pages. Its quality can differ from the verified page.</p>"
    if data["route"] == "walk":
        body += "<p>This uses the repaired walking prefix. One page has no reference within the timestamp tolerance.</p>"
    if data["route"] == "karlsruhe":
        body += "<p>The position check here is a 7 m proxy. Orientation and departure opportunities are unavailable.</p>"
    outcomes, quality, costs = [], [], []
    for key, label in (("held", "Held"), ("later", "Later")):
        r = data[key]
        outcomes.append(
            [
                cell(label),
                outcome(r["correct_cold"], r["queries"]),
                cell(r["extra_views"]),
                cell(r["warm"]),
                cell(r["refused"]),
                cell(r["wrong"]),
                cell(r["unscored"]),
                outcome(r["eligible_hits"], r["eligible"]),
            ]
        )
        for region, title, denom in (
            ("original", "Page", "primary"),
            ("extended", "Combined", "combined"),
            ("added", "Added only", None),
        ):
            part = r[region]
            quality.append(
                [
                    cell(label + " · " + title),
                    stat(part, "coverage", 2, scale=100),
                    cell(r["coverage_per_query"].get(denom), 2, 100),
                    stat(part, "psnr_db", 0, "n"),
                    stat(part, "psnr_db"),
                    stat(part, "depth_rmse_m", 3),
                ]
            )
        for method, title in (("single", "Page"), ("context", "Combined")):
            m = r["methods"][method]
            costs.append(
                [
                    cell(label + " · " + title),
                    cell(m["neighbor_reads"]),
                    cell(m["read_bytes"], 2, 1 / MIB),
                    stat(m, "cpu_ms"),
                    stat(m, "latency_ms", 0, "p95"),
                    cell(data["peak_rss_bytes"][method], 2, 1 / MIB),
                ]
            )
    body += table(
        "Unchanged search outcomes",
        "Probe|Correct cold|Gained pixels|Warm|Refused|Wrong|Unscored|Opportunity hits",
        outcomes,
    )
    body += "<p>Gained pixels counts correct cold responses with additional supported pixels at valid query depths. Later queries can include nearby views without a departure.</p>"
    body += table(
        "Support and fidelity",
        "Region|Correct cold %|All queries %|Views with PSNR|PSNR dB|Depth RMSE m",
        quality,
    )
    body += "<p>Coverage is the fraction of valid input ranges supported by the render. All-query coverage credits zero on failure. Added only isolates the new region. Color and range errors use shared pixels in each region, so a change in PSNR can reflect a change in support.</p>"
    body += table(
        "Cost including search and rendering",
        "Probe|Neighbor reads|Payload MiB|Mean CPU ms|p95 ms|Worker RAM MiB",
        costs,
    )
    body += "<p>Bytes are total logical appearance reads. Latency includes decode and any rendering, including unsuccessful attempts. Peak RAM covers the full worker across both sets.</p>"
    return "Appearance", "Adjacent page support", body


def query_memory(data):
    body = "<p>Twelve evenly spaced withheld queries from the 64-anchor map. Three fresh processes per condition in alternating order. Every pose, decision and output byte matched across versions for the same mode. Each query includes decoding and reopening the map.</p>"
    rows = []
    for mode, label in (("single", "Matched page"), ("context", "With neighbors")):
        for key, title in (("before", "Earlier"), ("after", "Revised")):
            runs = data["methods"][mode][key]
            rows.append(
                [
                    cell(label),
                    cell(title),
                    outcome(runs[0]["accepted"], 12),
                    cell(median(r["peak_rss_bytes"] for r in runs), 2, 1 / MIB),
                    cell(max(r["peak_rss_bytes"] for r in runs), 2, 1 / MIB),
                    cell(median(r["cpu_p50_ms"] for r in runs), 2),
                    cell(median(r["wall_p50_ms"] for r in runs), 1),
                ]
            )
    body += table(
        "Read-only query measurements",
        "Mode|Version|Accepted|Median peak MiB|Max peak MiB|CPU ms|Wall ms",
        rows,
    )
    body += "<p>Memory covers the whole worker, including verification. Times are the median of three per-run medians. The revised renderer also projects the primary page in strips and computes image errors without gathering pixel arrays. Acceptance here records a returned pose. See Adjacent page support for reference-based correctness and coverage.</p>"
    return "Appearance", "Query memory", body


def renderer(data):
    body = "<p>Three fresh processes per renderer. Each rendered the same thirty views on the unpaced balanced map. RGB, depth, uncertainty and coverage masks matched byte for byte. The map did not change.</p>"
    body += table(
        "Render-only timing and whole-process memory",
        "Renderer|Median CPU ms|Median wall ms|Median peak MiB|Highest peak MiB",
        [
            [
                cell(label),
                cell(median(r["cpu_p50_ms"] for r in data["methods"][key]), 2),
                cell(median(r["wall_p50_ms"] for r in data["methods"][key]), 1),
                cell(median(r["peak_rss_bytes"] for r in data["methods"][key]), 2, 1 / MIB),
                cell(max(r["peak_rss_bytes"] for r in data["methods"][key]), 2, 1 / MIB),
            ]
            for key, label in (("original", "Full canvas"), ("banded", "Strips"))
        ],
    )
    body += "<p>Timing is the median of the three per-run medians. Memory includes opening the map, preparing the camera, loading up to three pages and hashing the outputs. Scheduling and allocator state can change these results. This test does not measure tracker memory.</p>"
    return "Appearance", "Renderer memory", body


def paired(kind, data):
    label = (
        "Color filter"
        if kind == "color"
        else f"Direct alignment · {data['anchors_per_page']} anchors"
    )
    body = "<p>Both processes used identical geometry and the same accepted cold views. Statistics include all accepted cold responses. Raw pressure and timing depend on the host.</p>"
    body += table(
        "Paired measurements",
        "Method|Cold|Correct|Wrong|Mean position mm|Rotation °|PSNR dB|Depth m|Covered %|p95 ms|RAM MiB",
        [
            [
                method(k),
                cell(r["accepted_cold"]),
                cell(r["correct"] if r["scored_cold"] else None),
                cell(r["wrong"] if r["scored_cold"] else None),
                stat(r, "translation_m", 2, scale=1000),
                stat(r, "rotation_deg", 3),
                stat(r, "psnr_db", 3),
                stat(r, "depth_rmse_m", 4),
                stat(r, "coverage", 2, scale=100),
                stat(r, "latency_ms", 0, "p95"),
                cell(r["peak_rss_bytes"], 1, 1 / MIB),
            ]
            for k, r in data["methods"].items()
        ],
    )
    delta = data["paired"].get("psnr_db")
    if delta:
        body += f"<p>PSNR rose on {delta['increased']} views and fell on {delta['decreased']}. Mean change {delta['difference']['mean']:+.3f} dB.</p>"
    if kind == "color":
        body += "<p>The two maps have matching non-color digests, pose decisions, depth errors and support masks. The filter changes only RGB on compatible measured neighborhoods.</p>"
    else:
        body += "<p>Alignment can improve agreement with the same image used for pose estimation. This test cannot measure novel-view fidelity.</p>"
    return "Appearance", label, body


def worker(groups):
    rows = []
    for g in groups:
        r = g["data"]
        q = r["queue"]
        rows.append(
            [
                cell(r["mode"].capitalize()),
                cell(r["config"]["memory_mib"]),
                cell(r["reservations"]["total"], 1, 1 / MIB),
                cell(r["peak_rss_bytes"], 1, 1 / MIB),
                cell(q["peak_waiting"]),
                cell(q["peak_queued_bytes"], 1, 1 / MIB),
                cell(q["accepted"]),
                cell(r["callback_ms"]["n"]),
                cell(q["dropped"]),
                cell(r["lost"]),
                cell(r["rendered"]),
                stat(r, "callback_ms", 0, "p95"),
            ]
        )
    body = "<p>The serial producer waits for every receipt. Burst submits as fast as decoding permits. Peak RAM includes the runtime, so it can exceed the admission budget. Queue memory is for copied waiting frames only.</p>"
    body += table(
        "Live worker with 64 offered pairs",
        "Mode|Limit MiB|Plan MiB|RSS MiB|Queue|Queued MiB|Accepted|Receipts|Dropped|Lost|Renders|p95 ms",
        rows,
    )
    return "Worker", "Live producer", body


def verify(kind, data):
    if kind == "restart":
        body = "<p>A child process stopped after inserting the frame receipt and before committing it. A deliberately small SQLite cache forced an uncommitted change to disk. Read-only access required rollback. On a copy, recovery restored every byte of the earlier database. An exact retry left the file unchanged.</p>"
        body += table(
            "Process interruption during geometry fusion",
            "Stopped at|Journal bytes|Restored frames|Pages|Next input|After restart|Duplicate retry",
            [
                [
                    cell(data[k])
                    for k in (
                        "interrupted_frame",
                        "initial_journal_bytes",
                        "durable_frames",
                        "durable_pages",
                        "next_status",
                        "reopened_frames",
                        "next_retry_duplicate",
                    )
                ]
            ],
        )
        body += "<p>The original stopped file and journal were preserved. The check covers process interruption only. Neither storage corruption nor power failure was simulated.</p>"
        return "Checks", "Interrupted write", body
    if kind == "stereo":
        body = "<p>Both accepts exceeded the original 3 m error threshold. These full-resolution SIFT correspondences test consistency with the stereo images. They do not change the two failures.</p>"
        body += table(
            "Median reprojection error",
            "Source → query|Tracks|Accepted px|Reference px|Adjacent reference px|Pose error m",
            [
                [
                    cell(f"{r['origin']} → {r['input']}"),
                    cell(r["accepted"]["correspondences"]),
                    cell(r["accepted"]["median_pixel_error"], 2),
                    cell(r["reference"]["median_pixel_error"], 2),
                    cell(r["adjacent_reference"]["median_pixel_error"], 2),
                    cell(r["translation_error_m"], 2),
                ]
                for r in data
            ],
        )
        return "Checks", "Stereo consistency", body
    body = f"<p>After a forced rollback, a controlled transform moved {data['affected']} of {data['pages']} page poses. SQLite denied access to appearance, anchors, thumbnails, annotations and frames during correction. The update requested none of these reads. All stored appearance checksums matched after reopening.</p>"
    body += table(
        "Applied correction on a private copy",
        "Frames|CPU ms|Wall ms|Note error m|Sample error m",
        [
            [
                cell(data["frames"]),
                cell(data["correction_cpu_ms"], 2),
                cell(data["correction_wall_ms"], 2),
                cell(f"{data['note_error_m']:.2e}"),
                cell(f"{data['sample_error_m']:.2e}"),
            ]
        ],
    )
    return "Checks", "Correction rollback", body


def interrupted_panel(name, item):
    """Keep missing endpoints out of the complete-journey tables."""
    n, planned = item["matched_offers"], item["planned_offers"]
    arm = "Color" if name == "bedroom-color" else "Tracking"
    title = f"{arm} · interrupted at 0.4 Hz"
    body = (
        f'<section id="{name}" data-family="Interruptions" data-route="Redwood Bedroom" '
        f'data-name="{title}" data-code="{name}">'
        f'<div class="head"><h1>Redwood Bedroom</h1><small>{title}</small></div>'
        f"<p>Workers stopped before closing their runs. The first {n:,} of {planned:,} "
        "scheduled offers are shared by all twelve logs. Extra logged offers after this "
        "cutoff are excluded. The rest of the route has no score. No completion, final map "
        "size, full-run peak or corrected trajectory can be inferred.</p>"
        "<p>Rate and method names come from the launch plan. No closing receipts exist. "
        "RAM is the largest logged process sample. For ORB-SLAM2 it excludes its separate "
        "sensor feeder. Map size is the last sampled database size in the prefix.</p>"
    )
    timing, accuracy, appearance = [], [], []
    for run in item["data"]:
        key, m = run["method"], run["metrics"]
        timing.append(
            [
                method(key),
                cell(run["rows_logged"]),
                cell(m["tracked"]),
                cell(m["lost"]),
                cell(m["dropped"]),
                cell(m["peak_waiting"]),
                stat(m, "latency_ms", 0, "p95"),
                cell(m["over_deadline"]),
                cell(m["observed_rss_bytes"], 1, 1 / MIB),
                cell(m.get("last_disk_bytes"), 1, 1 / MIB),
            ]
        )
        pair = item["common_poses"].get(key, {})
        accuracy.append(
            [
                method(key),
                cell(m["online_ate_m"], 3),
                cell(pair.get("shared")),
                cell(pair.get("balanced_ate_m"), 3),
                cell(pair.get("method_ate_m"), 3),
                cell(m.get("evictions")),
                cell(m.get("cold_correct")),
                cell(m.get("cold_wrong")),
            ]
        )
        if key != "orb2":
            appearance.append(
                [
                    method(key),
                    stat(m, "coverage", 0, "n"),
                    stat(m, "coverage", 1, "mean", 100),
                    stat(m, "psnr_db"),
                    stat(m, "depth_rmse_m", 3),
                    stat(m, "loop_before_m", 3),
                    stat(m, "loop_after_m", 3),
                ]
            )
    body += table(
        "Partial logs · shared prefix only",
        "Method|Logged|Posed|Lost|Dropped|Queue|p95 ms|Over 100 ms|RAM MiB|Map MiB",
        timing,
    )
    body += table(
        "Online positions in the prefix",
        "Method|ATE m|Shared|Base m|Method m|Evictions|Cold correct|Cold wrong",
        accuracy,
    )
    body += "<p>Shared positions use only frames tracked by that method and the balanced baseline. Both errors use independent rigid alignments. A method can have low error on a short subset.</p>"
    body += table(
        "Measured overlap and local loop residual",
        "Method|Renders|Coverage %|PSNR dB|Depth RMSE m|Before m|After m",
        appearance,
    )
    return body + "</section>"


def overview(groups, interruptions=None):
    """Link one full matched comparison per route and rate, keeping reruns separate."""
    trials, returns = [], []
    for name, group in groups.items():
        data = group["data"]
        route = group["route"]
        link = f'<td><a href="#{name}">{ROUTES[route]}</a></td>'
        if group["kind"] == "journey" and name.endswith(("-fast", "-extra", "-final", "-long")):
            row = next(run for run in data if run["method"] == "balanced")
            m = row["metrics"]
            trials.append(
                [
                    link,
                    cell(row["hz"], 1),
                    outcome(sum(r["metrics"]["completed"] for r in data), len(data)),
                    cell(m["completed"]),
                    ratio(m["tracked"], m["offered"], m["lost"]),
                    cell(m["dropped"]),
                    stat(m, "latency_ms", 0, "p95"),
                    cell(m["peak_rss_bytes"], 1, 1 / MIB),
                    cell(m["online_ate_m"] if m["completed"] else None, 3),
                ]
            )
        if group["kind"] == "no_eviction":
            returns.append([link, cell("No eviction")] + [cell(None)] * 7)
        if group["kind"] == "limited" and not data.get("background_flow"):
            baseline, guided = (data["methods"][key] for key in ("balanced", "guided"))
            order = (baseline, guided)
            returns.append(
                [link]
                + [outcome(row["correct_cold"], row["withheld"]) for row in order]
                + [
                    outcome(row["later"]["cold_recoveries_on_opportunities"], data["opportunities"])
                    if "later" in row
                    else cell(None)
                    for row in order
                ]
                + [cell(guided.get("later", {}).get("wrong_pose"))]
                + [cell(row["coverage_per_withheld"], 1, 100) for row in order]
                + [stat(guided, "held_through_render_ms", 0, "p95")]
            )
    if not (trials or returns):
        return []
    body = (
        '<div class="head"><h1>All recordings</h1><small>Continuity and cold returns</small></div>'
    )
    if trials:
        body += "<p>Open a route for all methods. The first count shows how many methods completed that route at that rate. The remaining columns describe the balanced tracker. Only complete runs show trajectory error here. The working budget was 96 MiB. Process RAM can exceed it.</p>"
        body += legend("Pose", "Lost", "Dropped")
        body += table(
            "Matched journeys",
            "Route|Hz|Methods finished|Complete|Posed|Dropped|p95 ms|RAM MiB|ATE m",
            trials,
        )
        body += "<p>Low rates slow the source. The 10 Hz feed stresses admission. Earlier runs and repairs have separate panels in Journeys.</p>"
        if interruptions:
            body += (
                "<p><strong>Two interrupted trials.</strong> Both 0.4 Hz Bedroom groups stopped early. "
                'Inspect the shared prefix in the <a href="#bedroom-long">tracking</a> and '
                '<a href="#bedroom-color">color</a> panels. Neither counts as a completed journey.</p>'
            )
    if returns:
        body += table(
            "Same map, 64 anchors per page",
            "Route|Held base|Held guided|Later base|Later guided|Later wrong guided|Base %|Guided %|Guided p95 ms",
            returns,
        )
        body += "<p>Base uses one pass. Held counts correct recoveries of withheld neighbors. Later counts recoveries after a departure and return. Wrong includes all later wrong acceptances. A dash means no eligible return or no reference. Percentages show mean render coverage over all held queries, counting failed attempts as zero. The time includes decoding, search and any rendering. Guided search can spend more CPU time and RAM on the same map.</p>"
        body += "<p>Karlsruhe uses a 7 m proximity check. The walking RPY prefix failed before eviction. Its diagnostic rerun appears separately under Recovery.</p>"
    return [
        '<section id="overview" data-family="Overview" data-route="All recordings" data-name="Continuity and cold returns" data-code="overview">'
        + body
        + "</section>"
    ]


def render(bundle):
    groups = bundle["groups"]
    stops = bundle.get("interruptions", {})
    blocks = overview(groups, stops)
    blocks.extend(interrupted_panel(name, item) for name, item in stops.items())
    for name, g in groups.items():
        kind, route, data = g["kind"], g["route"], g["data"]
        if kind == "journey":
            result = journey(name, data, g.get("common_poses"))
        elif kind == "retention":
            result = retention(data)
        elif kind == "recovery":
            result = recovery(data)
        elif kind == "limited":
            result = limited(data)
        elif kind == "context":
            result = context(data)
        elif kind == "query_memory":
            result = query_memory(data)
        elif kind == "renderer":
            result = renderer(data)
        elif kind == "no_eviction":
            warning = "<p>The frozen prefix did not evict a page. No cold queries ran. This failed prerequisite supplies no recovery estimate.</p>"
            warning += table(
                "Unpaced even-frame prefix",
                "Inputs|Receipts|Tracked|Lost|Longest loss|Pages|Capacity|Evictions|Queries",
                [
                    [
                        cell(data[k])
                        for k in (
                            "prefix_frames",
                            "receipts",
                            "tracked",
                            "lost",
                            "longest_loss",
                            "pages",
                            "capacity",
                            "evictions",
                            "queries",
                        )
                    ]
                ],
            )
            result = "Recovery", "64 anchors · no eviction", warning
        elif kind in ("color", "alignment"):
            result = paired(kind, data)
        elif kind == "live":
            if not name.endswith("48-serial"):
                continue
            result = worker(
                [h for h in groups.values() if h["kind"] == "live" and h["route"] == route]
            )
        else:
            result = verify(kind, data)
        family, title, body = result
        rev = g["revision"] or g["script_revision"]
        if g["revision"] is None:
            body += "<p>The commit link identifies the reproduction script. This diagnostic did not record its own Git revision.</p>"
        label = ROUTES[route]
        blocks.append(f"""<section id="{name}" data-family="{family}" data-route="{label}" data-name="{title}" data-code="{name}">
<div class="head"><h1>{label}</h1><small>{title}</small><a href="https://github.com/nazeeh111/Return-Map/commit/{rev}" rel="noreferrer">{rev[:8]} ↗</a></div>
{body}
</section>""")
    view = ROOT / "src" / "returnmap" / "viewer"
    page = (ROOT / "examples" / "results.html").read_text(encoding="utf8")
    for weight in ("Regular", "SemiBold"):
        font = (view / f"PublicSans-{weight}.woff2").read_bytes()
        page = page.replace("@@" + weight + "@@", base64.b64encode(font).decode("ascii"))
    return (
        page.replace("@@BLOCKS@@", "\n".join(blocks))
        .replace("@@LICENSE@@", escape((ROOT / "LICENSE").read_text()))
        .replace("@@OFL@@", escape((view / "OFL.txt").read_text()))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--partial", action="store_true", help="local preview only")
    args = p.parse_args()
    bundle = json.loads(args.study.read_text())
    validate(bundle, partial=args.partial)
    content = render(bundle)
    with args.output.open("x", encoding="utf8") as out:
        out.write(content)
