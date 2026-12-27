"""Read references only after timed runs. Score online and corrected poses separately."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from identify_inputs import KITTI, ROUTES, TUM

from returnmap import Store
from returnmap.geometry import angle, inverse


def quaternion(x, y, z, w):
    x, y, z, w = np.array([x, y, z, w]) / np.linalg.norm([x, y, z, w])
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def normalize_rotation(pose):
    """Remove small stretch in text estimates before using a transpose as inverse."""
    r = pose[:3, :3]
    if (
        not np.isfinite(pose).all()
        or np.max(abs(pose[3] - [0, 0, 0, 1])) > 1e-8
        or np.max(abs(r.T @ r - np.eye(3))) > 1e-3
        or np.linalg.det(r) <= 0
    ):
        raise ValueError("reference is not near a rigid pose")
    u, _, vt = np.linalg.svd(r)
    out = pose.copy()
    out[:3, :3] = u @ vt
    return out


def reference(route, path, rows, *, normalize=True):
    poses = {}
    if route in ("lounge", "bedroom"):
        with path.open() as src:
            for header in src:
                fields = header.split()
                index = int(fields[2]) - 1 if route == "lounge" else int(fields[0])
                if index != len(poses):
                    raise ValueError("non-contiguous reference trajectory")
                poses[index] = np.array([next(src).split() for _ in range(4)], float)
    elif route in KITTI:
        for i, mat in enumerate(np.loadtxt(path).reshape(-1, 3, 4)):
            poses[i] = np.vstack([mat, [0.0, 0.0, 0.0, 1.0]])
    elif route in TUM:
        table = np.loadtxt(path)
        for row in rows:
            if "time" not in row:
                continue
            t = row["time"]
            i = int(np.argmin(abs(table[:, 0] - t)))
            if abs(table[i, 0] - t) > 0.03:
                continue
            m = np.eye(4)
            m[:3, :3] = quaternion(*table[i, 4:8])
            m[:3, 3] = table[i, 1:4]
            poses[row["input"]] = m
    elif route == "karlsruhe":
        # Approximate navigation positions, no camera attitude or lever-arm calibration.
        for i, entry in enumerate(np.loadtxt(path)):
            m = np.eye(4)
            m[:3, 3] = entry[4:7]
            poses[i] = m
    else:
        raise ValueError("unknown route")
    if normalize and route in ("lounge", "bedroom", *KITTI):
        return {i: normalize_rotation(m) for i, m in poses.items()}
    return poses


def align_rmse(estimated, reference):
    """Rigid alignment only. No scale or time offset fitting."""
    if len(estimated) < 3:
        return None
    x, y = np.asarray(estimated), np.asarray(reference)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    sign = -1 if np.linalg.det(u @ vt) < 0 else 1
    rot = u @ np.diag([1.0, 1.0, sign]) @ vt
    return float(np.sqrt(np.mean(np.sum((x @ rot - y) ** 2, axis=1))))


def stats(values):
    items = [float(v) for v in values if v is not None]
    if not items:
        return None
    summary = {"n": len(items), "mean": float(np.mean(items)), "max": max(items)}
    for q in (50, 95, 99):
        summary[f"p{q}"] = float(np.percentile(items, q))
    return summary


def pose_error(estimated, gt):
    d = inverse(gt) @ np.asarray(estimated)
    return float(np.linalg.norm(d[:3, 3])), float(np.degrees(angle(d)))


def full_route(meta, trace, expected):
    if (
        meta["identity"]["route"] != expected["route"]
        or meta["identity"]["input_sha256"] != expected["input_sha256"]
    ):
        raise ValueError("route or sensor bytes differ from the pinned recording")
    return (
        meta["start"] == 0
        and meta["stride"] == 1
        and len(trace) == expected["frames"]
        and trace[-1]["input"] == expected["frames"] - 1
    )


def evaluate(directory, route, poses, *, spz_lib=None):
    meta = json.loads((directory / "run.json").read_text())
    trace = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "inputs.json").read_text()
    )[route]
    if hashlib.sha256(poses.read_bytes()).hexdigest() != expected["reference_sha256"]:
        raise ValueError("reference bytes differ from the pinned recording")
    ref = reference(route, poses, trace)
    trace.sort(key=lambda r: r["input"])
    if not trace or any(
        r["input"] != meta["start"] + i * meta["stride"] for i, r in enumerate(trace)
    ):
        raise ValueError("missing or duplicate input offers")
    whole = full_route(meta, trace, expected)
    active = [r for r in trace if r["status"] != "dropped"]
    tracked = [r for r in active if r["pose"]]
    valid = [r for r in tracked if r["input"] in ref]
    if not active:
        raise ValueError("no samples processed")
    limit = meta["config"]["latency_ms"]
    n = len(trace)
    gap = longest = 0
    for r in trace:
        gap = 0 if r.get("pose") else gap + 1
        longest = max(gap, longest)
    gt = [ref[r["input"]][:3, 3] for r in valid]
    online = [np.array(r["pose"])[:3, 3] for r in valid]
    metrics = {
        "offered": n,
        "processed": len(active),
        "dropped": n - len(active),
        "tracked": len(tracked),
        "lost": len(active) - len(tracked),
        "max_gap_frames": longest,
        "end_tracked": bool(trace[-1].get("pose")),
        "entire_route": whole,
        "completed": bool(
            whole and len(tracked) / n >= 0.9 and longest <= 0.05 * n and trace[-1].get("pose")
        ),
        "pose_fraction": len(tracked) / n,
        "scored_poses": len(valid),
        "online_ate_m": align_rmse(online, gt),
        "latency_ms": stats(r["latency_ms"] for r in active),
        "queue_wait_ms": stats(r["wait_ms"] for r in active),
        "peak_waiting": max(r["backlog"] for r in trace),
        "over_deadline": sum(r["latency_ms"] > limit for r in active),
        "peak_rss_bytes": meta["result"]["peak_rss_bytes"],
        "map_bytes": meta["result"]["disk_bytes"],
        "on_time_pose_fraction": sum(r["latency_ms"] <= limit for r in tracked) / n,
        "per_offer_misses": 1 - sum(r["latency_ms"] <= limit for r in active) / n,
    }
    if route != "karlsruhe":
        motion = []
        for a, b in pairwise(valid):
            if b["input"] - a["input"] == meta["stride"]:
                estimated = inverse(np.asarray(a["pose"])) @ np.asarray(b["pose"])
                actual = inverse(ref[a["input"]]) @ ref[b["input"]]
                motion.append(pose_error(estimated, actual))
        metrics["step_translation_m"] = stats(t for t, _ in motion)
        metrics["step_rotation_deg"] = stats(a for _, a in motion)
    if meta["method"] == "orb2":
        # External system does not expose comparable dense, paging or correction telemetry.
        return dict(meta, route=route, metrics=metrics)
    codec = None
    if meta["method"] == "spz":
        from spz_control import SpzControl

        codec = SpzControl(spz_lib)
        if codec.digest != meta["codec"]["library_sha256"]:
            raise ValueError("different SPZ library from the timed run")
    db = directory / ("map.spzdb" if codec else "map.rmap")
    with Store(db, readonly=True, codec=codec) as store:
        history = {r["frame"]: r["pose"] for r in store.trajectory()}
        if len(history) != len(active):
            raise ValueError("trace and map disagree")
        corrected = [np.array(history[r["frame"]])[:3, 3] for r in valid]
        metrics["corrected_ate_m"] = align_rmse(corrected, gt)
        metrics.update(store.check())
        metrics["retained_anchor_bytes"] = (
            store.scalar("SELECT sum(length(anchors)) FROM landmarks") or 0
        )
        metrics["appearance_disk_bytes"] = (
            store.scalar("SELECT sum(length(data)) FROM appearance") or 0
        )
    metrics["growth_bytes_per_offer"] = metrics["map_bytes"] / n
    observe_appearance(active, route, ref, metrics)
    return dict(meta, route=route, metrics=metrics)


def observe_appearance(active, route, ref, metrics):
    """Score accepted cold matches and render samples from online rows only."""
    origin = {}
    evicted = set()
    cold = verified = unscorable = 0
    before, after = [], []
    for row in active:
        if row["created"]:
            origin[row["created"]] = row["input"]
        if row["evicted"]:
            evicted.add(row["evicted"])
        target = row["candidate"]
        if not target or not row["cold"]:
            continue
        if target not in evicted:
            raise ValueError("cold return without observed eviction")
        cold += 1
        if row["input"] not in ref or origin[target] not in ref or route == "karlsruhe":
            unscorable += 1
            continue
        relative = inverse(ref[origin[target]]) @ ref[row["input"]]
        t, a = pose_error(row["match_local"], relative)
        verified += int(t <= (3 if route in KITTI else 0.25) and a <= 12)
        if row["correction"]:
            before.append(pose_error(row["correction"]["before_local"], relative)[0])
            after.append(t)
    metrics.update(
        cold_accepted=cold,
        cold_correct=verified,
        cold_unscored=unscorable,
        cold_wrong=cold - verified - unscorable,
        loop_before_m=stats(before),
        loop_after_m=stats(after),
        cold_latency_ms=stats(r["latency_ms"] for r in active if r["cold"]),
        guided_attempts=sum(bool(r.get("guided_checks")) for r in active),
        guided_recoveries=sum(bool(r.get("guided_checks") and r["candidate"]) for r in active),
        alignment_attempts=sum("alignment" in r for r in active),
        aligned_returns=sum(bool(r.get("alignment", {}).get("applied")) for r in active),
        conflicts=sum(r["conflicts"] for r in active),
        candidate_refusals=sum(bool(r.get("candidate_rejected")) for r in active),
        pressure_frames=sum(r["pressure"] > 0 for r in active),
        motion_warnings=sum(bool(r.get("depth_warning")) for r in active),
        peak_resident_pages=max(r["resident_pages"] for r in active),
        peak_observation_bytes=max(r["keyframe_bytes"] for r in active),
        sampled_disk_with_journal_bytes=max(
            (r["pending_disk_bytes"] for r in active if "pending_disk_bytes" in r), default=None
        ),
    )
    for key in (
        "cpu_ms",
        "preprocessing_ms",
        "tracking_ms",
        "optimization_ms",
        "page_io_ms",
        "commit_ms",
        "decode_ms",
    ):
        metrics[key] = stats(r[key] for r in active)
    metrics["render_ms"] = stats(r["render_ms"] for r in active if r["fidelity"])
    for key in ("psnr_db", "depth_rmse_m", "coverage"):
        metrics[key] = stats(r["fidelity"][key] for r in active if r["fidelity"])
        metrics["cold_" + key] = stats(
            r["fidelity"][key] for r in active if r["fidelity"] and r["cold"]
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=ROUTES)
    p.add_argument("reference", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--spz-lib", type=Path, help="same trusted SPZ bridge as the timed run")
    args = p.parse_args()
    results = [
        evaluate(directory, args.route, args.reference, spz_lib=args.spz_lib)
        for directory in args.runs
    ]
    if (
        len(
            {
                (r["hz"], r["start"], r["stride"], r["limit"], r["metrics"]["offered"])
                for r in results
            }
        )
        != 1
    ):
        raise ValueError("unmatched input schedules")
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as out:
            out.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
