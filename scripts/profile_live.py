"""Exercise a real two-slot Live worker in a fresh process, including the decoder.

Serial waits for every receipt. Burst offers as soon as each pair decodes. Neither
is a camera-rate claim or a replacement for the scheduled journey measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path

import cv2
from identify_inputs import identify
from measure import provenance
from score import stats

from returnmap import Config, Live, Store
from returnmap.model import MIB, disk_bytes, peak_rss
from returnmap.recording import samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=("tum", "karlsruhe"))
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--memory-mib", type=int, default=96)
    p.add_argument("--mode", choices=("serial", "burst"), required=True)
    p.add_argument("--offers", type=int, default=64)
    args = p.parse_args()
    if not 1 <= args.offers <= 1024:
        p.error("use 1 to 1024 offers for this worker check")
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "docs" / "inputs.json").read_text())[args.route]
    manifest = provenance()
    manifest["live_module_sha256"] = hashlib.sha256(
        (root / "src" / "returnmap" / "live.py").read_bytes()
    ).hexdigest()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    cfg = Config.fit(memory_mib=args.memory_mib)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "live.rmap"
    rows, decode, errors = [], [], []

    def completion(start, receipt):
        elapsed = (time.perf_counter() - start) * 1000
        if receipt.cancelled():
            errors.append(RuntimeError("worker job was cancelled"))
            return
        if receipt.exception() is not None:
            errors.append(receipt.exception())
            return
        result = receipt.result()
        rows.append(
            {
                "callback_ms": elapsed,
                "worker_ms": result["latency_ms"],
                "wait_ms": result["wait_ms"],
                "pressure": result["pressure"],
                "status": result["status"],
                "rendered": result["fidelity"] is not None,
                "appearance_bytes": result["appearance_bytes"],
                "observation_bytes": result["keyframe_bytes"],
                "pending_disk_bytes": result["pending_disk_bytes"],
            }
        )

    start_load = os.getloadavg()
    start = time.perf_counter()
    with Live(path, cfg) as live:
        for sample in islice(samples(args.source), args.offers):
            arrival = time.perf_counter()
            frame = sample.decode(cfg.input_pixels)
            decode.append((time.perf_counter() - arrival) * 1000)
            receipt = live.submit(frame, evaluate=True)
            del frame
            if receipt is not None:
                receipt.add_done_callback(partial(completion, arrival))
                if args.mode == "serial":
                    receipt.result()
    elapsed = time.perf_counter() - start
    peak = peak_rss()
    counters = live.stats()
    if errors:
        raise errors[0]
    if (
        len(decode) != args.offers
        or live.accepted != len(rows)
        or counters["completed"] != len(rows)
        or counters["committed"] != len(rows)
        or counters["duplicates"]
        or counters["lost"] != sum(r["status"] == "lost" for r in rows)
        or counters["rendered"] != sum(r["rendered"] for r in rows)
        or sum(counters["pressure"].values()) != len(rows)
        or counters["failed"]
        or counters["cancelled"]
        or live.accepted + live.dropped != args.offers
        or counters["waiting"]
        or counters["queued_bytes"]
        or counters["peak_queued_bytes"] > cfg.plan["queue"]
        or counters["active_bytes"]
    ):
        raise RuntimeError("queue accounting mismatch")
    with Store(path, readonly=True) as store:
        if store.check()["frames"] != len(rows):
            raise RuntimeError("callbacks and durable receipts disagree")
    identity = identify(args.route, args.source)
    if identity["input_sha256"] != expected["input_sha256"]:
        raise ValueError("input bytes differ from the pinned recording")
    summary = {
        **manifest,
        "route": args.route,
        "identity": identity,
        "offered": args.offers,
        "mode": args.mode,
        "load_start": start_load,
        "config": asdict(cfg),
        "reservations": cfg.plan,
        "duration_s": elapsed,
        "queue": counters,
        "peak_rss_bytes": peak,
        "vram_peak_bytes": None,
        "process_exceeds_reservation_limit": peak > cfg.memory_mib * MIB
        if peak is not None
        else None,
        "map_bytes": disk_bytes(path),
        "peak_map_and_journal_sample": max(r["pending_disk_bytes"] for r in rows),
        "peak_appearance_bytes": max(r["appearance_bytes"] for r in rows),
        "peak_observation_bytes": max(r["observation_bytes"] for r in rows),
        "pressure": dict(Counter(r["pressure"] for r in rows)),
        "lost": sum(r["status"] == "lost" for r in rows),
        "rendered": sum(r["rendered"] for r in rows),
        "over_deadline": sum(r["callback_ms"] > cfg.latency_ms for r in rows),
        "decode_ms": stats(decode),
        **{key: stats(r[key] for r in rows) for key in ("callback_ms", "worker_ms", "wait_ms")},
    }
    (args.out / "scores.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
