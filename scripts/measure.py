"""Time an independent run. This module never opens a reference trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from itertools import chain, islice
from pathlib import Path

import cv2
import numpy as np
from identify_inputs import ROUTES, identify

from returnmap import Config
from returnmap.model import POLICIES, peak_rss
from returnmap.recording import samples
from returnmap.replay import replay, schedule
from returnmap.store import pack


def fingerprint():
    source = Path(__file__).resolve().parents[1] / "src" / "returnmap"
    digest = hashlib.sha256()
    for name in (
        "model",
        "mapper",
        "store",
        "vision",
        "geometry",
        "registration",
        "appearance",
        "replay",
        "recording",
    ):
        digest.update((source / (name + ".py")).read_bytes())
    return digest.hexdigest()


def provenance():
    root = Path(__file__).resolve().parents[1]
    revision = None
    if (root / ".git").exists():
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        if subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "src/returnmap", "scripts"],
            cwd=root,
            check=False,
        ).returncode:
            revision += "+modified"
    return {"source_digest": fingerprint(), "revision": revision}


def orb_settings(item, width, rate):
    cam = item.camera
    cam = cam.resized(width, round(width * cam.height / cam.width))
    baseline = cam.baseline or 40.0 / 525
    return f"""%YAML:1.0
Camera.fx: {cam.fx:.8f}
Camera.fy: {cam.fy:.8f}
Camera.cx: {cam.cx:.8f}
Camera.cy: {cam.cy:.8f}
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.k3: 0.0
Camera.width: {cam.width}
Camera.height: {cam.height}
Camera.fps: {rate:.3f}
Camera.bf: {cam.fx * baseline:.8f}
Camera.RGB: 0
ThDepth: 40.0
DepthMapFactor: {item.depth_scale or 1.0:.4f}
ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
"""


def receive(process, prefix):
    for line in process.stdout:
        if line.startswith(prefix + " "):
            return line.strip().split()[1:]
    raise RuntimeError(f"ORB-SLAM2 stopped before {prefix}, return code {process.wait()}")


def orb_run(args, cfg, log):
    offered = islice(samples(args.source), args.start, None, args.stride)
    stream = islice(offered, args.limit)
    item = next(stream)
    stream = chain((item,), stream)
    width = round(
        item.camera.width * min(1, cfg.width / item.camera.width, cfg.height / item.camera.height)
    )
    settings = args.output / "camera.yaml"
    rate = 30 if item.depth_scale else 10
    settings.write_text(orb_settings(item, width, rate / args.stride))
    command = [
        args.orb_dir / "orb_stream",
        args.orb_dir / "ORBvoc.txt",
        settings,
        "rgbd" if item.depth_scale else "stereo",
        str(width),
    ]
    started = time.perf_counter()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as process:
        try:
            initial = int(receive(process, "@ready")[0])
            startup = time.perf_counter() - started
            for offer in schedule(stream, args.hz, cfg.queue):
                index = args.start + args.stride * offer.index
                if offer.refused:
                    print(
                        pack({"input": index, "status": "dropped", "backlog": offer.backlog}),
                        file=log,
                    )
                    continue
                sample = offer.sample
                began = time.perf_counter()
                # Deliver one pair only after its release time. Wait for its result before the next.
                paths = " ".join(
                    json.dumps(str(p), ensure_ascii=False) for p in (sample.image, sample.other)
                )
                print(sample.time, paths, file=process.stdin, flush=True)
                result = receive(process, "@pose")
                ended = time.perf_counter()
                state, rss = map(int, result[:2])
                pose = None
                if state == 2 and len(result) == 18:
                    pose = np.array(result[2:], float).reshape(4, 4).tolist()
                row = {
                    "input": index,
                    "time": sample.time,
                    "status": "tracked" if pose else "lost",
                    "pose": pose,
                    "state": state,
                    "backlog": offer.backlog,
                    "dropped": offer.dropped,
                    "wait_ms": (began - offer.due) * 1000,
                    "peak_rss_bytes": rss,
                    "latency_ms": (ended - offer.due) * 1000,
                }
                print(pack(row), file=log)
            process.stdin.close()
            peak = int(receive(process, "@closed")[0])
            if process.wait(timeout=120) != 0:
                raise RuntimeError("ORB-SLAM2 did not shut down cleanly")
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise
    return {
        "startup_s": startup,
        "initial_rss_bytes": initial,
        "peak_rss_bytes": peak,
        "separate_feeder_peak_bytes": peak_rss(),
        "disk_bytes": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--method",
        choices=(*POLICIES, "orb2", "spz", "filtered", "background", "stereo-flow"),
        required=True,
    )
    parser.add_argument("--spz-lib", type=Path, help="trusted local SPZ bridge")
    parser.add_argument("--orb-dir", type=Path, default=Path("work/orb-build"))
    parser.add_argument("--hz", type=float, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--render-every", type=int, default=12)
    parser.add_argument("--latency-ms", type=float, default=100)
    parser.add_argument("--anchors", type=int, default=240)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    cv2.ocl.setUseOpenCL(False)
    codec = None
    if args.method == "spz":
        from spz_control import SpzControl

        codec = SpzControl(args.spz_lib)
    cfg = Config(
        policy={
            "orb2": "sparse",
            "spz": "balanced",
            "filtered": "balanced",
            "background": "balanced",
            "stereo-flow": "balanced",
        }.get(args.method, args.method),
        filter_color=args.method == "filtered",
        background_flow=args.method == "background",
        stereo_flow=args.method == "stereo-flow",
        pages=args.pages,
        latency_ms=args.latency_ms,
        anchors=args.anchors,
    )
    if args.method == "orb2" and (
        not (args.orb_dir / "orb_stream").is_file() or not (args.orb_dir / "ORBvoc.txt").is_file()
    ):
        parser.error("build the optional ORB-SLAM2 adapter and extract the vocabulary")
    args.output.mkdir(parents=True, exist_ok=False)
    meta = {
        "load_start": os.getloadavg(),
        "method": args.method,
        "hz": args.hz,
        "start": args.start,
        "stride": args.stride,
        "limit": args.limit,
        "render_every": 0 if args.method == "orb2" else args.render_every,
        "config": asdict(cfg),
        "processor": platform.machine(),
        "os": platform.system(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "renderer": "CPU",
        "vram_peak_bytes": None,
        **provenance(),
    }
    start = time.perf_counter()
    with (args.output / "trace.jsonl").open("x") as log:
        if args.method == "orb2":
            result = orb_run(args, cfg, log)
        else:
            result = replay(
                args.source,
                args.output / ("map.spzdb" if codec else "map.rmap"),
                cfg,
                hz=args.hz,
                start=args.start,
                stride=args.stride,
                limit=args.limit,
                render_every=args.render_every,
                log=log,
                codec=codec,
            )
    meta["duration_s"] = time.perf_counter() - start
    if codec:
        meta["codec"] = codec.report()
    meta["load_end"] = os.getloadavg()
    # Input hashing is outside the timed process window and never reads the reference.
    meta["identity"] = identify(args.route, args.source)
    meta["result"] = result
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(pack(meta), flush=True)


if __name__ == "__main__":
    main()
