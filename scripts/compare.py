"""Run matched recording offers through separate processes, then score the closed maps.

Example: python scripts/compare.py lounge SENSOR_DIR TRAJECTORY OUTPUT --hz 0.2 --parallel
Supply --methods explicitly to include locally built ORB-SLAM2 or SPZ controls.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

from identify_inputs import ROUTES

from returnmap.model import POLICIES

HERE = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=ROUTES)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hz", type=float, required=True)
    p.add_argument("--parallel", action="store_true", help="launch one process per method together")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=(*POLICIES, "orb2", "spz", "filtered", "background", "stereo-flow"),
        default=POLICIES,
    )
    p.add_argument("--orb-dir", type=Path, default=Path("work/orb-build"))
    p.add_argument("--spz-lib", type=Path)
    p.add_argument("--limit", type=int, help="a short check cannot qualify for completion")
    return p


def measure_args(args, method):
    command = [
        sys.executable,
        "-u",
        HERE / "measure.py",
        args.route,
        args.source,
        args.out / method,
        "--hz",
        str(args.hz),
        "--method",
        method,
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if method == "orb2":
        command.extend(["--orb-dir", args.orb_dir])
    if method == "spz":
        command.extend(["--spz-lib", args.spz_lib])
    return command


def compare(args):
    if not math.isfinite(args.hz) or args.hz < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("invalid rate or limit")
    if len(args.methods) != len(set(args.methods)):
        raise ValueError("list each method once")
    if "spz" in args.methods and not (args.spz_lib and args.spz_lib.is_file()):
        raise ValueError("supply a trusted local library with --spz-lib")
    if "orb2" in args.methods and not all(
        (args.orb_dir / f).is_file() for f in ("orb_stream", "ORBvoc.txt")
    ):
        raise ValueError("missing optional ORB-SLAM2 driver or vocabulary")
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(HERE.parent / "src"),
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    processes = {}
    try:
        for method in args.methods:
            print("Starting", method, flush=True)
            with (args.out / (method + ".log")).open("xb") as log:
                proc = subprocess.Popen(
                    measure_args(args, method), stdout=log, stderr=subprocess.STDOUT, env=env
                )
            processes[method] = proc
            if not args.parallel:
                proc.wait()
        failed = [m for m, proc in processes.items() if proc.wait() != 0]
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    if failed:
        raise RuntimeError(f"inspect the local logs for {', '.join(failed)}")
    # No worker receives the reference. Wait for every worker to exit before scoring.
    output = args.out / "scores.json"
    command = [
        sys.executable,
        HERE / "score.py",
        args.route,
        args.reference,
        *(args.out / m for m in args.methods),
        "--output",
        output,
    ]
    if "spz" in args.methods:
        command.extend(["--spz-lib", args.spz_lib])
    subprocess.run(command, env=env, check=True)
    print("Scored", output)


if __name__ == "__main__":
    compare(parser().parse_args())
