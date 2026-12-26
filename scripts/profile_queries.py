"""Compare camera-query resource use and pixel equivalence across two local checkouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from study import CONTEXT, PREFIX, require


def worker(args):
    import cv2
    import numpy as np
    from align_returns import catalog

    import returnmap
    from returnmap import Config, Store, locate_and_render
    from returnmap.model import peak_rss
    from returnmap.recording import samples

    require(
        Path(returnmap.__file__).resolve().is_relative_to(args.engine.resolve() / "src"),
        "wrong import",
    )
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    with Store(args.catalog, readonly=True) as db:
        created, cold, stop = catalog(db)
        require(db.cfg == Config(anchors=64) and stop == PREFIX[args.route], "wrong catalog")
    possible = sorted(created[pid] + 5 for pid in cold if created[pid] + 5 < stop)
    require(len(possible) >= 12, "too few cold views")
    wanted = {possible[i] for i in np.linspace(0, len(possible) - 1, 12, dtype=int)}
    outputs = hashlib.sha256()
    wall, cpu = [], []
    accepted = 0
    for i, sample in enumerate(samples(args.recording)):
        if i not in wanted:
            continue
        start, tick = time.perf_counter(), time.process_time()
        reply, image = locate_and_render(
            args.catalog, sample.decode(), guided=True, context=args.context
        )
        wall.append(1000 * (time.perf_counter() - start))
        cpu.append(1000 * (time.process_time() - tick))
        outputs.update(
            json.dumps([i, reply["page"], reply["status"], reply["pose"]], allow_nan=False).encode()
        )
        if image is not None:
            accepted += 1
            for field in (
                image.rgb,
                image.depth,
                image.measured,
                image.uncertainty,
                image.supplemental,
            ):
                if field is not None:
                    outputs.update(memoryview(field))
        del image, reply
        if len(cpu) == 12:
            break
    require(len(cpu) == 12 and accepted > 0, "no comparable render")
    return {
        "n": len(cpu),
        "accepted": accepted,
        "sha256": outputs.hexdigest(),
        "peak_rss_bytes": peak_rss(),
        "cpu_p50_ms": median(cpu),
        "wall_p50_ms": median(wall),
    }


def compare(args):
    from align_returns import record_identity
    from identify_inputs import identify
    from limited import digest
    from study import ROOT

    from returnmap import Store

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    engines = {"before": args.before, "after": args.after}
    revisions = {}
    for key, repo in engines.items():
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src"], cwd=repo, check=True)
        revisions[key] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
    require(
        revisions["before"] == CONTEXT and revisions["after"] != CONTEXT, "incorrect query builds"
    )
    before = digest(args.catalog)
    modes = ("single", "context")
    data = {mode: {k: [] for k in engines} for mode in modes}
    order = [(mode, k) for mode in modes for k in engines]
    for sequence in (order, list(reversed(order)), order):
        for mode, key in sequence:
            repo = engines[key].resolve()
            command = [
                sys.executable,
                Path(__file__).resolve(),
                "worker",
                args.route,
                args.catalog,
                args.recording,
                repo,
            ]
            if mode == "context":
                command.append("--context")
            env = dict(
                os.environ,
                PYTHONPATH=str(repo / "src"),
                VECLIB_MAXIMUM_THREADS="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            result = json.loads(subprocess.check_output(command, env=env, text=True))
            if data[mode]["before"]:
                require(
                    result["sha256"] == data[mode]["before"][0]["sha256"],
                    "query decisions or rendered pixels changed",
                )
            data[mode][key].append(result)
            print(mode, key, result["peak_rss_bytes"], flush=True)
    require(digest(args.catalog) == before, "map changed")
    with Store(args.catalog, readonly=True) as store:
        record_identity(store, args.recording, PREFIX[args.route])
    identity = identify(args.route, args.recording)
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[args.route]
    require(identity["input_sha256"] == expected["input_sha256"], "wrong recording")
    result = {
        "route": args.route,
        "identity": identity,
        "shared_map_sha256": before,
        "revisions": revisions,
        "methods": data,
    }
    with args.output.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name in ("compare", "worker"):
        sub = commands.add_parser(name)
        sub.add_argument("route", choices=("lounge", "bedroom", "kitti", "kitti05"))
        sub.add_argument("catalog", type=Path)
        sub.add_argument("recording", type=Path)
        if name == "worker":
            sub.add_argument("engine", type=Path)
            sub.add_argument("--context", action="store_true")
        else:
            for arg in ("before", "after", "output"):
                sub.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.action == "worker":
        print(json.dumps(worker(args), allow_nan=False))
    else:
        compare(args)
