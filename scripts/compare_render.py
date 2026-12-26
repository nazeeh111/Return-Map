"""Compare the same render outputs across two trusted Return Map checkouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from limited import digest
from study import EXTRA, LIMITED, ROOT


def compare(before, after, database, recording):
    source = ROOT / "scripts" / "profile_render.py"
    results = {"original": [], "banded": []}
    builds = {"original": (before, LIMITED), "banded": (after, EXTRA)}
    renderers = {}
    original = digest(database)
    for key, (repo, expected) in builds.items():
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip()
        if sha != expected:
            raise ValueError("checkout does not match the measured revision")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src"], check=True, cwd=repo)
        renderers[key] = {
            "revision": sha,
            "renderer_sha256": hashlib.sha256(
                (repo / "src" / "returnmap" / "appearance.py").read_bytes()
            ).hexdigest(),
        }
    for order in [("original", "banded"), ("banded", "original"), ("original", "banded")]:
        for key in order:
            env = dict(
                os.environ,
                PYTHONPATH=str(builds[key][0].resolve() / "src"),
                VECLIB_MAXIMUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            raw = subprocess.check_output(
                [sys.executable, str(source), str(database), str(recording)], env=env, text=True
            )
            measurements = json.loads(raw)
            if measurements["n"] != 30 or not measurements["peak_rss_bytes"]:
                raise ValueError("incomplete renderer measurement")
            results[key].append(measurements)
            print(key, raw.strip(), flush=True)
    if (
        digest(database) != original
        or len({r["sha256"] for rows in results.values() for r in rows}) != 1
    ):
        raise ValueError("the map or rendered pixels changed")
    return {
        "engines": renderers,
        "views_per_run": 30,
        "repetitions": 3,
        "map_sha256": original,
        "methods": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="trusted checkout at " + LIMITED)
    parser.add_argument("after", type=Path, help="trusted checkout at " + EXTRA)
    parser.add_argument("map", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    result = compare(args.before, args.after, args.map, args.recording)
    with args.out.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
