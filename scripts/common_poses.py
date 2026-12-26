"""Rescore each tracker and the balanced baseline on identical source indices.

Only used after measurement. Keep the individual coverage counts alongside
the pairwise errors because intersection can remove the hardest observations.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from score import align_rmse, reference


def positions(trace, times):
    """Recover offer order even if queue refusals were logged before older arrivals."""
    seen = np.zeros(len(times), bool)
    xyz = np.full((len(times), 3), np.nan)
    with trace.open() as f:
        for line in f:
            row = json.loads(line)
            i = row["input"]
            if type(i) is not int or not 0 <= i < len(times) or seen[i]:
                raise ValueError("invalid or duplicate source index")
            seen[i] = True
            if row["status"] == "dropped":
                if row.get("pose") is not None:
                    raise ValueError("drop has a pose")
                continue
            if not math.isfinite(row["time"]) or (
                np.isfinite(times[i]) and times[i] != row["time"]
            ):
                raise ValueError("different times for the same source index")
            times[i] = row["time"]
            if row["pose"] is not None:
                matrix = np.asarray(row["pose"], float)
                if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                    raise ValueError("invalid pose")
                xyz[i] = matrix[:3, 3]
    if not seen.all():
        raise ValueError("incomplete trace")
    return xyz


def paired(baseline, method, truth):
    common = np.isfinite(baseline[:, 0]) & np.isfinite(method[:, 0]) & np.isfinite(truth[:, 0])
    return {
        "shared": int(common.sum()),
        "balanced_ate_m": align_rmse(baseline[common], truth[common]),
        "method_ate_m": align_rmse(method[common], truth[common]),
    }


def compare(directory, runs, route, ref, expected):
    if hashlib.sha256(ref.read_bytes()).hexdigest() != expected["reference_sha256"]:
        raise ValueError("wrong reference for common-pose check")
    times = np.full(expected["frames"], np.nan)
    series = {r["method"]: positions(directory / r["method"] / "trace.jsonl", times) for r in runs}
    timeline = [{"input": int(i), "time": times[i]} for i in np.flatnonzero(np.isfinite(times))]
    poses = reference(route, ref, timeline)
    truth = np.full((len(times), 3), np.nan)
    for i, pose in poses.items():
        truth[i] = pose[:3, 3]
    for run in runs:
        xyz = series[run["method"]]
        reported = run["metrics"]
        tracked = np.isfinite(xyz[:, 0])
        valid = tracked & np.isfinite(truth[:, 0])
        error = align_rmse(xyz[valid], truth[valid])
        old = reported["online_ate_m"]
        if (
            tracked.sum() != reported["tracked"]
            or valid.sum() != reported["scored_poses"]
            or (error is None) != (old is None)
            or (error is not None and not math.isclose(error, old, abs_tol=1e-8))
        ):
            raise ValueError("trace differs from the reported trajectory")
    return {k: paired(series["balanced"], v, truth) for k, v in series.items() if k != "balanced"}
