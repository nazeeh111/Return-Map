"""Compare page encodings on the same cold query, pose and measured pixel intersection.

The timed streaming trials include tracking, admission and repeated fusion. This
read-only follow-up changes only the payload at display time. Use a trusted SPZ
bridge explicitly. Store aggregate measurements only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from align_returns import catalog, record_identity
from context_study import primary_digest
from identify_inputs import identify
from limited import digest
from measure import provenance
from score import stats
from spz_control import SpzControl
from study import PREFIX, ROOT, require

from returnmap import Config, Store
from returnmap.appearance import render_page
from returnmap.mapper import retrieve
from returnmap.model import COMPACT_SPLAT, SPLAT
from returnmap.recording import samples
from returnmap.vision import observe


def paired(obs, primary, candidate):
    common = primary.measured & candidate.measured
    reference = replace(primary, measured=common).compare(obs)
    other = replace(candidate, measured=common).compare(obs)
    visible = candidate.compare(obs)
    result = {
        "visible": visible["pixels"],
        "common": reference["pixels"],
        "coverage": visible["coverage"],
    }
    for metric in ("psnr_db", "depth_rmse_m"):
        result[metric] = other[metric] - reference[metric] if reference["pixels"] else None
    return result


def variants(db, page, fine, codec):
    small = fine.astype(COMPACT_SPLAT)
    yield "compact", small, small.nbytes
    del small
    coarse = db.level(page, 1)
    yield "coarse", coarse, coarse.nbytes
    del coarse
    if codec:
        payload = codec.encode(fine)
        decoded = np.frombuffer(codec.decode(payload, db.cfg.splats), SPLAT)
        require(len(decoded) == len(fine), "SPZ count changed")
        yield "spz", decoded, len(payload)


def run(route, source, path, context, library):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    codec = SpzControl(library) if library else None
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[route]
    prior = json.loads((context / "scores.json").read_text())
    require(not prior["held"]["wrong"] and not prior["held"]["unscored"], "uncertain held poses")
    before = digest(path)
    require(prior["route"] == route and prior["shared_map_sha256"] == before, "wrong map")
    grouped = {}
    originals = []
    with Store(path, readonly=True) as db:
        created, cold, stop = catalog(db)
        require(stop == PREFIX[route] and db.cfg == Config(anchors=64), "wrong prefix")
        held = {created[p] + 5 for p in cold if created[p] + 5 < stop}
        with (context / "single.jsonl").open() as f:
            saved = [r for line in f if (r := json.loads(line))["input"] < stop]
        require([r["input"] for r in saved] == sorted(held), "different camera schedule")
        rows = {r["input"]: r for r in saved}
        seen = set()
        for i, sample in enumerate(islice(samples(source), stop)):
            if i not in held:
                continue
            seen.add(i)
            obs = observe(sample.decode(db.cfg.input_pixels), db.cfg)
            match, status = retrieve(db, obs, guided=True)
            row = rows[i]
            require(
                status == row["status"] and (match[0] if match else None) == row["page"],
                "query decision changed",
            )
            if match is None or match[0] not in cold:
                continue
            page, estimate, world = match
            np.testing.assert_allclose(world, row["pose"], rtol=0, atol=1e-10)
            fine = db.level(page)
            primary = render_page(obs.camera, estimate.pose, fine)
            require(
                len(fine) and primary_digest(primary) == row["checksum"], "primary render changed"
            )
            originals.append(dict(primary.compare(obs), size=fine.nbytes))
            for name, points, size in variants(db, page, fine, codec):
                other = render_page(obs.camera, estimate.pose, points)
                grouped.setdefault(name, []).append(dict(paired(obs, primary, other), size=size))
                del other, points
            del primary, fine
        require(
            seen == held and len(originals) == prior["held"]["correct_cold"] > 0,
            "missing or unscored cold views",
        )
        record_identity(db, source, stop)
    identity = identify(route, source)
    require(
        identity["input_sha256"] == expected["input_sha256"] and digest(path) == before,
        "wrong input or changed map",
    )
    result = dict(
        provenance(),
        route=route,
        input_sha256=identity["input_sha256"],
        shared_map_sha256=before,
        queries=len(held),
        cold=len(originals),
        fine_bytes=sum(r["size"] for r in originals),
        fine_pixels=sum(r["pixels"] for r in originals),
        fine_coverage=stats(r["coverage"] for r in originals),
        variants={},
    )
    for name, values in grouped.items():
        require(len(values) == len(originals), "variant missing")
        result["variants"][name] = {
            "payload_bytes": sum(r["size"] for r in values),
            "common_pixels": sum(r["common"] for r in values),
            "visible_pixels": sum(r["visible"] for r in values),
            "coverage": stats(r["coverage"] for r in values),
            "delta_psnr_db": stats(r["psnr_db"] for r in values),
            "delta_depth_rmse_m": stats(r["depth_rmse_m"] for r in values),
        }
    if codec:
        result["codec"] = codec.report()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=("lounge", "bedroom", "kitti", "kitti05"))
    for item in ("recording", "catalog", "context"):
        p.add_argument(item, type=Path)
    p.add_argument("--spz-lib", type=Path, help="trusted local SPZ comparison bridge")
    args = p.parse_args()
    report = run(args.route, args.recording, args.catalog, args.context, args.spz_lib)
    print(json.dumps(report, allow_nan=False, indent=2))
