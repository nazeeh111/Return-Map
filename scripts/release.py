"""Build the procedural demo and verify a local release directory. No network actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
from audit import ROOT, SECRETS, SOURCE, VERSION, WHEEL, audit_archive, checkout, require
from report import render
from smoke import challenge
from study import validate

from returnmap import Frame, Store
from returnmap.demo import CAMERA, DEMO_CONFIG
from returnmap.mapper import fingerprint
from returnmap.view import document, snapshot

STATIONS = {"rgbd": "station", "stereo": "station-stereo"}
DEMO = (
    "station-pairs.zip",
    "station.rmap",
    "station.html",
    "station-stereo.rmap",
    "station-stereo.html",
    "replay-checks.json",
)
ASSETS = (*DEMO, WHEEL, SOURCE, "results.json", "results.html", "LICENSE", "NOTICE.md")
SENSORS = {"rgbd": "depth", "stereo": "right"}
# Hash the decoded sensor fingerprints, in acquisition order. The two separately
# generated station replays at seed 21 agree, regardless of the PNG compressor.
STATION_SHA256 = {
    "rgbd": "0f0a3e65a52e9315d9e64a37877b5b5de18f804a83008932205ce180504aa078",
    "stereo": "9310b9b939046b0478cb1b032056a6b0f7b1390e7cadf417709e05956102fbcb",
}
GUIDE = """Return Map generated station recordings

The pairs are synthetic. Each 49-frame journey ends with a dropout, a visually
similar wrong concourse and a return to the original ticket kiosk. No external
images or recorded trajectories are included.

Extract to a new directory. From that directory run the following commands
after installing the release wheel. Replace rgbd with stereo for disparity.
Use a fresh output map each time.

return-map replay rgbd/journey.jsonl walk.rmap --width 320 --height 240 --features 820 --anchors 144 --splats 6400 --pages 2 --interval 4 --search-every 4 --memory-mib 32 --input-pixels 76800 --render-every 6
return-map check walk.rmap
return-map locate walk.rmap rgbd/journey.jsonl --start 47 --limit 2 --render return.png
return-map export walk.rmap walk.html
"""


def revision():
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def recording_files():
    for sensor, other in SENSORS.items():
        yield f"{sensor}/journey.jsonl"
        for i in range(49):
            for channel in ("rgb", other):
                yield f"{sensor}/{channel}-{i:04}.png"


def write_demo(work):
    build = revision()
    work.mkdir(parents=True, exist_ok=False)
    checks = []
    for sensor in SENSORS:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        cv2.setRNGSeed(42)
        folder = work / sensor
        folder.mkdir()
        result = challenge(folder, sensor == "stereo")
        checks.append(result)
        print(sensor, result["frames"], result["decoy"], result["return_page"], flush=True)
    package = work / "demo"
    package.mkdir()
    for sensor, stem in STATIONS.items():
        target = package / (stem + ".rmap")
        shutil.copyfile(work / sensor / "portable.rmap", target)
        with Store(target, readonly=True) as db:
            (package / (stem + ".html")).write_text(document(snapshot(db)), encoding="utf-8")
    with zipfile.ZipFile(package / "station-pairs.zip", "x") as archive:

        def put(name, data):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)

        put("README.txt", GUIDE.encode("utf-8"))
        put("LICENSE", (ROOT / "LICENSE").read_bytes())
        for name in recording_files():
            sensor, file = name.split("/")
            put(name, (work / sensor / "pairs" / file).read_bytes())
    report = {"version": VERSION, "commit": build, "input": "Generated station", "checks": checks}
    (package / "replay-checks.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    check_demo(package, build)


def check_recording(archive, sensor):
    """Check calibration, timestamps and the full decoded stream, independent of the map."""
    other = SENSORS[sensor]
    camera = replace(CAMERA, baseline=0.105 if sensor == "stereo" else 0.0)
    header, *rows = [
        json.loads(line) for line in archive.read(sensor + "/journey.jsonl").splitlines()
    ]
    require(
        header == {"format": "return-map/1", "camera": asdict(camera), "depth_scale": 1000.0}
        and len(rows) == 49,
        "unexpected example calibration or length",
    )

    def decode(name, depth=False):
        raw = archive.read(sensor + "/" + name)
        require(
            raw.startswith(b"\x89PNG\r\n\x1a\n")
            and raw[16:24] == b"\x00\x00\x01@\x00\x00\x00\xf0"
            and raw.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"),
            "invalid example PNG",
        )
        pixels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        shape = (240, 320) if depth else (240, 320, 3)
        require(
            pixels is not None
            and pixels.shape == shape
            and pixels.dtype == (np.uint16 if depth else np.uint8),
            "invalid example pixels",
        )
        if depth:
            return pixels.astype(np.float32) / 1000.0
        return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)

    receipts = []
    stream = hashlib.sha256()
    for i, row in enumerate(rows):
        stamp = (i + (i >= 46)) / 10
        require(
            row == {"time": stamp, "rgb": f"rgb-{i:04}.png", other: f"{other}-{i:04}.png"}
            and type(row["time"]) is float,
            "unexpected example paths or timestamp",
        )
        frame = Frame(
            stamp, camera, decode(row["rgb"]), **{other: decode(row[other], depth=other == "depth")}
        )
        key = fingerprint(frame)
        stream.update(key)
        receipts.append((i + 1, stamp, key))
    require(stream.hexdigest() == STATION_SHA256[sensor], "changed example observations")
    return receipts


def check_demo(package, build):
    raw = (package / "replay-checks.json").read_bytes()
    require(not SECRETS.search(raw), "private example metadata")
    report = json.loads(raw, parse_constant=lambda v: require(False, f"invalid number {v}"))
    require(report["commit"] == build and report["version"] == VERSION, "wrong demo version")
    require([r["sensor"] for r in report["checks"]] == list(SENSORS), "missing sensor result")
    for r in report["checks"]:
        require(
            r["frames"] == 49
            and r["restart"] == "verified"
            and r["evictions"] > 0
            and r["decoy"] == "conflict"
            and r["decoy_inliers"] >= DEMO_CONFIG.min_inliers
            and r["inliers"] >= DEMO_CONFIG.min_inliers
            and r["return_page"] == 1,
            "generated challenge failed",
        )
    with zipfile.ZipFile(package / "station-pairs.zip") as archive:
        expected = set(recording_files()) | {"README.txt", "LICENSE"}
        require(
            len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected,
            "unexpected example files",
        )
        for f in archive.infolist():
            require(
                f.file_size <= 1_000_000 and f.external_attr >> 16 == 0o100644,
                "unsafe example member",
            )
            if not f.filename.endswith(".png"):
                require(not SECRETS.search(archive.read(f)), "private example metadata")
        require(
            archive.read("LICENSE") == (ROOT / "LICENSE").read_bytes()
            and archive.read("README.txt") == GUIDE.encode(),
            "incomplete notices",
        )
        for result in report["checks"]:
            sensor = result["sensor"]
            check_map(package, STATIONS[sensor], result, check_recording(archive, sensor))


def check_map(package, stem, result, receipts):
    # These files were produced by the challenge. Never run this verifier on untrusted maps.
    with Store(package / (stem + ".rmap"), readonly=True) as db:
        require(db.check()["frames"] == 49, "incomplete sample map")
        require(
            db.cfg == DEMO_CONFIG
            and db.db.execute("SELECT id,stamp,digest FROM events ORDER BY id").fetchall()
            == receipts,
            "packaged pairs and stored receipts differ",
        )
        rows = list(db.trajectory())
        wrong, good = rows[-2:]
        require(
            wrong["evidence"]["inliers"] == result["decoy_inliers"]
            and wrong["evidence"]["conflict"] == result["decoy_depth_conflict"]
            and good["inliers"] == result["inliers"]
            and good["fidelity"] == result["fidelity"]
            and sum(bool(r["evicted"]) for r in rows) == result["evictions"],
            f"wrong {stem} receipt summary",
        )
        require(
            wrong["pose"] is None
            and wrong["reason"] == "conflict"
            and good["page"] == 1
            and good["cold"]
            and good["status"] == "relocalized"
            and 1 not in wrong["resident_ids"]
            and 1 in good["resident_ids"]
            and all(r["pose"] is not None for r in rows[:-3]),
            "bad demo outcome",
        )
        require(
            any(r["evicted"] == 1 for r in rows) and rows[-3]["pose"] is None,
            "missing eviction or dropout",
        )
        require([r["label"] for r in db.annotations()] == ["Ticket kiosk"], "unexpected annotation")
        require(
            document(snapshot(db)) == (package / (stem + ".html")).read_text(encoding="utf-8"),
            "viewer differs from the map",
        )


def sums(folder):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(ASSETS))


def check_study(bundle):
    """Published comparisons must include the shared-frame checks from the private traces."""
    validate(bundle)
    for name, group in bundle["groups"].items():
        if group["kind"] == "journey" and len(group["data"]) > 1:
            require("common_poses" in group, f"missing shared frames for {name}")


def assemble(demo, dist, out):
    check_demo(demo, revision())
    bundle = json.loads((ROOT / "docs" / "results.json").read_text())
    check_study(bundle)
    out.mkdir(parents=True, exist_ok=False)
    for name in ASSETS:
        if name == "results.html":
            (out / name).write_text(render(bundle), encoding="utf-8")
            continue
        directory = (
            demo
            if name in DEMO
            else dist
            if name in (WHEEL, SOURCE)
            else ROOT / "docs"
            if name == "results.json"
            else ROOT
        )
        shutil.copyfile(directory / name, out / name)
    (out / "SHA256SUMS").write_text(sums(out), encoding="ascii")
    check_release(out)


def check_release(folder):
    files = checkout()
    build = revision()
    require(
        {p.name for p in folder.iterdir()} == set(ASSETS) | {"SHA256SUMS"}, "asset list differs"
    )
    for path in folder.iterdir():
        require(
            not path.is_symlink() and path.is_file() and 0 < path.stat().st_size < 80_000_000,
            f"unexpected file {path.name}",
        )
    require(
        (folder / "SHA256SUMS").read_text(encoding="ascii") == sums(folder), "checksum mismatch"
    )
    for name in (WHEEL, SOURCE):
        audit_archive(folder / name, files)
    for name in ("LICENSE", "NOTICE.md", "docs/results.json"):
        require((folder / Path(name).name).read_bytes() == files[name], "published text differs")
    bundle = json.loads((folder / "results.json").read_text())
    check_study(bundle)
    require(
        render(bundle) == (folder / "results.html").read_text(encoding="utf-8"),
        "report differs from results",
    )
    check_demo(folder, build)
    print(
        json.dumps(
            {
                "version": VERSION,
                "commit": build,
                "assets": len(ASSETS) + 1,
                "groups": len(bundle["groups"]),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    d = sub.add_parser("demo", help="replay both generated recordings into a new work directory")
    d.add_argument("work", type=Path)
    a = sub.add_parser("assemble", help="assemble a new, local asset directory with checksums")
    a.add_argument("demo", type=Path)
    a.add_argument("dist", type=Path)
    a.add_argument("out", type=Path)
    v = sub.add_parser(
        "verify", help="check your own release artifacts against this clean checkout"
    )
    v.add_argument("folder", type=Path)
    args = p.parse_args()
    if args.action == "demo":
        write_demo(args.work)
    elif args.action == "assemble":
        assemble(args.demo, args.dist, args.out)
    else:
        check_release(args.folder)
