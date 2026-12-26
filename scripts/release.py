"""Build the procedural demo and verify a local release directory. No network actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
from audit import ROOT, SECRETS, audit_archive, checkout, require
from report import render
from smoke import challenge
from study import validate

from returnmap import Store
from returnmap.view import document, snapshot

VERSION = "0.1.0"
WHEEL = f"return_map-{VERSION}-py3-none-any.whl"
SOURCE = f"return_map-{VERSION}.tar.gz"
DEMO = ("station-pairs.zip", "station.rmap", "station.html", "replay-checks.json")
ASSETS = (*DEMO, WHEEL, SOURCE, "results.json", "results.html", "LICENSE", "NOTICE.md")
SENSORS = {"rgbd": "depth", "stereo": "right"}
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
    shutil.copyfile(work / "rgbd" / "portable.rmap", package / "station.rmap")
    with Store(package / "station.rmap", readonly=True) as db:
        (package / "station.html").write_text(document(snapshot(db)), encoding="utf-8")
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


def check_demo(package, build):
    report = json.loads((package / "replay-checks.json").read_text())
    require(report["commit"] == build and report["version"] == VERSION, "wrong demo version")
    require([r["sensor"] for r in report["checks"]] == list(SENSORS), "missing sensor result")
    for r in report["checks"]:
        require(
            r["frames"] == 49
            and r["restart"] == "verified"
            and r["evictions"] > 0
            and r["decoy"] == "conflict"
            and r["decoy_inliers"] >= 14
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
            data = archive.read(f)
            if f.filename.endswith(".png"):
                require(
                    data.startswith(b"\x89PNG\r\n\x1a\n")
                    and data[16:24] == b"\x00\x00\x01@\x00\x00\x00\xf0",
                    "invalid example frame",
                )
            else:
                require(not SECRETS.search(data), "private example metadata")
        require(
            archive.read("LICENSE") == (ROOT / "LICENSE").read_bytes()
            and archive.read("README.txt") == GUIDE.encode(),
            "incomplete notices",
        )
        for key, other in SENSORS.items():
            header, *rows = [
                json.loads(line) for line in archive.read(key + "/journey.jsonl").splitlines()
            ]
            require(header["format"] == "return-map/1" and len(rows) == 49, "bad example length")
            for i, r in enumerate(rows):
                require(
                    r["rgb"] == f"rgb-{i:04}.png" and r[other] == f"{other}-{i:04}.png",
                    "unexpected sensor path",
                )
    # These files were produced by the challenge. Never run this verifier on untrusted maps.
    with Store(package / "station.rmap", readonly=True) as db:
        require(db.check()["frames"] == 49, "incomplete sample map")
        rows = list(db.trajectory())
        wrong, good = rows[-2:]
        require(
            wrong["pose"] is None
            and wrong["reason"] == "conflict"
            and good["page"] == 1
            and good["cold"]
            and good["status"] == "relocalized",
            "bad demo outcome",
        )
        require(
            any(r["evicted"] == 1 for r in rows) and rows[-3]["pose"] is None,
            "missing eviction or dropout",
        )
        require([r["label"] for r in db.annotations()] == ["Ticket kiosk"], "unexpected annotation")
        require(
            document(snapshot(db)) == (package / "station.html").read_text(encoding="utf-8"),
            "viewer differs from the map",
        )


def sums(folder):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(ASSETS))


def assemble(demo, dist, out):
    check_demo(demo, revision())
    bundle = json.loads((ROOT / "docs" / "results.json").read_text())
    validate(bundle)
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
    validate(bundle)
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
