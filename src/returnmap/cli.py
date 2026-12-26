"""Command line entry points. Report each operation as machine-readable JSON."""

import argparse
import json
import sqlite3
import sys
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path

import cv2

from .demo import demo, record
from .mapper import Mapper, locate, locate_and_render
from .model import POLICIES, Config, disk_bytes
from .recording import samples
from .replay import replay
from .store import Store, new_output
from .view import export, serve


def parser():
    p = argparse.ArgumentParser(
        prog="return-map", description="Stream and inspect measured 3D maps"
    )
    try:
        build = version("return-map")
    except PackageNotFoundError:
        build = "source checkout"
    p.add_argument("--version", action="version", version=f"%(prog)s {build}")
    commands = p.add_subparsers(dest="action", required=True)
    d = commands.add_parser("demo", help="build a station map and check the cold return and decoy")
    d.add_argument("map", type=Path)
    d.add_argument("--html", type=Path)
    d.add_argument("--policy", choices=POLICIES, default="balanced")
    d.add_argument("--stereo", action="store_true")
    d.add_argument("--seed", type=int, default=21)
    generate = commands.add_parser("record-demo", help="generate an original PNG-pair recording")
    generate.add_argument("directory", type=Path)
    generate.add_argument("--stereo", action="store_true")
    generate.add_argument(
        "--challenge", action="store_true", help="append loss, decoy and true return probes"
    )
    generate.add_argument("--seed", type=int, default=21)
    r = commands.add_parser("replay", help="import JSONL, TUM, Lounge, Bedroom, Karlsruhe or KITTI")
    r.add_argument("source", type=Path)
    r.add_argument("map", type=Path)
    r.add_argument(
        "--hz", type=float, default=0.0, help="fixed offered rate, 0 for sequential import"
    )
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--stride", type=int, default=1)
    r.add_argument("--limit", type=int)
    r.add_argument("--render-every", type=int, default=0)
    r.add_argument("--log", type=Path, help="new JSONL trace file")
    group = r.add_mutually_exclusive_group()
    group.add_argument("--segment", action="store_true")
    group.add_argument("--resume", action="store_true")
    for opt in (
        "memory_mib",
        "input_pixels",
        "features",
        "search_every",
        "disk_mib",
        "pages",
        "queue",
        "width",
        "height",
        "anchors",
        "splats",
        "interval",
    ):
        r.add_argument("--" + opt.replace("_", "-"), type=int)
    r.add_argument(
        "--fit", action="store_true", help="reduce working resolution to fit the reservation limit"
    )
    r.add_argument(
        "--filter-color",
        action="store_true",
        default=None,
        help="average keyframe colors over measured, continuous surfaces",
    )
    r.add_argument(
        "--background-flow",
        action="store_true",
        default=None,
        help="experimental RGB-D tracking with more distant correspondences in moving scenes",
    )
    r.add_argument(
        "--stereo-flow",
        action="store_true",
        default=None,
        help="refine sparse stereo disparities and reduce the influence of high-error tracks",
    )
    r.add_argument("--latency-ms", type=float)
    r.add_argument("--policy", choices=POLICIES)
    for name, helptext in [
        ("locate", "localize a new recording without modifying the map"),
        ("inspect", "inspect budgets, state and annotations"),
        ("check", "read all payloads and verify integrity one page at a time"),
        ("export", "write a new .html, .ply, .csv or .rmap"),
        ("serve", "serve a read-only snapshot on loopback"),
        ("annotate", "add a label at page-local XYZ in metres"),
        ("correct", "set a page's world pose using a 4x4 JSON matrix"),
    ]:
        sp = commands.add_parser(name, help=helptext)
        sp.add_argument("map", type=Path)
        if name == "locate":
            sp.add_argument("source", type=Path)
            sp.add_argument("--limit", type=int, default=30)
            sp.add_argument("--start", type=int, default=0, help="first source index, zero-based")
            sp.add_argument(
                "--render",
                type=Path,
                help="new RGBA PNG of the verified page. Unsupported pixels stay transparent",
            )
            sp.add_argument(
                "--context",
                action="store_true",
                help="fill gaps from adjacent pages with compatible depth, using alpha 160",
            )
            sp.add_argument(
                "--guided",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="try a second geometric search when the first has no verified place",
            )
            sp.add_argument(
                "--refine",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="align a verified pose to the selected page using measured color and depth",
            )
        elif name == "inspect":
            sp.add_argument(
                "--summary",
                action="store_true",
                help="scan every receipt for coverage, gaps, pressure and cold matches",
            )
        elif name == "serve":
            sp.add_argument("--port", type=int, default=8765)
        elif name == "export":
            sp.add_argument("destination", type=Path)
        elif name == "annotate":
            sp.add_argument("page", type=int)
            sp.add_argument("xyz", nargs=3, type=float)
            sp.add_argument("label")
        elif name == "correct":
            sp.add_argument("page", type=int)
            sp.add_argument("pose", type=json.loads)
            sp.add_argument("--fixed", type=int)
    return p


def run(args):
    action = args.action
    if action == "record-demo":
        return {
            "manifest": str(
                record(args.directory, stereo=args.stereo, seed=args.seed, challenge=args.challenge)
            )
        }
    path = args.map
    if action == "demo":
        result = demo(path, policy=args.policy, seed=args.seed, stereo=args.stereo)
        if args.html:
            export(path, args.html, "html")
        return result
    if action == "replay":
        settings = {
            k: v
            for k, v in vars(args).items()
            if k in Config.__dataclass_fields__ and v is not None
        }
        if (settings or args.fit) and (args.resume or args.segment):
            raise ValueError("existing maps retain their saved configuration")
        cfg = Config.fit(**settings) if args.fit else (Config(**settings) if settings else None)
        with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as stream:
            return replay(
                args.source,
                path,
                cfg,
                hz=args.hz,
                start=args.start,
                limit=args.limit,
                stride=args.stride,
                render_every=args.render_every,
                log=stream,
                segment=args.segment,
                resume=args.resume,
            )
    if action == "serve":
        serve(path, args.port)
        return {}
    if action == "locate":
        with Store(path, readonly=True) as store:
            pixel_limit = store.cfg.input_pixels
        if args.start < 0 or args.limit < 1:
            raise ValueError("invalid query range")
        if args.context and not args.render:
            raise ValueError("--context requires --render")
        if args.render and args.render.suffix.lower() != ".png":
            raise ValueError("query renders use .png")
        last = None
        items = islice(samples(args.source), args.start, args.start + args.limit)
        for i, item in enumerate(items, args.start):
            frame = item.decode(pixel_limit)
            if args.render:
                last, image = locate_and_render(
                    path, frame, refine=args.refine, guided=args.guided, context=args.context
                )
                if image is not None:
                    bgra = cv2.cvtColor(image.rgb, cv2.COLOR_RGB2BGRA)
                    bgra[~image.measured, 3] = 0
                    if image.supplemental is not None:
                        bgra[image.supplemental, 3] = 160
                    ok, encoded = cv2.imencode(".png", bgra)
                    if not ok:
                        raise OSError("PNG encoding failed")
                    with new_output(args.render) as temp:
                        temp.write_bytes(encoded)
                    last["saved"] = str(args.render)
                    last["measured_pixels"] = int(image.measured.sum())
            else:
                last = locate(path, frame, refine=args.refine, guided=args.guided)
            last["input"] = i
            if last["pose"] is not None:
                break
        if last is None:
            raise ValueError("no samples")
        return last
    if action == "export":
        export(path, args.destination)
        return {"saved": str(args.destination), "bytes": args.destination.stat().st_size}
    if action in ("correct", "annotate"):
        if not path.is_file():
            raise FileNotFoundError(path)
        with Mapper(path) as mapper:
            if action == "correct":
                return {"affected": mapper.correct(args.page, args.pose, fixed=args.fixed)}
            return {"annotation": mapper.store.annotate(args.page, args.xyz, args.label)}
    with Store(path, readonly=True) as store:
        if action == "check":
            return store.check()
        store.db.execute("BEGIN")
        last = store.last_event()
        return {
            **({"journey": store.summary()} if args.summary else {}),
            "frames": last[0] if last else 0,
            "policy": store.cfg.policy,
            "pages": store.scalar("SELECT count(*) FROM poses"),
            "reservations": store.cfg.plan,
            "disk_bytes": disk_bytes(path),
            "last": json.loads(last[4]) if last else None,
            "annotations": list(islice(store.annotations(), 100)),
        }


def main():
    args = parser().parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    try:
        result = run(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        if result.get("passed") is False or (args.action == "locate" and result["pose"] is None):
            return 1
    except (
        ValueError,
        OSError,
        RuntimeError,
        BufferError,
        KeyError,
        sqlite3.Error,
        cv2.error,
    ) as exc:
        print(f"return-map: {exc}", file=sys.stderr)
        return 2
    return 0
