"""Replay a saved admission schedule to isolate cache reads from timing noise.

Run this script with the package from each checkout on the Python path. Every
trace is a completed balanced run. Reference poses and previous decisions are
excluded from the tracking inputs. Compare digests before interpreting costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
from identify_inputs import identify
from study import ROOT, require

from returnmap import Config, Mapper
from returnmap.recording import samples
from returnmap.store import pack


def replay_schedule(route, source, directory, out):
    meta = json.loads((directory / "run.json").read_text())
    expected = json.loads((ROOT / "docs" / "inputs.json").read_text())[route]
    require(
        meta["identity"]["route"] == route
        and meta["method"] == "balanced"
        and meta["start"] == 0
        and meta["stride"] == 1
        and meta["limit"] is None
        and identify(route, source) == meta["identity"]
        and meta["identity"]["input_sha256"] == expected["input_sha256"],
        "wrong balanced run",
    )
    # Extract only source order and pressure. A full queue can log drops
    # before older admitted inputs, so restore source order before replay.
    schedule = {}
    with (directory / "trace.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            index = r["input"]
            require(index not in schedule, "duplicate offer")
            schedule[index] = None if r["status"] == "dropped" else r["pressure"]
    require(sorted(schedule) == list(range(expected["frames"])), "missing offer")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    out.mkdir(parents=True, exist_ok=False)
    reads = empty = payload = processed = 0
    decisions = hashlib.sha256()
    content = hashlib.sha256()
    with Mapper(out / "map.rmap", Config(**meta["config"])) as mapper:
        read = mapper.store.level

        def counted(page, level=0):
            nonlocal reads, empty, payload
            points = read(page, level)
            reads += 1
            empty += int(not len(points))
            payload += points.nbytes
            return points

        mapper.store.level = counted
        for i, sample in enumerate(samples(source)):
            if schedule[i] is None:
                continue
            r = mapper.process(
                sample.decode(mapper.cfg.input_pixels),
                pressure=schedule[i],
                evaluate=bool(meta["render_every"] and not i % meta["render_every"]),
                render_returns=bool(meta["render_every"]),
            )
            processed += 1
            decisions.update(
                pack(
                    [i]
                    + [
                        r[k]
                        for k in (
                            "status",
                            "reason",
                            "pose",
                            "page",
                            "created",
                            "evicted",
                            "cold",
                            "candidate",
                            "correction",
                            "pressure",
                            "resident_ids",
                            "coarse_ids",
                            "appearance_bytes",
                            "fidelity",
                            "conflicts",
                        )
                    ]
                ).encode()
            )
        require(processed == sum(p is not None for p in schedule.values()), "incomplete replay")
        check = mapper.store.check()
        for table, fields, order in (
            ("poses", "world", "id"),
            ("appearance", "checksum", "id,level"),
            ("landmarks", "checksum", "id"),
            ("signatures", "vector", "id"),
        ):
            for (value,) in mapper.store.db.execute(
                f"SELECT {fields} FROM {table} ORDER BY {order}"
            ):
                content.update(value)
    return {
        **check,
        "offers": len(schedule),
        "level_reads": reads,
        "empty_reads": empty,
        "appearance_read_bytes": payload,
        "decisions_sha256": decisions.hexdigest(),
        "map_payload_sha256": content.hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=("lounge", "kitti"))
    p.add_argument("source", type=Path)
    p.add_argument(
        "run", type=Path, help="original balanced directory with run.json and trace.jsonl"
    )
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = replay_schedule(args.route, args.source, args.run, args.out)
    with (args.out / "scores.json").open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
