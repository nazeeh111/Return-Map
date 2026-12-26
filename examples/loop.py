"""Track out and back, then check how an actual loop moves a local note."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from returnmap import Mapper, Store, export
from returnmap.demo import DEMO_CONFIG, station
from returnmap.geometry import transform


def example(folder):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "loop.rmap"
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(42)
    with Mapper(path, DEMO_CONFIG) as mapper:
        for i in range(31):
            row = mapper.process(station(i * 0.10, i * 0.1))
            if row["correction"]:
                raise RuntimeError("unexpected closure before the turn")
        if row["pose"] is None or not mapper.evictions:
            raise RuntimeError("turnaround has no pose or no eviction occurred")
        page = row["page"]
        # Mark a measured point with a page-local coordinate before the return.
        samples = mapper.store.level(page)
        local = samples["xyz"][len(samples) // 2].astype(float)
        mapper.store.annotate(page, local, "Turnaround")
        before = next(mapper.store.annotations())["world"]
        del samples
        for i in range(1, 31):
            mapper.process(station(3.0 - i * 0.10, 3.0 + i * 0.1))
    with Store(path, readonly=True) as db:
        counts = db.check()
        after = next(db.annotations())["world"]
        world = transform(db.pose(page), local)
        updates = db.scalar("SELECT revision FROM poses WHERE id=?", (page,))
        cold = sum(row["status"] == "loop" and row["cold"] for row in db.trajectory())
        if not (counts["frames"] == 61 and updates and cold):
            raise RuntimeError("expected a cold loop that corrects the marked page")
        if np.linalg.norm(world - after) > 1e-7:
            raise RuntimeError("the note did not follow its page")
    export(path, folder / "loop.html")
    return {
        **counts,
        "cold_loops": cold,
        "note_page": page,
        "note_updates": updates,
        "note_displacement_mm": 1000 * float(np.linalg.norm(np.subtract(after, before))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(example(parser.parse_args().folder), indent=2))
