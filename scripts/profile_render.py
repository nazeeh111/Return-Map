"""Render the same thirty page-local views and hash every pixel and support mask."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from returnmap import Store
from returnmap.appearance import render
from returnmap.model import peak_rss
from returnmap.recording import samples
from returnmap.vision import observe


def profile(db_path, source):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with Store(db_path, readonly=True) as db:
        query = observe(next(iter(samples(source))).decode(db.cfg.input_pixels), db.cfg)
        count = db.scalar("SELECT count(*) FROM poses")
        if count < 6:
            raise ValueError("use a dense map with at least six pages")
        sig = hashlib.sha256()
        views = []
        for page in (1, count // 2, count):
            pose = db.pose(page)
            pages = [(db.pose(i), db.level(i)) for i in range(max(1, page - 2), page + 1)]
            if not all(len(samples_) > 0 for _, samples_ in pages):
                raise ValueError("this comparison needs populated fine pages")
            for j in range(10):
                camera = pose.copy()
                camera[0, 3] += 0.025 * j
                t = time.perf_counter()
                c = time.process_time()
                img = render(query.camera, camera, pages)
                views.append([(time.perf_counter() - t) * 1000, (time.process_time() - c) * 1000])
                for field in ("rgb", "depth", "uncertainty", "measured"):
                    sig.update(getattr(img, field).tobytes())
                del img
        return {
            "n": len(views),
            "sha256": sig.hexdigest(),
            "wall_p50_ms": float(np.median(views, axis=0)[0]),
            "cpu_p50_ms": float(np.median(views, axis=0)[1]),
            "peak_rss_bytes": peak_rss(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("map", type=Path)
    p.add_argument("recording", type=Path)
    args = p.parse_args()
    print(json.dumps(profile(args.map, args.recording), allow_nan=False))
