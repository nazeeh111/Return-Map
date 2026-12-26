"""Pin recording inputs and scoring references separately. No images leave the machine."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

KITTI = ("kitti", "kitti05")
TUM = ("tum", "xyz", "walk")
ROUTES = (*TUM, "karlsruhe", "lounge", *KITTI, "bedroom")


def identify(route: str, root: Path, reference: Path | None = None):
    def files():
        if route in KITTI:
            yield root / "calib.txt"
            yield root / "times.txt"
            for n in range(len((root / "times.txt").read_text().splitlines())):
                yield root / "image_0" / f"{n:06}.png"
                yield root / "image_1" / f"{n:06}.png"
        elif route == "karlsruhe":
            yield root.with_name(root.name + "_calib.txt")
            for i in range(len(list(root.glob("I1_*.png")))):
                yield root / f"I1_{i:06}.png"
                yield root / f"I2_{i:06}.png"
        elif route in TUM:
            for name in ("rgb", "depth"):
                listing = root / (name + ".txt")
                yield listing
                for row in listing.read_text().splitlines():
                    if row.strip() and not row.startswith("#"):
                        rel = Path(row.split()[1])
                        if rel.parent != Path(name) or rel.suffix != ".png":
                            raise ValueError("unexpected TUM filename")
                        yield root / rel
        elif route == "bedroom":
            for i in range(21931):
                yield root / "image" / f"{i:06}.jpg"
                yield root / "depth" / f"{i:06}.png"
        elif route == "lounge":
            for i in range(1, 3001):
                yield root / "color" / f"{i:06}.png"
                yield root / "depth" / f"{i:06}.png"

    digest = hashlib.sha256()
    count = size = 0
    for path in files():
        if path.is_symlink():
            raise ValueError(f"symlinked input {path}")
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
        count += 1
        size += len(data)
    return {
        "route": route,
        "input_files": count,
        "input_bytes": size,
        "input_sha256": digest.hexdigest(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()
        if reference
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(identify(args.route, args.source, args.reference), indent=2))
