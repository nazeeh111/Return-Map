"""Bounded producer. Use 'return-map record-demo pairs' first."""

import argparse
import json
from collections import deque

from returnmap import Live, frames


def report(receipt):
    item = receipt.result()
    if item["duplicate"]:
        print(item["frame"], "duplicate")
    else:
        print(item["frame"], item["status"], round(item["latency_ms"], 1), "ms")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording")
    p.add_argument("map")
    p.add_argument(
        "--segment", action="store_true", help="begin a new camera clock on an existing map"
    )
    args = p.parse_args()
    pending = deque()
    with Live(args.map, segment=args.segment) as engine:
        for frame in frames(args.recording):
            while pending and (pending[0].done() or len(pending) > engine.cfg.queue):
                report(pending.popleft())
            receipt = engine.submit(frame)
            if receipt is not None:
                pending.append(receipt)
        while pending:
            report(pending.popleft())
    print(json.dumps(engine.stats(), indent=2))


if __name__ == "__main__":
    main()
