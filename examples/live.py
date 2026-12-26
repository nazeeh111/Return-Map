"""Bounded producer. Use 'return-map record-demo pairs' first."""

import argparse
from collections import deque

from returnmap import Live, frames


def report(receipt):
    item = receipt.result()
    print(item["frame"], item["status"], round(item["latency_ms"], 1), "ms")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording")
    p.add_argument("map")
    args = p.parse_args()
    pending = deque()
    with Live(args.map) as engine:
        for frame in frames(args.recording):
            while pending and (pending[0].done() or len(pending) > engine.cfg.queue):
                report(pending.popleft())
            receipt = engine.submit(frame)
            if receipt is not None:
                pending.append(receipt)
        while pending:
            report(pending.popleft())
        print(
            "Accepted", engine.accepted, "dropped", engine.dropped, "peak queue", engine.high_water
        )


if __name__ == "__main__":
    main()
