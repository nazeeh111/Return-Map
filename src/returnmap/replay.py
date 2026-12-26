"""Causal, fixed-rate playback with finite FIFO admission. The consumer never sees future pixels."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path

from .mapper import Mapper
from .model import disk_bytes, peak_rss
from .recording import samples
from .store import pack


@dataclass
class Dispatch:
    index: int
    sample: object
    due: float
    backlog: int
    dropped: int
    refused: bool


def schedule(stream, hz, capacity, *, clock=time.perf_counter, pause=time.sleep):
    """Replay all immediately at hz=0. Otherwise offer at i/hz, rejecting newest on overflow."""
    if not (0 <= hz < math.inf) or capacity < 1:
        raise ValueError("invalid input rate or queue capacity")
    queue = deque()
    cursor = iter(enumerate(stream))
    pending = next(cursor, None)
    start = clock()
    drops = 0
    while pending is not None or queue:
        if not hz:
            i, sample = pending
            yield Dispatch(i, sample, clock(), 0, drops, False)
            pending = next(cursor, None)
            continue
        if not queue and pending and start + pending[0] / hz > clock():
            pause(max(0, start + pending[0] / hz - clock()))
        now = clock()
        while pending and start + pending[0] / hz <= now:
            i, sample = pending
            if len(queue) >= capacity:
                drops += 1
                yield Dispatch(i, None, start + i / hz, len(queue), drops, True)
            else:
                queue.append((i, sample, start + i / hz))
            pending = next(cursor, None)
        if queue:
            i, sample, due = queue.popleft()
            yield Dispatch(i, sample, due, len(queue) + 1, drops, False)


def replay(
    source,
    path,
    config=None,
    *,
    hz=0.0,
    start=0,
    limit=None,
    stride=1,
    render_every=0,
    log=None,
    segment=False,
    resume=False,
    codec=None,
):
    """Import a segment. Resume checks the last timestamp and exact pixels before any addition."""
    if start < 0 or (limit is not None and limit <= 0) or stride <= 0 or render_every < 0:
        raise ValueError("invalid selection")
    if not 0 <= hz < math.inf or (segment and resume):
        raise ValueError("invalid rate or segment options")
    if Path(path).exists() and not (segment or resume):
        raise FileExistsError(f"{path} exists. Use --resume or --segment")
    if not Path(path).exists() and (segment or resume):
        raise FileNotFoundError(path)
    stream = islice(samples(source), start, None, stride)
    stream = islice(stream, limit)
    first = next(stream, None)
    if first is None:
        raise ValueError("no frames selected")

    stream = chain((first,), stream)
    results = {
        "offered": 0,
        "processed": 0,
        "dropped": 0,
        "lost": 0,
        "cold_returns": 0,
        "loops": 0,
        "peak_backlog": 0,
        "deadline_misses": 0,
        "max_latency_ms": 0.0,
        "peak_appearance_bytes": 0,
    }
    with Mapper(path, config, codec=codec) as engine:
        if segment:
            engine.begin_segment()
        offset = 0
        if resume and (last := engine.store.last_event()):
            for offset, item in enumerate(stream, 1):
                if item.time >= last[2]:
                    if (
                        item.time != last[2]
                        or not engine.process(item.decode(engine.cfg.input_pixels))["duplicate"]
                    ):
                        raise ValueError("the last committed frame was not found")
                    break
            else:
                raise ValueError("recording ends before the last committed frame")
        cfg = engine.cfg
        for offer in schedule(stream, hz, cfg.queue):
            index = start + (offset + offer.index) * stride
            results["offered"] += 1
            results["peak_backlog"] = max(results["peak_backlog"], offer.backlog)
            results["dropped"] = offer.dropped
            if offer.refused:
                if log:
                    print(
                        pack({"input": index, "status": "dropped", "backlog": offer.backlog}),
                        file=log,
                    )
                continue
            cpu_start = time.process_time()
            began = time.perf_counter()
            frame = offer.sample.decode(cfg.input_pixels)
            decoded = time.perf_counter()
            wait = max(0.0, (began - offer.due) * 1000)
            result = engine.process(
                frame,
                backlog=offer.backlog,
                wait_ms=wait,
                dropped=offer.dropped,
                render_returns=render_every > 0,
                evaluate=bool(render_every and (offset + offer.index) % render_every == 0),
            )
            latency = (time.perf_counter() - offer.due) * 1000
            cpu = (time.process_time() - cpu_start) * 1000
            results["processed"] += 1
            results["lost"] += int(result["status"] == "lost")
            results["cold_returns"] += int(result["cold"] and result["candidate"] is not None)
            results["loops"] += int(result["correction"] is not None)
            results["max_latency_ms"] = max(results["max_latency_ms"], latency)
            results["deadline_misses"] += int(latency > cfg.latency_ms)
            results["peak_appearance_bytes"] = max(
                results["peak_appearance_bytes"], result["appearance_bytes"]
            )
            if log:
                result.update(
                    input=index, cpu_ms=cpu, decode_ms=(decoded - began) * 1000, latency_ms=latency
                )
                print(pack(result), file=log)
            del frame
        results.update(
            evictions=engine.evictions,
            reservations=engine.store.reservations,
            peak_rss_bytes=peak_rss(),
            disk_bytes=disk_bytes(path),
        )
    return results
