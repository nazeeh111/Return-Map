"""Bounded input ownership for a live producer. One worker owns all mapping and disk I/O."""

from concurrent.futures import Future
from queue import Empty, Queue
from threading import Lock, Thread
from time import perf_counter

from .mapper import Mapper


class Live:
    """Submit returns a Future, or None when the queue is full. The producer owns results."""

    def __init__(self, path, config=None):
        self.ready = Future()
        self.lock = Lock()
        self.closed = False
        self.dropped = self.accepted = self.high_water = 0
        self.worker = Thread(target=self._run, args=(path, config), name="return-map")
        self.worker.start()
        self.ready.result()

    def _run(self, path, config):
        try:
            with Mapper(path, config) as engine:
                self.cfg = engine.cfg
                self.queue = Queue(self.cfg.queue)
                self.ready.set_result(None)
                while True:
                    job = self.queue.get()
                    if job is None:
                        break
                    source, arrival, future, evaluate = job
                    if not future.set_running_or_notify_cancel():
                        continue
                    try:
                        info = engine.process(
                            source,
                            backlog=min(self.cfg.queue, self.queue.qsize() + 1),
                            wait_ms=(perf_counter() - arrival) * 1000,
                            dropped=self.dropped,
                            evaluate=evaluate,
                        )
                        future.set_result(info)
                    except Exception as exc:  # noqa: BLE001 - relay every frame error to its submitter
                        future.set_exception(exc)
        except BaseException as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            else:
                with self.lock:
                    self.closed = True
                while True:
                    try:
                        job = self.queue.get_nowait()
                    except Empty:
                        break
                    if job and not job[2].done():
                        job[2].set_exception(exc)
                raise

    def submit(self, frame, *, evaluate=False):
        arrival = perf_counter()
        frame.validate(self.cfg.input_pixels)
        with self.lock:
            if self.closed:
                raise RuntimeError("input closed")
            if self.queue.full():
                self.dropped += 1
                return None
            future = Future()
            self.queue.put_nowait((frame.copy(), arrival, future, evaluate))
            self.accepted += 1
            self.high_water = max(self.high_water, self.queue.qsize())
            return future

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.queue.put(None)
        self.worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
