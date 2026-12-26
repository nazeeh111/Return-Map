"""Bounded input ownership for a live producer. One worker owns all mapping and disk I/O."""

from collections import deque
from concurrent.futures import Future
from threading import Condition, Thread, current_thread
from time import perf_counter

from .mapper import Mapper


class Live:
    """Submit returns a Future, or None when the queue is full. The producer owns results."""

    def __init__(self, path, config=None):
        self.ready = Future()
        self._available = Condition()
        self._jobs = deque()
        self.closed = False
        self.dropped = self.accepted = self.high_water = 0
        self._completed = self._failed = self._cancelled = 0
        self._queued = self._peak_queued = self._working = self._peak_input = 0
        self.worker = Thread(target=self._run, args=(path, config), name="return-map")
        self.worker.start()
        self.ready.result()

    def stats(self):
        """Return one consistent sample of queue counters and owned sensor payload bytes."""
        with self._available:
            return {
                "accepted": self.accepted,
                "completed": self._completed,
                "failed": self._failed,
                "cancelled": self._cancelled,
                "dropped": self.dropped,
                "waiting": len(self._jobs),
                "peak_waiting": self.high_water,
                "queued_bytes": self._queued,
                "peak_queued_bytes": self._peak_queued,
                "active_bytes": self._working,
                "peak_input_bytes": self._peak_input,
                "closed": self.closed,
            }

    def _run(self, path, config):
        future = None
        try:
            with Mapper(path, config) as engine:
                self.cfg = engine.cfg
                self.ready.set_result(None)
                while True:
                    with self._available:
                        self._available.wait_for(lambda: self._jobs or self.closed)
                        if not self._jobs:
                            return
                        # Count at dequeue, with no close marker or racing producer.
                        backlog, dropped = len(self._jobs), self.dropped
                        source, arrival, future, evaluate = self._jobs.popleft()
                        self._working = source.nbytes
                        self._queued -= self._working
                    running = future.set_running_or_notify_cancel()
                    error = None
                    if running:
                        try:
                            info = engine.process(
                                source,
                                backlog=backlog,
                                wait_ms=(perf_counter() - arrival) * 1000,
                                dropped=dropped,
                                evaluate=evaluate,
                            )
                        except Exception as exc:  # noqa: BLE001 - relay per-frame errors to the producer
                            error = exc
                    del source
                    # Publish the outcome before invoking user callbacks. A callback
                    # can sample stats, enqueue another frame or request a drain.
                    with self._available:
                        self._working = 0
                        if not running:
                            self._cancelled += 1
                        elif error is None:
                            self._completed += 1
                        else:
                            self._failed += 1
                    if running:
                        if error is not None:
                            future.set_exception(error)
                        else:
                            future.set_result(info)
                    future = error = None
        except BaseException as exc:
            with self._available:
                self.closed = True
                pending = []
                if self._working and future and not future.done():
                    pending.append(future)
                while self._jobs:
                    _, _, queued, _ = self._jobs.popleft()
                    if queued.set_running_or_notify_cancel():
                        pending.append(queued)
                    else:
                        self._cancelled += 1
                self._failed += len(pending)
                self._queued = self._working = 0
            if not self.ready.done():
                self.ready.set_exception(exc)
                return
            for job in pending:
                job.set_exception(exc)
            raise

    def submit(self, frame, *, evaluate=False):
        arrival = perf_counter()
        frame.validate(self.cfg.input_pixels)
        with self._available:
            if self.closed:
                raise RuntimeError("input closed")
            if len(self._jobs) >= self.cfg.queue:
                self.dropped += 1
                return None
            future = Future()
            owned = frame.copy()
            self._jobs.append((owned, arrival, future, evaluate))
            self.accepted += 1
            self.high_water = max(self.high_water, len(self._jobs))
            self._queued += owned.nbytes
            self._peak_queued = max(self._peak_queued, self._queued)
            self._peak_input = max(self._peak_input, self._queued + self._working)
            self._available.notify()
            return future

    def close(self):
        """Stop accepting new work and drain accepted frames before returning to the producer."""
        with self._available:
            self.closed = True
            self._available.notify_all()
        if current_thread() is not self.worker:
            self.worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
