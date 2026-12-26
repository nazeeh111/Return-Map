from dataclasses import replace
from threading import Event

import pytest

from returnmap import Live, Mapper, Store
from returnmap.demo import DEMO_CONFIG, station


def test_exact_payload_accounting_and_drain_from_callback(tmp_path, monkeypatch):
    started, release = Event(), Event()
    process = Mapper.process

    def pause(self, *args, **kwargs):
        started.set()
        assert release.wait(60)
        return process(self, *args, **kwargs)

    monkeypatch.setattr(Mapper, "process", pause)
    inputs = [station(i * 0.03, i * 0.1) for i in range(4)]
    size = inputs[0].nbytes
    assert size == 320 * 240 * 7
    stereo = station(stereo=True)
    assert stereo.nbytes == stereo.rgb.nbytes + stereo.right.nbytes
    path = tmp_path / "live.rmap"
    cfg = replace(DEMO_CONFIG, queue=2, latency_ms=1_000_000)
    with Live(path, cfg) as live:
        first = live.submit(inputs[0])
        try:
            assert started.wait(60)
            middle = live.submit(inputs[1])
            last = live.submit(inputs[2])
            assert live.submit(inputs[3]) is None
            before = live.stats()
            assert before["waiting"] == before["peak_waiting"] == 2
            assert before["active_bytes"] == size
            assert before["queued_bytes"] == before["peak_queued_bytes"] == 2 * size
            assert before["peak_input_bytes"] == 3 * size
            assert before["peak_queued_bytes"] <= cfg.plan["queue"]
            first.add_done_callback(lambda _: live.close())
        finally:
            release.set()
    assert first.result()["backlog"] == 1
    assert middle.result()["backlog"] == 2 and middle.result()["pressure"] == 1
    assert last.result()["backlog"] == 1 and last.result()["pressure"] == 0
    after = live.stats()
    assert after["closed"] and after["accepted"] == 3 and after["dropped"] == 1
    assert after["completed"] == 3 and after["cancelled"] == after["failed"] == 0
    assert after["waiting"] == after["active_bytes"] == after["queued_bytes"] == 0
    with Store(path, readonly=True) as store:
        assert store.check()["frames"] == 3
    with pytest.raises(RuntimeError):
        live.submit(inputs[3])


def test_failed_and_cancelled_submissions_are_not_receipts(tmp_path, monkeypatch):
    started, release = Event(), Event()
    process = Mapper.process

    def wait_for_producer(self, *args, **kwargs):
        started.set()
        assert release.wait(60)
        return process(self, *args, **kwargs)

    monkeypatch.setattr(Mapper, "process", wait_for_producer)
    first, other = station(), station(0.08, 0)
    path = tmp_path / "failures.rmap"
    callbacks = []
    with Live(path, replace(DEMO_CONFIG, queue=2)) as live:
        job = live.submit(first)
        try:
            assert started.wait(60)
            assert live.submit(first).cancel()
            conflict = live.submit(other)
            conflict.add_done_callback(lambda _: callbacks.append(live.stats()))
            assert live.stats()["completed"] == 0
        finally:
            release.set()
        assert job.result()["frame"] == 1
        with pytest.raises(ValueError, match="conflicting input"):
            conflict.result()
    end = live.stats()
    assert end["accepted"] == 3 and end["dropped"] == 0
    assert end["completed"] == end["failed"] == end["cancelled"] == 1
    assert end["waiting"] == end["active_bytes"] == end["queued_bytes"] == 0
    assert callbacks[0]["failed"] == 1
    with Store(path, readonly=True) as db:
        assert db.check()["frames"] == 1


def test_one_slot_writer_does_not_force_coarse_until_waiting(tmp_path):
    cfg = replace(DEMO_CONFIG, queue=1)
    with Mapper(tmp_path / "slots.rmap", cfg) as engine:
        row = engine.process(station(), backlog=1)
        assert row["pressure"] == 0 and row["coarse_ids"] == []
        second = engine.process(station(0.02, 0.1), backlog=1, wait_ms=cfg.latency_ms)
        assert second["pressure"] == 1


def test_new_stream_has_no_motion_prior_and_retries_do_not_recount_events(tmp_path):
    path = tmp_path / "survey.rmap"
    cfg = replace(DEMO_CONFIG, latency_ms=1_000_000)
    with pytest.raises(FileNotFoundError):
        Live(path, segment=True)
    assert not path.exists()
    with Mapper(path, cfg) as mapper:
        mapper.process(station(time=9.0))
    with Live(path, segment=True) as stream:
        start = stream.stats()
        assert start["segment"] == 2 and start["committed"] == 0
        assert start["mean_latency_ms"] is None and start["max_latency_ms"] is None
        wrong = stream.submit(station(0.018, 0, wrong=True), evaluate=True).result()
        assert wrong["status"] == "lost" and wrong["pose"] is None
        returned = station(0.02, 0.1)
        hit = stream.submit(returned, evaluate=True).result()
        assert hit["status"] == "relocalized" and hit["segment"] == 2
        duplicate = stream.submit(returned, evaluate=True).result()
        assert duplicate["duplicate"]
    end = stream.stats()
    assert end["accepted"] == end["completed"] == 3
    assert end["committed"] == sum(end["pressure"].values()) == 2
    assert end["cold_matches"] == end["duplicates"] == end["lost"] == end["rendered"] == 1
    assert end["deadline_misses"] == end["dropped"] == 0
    assert 0 < end["mean_latency_ms"] <= end["max_latency_ms"]
    assert 0 < end["peak_appearance_bytes"] <= cfg.plan["resident_appearance"]
    assert end["sampled_peak_disk_bytes"] >= path.stat().st_size
    with Live(path) as reopened:
        assert reopened.submit(returned).result()["duplicate"]
    again = reopened.stats()
    assert (
        again["segment"] == 2
        and again["committed"] == again["rendered"] == again["cold_matches"] == 0
    )
    assert again["duplicates"] == 1
    with Store(path, readonly=True) as db:
        assert db.check()["frames"] == 3 and db.summary()["segments"] == 2


def test_worker_deadline_counts_receipts_without_dropping(tmp_path):
    cfg = replace(DEMO_CONFIG, latency_ms=1e-6)
    with Live(tmp_path / "slow.rmap", cfg) as stream:
        job = stream.submit(station(), evaluate=True)
        assert job.result()["pressure"] == 2
    result = stream.stats()
    assert result["deadline_misses"] == result["pressure"]["tracking_first"] == 1
    assert result["rendered"] == result["dropped"] == 0
