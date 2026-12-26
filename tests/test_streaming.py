import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from returnmap import Live, Mapper, Store, export, frames
from returnmap.demo import DEMO_CONFIG, record, station
from returnmap.recording import samples
from returnmap.replay import replay, schedule
from returnmap.view import snapshot


def test_import_and_resume_without_double_fusion(tmp_path):
    manifest = record(tmp_path / "recorded")
    path = tmp_path / "map.rmap"
    log = io.StringIO()
    first = replay(manifest, path, DEMO_CONFIG, limit=6, log=log, render_every=2)
    rows = [json.loads(s) for s in log.getvalue().splitlines()]
    assert len(rows) == first["processed"] == 6
    assert rows[0]["fidelity"] is None
    assert rows[2]["fidelity"]["psnr_db"] > 5
    assert all(row["latency_ms"] >= row["decode_ms"] for row in rows)
    with pytest.raises(FileExistsError):
        replay(manifest, path)
    next_log = io.StringIO()
    resumed = replay(manifest, path, limit=8, resume=True, log=next_log, render_every=2)
    resumed_rows = [json.loads(line) for line in next_log.getvalue().splitlines()]
    assert [r["input"] for r in resumed_rows] == [6, 7]
    assert resumed_rows[0]["fidelity"] and resumed_rows[1]["fidelity"] is None
    assert resumed["processed"] == 2
    assert replay(manifest, path, limit=8, resume=True)["processed"] == 0
    with Store(path, readonly=True) as store:
        assert store.check()["frames"] == 8
    first = next(frames(manifest))
    assert first.depth.dtype == np.float32
    bad = manifest.read_text().replace("rgb-0000.png", "../bad.png")
    manifest.write_text(bad)
    with pytest.raises(ValueError, match="escapes"):
        next(samples(manifest))


def test_stereo_recording(tmp_path):
    manifest = record(tmp_path / "recorded", stereo=True, challenge=True)
    frame = next(frames(manifest))
    assert frame.right.shape == (240, 320, 3)
    assert frame.depth is None
    assert sum(1 for _ in samples(manifest)) == 49
    with pytest.raises(ValueError, match="pixel limit"):
        next(frames(manifest, pixel_limit=10))


def test_finite_fifo_honors_arrival_and_drops_newest():
    clock = [50.0]
    stream = schedule(
        range(7),
        10,
        2,
        clock=lambda: clock[0],
        pause=lambda delay: clock.__setitem__(0, clock[0] + delay),
    )
    assert next(stream).index == 0
    clock[0] += 0.45
    rest = list(stream)
    assert [d.index for d in rest if d.refused] == [3, 4]
    assert [d.index for d in rest if not d.refused] == [1, 2, 5, 6]
    assert rest[-1].dropped == 2 and max(d.backlog for d in rest) == 2
    assert clock[0] >= 50.6


def test_live_queue_pressure_and_input_ownership(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    process = Mapper.process

    def slow(self, *args, **kwargs):
        started.set()
        assert release.wait(timeout=20)
        return process(self, *args, **kwargs)

    monkeypatch.setattr(Mapper, "process", slow)
    with Live(tmp_path / "live.rmap", replace(DEMO_CONFIG, queue=1)) as live:
        frame = station()
        f1 = live.submit(frame)
        try:
            assert started.wait(timeout=20)
            frame.depth.fill(0)
            f2 = live.submit(station(0.1, 0.1))
            assert live.submit(station(0.2, 0.2)) is None
            assert live.dropped == 1 and live.high_water == 1
        finally:
            release.set()
        assert f1.result(timeout=30)["status"] == "origin"
        assert f2.result(timeout=30)["frame"] == 2
        with pytest.raises(ValueError):
            live.submit(station(0.2, 0.1)).result(timeout=30)
    with pytest.raises(RuntimeError):
        live.submit(station())


def test_portable_exports_are_readable_and_do_not_clobber(mapped, tmp_path):
    with Store(mapped) as db:
        db.annotate(1, [0.0, 0.0, 2.0], "</script><script>alert('unsafe')</script>")
        expected = db.check()
        preview = snapshot(db, max_points=45, max_frames=8)
        assert len(preview["events"]) <= 8
        assert len(preview["points"]) <= 45 * 9 * 4 * 4 // 3
    for ext in ("rmap", "ply", "csv", "html"):
        dst = tmp_path / f"out.{ext}"
        export(mapped, dst)
        with pytest.raises(FileExistsError):
            export(mapped, dst)
    with Store(tmp_path / "out.rmap", readonly=True) as db:
        assert db.check() == expected
        assert next(db.annotations())["label"].startswith("</script>")
    header, body = (tmp_path / "out.ply").read_bytes().split(b"end_header\n", 1)
    count = int(header.split(b"element vertex ")[1].split(b"\n")[0])
    assert len(body) == count * 22 and count > 0
    assert len((tmp_path / "out.csv").read_text().splitlines()) == expected["frames"] + 1
    page = (tmp_path / "out.html").read_text()
    assert "@@" not in page and "</script><script>alert" not in page
    assert "SIL OPEN FONT LICENSE" in page and "data:font/woff2" in page


def test_unrelated_or_newer_database_safely_refused(tmp_path):
    path = tmp_path / "other.rmap"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE keep(user_text)")
    db.execute("PRAGMA user_version=919")
    db.commit()
    db.close()
    before = path.read_bytes()
    with pytest.raises(ValueError):
        Mapper(path)
    assert path.read_bytes() == before


def test_storage_exhaustion_rolls_back(tmp_path):
    cfg = replace(DEMO_CONFIG, disk_mib=2, interval=1)
    path = tmp_path / "tiny.rmap"
    with Mapper(path, cfg) as m:
        for n in range(50):
            frame = station(0.12 * n, n * 0.1)
            try:
                m.process(frame)
            except BufferError:
                assert m.last == n and m.store.check()["frames"] == n
                break
        else:
            pytest.fail("expected a finite storage limit")
    with Store(path, readonly=True) as d:
        assert d.check()["frames"] == n


def test_corrupt_page_is_detected(mapped):
    with Store(mapped) as s:
        with s.write():
            s.db.execute("UPDATE appearance SET data=zeroblob(22) WHERE id=1 AND level=0")
        with pytest.raises(ValueError, match="corrupt"):
            s.check()


def test_process_death_during_write_recovers_and_retry_is_safe(tmp_path):
    path = tmp_path / "crash.rmap"
    with Mapper(path, DEMO_CONFIG) as mapper:
        mapper.process(station())
    code = """
import os,sys
from returnmap import Mapper
from returnmap.demo import station
with Mapper(sys.argv[1]) as m:
    assert m.process(station())["duplicate"]
    m.store.db.execute("PRAGMA cache_size=2")
    def abort(*args):
        os._exit(37)
    m.store.db.create_function("crash",0,abort)
    m.store.db.execute("CREATE TEMP TRIGGER simulate BEFORE INSERT ON events BEGIN SELECT crash(); END")
    m.process(station(.01,.1))
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    run = subprocess.run([sys.executable, "-c", code, str(path)], env=env, timeout=120, check=False)
    assert run.returncode == 37
    with Mapper(path) as m:
        assert m.store.check()["frames"] == 1
        assert m.process(station())["duplicate"]
        assert m.process(station(0.01, 0.1))["frame"] == 2
        assert m.process(station(0.01, 0.1))["duplicate"]
        assert m.store.check()["frames"] == 2
