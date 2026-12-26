"""Damage a disposable map inside a transaction. Auditing must never commit a repair."""

import pytest

from returnmap import Mapper, Store
from returnmap.demo import DEMO_CONFIG, station


def test_check_detects_logical_damage_in_valid_sqlite_file(tmp_path):
    path = tmp_path / "receipt.rmap"
    with Mapper(path, DEMO_CONFIG) as engine:
        first = engine.process(station())
        engine.process(station(0.02, 0.1))
        db = engine.store
        db.annotate(first["page"], [0.1, 0.2, 2.0], "Point")
        pristine = db.check()
        assert pristine["frames"] == 2
        assert not db.db.in_transaction
        for sql, reason in [
            ("DELETE FROM signatures", "signature"),
            ("UPDATE signatures SET vector=zeroblob(1)", "signature"),
            ("UPDATE events SET digest=zeroblob(3) WHERE id=1", "receipt"),
            ("UPDATE events SET stamp=-5 WHERE id=2", "receipt"),
            ("UPDATE events SET local=zeroblob(128) WHERE id=2", "receipt"),
            ("UPDATE events SET report='{}' WHERE id=2", "receipt"),
            ("UPDATE events SET page=NULL WHERE id=2", "receipt"),
            ("DELETE FROM events WHERE id=1", "receipt"),
            ("UPDATE poses SET created=2", "receipt"),
            ("UPDATE annotations SET label=''", "annotation"),
        ]:
            db.db.execute("BEGIN")
            try:
                db.db.execute(sql)
                assert db.scalar("PRAGMA integrity_check") == "ok"
                with pytest.raises(ValueError, match=reason):
                    db.check()
                assert db.db.in_transaction
            finally:
                db.db.rollback()
            assert db.check() == pristine
    with Store(path, readonly=True) as fresh:
        assert fresh.check() == pristine
        assert not fresh.db.in_transaction


def test_summary_preserves_unknowns_and_never_reads_pages(tmp_path):
    import sqlite3
    from dataclasses import replace

    import numpy as np

    from returnmap.cli import parser, run

    path = tmp_path / "journey.rmap"
    with Mapper(path, DEMO_CONFIG) as m:
        initial = m.store.summary()
        assert initial["receipts"] == 0 and initial["mean_valid_input_fraction"] is None
        assert initial["mean_pose_uncertainty"] is None and initial["mean_render_coverage"] is None
        frame = station()
        blank = replace(frame, depth=np.zeros_like(frame.depth))
        assert m.process(blank, wait_ms=250)["status"] == "lost"
        assert m.store.summary()["mean_pose_uncertainty"] is None
        m.begin_segment()
        m.process(blank)
        m.process(replace(frame, time=0.1))
        m.process(replace(frame, time=0.2), evaluate=True)

    def deny_pages(op, table, *args):
        if op == sqlite3.SQLITE_READ and table in (
            "appearance",
            "poses",
            "signatures",
            "landmarks",
        ):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    before = path.read_bytes()
    with Store(path, readonly=True) as db:
        db.db.set_authorizer(deny_pages)
        summary = db.summary()
        assert not db.db.in_transaction
    assert summary["segments"] == 2 and summary["receipts"] == 4
    assert summary["posed"] == summary["status"]["lost"] == 2
    assert summary["longest_loss_frames"] == 1
    assert summary["pressure"]["tracking_first"] == 1
    assert summary["max_wait_ms"] == 250 and summary["renders"] == 1
    assert 0 < summary["mean_valid_input_fraction"] <= 0.5
    assert 0 < summary["mean_render_coverage"] <= 1
    assert run(parser().parse_args(["inspect", str(path), "--summary"]))["journey"] == summary
    assert before == path.read_bytes()
