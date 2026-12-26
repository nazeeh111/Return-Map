"""Interrupted exports must leave the final name free for a safe retry."""

import pytest

from returnmap import Mapper, Store, export
from returnmap.demo import DEMO_CONFIG, station
from returnmap.store import new_output


def test_no_visible_partial_file_or_replacement(tmp_path):
    dest = tmp_path / "map.html"
    with pytest.raises(OSError, match="short write"), new_output(dest) as temp:
        temp.write_bytes(b"unfinished")
        assert not dest.exists()
        raise OSError("short write")
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError), new_output(dest) as temp:
        temp.write_bytes(b"candidate")
        dest.write_bytes(b"another writer")
    assert list(tmp_path.iterdir()) == [dest]
    assert dest.read_bytes() == b"another writer"


@pytest.mark.parametrize("suffix", [".ply", ".csv", ".html"])
def test_mid_export_failure_can_be_retried(tmp_path, monkeypatch, suffix):
    path = tmp_path / "map.rmap"
    dest = tmp_path / ("copy" + suffix)
    with Mapper(path, DEMO_CONFIG) as m:
        m.process(station())
        m.process(station(0.03, 0.1))
    original = path.read_bytes()

    def fail(*args, **kwargs):
        assert not dest.exists()
        raise OSError("injected read error")

    with monkeypatch.context() as patch:
        patch.setattr(Store, "level" if suffix == ".ply" else "trajectory", fail)
        with pytest.raises(OSError, match="injected"):
            export(path, dest)
    assert not dest.exists() and not list(tmp_path.glob(".return-map-*"))
    export(path, dest)
    assert dest.stat().st_size > 0
    assert path.read_bytes() == original


def test_invalid_backup_never_appears_at_destination(tmp_path):
    path = tmp_path / "map.rmap"
    with Mapper(path, DEMO_CONFIG) as m:
        m.process(station())
        with m.store.write():
            m.store.db.execute("UPDATE appearance SET data=zeroblob(22) WHERE level=0")
    dest = path.with_name("copy.rmap")
    with pytest.raises(ValueError, match="corrupt geometry"):
        export(path, dest)
    assert not dest.exists() and not list(tmp_path.glob(".return-map-*"))


def test_recover_dirty_pages_on_a_copy_only(tmp_path, monkeypatch):
    from pathlib import Path

    from returnmap.demo import record

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_interruption import exercise
    from check_restart import digest, verify

    manifest = record(tmp_path / "pairs")
    out = tmp_path / "crash"
    result = exercise(manifest, out, committed=2)
    assert result["interrupted_frame"] == result["reopened_frames"] == 3
    assert result["durable_frames"] == 2
    assert result["database_changed"] and not result["read_only_succeeded"]
    assert result["rollback_byte_identical"] and result["retry_byte_identical"]
    assert result["next_retry_duplicate"]
    stopped = out / "stopped.rmap"
    journal = out / "stopped.rmap-journal"
    original = digest(stopped), digest(journal)
    with pytest.raises(FileExistsError):
        exercise(manifest, out, committed=2)
    with pytest.raises(RuntimeError, match="committed database"):
        verify(stopped, manifest, tmp_path / "bad", expected_digest=b"invalid")
    assert original == (digest(stopped), digest(journal))
