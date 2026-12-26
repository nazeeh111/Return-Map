"""One missing fine payload should not trigger a disk retry on every frame."""

from dataclasses import replace

import pytest

from returnmap import Mapper
from returnmap.demo import DEMO_CONFIG, station


def instrument(mapper, monkeypatch):
    calls = []
    read = mapper.store.level

    def record(page, level=0):
        calls.append((page, level))
        return read(page, level)

    monkeypatch.setattr(mapper.store, "level", record)
    return calls


@pytest.mark.parametrize("first_pressure", [0, 1])
def test_coarse_only_is_remembered_after_reopening(tmp_path, monkeypatch, first_pressure):
    path = tmp_path / "map.rmap"
    with Mapper(path, DEMO_CONFIG) as m:
        calls = instrument(m, monkeypatch)
        for i, p in enumerate([1, 0, 0, 1, 0]):
            r = m.process(station(0.005 * i, i * 0.1), pressure=p)
            assert r["pose"] and r["coarse_ids"] == [1]
        assert calls == []
        assert not len(m.store.level(1, 0)) and len(m.store.level(1, 1)) > 0
        m.store.check()
    with Mapper(path) as m:
        calls = instrument(m, monkeypatch)
        for i in range(5, 10):
            r = m.process(station(0.005 * i, i * 0.1), pressure=first_pressure if i == 5 else 0)
            assert r["pose"] and r["coarse_ids"] == [1]
        assert calls == [(1, first_pressure), (1, 1 - first_pressure)]
        assert m.store.check()["frames"] == 10


def test_temporary_demotion_does_not_hide_available_fine_payload(tmp_path, monkeypatch):
    with Mapper(tmp_path / "fine.rmap", DEMO_CONFIG) as m:
        calls = instrument(m, monkeypatch)
        m.process(station())
        reduced = m.process(station(0.01, 0.1), pressure=1)
        restored = m.process(station(0.02, 0.2))
        assert calls == [(1, 1), (1, 0)]
        assert reduced["coarse_ids"] == [1] and restored["coarse_ids"] == []
        assert restored["appearance_bytes"] > reduced["appearance_bytes"]


def test_eviction_discards_negative_cache_and_rollbacks_keep_it(tmp_path, monkeypatch):
    with Mapper(tmp_path / "one.rmap", replace(DEMO_CONFIG, pages=1, interval=1)) as m:
        m.process(station(), pressure=1)
        calls = instrument(m, monkeypatch)
        with monkeypatch.context() as mp:

            def fail(*args, **kwargs):
                raise OSError("interrupted")

            mp.setattr(m.store, "new_page", fail)
            with pytest.raises(OSError, match="interrupted"):
                m.process(station(0.15, 0.1))
        receipt = m.process(station(0.01, 0.1))
        assert receipt["page"] == 1 and not calls
        receipt = m.process(station(0.16, 0.2))
        assert receipt["evicted"] == 1
        m.begin_segment()
        receipt = m.process(station())
        assert receipt["page"] == 1 and receipt["cold"]
        assert calls == [(1, 0), (1, 1)]
        assert m.store.check()["frames"] == 4
