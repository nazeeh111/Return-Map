"""A local refinement may adjust a verified camera. It cannot admit a rejected place."""

from dataclasses import replace

import numpy as np
import pytest

from returnmap import Mapper, Store, locate, registration
from returnmap.appearance import build
from returnmap.demo import DEMO_CONFIG, station
from returnmap.geometry import angle, inverse
from returnmap.vision import observe


def test_alignment_is_local_and_has_no_unmeasured_fallback():
    cfg = replace(DEMO_CONFIG, policy="refined")
    assert cfg.plan == DEMO_CONFIG.plan
    obs = observe(station(), cfg)
    points = build(obs, cfg)[0]
    seed = np.eye(4)
    seed[0, 3] = 0.025
    changed = registration.align(obs, seed, points, cfg)
    delta = inverse(seed) @ changed
    assert angle(delta) <= 0.045 and np.linalg.norm(delta[:3, 3]) <= 0.065
    assert np.linalg.norm(changed[:3, 3]) < 0.01
    assert registration.align(obs, seed, points[:80], cfg) is seed
    points["conflicts"] = 255
    assert registration.align(obs, seed, points, cfg) is seed


@pytest.mark.parametrize("pressure", [0, 1, 2])
def test_alignment_only_after_verification_and_without_pressure(tmp_path, monkeypatch, pressure):
    path = tmp_path / "refinement.rmap"
    cfg = replace(DEMO_CONFIG, policy="refined")
    with Mapper(path, cfg) as m:
        m.process(station())
    calls = []
    real = registration.align

    def count(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(registration, "align", count)
    with Mapper(path) as m:
        wrong = m.process(station(0.018, 0.1, wrong=True))
        assert wrong["reason"] == "conflict" and wrong["pose"] is None and not calls
        good = m.process(station(0.035, 0.2), pressure=pressure, evaluate=True)
        assert good["cold"] and good["status"] == "relocalized" and good["page"] == 1
        assert np.linalg.norm(np.array(good["pose"])[:3, 3] - [0.035, 0, 0]) < 0.06
        assert bool(calls) == ("alignment" in good) == (pressure == 0)
    with Store(path, readonly=True) as store:
        np.testing.assert_allclose(list(store.trajectory())[-1]["pose"], good["pose"], atol=1e-8)


def test_conflicting_refinement_is_discarded_without_writes(tmp_path, monkeypatch):
    path = tmp_path / "recheck.rmap"
    with Mapper(path, DEMO_CONFIG) as engine:
        engine.process(station())
    before = path.read_bytes()
    query = station(0.04)
    plain = locate(path, query)
    bad = np.eye(4)
    bad[2, 3] = 1
    monkeypatch.setattr(registration, "align", lambda *args: bad)
    checked = locate(path, query, refine=True)
    assert checked["pose"] == plain["pose"]
    assert checked["alignment"] == {"applied": False, "reason": "probe_conflict"}
    assert path.read_bytes() == before
