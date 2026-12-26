"""A motion-only warning can never initialize a segment or rewrite geometry."""

from dataclasses import replace

import numpy as np
import pytest

from returnmap import Mapper
from returnmap.demo import DEMO_CONFIG, station
from returnmap.vision import Estimate


def test_distant_flow_is_optional_and_cannot_bypass_a_depth_contradiction(tmp_path):
    cfg = replace(DEMO_CONFIG, background_flow=True)
    assert cfg.plan == DEMO_CONFIG.plan
    with Mapper(tmp_path / "map.rmap", cfg) as engine:
        engine.process(station())
        wrong = engine.process(station(0.02, 0.1, wrong=True))
        assert wrong["pose"] is None and not wrong.get("depth_warning")
        engine.begin_segment()
        wrong = engine.process(station(0.02, 0, wrong=True))
        assert wrong["pose"] is None and not wrong.get("depth_warning")
    with pytest.raises(ValueError):
        replace(cfg, background_flow=1)


@pytest.mark.parametrize(
    "delay,background,expect", [(0.1, True, True), (0.5, True, False), (0.1, False, False)]
)
def test_only_recent_background_motion_can_be_flagged(
    tmp_path, monkeypatch, delay, background, expect
):
    import returnmap.mapper as module

    cfg = replace(DEMO_CONFIG, background_flow=True, interval=1)
    with Mapper(tmp_path / "map.rmap", cfg) as m:
        m.process(station())
        m.process(station(0.01, 0.1))
        before = m.store.level(m.page).tobytes()
        estimate = Estimate(
            np.eye(4),
            126,
            155,
            0.7,
            conflict=0.18,
            overlap=0.83,
            support=0.69,
            occluded=0.09,
            missing=0.09,
            background=background,
        )
        estimate.pose[0, 3] = 0.14
        monkeypatch.setattr(module, "track", lambda *_: estimate)
        monkeypatch.setattr(module, "compare", lambda *_: None)
        monkeypatch.setattr(module, "match", lambda *args, **kwargs: None)
        row = m.process(station(0.15, 0.1 + delay))
        assert bool(row.get("depth_warning")) is expect
        assert row["created"] is None and row["candidate"] is None and row["correction"] is None
        assert m.store.level(1).tobytes() == before
        if expect:
            assert row["pose"] and row["uncertainty"] >= 0.5 and row["reason"] == "partial_depth"
        else:
            assert row["pose"] is None
        assert m.store.summary()["motion_warnings"] == int(expect)
