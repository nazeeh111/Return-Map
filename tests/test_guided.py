"""The wider geometric search must preserve abstentions and queue bounds."""

from dataclasses import replace

import numpy as np
import pytest

from returnmap import Mapper, locate
from returnmap.appearance import build
from returnmap.demo import DEMO_CONFIG, station
from returnmap.mapper import _guided_status
from returnmap.vision import Estimate, choose_anchors, observe


@pytest.mark.parametrize("stereo", [False, True])
def test_guided_search_cannot_rescue_recessed_decoy(tmp_path, stereo):
    path = tmp_path / "station.rmap"
    cfg = replace(DEMO_CONFIG, policy="guided")
    assert cfg.plan == DEMO_CONFIG.plan
    with Mapper(path, cfg) as engine:
        engine.process(station(stereo=stereo))
    before = path.read_bytes()
    refusal = locate(path, station(0.018, wrong=True, stereo=stereo))
    assert refusal["status"] == "conflict" and refusal["pose"] is None
    assert refusal["guided_checks"] == 1
    accepted = locate(path, station(0.04, stereo=stereo))
    assert accepted["page"] == 1 and "guided_checks" not in accepted
    assert path.read_bytes() == before
    with Mapper(path) as engine:
        row = engine.process(station(0.018, 0.1, wrong=True, stereo=stereo), pressure=1)
        assert row["pose"] is None and "guided_checks" not in row


def test_confirmed_ambiguity_never_starts_second_pass(tmp_path):
    path = tmp_path / "ambiguous.rmap"
    cfg = replace(DEMO_CONFIG, policy="guided")
    with Mapper(path, cfg) as m:
        m.process(station())
        obs = observe(station(), cfg)
        world = np.eye(4)
        world[0, 3] = 18
        with m.store.write():
            m.store.new_page(2, world, obs, choose_anchors(obs, cfg), *build(obs, cfg), parent=1)
    reply = locate(path, station(0.014))
    assert reply["status"] == "ambiguous" and reply["pose"] is None
    assert "guided_checks" not in reply and "rival" in reply


def test_occlusion_does_not_excuse_missing_structure_or_stationary_change():
    obs = observe(station(), DEMO_CONFIG)
    moved = np.eye(4)
    moved[0, 3] = 0.26
    fit = Estimate(
        moved, 27, 30, 1.0, conflict=0.19, overlap=0.8, support=0.6, occluded=0.18, missing=0.01
    )
    assert _guided_status(fit, obs.camera) == "verified"
    for edit in (
        {"pose": np.eye(4)},
        {"support": 0.4},
        {"occluded": 0.01, "missing": 0.18},
        {"overlap": 0.22},
        {"occluded": 0.21, "conflict": 0.22},
    ):
        assert _guided_status(replace(fit, **edit), obs.camera) == "conflict"
