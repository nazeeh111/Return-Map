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
@pytest.mark.parametrize("anchors", [64, DEMO_CONFIG.anchors])
def test_guided_search_cannot_rescue_recessed_decoy(tmp_path, stereo, anchors):
    path = tmp_path / "station.rmap"
    cfg = replace(DEMO_CONFIG, policy="guided", anchors=anchors)
    assert cfg.plan == replace(DEMO_CONFIG, anchors=anchors).plan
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


def test_projection_uses_one_vote_per_feature_and_rejects_depth_mismatch():
    from returnmap.vision import _projected_fit

    cfg = replace(DEMO_CONFIG, anchors=64)
    obs = observe(station(), cfg)
    anchors = choose_anchors(obs, cfg)
    seed = Estimate(np.eye(4), 9, 11, 1.0)
    fit = _projected_fit(seed, anchors, obs, cfg.min_inliers)
    assert fit is not None and fit.projected and fit.inliers >= cfg.min_inliers
    # The observed feature can be used only once, even by identical landmarks.
    repeated = np.repeat(anchors[:1], cfg.anchors)
    assert _projected_fit(seed, repeated, obs, cfg.min_inliers) is None
    behind = anchors.copy()
    behind["xyz"] *= 2
    assert _projected_fit(seed, behind, obs, cfg.min_inliers) is None
