"""Sparse stereo changes may refine motion, never synthesize dense support."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from returnmap import Mapper, Store, locate
from returnmap.demo import DEMO_CONFIG, station
from returnmap.vision import _robust_stereo, _stereo_landmarks, observe


def test_sparse_only_and_reopen(tmp_path):
    cfg = replace(DEMO_CONFIG, stereo_flow=True)
    assert cfg.plan == DEMO_CONFIG.plan
    with pytest.raises(ValueError, match="stereo_flow"):
        replace(cfg, stereo_flow=1)
    for stereo in [False, True]:
        frame = station(stereo=stereo)
        a, b = observe(frame, DEMO_CONFIG), observe(frame, cfg)
        for key in ("depth", "grey", "rgb", "probe", "uv", "signature"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        np.testing.assert_array_equal(a.features["desc"], b.features["desc"])
        assert a.nbytes == b.nbytes
        assert bool(np.any(a.features["xyz"] != b.features["xyz"])) is stereo
    path = tmp_path / "stereo.rmap"
    with Mapper(path, cfg) as engine:
        engine.process(station(stereo=True))
        assert engine.process(station(0.02, 0.1, stereo=True))["pose"] is not None
    with Store(path, readonly=True) as db:
        assert db.cfg == cfg
    assert locate(path, station(0.018, wrong=True, stereo=True))["pose"] is None
    assert locate(path, station(0.035, stereo=True))["page"] == 1


def test_inconsistent_right_patch_keeps_the_original_disparity(monkeypatch):
    camera = station(stereo=True).camera
    z = np.full(5, camera.fx * camera.baseline / 5, np.float32)
    uv = np.full((5, 2), 100.0, np.float32)

    def disagree(left, right, pixels, target, **kw):
        target[:, 0] -= 0.25
        target[0, 0] += 2
        target[1, 1] += 0.7
        ok = np.ones((5, 1), np.uint8)
        ok[2] = 0
        error = np.zeros((5, 1), np.float32)
        error[3] = 25
        return target, ok, error

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", disagree)
    answer = _stereo_landmarks(None, None, uv, z, camera)
    np.testing.assert_array_equal(answer[:4], z[:4])
    assert answer[4] == pytest.approx(camera.fx * camera.baseline / 5.25)


def test_reweighting_downweights_a_displaced_cluster():
    camera = station(stereo=True).camera
    rng = np.random.default_rng(6)
    xyz = rng.uniform([-1, -1, 3], [1, 1, 12], (180, 3))
    zero = np.zeros((3, 1))
    pixels = cv2.projectPoints(xyz, zero, zero, camera.K, None)[0].reshape(-1, 2)
    pixels[:40] += np.array([1.9, 0.8])
    r, t = cv2.solvePnPRefineLM(xyz, pixels, camera.K, None, zero.copy(), zero.copy())
    nr, nt = _robust_stereo(xyz, pixels, camera, r, t)

    def residual(rot, shift):
        p = cv2.projectPoints(xyz, rot, shift, camera.K, None)[0].reshape(-1, 2)
        return np.median(np.linalg.norm(p - pixels, axis=1))

    assert residual(nr, nt) < residual(r, t)
