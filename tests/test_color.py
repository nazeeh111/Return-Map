from dataclasses import replace

import numpy as np

from returnmap.appearance import _initial_color, build
from returnmap.demo import DEMO_CONFIG, station
from returnmap.vision import observe


def test_prefilter_preserves_geometry_quota_and_discontinuities():
    obs = observe(station(), DEMO_CONFIG)
    cfg = replace(DEMO_CONFIG, filter_color=True)
    base, alternative = build(obs, DEMO_CONFIG), build(obs, cfg)
    assert cfg.plan == DEMO_CONFIG.plan
    for a, b in zip(base, alternative):
        assert a.nbytes == b.nbytes
        assert np.any(a["rgb"] != b["rgb"])
        for name in a.dtype.names:
            if name != "rgb":
                np.testing.assert_array_equal(a[name], b[name])
    # A foreground edge or even one missing depth should leave the centre unchanged.
    obs.depth[10:13, 10:13] = 2
    obs.rgb[10:13, 10:13] = 0
    obs.rgb[11, 11] = 255
    index = np.array([11])
    assert (_initial_color(obs, index, index, True) < 255).all()
    for z in (0.0, 1.0, 3.0):
        obs.depth[10, 10] = z
        assert (_initial_color(obs, index, index, True) == 255).all()


def test_pressure_skips_prefilter():
    obs = observe(station(), DEMO_CONFIG)
    a = build(obs, DEMO_CONFIG, coarse_only=True)
    b = build(obs, replace(DEMO_CONFIG, filter_color=True), coarse_only=True)
    assert a[1].tobytes() == b[1].tobytes()
