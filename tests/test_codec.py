"""Alternate payloads must never be opened as native maps or select a shared library."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from returnmap import Mapper, Store
from returnmap.appearance import build
from returnmap.demo import DEMO_CONFIG, station
from returnmap.model import MIB
from returnmap.store import APP_ID
from returnmap.vision import observe


class SimpleTestCodec:
    application_id = 0x52544553
    extra = 1024

    def reserve(self, cfg):
        return self.extra

    def encode(self, data):
        return data.tobytes()[::-1]

    def decode(self, blob, count):
        return blob[::-1]


def test_custom_format_checks_before_writing(tmp_path):
    codec = SimpleTestCodec()
    path = tmp_path / "alternate.db"
    codec.extra = 96 * MIB
    with pytest.raises(ValueError, match="budget"):
        Mapper(path, DEMO_CONFIG, codec=codec)
    assert not path.exists()
    codec.extra = 1024
    codec.application_id = APP_ID
    with pytest.raises(ValueError, match="identifier"):
        Store(path, DEMO_CONFIG, codec=codec)
    assert not path.exists()
    codec.application_id = SimpleTestCodec.application_id
    with Mapper(path, DEMO_CONFIG, codec=codec) as engine:
        assert engine.store.reservations["total"] == DEMO_CONFIG.plan["total"] + codec.extra
        engine.process(station())
        original = engine.cache[1][1]
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unrecognized"):
        Store(path)
    assert path.read_bytes() == before
    with Store(path, readonly=True, codec=codec) as store:
        assert store.check()["pages"] == 1
        np.testing.assert_array_equal(store.level(1), original)


def test_reference_spz_round_trip(tmp_path, request, monkeypatch):
    library = request.config.getoption("--spz-lib")
    if not library:
        pytest.skip("optional upstream SPZ comparison needs --spz-lib")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from spz_control import SpzControl

    codec = SpzControl(library)
    cfg = replace(DEMO_CONFIG, memory_mib=48)
    source = observe(station(), cfg)
    points, _ = build(source, cfg)
    points["conflicts"][::3] = 4
    points["observations"][1::5] = 32
    packed = codec.encode(points)
    assert len(packed) < points.nbytes
    with pytest.raises(ValueError, match="allocation"):
        codec.decode(packed, len(points) - 1)
    assert codec.decode(codec.encode(points[:0]), cfg.splats) == b""
    decoded = np.frombuffer(codec.decode(packed, cfg.splats), points.dtype)
    np.testing.assert_allclose(decoded["xyz"], points["xyz"], atol=0.00013)
    np.testing.assert_allclose(decoded["sigma"], points["sigma"], rtol=0.033)
    np.testing.assert_allclose(decoded["rgb"], points["rgb"], atol=1)
    for key in ("observations", "conflicts", "alpha"):
        np.testing.assert_array_equal(decoded[key], points[key])
    path = tmp_path / "codec.spzdb"
    with Mapper(path, cfg, codec=codec) as engine:
        engine.process(station())
    with Mapper(path, codec=codec) as engine:
        decoy = engine.process(station(0.018, 0.1, wrong=True))
        assert decoy["pose"] is None and decoy["reason"] == "conflict"
        good = engine.process(station(0.03, 0.2), evaluate=True)
        assert good["cold"] and good["page"] == 1 and good["fidelity"]["coverage"] > 0.65
        assert engine.store.check()["frames"] == 3
    assert codec.report()["writes"] >= 3 and codec.report()["reads"] >= 2


def test_codec_fidelity_uses_only_mutually_measured_valid_pixels(monkeypatch):
    from types import SimpleNamespace

    from returnmap import Render

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_payloads import paired

    obs = SimpleNamespace(rgb=np.zeros((2, 3, 3), np.uint8), depth=np.ones((2, 3), np.float32))
    obs.depth[0, 0] = 0
    primary = Render(
        np.full_like(obs.rgb, 10),
        obs.depth + 0.25,
        np.array([[True, True, True], [False, False, False]]),
        np.zeros_like(obs.depth),
    )
    candidate = Render(
        np.full_like(obs.rgb, 20),
        obs.depth + 0.5,
        np.array([[True, True, False], [True, True, False]]),
        np.zeros_like(obs.depth),
    )
    candidate.rgb[1, :] = 255
    primary.rgb[0, 2] = 255
    candidate.depth[0, 0] = 1000
    score = paired(obs, primary, candidate)
    assert (score["common"], score["visible"], score["coverage"]) == (1, 3, 0.6)
    assert score["psnr_db"] == pytest.approx(-20 * np.log10(2))
    assert score["depth_rmse_m"] == pytest.approx(0.25)
    candidate.measured[0, 1] = False
    missing = paired(obs, primary, candidate)
    assert missing["common"] == 0 and missing["visible"] == 2
    assert missing["psnr_db"] is None and missing["depth_rmse_m"] is None


def test_recorded_payload_comparison_has_paired_support(monkeypatch):
    import json

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from spz_control import SpzControl
    from study import public_fields

    docs = root / "docs"
    cases = json.loads((docs / "payloads.json").read_text())
    inputs = json.loads((docs / "inputs.json").read_text())
    public_fields(cases)
    assert set(cases) == {"lounge", "bedroom", "kitti", "kitti05"}
    for route, case in cases.items():
        assert case["revision"] == "0e8b6e2c29628e533877c34221161d8adc8da33d"
        assert case["route"] == route
        assert case["input_sha256"] == inputs[route]["input_sha256"]
        n = case["cold"]
        assert 0 < n == case["fine_coverage"]["n"] <= case["queries"]
        variants = case["variants"]
        assert set(variants) == {"compact", "coarse", "spz"}
        for arm in variants.values():
            assert 0 < arm["common_pixels"] <= min(case["fine_pixels"], arm["visible_pixels"])
            assert (
                arm["coverage"]["n"]
                == arm["delta_psnr_db"]["n"]
                == arm["delta_depth_rmse_m"]["n"]
                == n
            )
        assert variants["compact"]["payload_bytes"] * 22 == case["fine_bytes"] * 14
        codec = case["codec"]
        assert codec["pinned_source"] == SpzControl.upstream_revision
        assert codec["reads"] == codec["writes"] == n
        assert codec["input_bytes_written"] == case["fine_bytes"]
        assert codec["encoded_bytes_written"] == variants["spz"]["payload_bytes"]
