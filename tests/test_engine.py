from dataclasses import replace

import numpy as np
import pytest

from returnmap import Camera, Config, Mapper, Store, locate
from returnmap.appearance import build, fuse, render
from returnmap.demo import DEMO_CONFIG, demo, journey, station
from returnmap.geometry import inverse, transform
from returnmap.model import ANCHOR
from returnmap.vision import choose_anchors, match, observe


def test_real_eviction_rejects_decoy_and_recovers_after_restart(tmp_path):
    result = demo(tmp_path / "cold.rmap")
    assert result["passed"], result
    assert result["decoy"] == "conflict"
    assert result["return"]["fidelity"]["pixels"] > 0
    assert result["return"]["inliers"] >= DEMO_CONFIG.min_inliers
    assert result["return"]["cold"]
    assert result["restart"]["page"] == 1


def test_decoy_passes_sparse_fit_but_fails_depth_check(tmp_path):
    ref = observe(station(), DEMO_CONFIG)
    wrong = observe(station(0.018, wrong=True), DEMO_CONFIG)
    fit = match(choose_anchors(ref, DEMO_CONFIG), ref.camera, ref.probe, wrong, DEMO_CONFIG)
    assert fit and fit.inliers >= DEMO_CONFIG.min_inliers and fit.conflict > 0.15
    path = tmp_path / "one.rmap"
    with Mapper(path, DEMO_CONFIG) as mapper:
        mapper.process(station())
    original = path.read_bytes()
    decoy = locate(path, station(0.018, wrong=True))
    assert decoy["pose"] is None and decoy["page"] is None
    assert decoy["status"] == "conflict" and decoy["searched"] == 1
    assert decoy["evidence"]["page"] == 1 and decoy["evidence"]["conflict"] > 0.15
    assert decoy["evidence"]["inliers"] >= DEMO_CONFIG.min_inliers
    assert locate(path, station(0.02))["page"] == 1
    assert original == path.read_bytes()


def test_equal_cost_retention_is_real():
    ref = observe(station(), DEMO_CONFIG)
    a = choose_anchors(ref, DEMO_CONFIG)
    b = choose_anchors(ref, replace(DEMO_CONFIG, policy="distinct"), [a])
    assert len(ref.features) > len(a)
    assert a.nbytes == b.nbytes == ANCHOR.itemsize * DEMO_CONFIG.anchors
    assert not np.array_equal(a, b)


def test_rectified_stereo_has_metric_scale_and_tracks(tmp_path):
    stereo = station(stereo=True)
    obs = observe(stereo, DEMO_CONFIG)
    ref = station().depth
    good = (obs.depth > 0) & (ref > 0)
    assert good.mean() > 0.25
    assert np.median(abs(obs.depth[good] - ref[good])) < 0.35
    with Mapper(tmp_path / "stereo.rmap", DEMO_CONFIG) as mapper:
        mapper.process(stereo)
        result = mapper.process(station(0.09, 0.1, stereo=True))
        assert result["status"] == "tracked"
        assert abs(result["pose"][0][3] - 0.09) < 0.09


def test_manual_correction_no_geometry_reads_and_local_data_unchanged(mapped):
    with Mapper(mapped) as engine:
        store = engine.store
        end = store.scalar("SELECT max(id) FROM poses") - 1
        assert end >= 3
        store.annotate(2, [1.0, 0.1, 1.2], "Seen here")
        note = np.array(next(store.annotations())["world"])
        raw = list(store.db.execute("SELECT id,level,checksum FROM appearance ORDER BY id,level"))
        before = next(r for r in store.trajectory() if r["page"] == 2)
        p0, p1, p2 = store.pose(1), store.pose(end), store.pose(end + 1)
        target = p1.copy()
        target[:3, 3] += [0.3, -0.1, 0.06]
        trace = []
        store.db.set_trace_callback(trace.append)
        count = engine.correct(end, target, fixed=1)
        store.db.set_trace_callback(None)
        assert count == end
        assert not engine.cache
        assert all("appearance" not in s.lower() and "landmarks" not in s.lower() for s in trace)
        assert raw == list(
            store.db.execute("SELECT id,level,checksum FROM appearance ORDER BY id,level")
        )
        np.testing.assert_allclose(store.pose(1), p0)
        np.testing.assert_allclose(store.pose(end), target, atol=1e-7)
        np.testing.assert_allclose(store.pose(end + 1), target @ inverse(p1) @ p2, atol=1e-7)
        shift = np.array([0.3, -0.1, 0.06]) / (end - 1)
        np.testing.assert_allclose(next(store.annotations())["world"], note + shift)
        after = next(r for r in store.trajectory() if r["frame"] == before["frame"])
        np.testing.assert_allclose(
            np.array(after["pose"])[:3, 3], np.array(before["pose"])[:3, 3] + shift
        )
        with pytest.raises(ValueError):
            engine.correct(end, np.zeros((4, 4)), fixed=1)
        with pytest.raises(ValueError):
            engine.correct(end, target, fixed=end)
    with Store(mapped, readonly=True) as store:
        np.testing.assert_allclose(next(store.annotations())["world"], note + shift)


def test_mask_conflict_and_multi_resolution():
    obs = observe(station(), DEMO_CONFIG)
    fine, coarse = build(obs, DEMO_CONFIG)
    assert 0 < len(coarse) < len(fine) <= DEMO_CONFIG.splats
    result = render(obs.camera, np.eye(4), [(np.eye(4), fine)])
    assert not result.measured[:50, :20].any()
    assert result.measured.mean() > 0.65
    assert np.all(result.uncertainty[~result.measured] == 1)
    assert np.all(result.depth[~result.measured] == 0)
    corrupted = observe(station(wrong=True), DEMO_CONFIG)
    fused, bad = fuse(fine, corrupted, np.eye(4))
    assert bad > len(fine) * 0.15
    flag = fused["conflicts"] > 0
    np.testing.assert_array_equal(fine["xyz"][flag], fused["xyz"][flag])
    assert fused["observations"].max() == 2
    assert np.isfinite(fused["xyz"]).all()


def test_restart_exact_retry_and_new_segment(mapped):
    with Mapper(mapped) as m:
        n = m.last
        last = list(journey())[-1]
        assert m.process(last)["duplicate"]
        with pytest.raises(ValueError):
            m.process(replace(last, rgb=np.zeros_like(last.rgb)))
        assert m.last == n
        m.begin_segment()
        wrong = m.process(station(time=0, wrong=True))
        assert wrong["page"] is None and wrong["pose"] is None
        good = m.process(station(0.03, time=0.1))
        assert good["status"] == "relocalized" and good["cold"] and good["segment"] == 2


def test_pressure_and_invalid_inputs(tmp_path):
    with pytest.raises(ValueError):
        Config(memory_mib=1)
    with pytest.raises(ValueError):
        Camera(100, 100, -1, 12.0, 10.0, 10.0)
    with Mapper(tmp_path / "map.rmap", DEMO_CONFIG) as m:
        base = station()
        for bad in [
            replace(base, time=float("nan")),
            replace(base, depth=None),
            replace(base, depth=base.depth.astype(float)),
            replace(base, right=base.rgb),
        ]:
            with pytest.raises(ValueError):
                m.process(bad)
        assert m.store.last_event() is None
        first = m.process(base, pressure=1)
        assert first["pressure"] == 1 and len(m.store.level(1)) == 0
        assert 0 < len(m.store.level(1, 1)) <= DEMO_CONFIG.splats // 4
        next_ = m.process(station(0.1, 0.1), wait_ms=320, evaluate=True)
        assert next_["pressure"] == 2 and next_["fidelity"] is None
        assert next_["latency_ms"] >= 320
        invalid = replace(base, time=0.2, depth=np.full_like(base.depth, np.nan))
        assert m.process(invalid)["pose"] is None


def test_rigid_transform():
    world = np.eye(4)
    world[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    world[:3, 3] = [2.0, 1.0, 0.8]
    xyz = np.array([0.4, 0.5, 0.6])
    np.testing.assert_allclose(transform(inverse(world), transform(world, xyz)), xyz)


def test_fit_budget_preserves_anchor_and_working_quotas():
    full = Config()
    reduced = Config.fit(memory_mib=48)
    assert reduced.plan["total"] <= 48 * 1024 * 1024
    assert reduced.width < full.width and reduced.height < full.height
    assert (reduced.anchors, reduced.splats, reduced.queue) == (
        full.anchors,
        full.splats,
        full.queue,
    )
    with pytest.raises(ValueError, match="cannot fit"):
        Config.fit(memory_mib=8)


def test_compact_appearance_keeps_sample_count_and_valid_ply(tmp_path):
    from returnmap import export

    frame = station()
    cfg = replace(DEMO_CONFIG, policy="compact")
    obs = observe(frame, cfg)
    full, _ = build(obs, DEMO_CONFIG)
    compact, _ = build(obs, cfg)
    assert len(compact) == len(full) > 0
    assert compact.nbytes * 22 == full.nbytes * 14
    np.testing.assert_allclose(compact["xyz"], full["xyz"], atol=0.003)
    path = tmp_path / "compact.rmap"
    with Mapper(path, cfg) as mapper:
        mapper.process(frame)
        mapper.process(station(0.04, 0.1))
        mapper.process(station(0.08, 0.2))
    with Store(path, readonly=True) as store:
        assert store.level(1).dtype.itemsize == 14
        assert store.check()["pages"] == 1
    ply = tmp_path / "compact.ply"
    export(path, ply)
    payload = ply.read_bytes().split(b"end_header\n", 1)[1]
    assert len(payload) == len(full) * 22


def test_motion_continuity_cannot_override_a_depth_contradiction(tmp_path):
    with Mapper(tmp_path / "lookalike.rmap", DEMO_CONFIG) as engine:
        engine.process(station())
        row = engine.process(station(0.02, 0.1, wrong=True))
        assert row["pose"] is None and row["reason"] == "conflict"


def test_following_a_wall_is_not_a_loop_but_walking_back_is(tmp_path):
    with Mapper(tmp_path / "loop.rmap", DEMO_CONFIG) as m:
        outgoing = [m.process(station(i * 0.10, i * 0.1)) for i in range(31)]
        assert m.evictions >= 2 and all(r["status"] != "loop" for r in outgoing)
        returning = [m.process(station(3.0 - i * 0.10, 3.0 + i * 0.1)) for i in range(1, 31)]
        closures = [r for r in returning if r["status"] == "loop"]
        assert closures and all(r["correction"]["affected"] >= 1 for r in closures)
        assert any(r["cold"] for r in closures)
        assert m.store.check()["corrections"] == len(closures)


@pytest.mark.parametrize("decoy", [True, False])
def test_lookalike_in_the_same_catalog_is_geometry_checked(tmp_path, decoy):
    path = tmp_path / "twins.rmap"
    with Mapper(path, DEMO_CONFIG) as m:
        m.process(station())
        obs = observe(station(wrong=decoy), DEMO_CONFIG)
        world = np.eye(4)
        world[0, 3] = 15
        with m.store.write():
            m.store.new_page(
                2, world, obs, choose_anchors(obs, DEMO_CONFIG), *build(obs, DEMO_CONFIG), parent=1
            )
    result = locate(path, station(0.014))
    if decoy:
        assert result["status"] == "verified" and result["page"] == 1
    else:
        # If the visible evidence is genuinely indistinguishable, no page wins.
        assert result["status"] == "ambiguous" and result["pose"] is None
        assert result["searched"] == 2
        assert {result["evidence"]["page"], result["rival"]["page"]} == {1, 2}
