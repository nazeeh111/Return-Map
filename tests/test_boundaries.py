from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from returnmap import Camera, Mapper, Store
from returnmap.appearance import build
from returnmap.demo import DEMO_CONFIG, station
from returnmap.model import peak_rss
from returnmap.recording import samples
from returnmap.replay import schedule
from returnmap.vision import choose_anchors, observe


def test_exactly_full_scheduler_reaches_pressure_without_drops(tmp_path):
    clock = [0.0]
    offers = schedule(range(3), 10, 2, clock=lambda: clock[0])
    assert next(offers).index == 0
    clock[0] = 0.21
    full = next(offers)
    assert full.backlog == 2 and full.dropped == 0 and not full.refused
    with Mapper(tmp_path / "load.rmap", DEMO_CONFIG) as m:
        assert m.process(station(), backlog=full.backlog)["pressure"] == 1


def test_public_render_cannot_exceed_reservation(tmp_path):
    with Mapper(tmp_path / "render.rmap", DEMO_CONFIG) as m:
        m.process(station())
        before = peak_rss()
        view = m.render(station().camera, np.eye(4))
        assert view.measured.any()
        assert m.cfg.plan["render"] >= view.depth.size * 128
        after = peak_rss()
        if before:
            assert after >= before
        too_large = Camera(1920, 1080, 1500, 1500, 959, 539)
        with pytest.raises(ValueError, match="render exceeds"):
            m.render(too_large, np.eye(4))


def test_sibling_branch_is_not_corrected_and_descendants_follow(tmp_path):
    cfg = DEMO_CONFIG
    obs = observe(station(), cfg)
    a = choose_anchors(obs, cfg)
    fine, coarse = build(obs, cfg)
    with Store(tmp_path / "tree.rmap", cfg) as store:
        with store.write():
            # Two branches off 1. Child 6 follows corrected 3, and 7 follows 2.
            for n, parent in enumerate([None, 1, 2, 1, 4, 3, 2], 1):
                store.new_page(n, np.eye(4), obs, a, fine, coarse, parent=parent)
        store.annotate(4, [0, 0, 1], "unrelated")
        assert store.common_ancestor(3, 5) == 1
        goal = np.eye(4)
        goal[0, 3] = 0.4
        with store.write():
            assert store.correct(3, goal, fixed=1) == 4
        np.testing.assert_allclose(
            [store.pose(i)[0, 3] for i in range(1, 8)], [0, 0.2, 0.4, 0, 0, 0.4, 0.2]
        )
        assert next(store.annotations())["world"] == [0, 0, 1]
        with pytest.raises(ValueError), store.write():
            store.correct(5, goal, fixed=2)


def test_distinct_rivals_follow_insertion_order_on_a_revisited_branch(tmp_path, monkeypatch):
    cfg = replace(DEMO_CONFIG, policy="distinct")
    m = Mapper(tmp_path / "rivals.rmap", cfg)
    with m, m.store.write():
        obs = observe(station(), cfg)
        points = build(obs, cfg)
        for i in range(1, 9):
            m.store.new_page(
                i, np.eye(4), obs, choose_anchors(obs, cfg), *points, parent=i - 1 or None
            )
        old = m.store.shortlist
        ids = []

        def capture(signature, limit, *, before):
            ids.append(before)
            return old(signature, limit, before=before)

        monkeypatch.setattr(m.store, "shortlist", capture)
        m.since_page = cfg.interval
        world = np.eye(4)
        world[0, 3] = 0.5
        next_obs = observe(station(0.5), cfg)
        result = m._mapping(next_obs, 9, 1, world, {"status": "tracked"}, OrderedDict(), 0, False)
        assert result[0] == 9 and m.store.parent(9) == 1 and ids == [7]
        rival_ids = old(next_obs.signature, 2, before=7)
        expected = choose_anchors(next_obs, cfg, (m.store.anchors(k)[0] for k in rival_ids))
        np.testing.assert_array_equal(m.store.anchors(9)[0], expected)


def test_karlsruhe_rejects_middle_gap(tmp_path):
    root = tmp_path / "drive"
    root.mkdir()
    (tmp_path / "drive_calib.txt").write_text(
        "P1_roi: 60 0 31 0 0 60 31 0 0 0 1 0\nP2_roi: 60 0 31 -6 0 60 31 0 0 0 1 0\n"
    )
    for i in (0, 2):
        for cam in (1, 2):
            assert cv2.imwrite(str(root / f"I{cam}_{i:06}.png"), np.zeros((64, 64), np.uint8))
    with pytest.raises(ValueError, match="gap"):
        list(samples(root))


def test_incomplete_or_mismatched_route_cannot_count(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score import full_route

    pin = {"route": "tum", "input_sha256": "known", "frames": 721}
    meta = {"identity": pin.copy(), "start": 0, "stride": 1}
    rows = [{"input": i} for i in range(721)]
    assert not full_route(meta, rows[:1], pin)
    assert full_route(meta, rows, pin)
    meta["identity"]["input_sha256"] = "different"
    with pytest.raises(ValueError, match="pinned"):
        full_route(meta, rows, pin)


def test_roundoff_does_not_accumulate_across_page_local_round_trips():
    from returnmap.geometry import inverse, rigid

    world = np.eye(4)
    world[0, 0] += 1e-12
    step = np.eye(4)
    step[:3, :3] = cv2.Rodrigues(np.array([0.004, 0.002, -0.001]))[0]
    step[:3, 3] = [0.1, 0.01, 0.4]
    for _ in range(128):
        base = rigid(world)
        local = np.eye(4)
        for _ in range(5):
            world = base @ local @ step
            local = rigid(inverse(base) @ world)
    np.testing.assert_allclose(world, np.linalg.matrix_power(step, 640), atol=1e-7)
    stretched = np.eye(4)
    stretched[0, 0] = 1.01
    with pytest.raises(ValueError):
        rigid(stretched)


def test_departure_requires_moving_away_then_returning(tmp_path):
    cfg = DEMO_CONFIG
    obs = observe(station(stereo=True), cfg)
    a = choose_anchors(obs, cfg)
    fine, coarse = build(obs, cfg)
    with Mapper(tmp_path / "exit.rmap", cfg) as mapper:
        with mapper.store.write():
            for i in range(1, 7):
                position = np.eye(4)
                position[0, 3] = (i - 1) * 0.9
                mapper.store.new_page(i, position, obs, a, fine, coarse, parent=i - 1 or None)
        # A sign repeats while the camera is still moving away from page one.
        prediction = np.eye(4)
        prediction[0, 3] = 4.9
        lookalike = np.eye(4)
        lookalike[0, 3] = -0.8
        assert not mapper._departed(6, 1, 1, prediction, lookalike, obs)
        prediction[0, 3] = 0.07
        assert mapper._departed(6, 1, 1, prediction, np.eye(4), obs)
