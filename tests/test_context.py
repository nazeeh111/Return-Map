"""A supplemental view may reveal additional surfaces only after a verified return."""

import json
from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest

from returnmap import Mapper, Store, appearance, locate_and_render
from returnmap.cli import parser, run
from returnmap.demo import DEMO_CONFIG, station
from returnmap.vision import observe


@pytest.fixture
def adjacent(tmp_path):
    path = tmp_path / "adjacent.rmap"
    with Mapper(path, replace(DEMO_CONFIG, interval=1)) as mapper:
        mapper.process(station())
        second = mapper.process(station(0.14, 0.1))
        assert second["created"] == 2
        with mapper.store.write():
            points = mapper.store.level(1)
            mapper.store.set_level(1, 0, points[points["xyz"][:, 0] < 0.4])
    return path


def test_context_is_bounded_and_leaves_primary_unchanged(adjacent, monkeypatch):
    data = adjacent.read_bytes()
    frame = station()
    result, base = locate_and_render(adjacent, frame)
    assert result["page"] == 1 and base.supplemental is None
    calls = []
    read = Store.level

    def remember(self, page, level=0):
        assert self.readonly and self.db.in_transaction
        calls.append(page)
        return read(self, page, level)

    monkeypatch.setattr(Store, "level", remember)
    reply, extra = locate_and_render(adjacent, frame, context=True)
    assert calls == [1, 2]
    assert result["pose"] == reply["pose"]
    assert result["fidelity"] == reply["primary_fidelity"]
    assert reply["context_pixels"] == extra.supplemental.sum() > 0
    assert (
        reply["supplemental_fidelity"]["pixels"] + result["fidelity"]["pixels"]
        == reply["fidelity"]["pixels"]
    )
    assert not (base.measured & extra.supplemental).any()
    np.testing.assert_array_equal(extra.measured, base.measured | extra.supplemental)
    for key in ("rgb", "depth", "uncertainty"):
        np.testing.assert_array_equal(
            getattr(base, key)[~extra.supplemental], getattr(extra, key)[~extra.supplemental]
        )
    assert (extra.uncertainty[extra.supplemental] >= 0.5).all()
    assert (extra.depth[extra.supplemental] > 0).all()
    assert (extra.depth[~extra.measured] == 0).all()
    calls.clear()
    rejection, empty = locate_and_render(adjacent, station(0.018, wrong=True), context=True)
    assert not calls and not rejection["pose"] and empty is None
    assert adjacent.read_bytes() == data


def test_no_mixed_revision_if_writer_commits_during_render(adjacent, monkeypatch):
    render = appearance.render_page

    def changed(*args, **kwargs):
        with Store(adjacent) as writer:
            writer.annotate(1, [0, 0, 2], "Committed between reads")
        return render(*args, **kwargs)

    monkeypatch.setattr(appearance, "render_page", changed)
    reply, image = locate_and_render(adjacent, station(), context=True)
    assert reply["context_interrupted"] and not reply["context"]
    assert not image.supplemental.any()
    assert reply["primary_fidelity"] == reply["fidelity"]


def test_unrelated_branch_does_not_supply_context(adjacent):
    with Store(adjacent) as db, db.write():
        db.db.execute("UPDATE poses SET parent=NULL WHERE id=2")
    reply, image = locate_and_render(adjacent, station(), context=True)
    assert reply["context_pixels"] == 0 and not reply["context"]
    assert not image.supplemental.any()


def test_depth_disagreement_leaves_every_unknown_pixel_blank():
    obs = observe(station(), DEMO_CONFIG)
    points, _ = appearance.build(obs, DEMO_CONFIG)
    pose = np.eye(4)
    base = appearance.render(obs.camera, pose, [(pose, points[points["xyz"][:, 0] < 0.4])])
    before = [x.tobytes() for x in (base.rgb, base.depth, base.measured, base.uncertainty)]
    points["xyz"] *= 2
    points["sigma"] *= 2
    info = appearance.extend(obs.camera, pose, base, pose, points)
    assert info["overlap"] > 0.9 and info["agreement"] < 0.7 and info["pixels"] == 0
    assert before == [x.tobytes() for x in (base.rgb, base.depth, base.measured, base.uncertainty)]


def test_extension_matches_full_reference_window_across_seams():
    obs = observe(station(), DEMO_CONFIG)
    points, _ = appearance.build(obs, DEMO_CONFIG)
    pose = np.eye(4)
    points["sigma"][::2] *= 3
    points["sigma"][::5] *= 0.4
    full = appearance.render(obs.camera, pose, [(pose, points)])
    base = appearance.render(obs.camera, pose, [(pose, points[points["xyz"][:, 0] < 0.4])])
    info = appearance.extend(obs.camera, pose, base, pose, points)
    added = base.supplemental
    assert info["pixels"] > 0
    for key in ("rgb", "depth"):
        np.testing.assert_array_equal(getattr(full, key)[added], getattr(base, key)[added])


def test_png_separates_supplemental_support_and_unknowns(adjacent, tmp_path):
    frame = station()
    assert cv2.imwrite(str(tmp_path / "color.png"), frame.rgb[:, :, ::-1])
    assert cv2.imwrite(str(tmp_path / "depth.png"), np.rint(frame.depth * 1000).astype(np.uint16))
    source = tmp_path / "input.jsonl"
    source.write_text(
        json.dumps({"format": "return-map/1", "camera": asdict(frame.camera), "depth_scale": 1000})
        + "\n"
        + json.dumps({"rgb": "color.png", "depth": "depth.png", "time": 0})
        + "\n"
    )
    out = tmp_path / "view.png"
    args = ["locate", str(adjacent), str(source), "--context"]
    with pytest.raises(ValueError, match="requires"):
        run(parser().parse_args(args))
    response = run(parser().parse_args(args + ["--render", str(out)]))
    alpha = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[:, :, 3]
    assert set(np.unique(alpha)) == {0, 160, 255}
    assert response["context_pixels"] == np.count_nonzero(alpha == 160) > 0


def test_query_evidence_rejects_changed_pixels_or_poses(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from context_study import check_pairs

    record = {
        "input": 1,
        "pose": [0.0],
        "page": 1,
        "checksum": "a",
        "primary": {"pixels": 7},
        "read_bytes": 14,
    }
    check_pairs({"single": [record], "context": [dict(record, read_bytes=28)]}, {1})
    for changed in (
        {"pose": [0.01]},
        {"page": 2},
        {"checksum": "b"},
        {"primary": {"pixels": 8}},
        {"read_bytes": 12},
    ):
        with pytest.raises(ValueError):
            check_pairs({"single": [record], "context": [{**record, **changed}]}, {1})


@pytest.mark.parametrize("stereo", [False, True])
def test_camera_strips_and_masked_error_match_full_precision(stereo):
    obs = observe(station(stereo=stereo), DEMO_CONFIG)
    points, _ = appearance.build(obs, DEMO_CONFIG)
    points["sigma"][::3] *= 2.5
    pose = np.eye(4)
    pose[0, 3] = 0.061
    full = appearance.render(obs.camera, pose, [(np.eye(4), points)])
    actual = appearance.render_page(obs.camera, pose, points)
    for key in ("rgb", "depth", "measured", "uncertainty"):
        np.testing.assert_array_equal(getattr(actual, key), getattr(full, key))
    valid = full.measured & (obs.depth > 0)
    mse = np.mean((full.rgb[valid].astype(float) - obs.rgb[valid]) ** 2)
    depth = np.sqrt(np.mean((full.depth[valid].astype(float) - obs.depth[valid]) ** 2))
    score = actual.compare(obs)
    assert score["pixels"] == int(valid.sum()) > 0
    assert score["psnr_db"] == pytest.approx(10 * np.log10(255**2 / mse), abs=1e-7)
    assert score["depth_rmse_m"] == pytest.approx(depth, rel=1e-6)


def test_masked_metrics_exclude_extreme_values_outside_support():
    obs = observe(station(), DEMO_CONFIG)
    mask = np.zeros_like(obs.depth, bool)
    mask[2:5, 2:5] = True
    image = appearance.Render(
        np.full_like(obs.rgb, 255), np.full_like(obs.depth, 1e5), mask, np.zeros_like(obs.depth)
    )
    obs.rgb[:] = 0
    obs.depth[:] = 3
    image.depth[mask] = 4
    score = image.compare(obs)
    assert score == {"coverage": 9 / mask.size, "pixels": 9, "psnr_db": 0.0, "depth_rmse_m": 1.0}
