"""Queries render only verified pages and never fuse into the old map."""

import json
from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest

from returnmap import Mapper, Store, locate, locate_and_render
from returnmap.cli import parser, run
from returnmap.demo import DEMO_CONFIG, station


def test_failed_queries_load_no_appearance(tmp_path, monkeypatch):
    path = tmp_path / "one.rmap"
    with Mapper(path, DEMO_CONFIG) as mapper:
        mapper.process(station())
    raw = path.read_bytes()
    calls = []
    read = Store.level

    def record(self, page, level=0):
        assert self.readonly and self.db.in_transaction
        calls.append((page, level))
        return read(self, page, level)

    monkeypatch.setattr(Store, "level", record)
    rejection, missing = locate_and_render(
        path, station(0.018, wrong=True), guided=True, refine=True
    )
    assert rejection["pose"] is None and missing is None and not calls
    plain = locate(path, station(0.04))
    assert plain["pose"] and not calls
    result, image = locate_and_render(path, station(0.04), refine=True)
    assert calls == [(1, 0)]
    assert result["page"] == 1 and result["page_level"] == 0
    assert image.measured.any() and result["fidelity"]["coverage"] > 0.65
    assert (image.depth[~image.measured] == 0).all()
    assert (image.uncertainty[~image.measured] == 1).all()
    assert path.read_bytes() == raw


@pytest.mark.parametrize("policy", ["prune", "sparse"])
def test_query_missing_fine_data(policy, tmp_path):
    path = tmp_path / "tiers.rmap"
    with Mapper(path, replace(DEMO_CONFIG, policy=policy)) as mapper:
        mapper.process(station())
        with mapper.store.write():
            mapper.store.set_level(1, 0, mapper.store.level(1)[:0])
    reply, image = locate_and_render(path, station(0.04))
    assert reply["page"] == 1
    if policy == "sparse":
        assert not image.measured.any() and reply["page_level"] is None
        assert reply["fidelity"]["psnr_db"] is None
    else:
        assert image.measured.any() and reply["page_level"] == 1


def test_cli_queries_a_slice_writes_only_on_success_and_preserves_files(tmp_path):
    path = tmp_path / "station.rmap"
    with Mapper(path, DEMO_CONFIG) as mapper:
        mapper.process(station())
    recording = tmp_path / "segment.jsonl"
    target = tmp_path / "query.png"
    with recording.open("x") as out:
        print(
            json.dumps(
                {"format": "return-map/1", "camera": asdict(station().camera), "depth_scale": 1000}
            ),
            file=out,
        )
        for i, frame in enumerate([station(), station(0.018, wrong=True), station(0.04)]):
            rgb, depth = f"image{i}.png", f"depth{i}.png"
            assert cv2.imwrite(str(tmp_path / rgb), frame.rgb[:, :, ::-1])
            assert cv2.imwrite(str(tmp_path / depth), np.rint(frame.depth * 1000).astype(np.uint16))
            print(json.dumps({"time": i, "rgb": rgb, "depth": depth}), file=out)

    def args(limit):
        return parser().parse_args(
            [
                "locate",
                str(path),
                str(recording),
                "--start",
                "1",
                "--limit",
                str(limit),
                "--render",
                str(target),
            ]
        )

    assert run(args(1))["status"] == "conflict" and not target.exists()
    reply = run(args(2))
    assert reply["input"] == 2 and reply["page"] == 1
    result = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
    assert result.shape == (240, 320, 4)
    assert np.count_nonzero(result[:, :, 3]) == reply["measured_pixels"]
    assert np.all(result[:40, :16, 3] == 0)
    raw = target.read_bytes()
    with pytest.raises(FileExistsError):
        run(args(2))
    assert raw == target.read_bytes()
