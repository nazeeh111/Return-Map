"""Publish complete, matched cohorts. Keep maps and recordings out of result summaries."""

from pathlib import Path

import pytest


@pytest.fixture
def study_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study

    return study


def test_reject_false_completion_and_rate_mismatch(study_module):
    expected = {"input_sha256": "hash", "frames": 100, "route": "tum"}
    row = {
        "route": "tum",
        "revision": "rev",
        "source_digest": "src",
        "identity": expected,
        "method": "orb2",
        "start": 0,
        "stride": 1,
        "limit": None,
        "hz": 10,
        "config": {"queue": 2, "latency_ms": 100},
        "vram_peak_bytes": None,
        "result": {"separate_feeder_peak_bytes": 32},
        "metrics": {
            "offered": 100,
            "tracked": 90,
            "dropped": 5,
            "processed": 95,
            "lost": 5,
            "max_gap_frames": 6,
            "completed": False,
            "end_tracked": True,
            "entire_route": True,
            "peak_waiting": 2,
            "peak_rss_bytes": 10,
            "latency_ms": {"n": 95},
            "over_deadline": 10,
        },
    }

    def verify():
        study_module.check_journey([row], expected, "rev", 10, {"orb2"})

    verify()
    row["metrics"]["completed"] = True
    with pytest.raises(ValueError, match="completion"):
        verify()
    row["hz"] = 0.2
    with pytest.raises(ValueError, match="schedule"):
        verify()


def test_refuse_unmatched_retained_costs(study_module):
    data = {"route": "tum", "anchors_per_page": 240, "delta": 1, "methods": {}}
    for policy in ("balanced", "distinct", "paging"):
        data["methods"][policy] = {"anchor_bytes": 1024, "appearance_bytes": 768, "withheld": 21}
    data["methods"]["distinct"]["anchor_bytes"] += 1
    with pytest.raises(ValueError, match="unequal retained"):
        study_module.check_group("ret-tum-dev2", data, {})


def test_no_private_raw_values_or_partial_release(study_module):
    for bad in [
        {"trace": []},
        {"payload": {"pose": None}},
        {"nested": {"points": "raw"}},
        {"number": float("nan")},
    ]:
        with pytest.raises(ValueError):
            study_module.public_fields(bad)
    with pytest.raises(ValueError, match="input inventory"):
        study_module.validate({"schema": study_module.SCHEMA, "inputs": {}, "groups": {}})
