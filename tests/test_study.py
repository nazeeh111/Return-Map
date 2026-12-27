"""Publish complete, matched cohorts. Keep maps and recordings out of result summaries."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest

from returnmap import Config


@pytest.fixture
def study_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study

    return study


def test_reject_false_completion_and_rate_mismatch(study_module):
    expected = {"input_sha256": "hash", "frames": 100, "route": "tum"}
    revision = study_module.MAIN
    config = asdict(Config(policy="sparse"))
    del config["stereo_flow"]
    del config["background_flow"]
    del config["filter_color"]  # The original engine has no color filter.
    row = {
        "route": "tum",
        "revision": revision,
        "source_digest": study_module.SOURCE_DIGEST[revision],
        "identity": {"input_sha256": "hash", "route": "tum", "reference_sha256": None},
        "method": "orb2",
        "start": 0,
        "stride": 1,
        "limit": None,
        "hz": 10,
        "config": config,
        "render_every": 0,
        "vram_peak_bytes": None,
        "duration_s": 12,
        "result": {"separate_feeder_peak_bytes": 32, "startup_s": 1.5, "peak_rss_bytes": 10},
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
        study_module.check_journey([row], expected, revision, 10, {"orb2"})

    verify()
    for duration in (11, float("inf"), float("nan")):
        row["duration_s"] = duration
        with pytest.raises(ValueError, match="duration"):
            verify()
    row["duration_s"] = 12
    row["result"]["peak_rss_bytes"] = 11
    with pytest.raises(ValueError, match="memory"):
        verify()
    row["result"]["peak_rss_bytes"] = 10
    row["config"]["policy"] = "guided"
    with pytest.raises(ValueError, match="configuration"):
        verify()
    row["config"]["policy"] = "sparse"
    row["metrics"]["completed"] = True
    with pytest.raises(ValueError, match="completion"):
        verify()
    row["hz"] = 0.2
    with pytest.raises(ValueError, match="schedule"):
        verify()


@pytest.fixture
def development(study_module):
    revision = study_module.MAIN
    return {
        "route": "tum",
        "revision": revision,
        "source_digest": study_module.SOURCE_DIGEST[revision],
        "identity": {"route": "tum", "input_sha256": "hash", "reference_sha256": "ref"},
        "anchors_per_page": 240,
        "delta": 1,
        "prefix_frames": 360,
        "methods": {},
    }


def test_refuse_unmatched_retained_costs(study_module, development):
    for policy in ("balanced", "distinct", "paging"):
        development["methods"][policy] = {
            "anchor_bytes": 1024,
            "appearance_bytes": 768,
            "withheld": 21,
        }
    development["methods"]["distinct"]["anchor_bytes"] += 1
    with pytest.raises(ValueError, match="unequal retained"):
        study_module.check_group("ret-tum-dev2", development, development["identity"])


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("guided", True, "guided"),
        ("prefix_frames", 358, "prefix"),
        ("identity", {"route": "tum"}, "wrong input"),
        ("source_digest", "foreign", "source"),
        ("revision", None, "revision"),
    ],
)
def test_reject_development_substitution(study_module, development, key, value, match):
    expected = development["identity"]
    development[key] = value
    with pytest.raises(ValueError, match=match):
        study_module.check_group("ret-tum-dev2", development, expected)


def test_recovery_schedule_and_conditional_credit(study_module):
    row = {
        "cold_recoveries_on_opportunities": 2,
        "refusals_on_opportunities": 0,
        "later_verified": 8,
        "correct_pose": 8,
        "wrong_pose": 0,
        "unscored": 0,
        "correct_cold": 3,
        "diagnosed_recovered": 0,
        "second_pass": 0,
        "distant_queries": 30,
        "distant_verified": 0,
        "hard_distant_queries": 20,
        "hard_distant_verified": 0,
        "retrieval_ms": {"n": 300},
        "coverage": {"n": 3, "mean": 0.75},
        "coverage_per_query": 0.0075,
    }
    data = {
        "order": ["balanced", "guided"],
        "opportunities": 7,
        "diagnosed_views": 3,
        "later_queries": 300,
        "offset": 0,
        "step": 5,
        "methods": {"balanced": row, "guided": deepcopy(row)},
    }
    study_module.check_recovery(data, "lounge", 3000)
    for owner, key, value in (
        (data, "offset", 1),
        (data, "step", 10),
        (data, "later_queries", 301),
        (row, "cold_recoveries_on_opportunities", 7),
        (row, "diagnosed_recovered", 3),
        (row, "coverage_per_query", 0.75),
        (row, "second_pass", 1),
    ):
        old = owner[key]
        owner[key] = value
        with pytest.raises(ValueError):
            study_module.check_recovery(data, "lounge", 3000)
        owner[key] = old


def test_drained_live_worker_must_have_receipts(study_module):
    queue = {
        "accepted": 60,
        "dropped": 4,
        "closed": True,
        "waiting": 0,
        "active_bytes": 0,
        "queued_bytes": 0,
        "peak_waiting": 2,
        "peak_queued_bytes": 8,
    }
    data = {
        "queue": queue,
        "offered": 64,
        "pressure": {"0": 60},
        "config": {"queue": 2, "memory_mib": 48},
        "reservations": {"total": 48 * 2**20, "queue": 8},
        "decode_ms": {"n": 64},
        "callback_ms": {"n": 60},
        "worker_ms": {"n": 60},
        "wait_ms": {"n": 60},
    }
    study_module.check_live(data)
    for counter in ("failed", "cancelled", "queued_bytes", "active_bytes", "completed"):
        with pytest.raises(ValueError):
            study_module.check_live(dict(data, queue={**queue, counter: 1}))
    data["callback_ms"]["n"] = 59
    with pytest.raises(ValueError, match="incomplete worker receipts"):
        study_module.check_live(data)


def test_published_report_matches_the_plan(study_module):
    path = study_module.ROOT / "docs" / "results.json"
    if not path.is_file():
        pytest.skip("full benchmark is not bundled in this development revision")
    bundle = json.loads(path.read_text())
    from release import check_study

    check_study(bundle)
    payloads = json.loads((path.parent / "payloads.json").read_text())
    for route, case in payloads.items():
        context = bundle["groups"]["context-" + route]["data"]
        assert case["shared_map_sha256"] == context["shared_map_sha256"]
        assert case["cold"] == context["held"]["correct_cold"]
        assert case["queries"] == context["held"]["queries"]
        assert case["fine_coverage"]["mean"] == pytest.approx(
            context["held"]["original"]["coverage"]["mean"], abs=1e-10
        )
    comparison = bundle["groups"]["kitti-final"]
    shared = comparison.pop("common_poses")
    with pytest.raises(ValueError, match="missing shared frames"):
        check_study(bundle)
    comparison["common_poses"] = shared
    render = deepcopy(bundle["groups"]["render-lounge"]["data"])
    render["methods"]["banded"][1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="different rendered"):
        study_module.check_renderer(render)
    context = deepcopy(bundle["groups"]["context-lounge"]["data"])
    context["held"]["coverage_per_query"]["combined"] += 0.1
    with pytest.raises(ValueError, match="failure credit"):
        study_module.check_context(context, "lounge", 3000)
    context["shared_map_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from 64-anchor"):
        study_module.match_context(context, bundle["groups"]["limited-lounge"]["data"])
    restart = bundle["groups"]["restart-kitti"]["data"]
    for values in (
        {"read_only_succeeded": True},
        {"database_changed": False},
        {"reopened_frames": 19},
        {"rollback_byte_identical": False},
    ):
        with pytest.raises(ValueError, match="recovery evidence"):
            study_module.check_restart(dict(restart, **values))
    walk = deepcopy(bundle["groups"]["limited-walk-repair"]["data"])
    walk["methods"]["guided"]["novel"] = 1
    with pytest.raises(ValueError, match="distance needs a complete reference"):
        study_module.check_limited(walk, "walk", bundle["inputs"]["walk"]["frames"])
    group = bundle["groups"]["limited-lounge"]["data"]
    group["methods"]["balanced"]["projected_verified"] = 1
    with pytest.raises(ValueError, match="unexpected projected"):
        study_module.validate(bundle)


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


def test_failed_prefix_is_never_credited_as_queries(study_module):
    expected = {"route": "walk", "frames": 866, "input_sha256": "hash"}
    failed = {
        "route": "walk",
        "identity": {"route": "walk", "input_sha256": "hash"},
        "status": "no_eviction",
        "prefix_frames": 432,
        "anchors_per_page": 64,
        "capacity": 3,
        "receipts": 216,
        "pages": 2,
        "tracked": 18,
        "lost": 198,
        "longest_loss": 198,
        "evictions": 0,
        "queries": 0,
    }
    study_module.check_group("limited-walk", failed, expected)
    for values in (
        {"queries": 1},
        {"evictions": 1},
        {"methods": {}},
        {"tracked": 216},
        {"pages": 4},
    ):
        with pytest.raises(ValueError):
            study_module.check_group("limited-walk", dict(failed, **values), expected)


def test_background_motion_runs_keep_the_initial_failure_and_their_own_config(study_module):
    plan = study_module.inventory()
    assert plan["limited-walk"][0] == "no_eviction"
    assert plan["limited-walk-repair"][:3] == ("limited", "walk", study_module.MOTION_SCORE)
    assert plan["walk-paced"][3:] == (0.2, {"balanced", "background"})
    for method in ("background", "balanced"):
        config = asdict(Config(background_flow=method == "background"))
        del config["stereo_flow"]
        study_module.check_config(config, method, study_module.MOTION)
        with pytest.raises(ValueError, match="configuration"):
            study_module.check_config(
                config, "balanced" if method == "background" else "background", study_module.MOTION
            )


def test_recovered_motion_prefix_requires_supported_evictions(study_module):
    summary = {
        "segments": 1,
        "receipts": 216,
        "posed": 216,
        "motion_warnings": 15,
        "evictions": 19,
        "peak_resident_pages": 3,
        "status": {"origin": 1, "tracked": 215, "loop": 0, "relocalized": 0, "lost": 0},
    }
    data = {"background_flow": True, "cold_pages": 19, "prefix_summary": summary}
    study_module.check_motion_prefix(data)
    for values in (
        {"motion_warnings": 217},
        {"posed": 215},
        {"evictions": 0},
        {"receipts": 215},
        {"segments": 2},
    ):
        with pytest.raises(ValueError, match="prefix"):
            study_module.check_motion_prefix(dict(data, prefix_summary={**summary, **values}))
    with pytest.raises(ValueError, match="prefix"):
        study_module.check_motion_prefix(dict(data, cold_pages=0))


def test_common_pose_counts_are_intersections(study_module):
    runs = [
        {"method": "balanced", "metrics": {"offered": 10, "scored_poses": 8, "online_ate_m": 0.4}},
        {"method": "orb2", "metrics": {"offered": 10, "scored_poses": 9, "online_ate_m": 0.6}},
    ]
    item = {"shared": 8, "balanced_ate_m": 0.4, "method_ate_m": 0.5}
    study_module.check_shared(runs, {"orb2": item})
    for changes in ({"shared": 6}, {"shared": 9}, {"balanced_ate_m": 0.3}):
        with pytest.raises(ValueError):
            study_module.check_shared(runs, {"orb2": dict(item, **changes)})


def test_query_resources_need_comparable_pixels_order_and_inputs(study_module):
    row = {
        "n": 12,
        "accepted": 11,
        "peak_rss_bytes": 1234,
        "cpu_p50_ms": 3,
        "wall_p50_ms": 4,
        "sha256": "f" * 64,
    }
    expected = {
        "route": "lounge",
        "reference_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "frames": 3000,
    }
    data = {
        "route": "lounge",
        "revisions": {"before": study_module.CONTEXT, "after": study_module.QUERY},
        "identity": {"route": "lounge", "reference_sha256": None, "input_sha256": "b" * 64},
        "shared_map_sha256": "0" * 64,
        "methods": {
            mode: {arm: [row.copy() for _ in range(3)] for arm in ("before", "after")}
            for mode in ("single", "context")
        },
    }
    study_module.check_query_memory(data, expected)
    for changes in ({"n": 11}, {"sha256": "1" * 64}, {"accepted": 1}, {"peak_rss_bytes": 0}):
        broken = deepcopy(data)
        broken["methods"]["context"]["after"][1].update(changes)
        with pytest.raises(ValueError):
            study_module.check_query_memory(broken, expected)


def test_checkpoint_merge_preserves_evidence_and_rechecks_cross_batch_links(study_module):
    path = study_module.ROOT / "docs" / "trials.json"
    data = json.loads(path.read_text())
    selected = "context-lounge"
    item = data["groups"].pop(selected)
    supplement = {**data, "groups": {selected: item}}
    with pytest.raises(ValueError, match="refusing to replace"):
        study_module.merge(supplement, supplement, partial=True)
    with pytest.raises(ValueError, match="missing runs"):
        study_module.merge(
            {**data, "groups": {"limited-lounge": data["groups"]["limited-lounge"]}}, supplement
        )
    result = study_module.merge(supplement, data, partial=True)
    assert selected not in data["groups"]
    assert list(supplement["groups"]) == [selected]
    assert list(result["groups"]) == [k for k in study_module.inventory() if k in result["groups"]]
    assert result == json.loads(path.read_text())
    item["data"]["shared_map_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from 64-anchor"):
        study_module.merge(data, supplement, partial=True)


def test_interruptions_are_separate_and_immutable(study_module):
    from endurance import attach

    folder = study_module.ROOT / "docs"
    checkpoint = json.loads((folder / "trials.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    observations = result["interruptions"]
    assert attach(checkpoint, observations) == result
    assert result["groups"] == checkpoint["groups"]
    with pytest.raises(ValueError, match="missing runs"):
        study_module.validate(checkpoint)
    with pytest.raises(ValueError, match="unexpected study fields"):
        study_module.validate(dict(result, schema=study_module.SCHEMA))
    with pytest.raises(ValueError, match="missing interruption"):
        attach(checkpoint, {"bedroom-long": observations["bedroom-long"]})
    with pytest.raises(ValueError, match="interrupted inventory"):
        attach({**checkpoint, "groups": dict(list(checkpoint["groups"].items())[1:])}, observations)
    for name, item in observations.items():
        assert item["matched_offers"] == 8009 < item["planned_offers"]
        for run in item["data"]:
            assert not (
                {"completed", "entire_route", "map_bytes", "peak_rss_bytes"} & run["metrics"].keys()
            )
        for field, value in (("completed", True), ("offered", 21931), ("corrected_ate_m", 0.0)):
            changed = deepcopy(observations)
            changed[name]["data"][0]["metrics"][field] = value
            with pytest.raises(ValueError):
                study_module.check_interruptions(changed, checkpoint["inputs"]["bedroom"])


def test_interruptions_reject_mixed_times_and_torn_or_duplicate_rows(study_module, tmp_path):
    from endurance import load_rows

    path = tmp_path / "trace.jsonl"
    dropped = {"input": 1, "backlog": 2, "status": "dropped"}
    first = {
        "input": 0,
        "backlog": 1,
        "status": "lost",
        "time": 0.0,
        "pose": None,
        "wait_ms": 0,
        "latency_ms": 2.4,
        "peak_rss_bytes": 8192,
    }

    def save(*rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    save(dropped, first)
    assert load_rows(path, 3) == [first, dropped]
    with pytest.raises(ValueError, match="interrupted trace"):
        load_rows(path, 2)
    for edits in (
        {"input": 1},
        {"input": -1},
        {"backlog": 3},
        {"time": 2.0},
        {"wait_ms": -1},
        {"pose": []},
        {"status": "tracked"},
    ):
        save(dropped, {**first, **edits})
        with pytest.raises(ValueError):
            load_rows(path, 3)
    save(first, dropped)
    with path.open("a") as f:
        f.write("{")
    with pytest.raises(ValueError):
        load_rows(path, 4)
