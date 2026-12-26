"""Guard the post-run scorer against scale fitting, warm credit and silent omissions."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import retention
    import score

    return score, retention


def test_ate_removes_rigid_alignment_only(scoring):
    score, _ = scoring
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert score.align_rmse(p, p @ rot + [2.0, 4.0, 3.0]) < 1e-7
    assert score.align_rmse(p, 2 * p) > 0.5
    assert score.align_rmse(p[:2], p[:2]) is None
    assert score.stats([]) is None


def test_correct_recovery_requires_a_cold_page_and_a_correct_pose(scoring):
    _, retention = scoring
    ref = {i: np.eye(4) for i in [0, 1, 2, 3, 4, 5, 6, 7, 10]}
    ref[10][0, 3] = 10.0
    created = {1: 0, 2: 2, 3: 4, 4: 6, 5: 7}

    def query(i, pid, target, error=0.0):
        m = np.eye(4)
        m[0, 3] = error
        return {
            "input": i,
            "source": pid,
            "page": target,
            "local": m,
            "similarity": 0.8,
            "retrieval_ms": 3.0,
            "through_render_ms": 7.0,
            "fidelity": {"coverage": 0.75, "psnr_db": 18.0, "depth_rmse_m": 0.025},
        }

    rows = [
        query(1, 1, 1),
        query(3, 2, 2, 0.6),
        query(5, 3, None),
        query(7, 4, 5),
        query(10, None, 1),
    ]
    metrics = retention.score(rows, created, {1, 2, 3, 4}, ref, "lounge")
    assert metrics["withheld"] == 4
    assert (
        metrics["correct_cold"]
        == metrics["wrong_accepts"]
        == metrics["abstained"]
        == metrics["warm_choices"]
        == 1
    )
    assert metrics["hard_novel"] == metrics["novel_accepts"] == 1
    assert metrics["depth_rmse_m"]["n"] == 1 and metrics["depth_rmse_m"]["mean"] == 0.025
    assert metrics["coverage_per_withheld"] == 0.75 / 4
    assert metrics["success_through_render_ms"]["n"] == 1
    assert metrics["success_through_render_ms"]["p95"] == 7.0


@pytest.mark.parametrize("route", ["tum", "walk", "xyz"])
def test_load_reference_only_accepts_close_timestamps(tmp_path, scoring, route):
    score, _ = scoring
    path = tmp_path / "ref.txt"
    path.write_text("# test poses\n0.0 1 2 3 0 0 0 1\n1.0 4 5 6 0 0 0 1\n")
    ref = score.reference(route, path, [{"time": 0.1, "input": 0}, {"time": 0.99, "input": 1}])
    assert set(ref) == {1}
    np.testing.assert_array_equal(ref[1][:3, 3], [4.0, 5.0, 6.0])


def test_estimated_trajectories_use_different_frame_numbers(tmp_path, scoring):
    score, _ = scoring
    path = tmp_path / "estimate.log"
    for route, headers in (("lounge", ["0 -1 1", "0 -1 2"]), ("bedroom", ["0 0 1", "1 1 1"])):
        with path.open("w") as f:
            for i, header in enumerate(headers):
                pose = np.eye(4)
                pose[1, 3] = 3 + i
                print(header, file=f)
                np.savetxt(f, pose)
        poses = score.reference(route, path, [])
        assert list(poses) == [0, 1] and poses[1][1, 3] == 4
        with path.open("a") as f:
            print(headers[1], file=f)
        with pytest.raises(ValueError, match="non-contiguous"):
            score.reference(route, path, [])


def test_delayed_return_needs_departure_compatible_orientation_and_cold_credit(scoring):
    import delayed

    poses = {i: np.eye(4) for i in range(7)}
    poses[2][0, 3] = 2.05
    poses[3][0, 3] = 0.41
    poses[4][:3, :3] = np.diag([-1, 1, -1])
    query = set(range(1, 7))
    created, cold = {1: 0, 2: 1}, {1}
    actual = delayed.opportunities(created, cold, poses, query, False)
    assert actual == {5, 6}
    assert not delayed.opportunities(created, cold, poses, query, True)
    rows = [{"input": i, "page": page, "local": np.eye(4)} for i, page in [(3, 1), (5, 1), (6, 2)]]
    report = delayed.counts(rows, created, cold, poses, actual, False)
    assert report["correct_pose"] == 2
    assert report["cold_recoveries_on_opportunities"] == 1
    assert report["wrong_pose"] == 1


def test_recovery_wrong_and_warm_matches_get_no_fidelity_credit(scoring):
    from recovery import describe

    ref = {i: np.eye(4) for i in range(7)}
    ref[6][0, 3] = 3
    rows = []
    for i, page in [(2, 1), (3, None), (4, 2), (6, 1)]:
        rows.append(
            {
                "input": i,
                "page": page,
                "local": np.eye(4),
                "guided": True,
                "similarity": 0.9,
                "retrieval_ms": 3,
                "through_render_ms": 7,
                "fidelity": {"coverage": 0.6, "psnr_db": 24, "depth_rmse_m": 0.05},
            }
        )
    report = describe(rows, {1: 0, 2: 1}, {1}, ref, False, {2, 3, 4}, 8000)
    assert report["cold_recoveries_on_opportunities"] == 1
    assert report["wrong_pose"] == report["distant_verified"] == 1
    assert report["correct_pose"] == 2 and report["correct_cold"] == 1
    assert report["coverage_per_query"] == 0.15 and report["psnr_db"]["n"] == 1


def test_reference_roundoff_cannot_hide_a_small_rotation(scoring):
    score, _ = scoring
    estimate = np.eye(4)
    estimate[0, 3] = 3.8
    small = 0.001
    c, s = np.cos(small), np.sin(small)
    estimate[:2, :2] = np.array([[c, -s], [s, c]]) * 1.00001
    corrected = score.normalize_rotation(estimate)
    assert estimate[0, 0] != corrected[0, 0]
    assert corrected[0, 3] == 3.8
    assert score.pose_error(np.eye(4), corrected)[1] == pytest.approx(np.degrees(small))
    for bad in (np.diag([-1.0, 1, 1, 1]), np.diag([1.1, 1, 1, 1])):
        with pytest.raises(ValueError, match="not near"):
            score.normalize_rotation(bad)


@pytest.mark.parametrize("route", ["kitti", "kitti05"])
def test_all_kitti_sequences_use_camera_poses_and_outdoor_threshold(tmp_path, scoring, route):
    score, retention = scoring
    path = tmp_path / "camera.txt"
    np.savetxt(path, np.repeat(np.eye(4)[:3].reshape(1, 12), 2, axis=0))
    poses = score.reference(route, path, [])
    assert set(poses) == {0, 1}
    estimated = np.eye(4)
    estimated[0, 3] = 1
    measurement = {
        "input": 1,
        "source": 1,
        "page": 1,
        "local": estimated,
        "similarity": 1,
        "retrieval_ms": 1,
        "through_render_ms": 2,
        "fidelity": {"coverage": 0.72, "depth_rmse_m": 0.2, "psnr_db": 15},
    }
    assert retention.score([measurement], {1: 0}, {1}, poses, route)["correct_cold"] == 1
    assert retention.score([measurement], {1: 0}, {1}, poses, "walk")["wrong_accepts"] == 1


def test_missing_origin_keeps_accepted_queries_without_claiming_distant_negatives(scoring):
    _, retention = scoring

    def prediction(i, source, page):
        return {
            "input": i,
            "source": source,
            "page": page,
            "local": np.eye(4),
            "similarity": 0.8,
            "retrieval_ms": 2.0,
            "through_render_ms": 5.0,
            "fidelity": {"coverage": 0.5, "depth_rmse_m": 0.1, "psnr_db": 17.0},
        }

    ref = {i: np.eye(4) for i in (1, 2, 3, 8)}
    ref[8][0, 3] = 12
    rows = [
        prediction(1, 1, 1),
        prediction(3, 2, 2),
        prediction(5, 2, 2),
        prediction(7, 2, None),
        prediction(8, None, 1),
    ]
    result = retention.score(rows, {1: 0, 2: 2}, {1, 2}, ref, "walk")
    assert result["withheld"] == result["held_retrieval_ms"]["n"] == 4
    assert result["unscored_accepts"] == 2
    assert result["wrong_accepts"] == result["novel"] == result["novel_accepts"] == 0
    assert result["correct_cold"] == result["abstained"] == 1
    assert result["missing_page_references"] == result["distance_unscored"] == 1
    assert result["coverage_per_withheld"] == 0.5 / 4
    assert result["later_retrieval_ms"]["n"] == 1


def test_shared_pose_comparison_uses_reference_and_both_predictions(scoring, tmp_path):
    import json

    from common_poses import paired, positions

    times = np.full(6, np.nan)

    def read(method, drop, changed=False):
        path = tmp_path / (method + ".jsonl")
        with path.open("x") as f:
            for i in (0, 1, 3, 4, 2, 5):
                if i == drop:
                    print(json.dumps({"input": i, "status": "dropped"}), file=f)
                    continue
                mat = np.eye(4)
                mat[:3, 3] = [i, i**2, i**3]
                if i == 4 and method != "balanced":
                    mat[0, 3] += 100
                print(
                    json.dumps(
                        {
                            "input": i,
                            "status": "tracked",
                            "time": i + int(changed),
                            "pose": mat.tolist(),
                        }
                    ),
                    file=f,
                )
        return positions(path, times)

    a = read("balanced", 4)
    b = read("other", 2)
    reference = a.copy()
    reference[5] = np.nan
    row = paired(a, b, reference)
    assert row["shared"] == 3 and row["method_ate_m"] < 1e-9 and row["balanced_ate_m"] < 1e-9
    reference[3] = np.nan
    assert paired(a, b, reference)["method_ate_m"] is None
    with pytest.raises(ValueError, match="different times"):
        read("wrong", 2, True)
