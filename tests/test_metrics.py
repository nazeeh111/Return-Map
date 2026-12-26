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


def test_load_reference_only_accepts_close_timestamps(tmp_path, scoring):
    score, _ = scoring
    path = tmp_path / "ref.txt"
    path.write_text("# test poses\n0.0 1 2 3 0 0 0 1\n1.0 4 5 6 0 0 0 1\n")
    ref = score.reference("tum", path, [{"time": 0.1, "input": 0}, {"time": 0.99, "input": 1}])
    assert set(ref) == {1}
    np.testing.assert_array_equal(ref[1][:3, 3], [4.0, 5.0, 6.0])
