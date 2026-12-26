from returnmap.view import _timeline


def journey(length, lost, returns):
    for i in range(1, length + 1):
        yield {
            "frame": i,
            "segment": 1,
            "status": "lost" if i in lost else "relocalized" if i in returns else "tracked",
            "reason": "conflict" if i in lost else "verified",
            "evidence": {"page": 1} if i in lost else None,
            "cold": i in returns,
            "evicted": 1 if i == 8 else None,
            "backlog": 2 if i == 59 else 0,
        }


def test_budget_preserves_boundaries_and_aggregates_all_frames():
    chosen, bins = _timeline(journey(150, {56, 57}, {58}), 150, 8)
    events = list(chosen)
    indexes = [e["frame"] for e in events]
    assert len(events) == len(bins) == 8
    assert indexes == sorted(indexes)
    assert {1, 8, 56, 58, 150}.issubset(indexes)
    assert bins[0][1] and max(b[2] for b in bins) == 2
    assert sum(bool(b[0] & 1) for b in bins) and sum(bool(b[0] & 2) for b in bins)
    assert events[indexes.index(58)]["break_before"]


def test_unsampled_loss_still_breaks_line_and_appears_in_overview():
    chosen, bins = _timeline(journey(25000, {201}, {202}), 25000, 2)
    first, last = list(chosen)
    assert first["frame"] == 1 and last["frame"] == 25000
    assert last["break_before"] and bins[0] == [3, 1, 2]


def test_full_timeline_when_limit_exactly_met():
    chosen, bins = _timeline(journey(9, {6}, {7}), 9, 9)
    assert bins is None and len(list(chosen)) == 9
