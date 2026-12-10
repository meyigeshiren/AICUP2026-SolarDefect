import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_resolution_geometry import aligned_geometries
from eval_ir_resolution_scores import fresh_candidates, positive_union


def box(x, y, w=20, h=20):
    return {"points": [[x,y], [x+w,y], [x+w,y+h], [x,y+h]]}


def test_resolution_midpoint_preserves_unmatched_anchors():
    anchors = [box(0, 0), box(80, 80)]
    alt = [box(2, 2)]
    mid, full, n = aligned_geometries(anchors, alt)
    assert n == 1 and mid[1] == full[1] == anchors[1]
    np.testing.assert_allclose(mid[0]["points"], box(1, 1)["points"])
    assert full[0] == alt[0]


def test_resolution_rescue_rejects_contained_duplicate_fragments():
    assert fresh_candidates([box(0, 0)], [box(0, 0), box(1, 1, 5, 5), box(100, 100)]) == [2]


def test_positive_union_keeps_existing_alerts_and_only_adds_unanimous_distinct_ones():
    base = [("a", 0, box(0, 0)), ("b", 0, box(2, 0))]
    alt = [("a", 0, box(1, 0)), ("a", 1, box(1, 1, 5, 5)), ("a", 2, box(40, 0)), ("b", 0, box(60, 0))]
    combined = positive_union(base, np.array([True, True]), alt, np.array([2, 3, 3, 2]), True)
    assert len(combined) == 3
    assert combined[-1][2] == base[-1][2]
    assert combined[1][2] == alt[2][2]
