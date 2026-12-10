from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ir_overlapping_hotspots import false_detail, suppress
from eval_ir_resolution_scores import suppress_union


def box(x, y, w, h):
    return {"label": "hotspot", "reason": "隱裂", "points": [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]}


def test_small_duplicate_within_large_panel_differs_from_side_by_side():
    panel, small, neighbor = box(0, 0, 20, 20), box(0, 0, 4, 20), box(20, 0, 20, 20)
    assert suppress([panel, small, neighbor], [.9,.8,.7], "iou50") == {0,1,2}
    assert suppress([panel, small, neighbor], [.9,.8,.7], "contained80") == {0,2}


def test_unmatched_partial_hotspot_is_distinguished_from_a_second_call_for_same_gt():
    truth = {"a": [box(0,0,20,20)], "b": [box(0,0,20,20)]}
    fragment = box(4,4,4,8)
    calls = defaultdict(list, {"a":[(5,fragment)], "b":[(0,box(0,0,20,20)), (5,fragment)]})
    a, b = false_detail(truth, calls)
    assert .0 < a["best_hot_gt_iou"] < .5 and not a["best_gt_already_has_another_accepted_call"]
    assert b["best_gt_already_has_another_accepted_call"] and b["max_other_hot_containment"] == 1.


def test_union_suppression_preserves_neighboring_frames_and_larger_outline():
    small = ("a", 0, box(0, 0, 8, 10))
    large = ("a", 1, box(0, 0, 10, 10))
    next_photo = ("b", 0, box(0, 0, 10, 10))
    assert suppress_union([small, large, next_photo], "iou50") == [large, next_photo]
