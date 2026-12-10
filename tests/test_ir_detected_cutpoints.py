import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_detected_cutpoints import selected_crop_errors, top_count


def box(x):
    return [[x, 0], [x + 5, 0], [x + 5, 5], [x, 5]]


def test_duplicate_panel_and_unmatched_proposals_stay_in_false_positives():
    gt = {"a": [{"label": "hotspot", "points": box(0)}, {"label": "solar_panel", "points": box(8)}],
          "b": [{"label": "solar_panel", "points": box(0)}]}
    predictions = {"a": [{"points": box(x), "scores": {"base": p}, "detector_index": i}
                         for i, (x, p) in enumerate([(0, .9), (0, .3), (8, .2)])],
                   "b": [{"points": box(20), "scores": {"base": .1}, "detector_index": 0}]}
    errors = selected_crop_errors(gt, predictions)
    assert errors["false_positives_by_best_annotation"] == {"solar_panel": 1, "hotspot": 1, "unmatched": 1}
    assert errors["normal_frames_with_alerts"] == errors["normal_frames"] == 1
    assert errors["base_median_on_tp"] == .9
    assert errors["base_median_on_fp"] == .2
    assert errors["false_positive_proposals"] == [("a", 1), ("a", 2), ("b", 0)]
    assert errors["missed_hotspots"] == []


def test_count_keeps_exactly_k_in_original_order_across_ties():
    p = np.array([.1, .8, .8, .9])
    assert top_count(p, 2).tolist() == [False, True, False, True]
    assert not top_count(p, 0).any()
