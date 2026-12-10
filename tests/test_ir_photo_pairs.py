import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from expand_ir_photo_pairs import annotation_agreement, merged_pairs, motion_error, motion_scale, shortlist
from score_ir_detector_crops import digest


def test_retrieve_a_quarter_frame_translation():
    rng = np.random.default_rng(123)
    center = rng.integers(0, 256, (36, 64), dtype=np.uint8)
    shifted = np.roll(center, 16, axis=1)
    noise = rng.integers(0, 256, (36, 64), dtype=np.uint8)
    found = shortlist([center, noise, shifted], 1, "cpu")
    assert (0, 2) in found
    assert all(i < j for i, j in found)
    assert shortlist([center], 16, "cpu") == set()


def test_extra_pairs_verify_source_mode_and_undirected_uniqueness(tmp_path):
    original = tmp_path / "original.json"
    extra = tmp_path / "extra.json"
    homography = np.eye(3).tolist()
    old = [{"a": "a.jpg", "b": "b.jpg", "H": homography},
           {"a": "a.jpg", "b": "c.jpg", "H": None}]
    original.write_text(json.dumps(old), encoding="utf8")
    new = {"a": "c.jpg", "b": "a.jpg", "H": homography}
    report = {"mode": "test", "source_pairs_sha256": digest(original), "additional_pairs": [new]}
    extra.write_text(json.dumps(report), encoding="utf8")
    assert merged_pairs(original, extra, "test") == old + [new]
    with pytest.raises(ValueError, match="different photographs"):
        merged_pairs(original, extra, "train")
    report["additional_pairs"] = [dict(new, a="b.jpg")]
    extra.write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        merged_pairs(original, extra, "test")
    original.write_text("[]", encoding="utf8")
    with pytest.raises(ValueError, match="different photographs"):
        merged_pairs(original, extra, "test")


def test_annotation_comparison_counts_each_matched_panel_and_keeps_conflicts():
    def panel(x, label):
        return {"label": label, "points": [[x, 20], [x + 10, 20], [x + 10, 30], [x, 30]]}

    a = [panel(20, "hotspot"), panel(51, "solar_panel"), panel(90, "hotspot")]
    b = [panel(20, "hotspot"), panel(51, "solar_panel"), panel(90, "solar_panel")]
    frames = {"test/IR/image/a.jpg": a, "test/IR/image/b.jpg": b}
    pair = {"a": "a.jpg", "b": "b.jpg", "H": np.eye(3).tolist()}
    assert annotation_agreement(frames, [pair]) == {
        "matched_panel_pairs": 3, "at_least_one_hot": 2, "both_hot": 1, "registered_photos": 1}


def test_independent_sensor_motion_uses_each_cameras_pixel_scale_and_rejects_opposite_motion():
    def translation(x, y):
        return [[1., 0., x], [0., 1., y], [0., 0., 1.]]

    old = [{"H_eo": translation(192., 108.), "H": translation(80., 40.96)} for _ in range(6)]
    scale = motion_scale(old)
    assert np.allclose(scale, [1.25, .8])
    assert motion_error(old[0]["H_eo"], old[0]["H"], scale) < 1e-8
    assert motion_error(old[0]["H_eo"], translation(-80., 40.96), scale) > .04
    assert np.array_equal(motion_scale([]), np.ones(2))
