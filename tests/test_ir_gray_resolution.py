import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ir_gray_resolution import insert_new, update_existing


def shape(x):
    return {"points": [[x, 10], [x + 12, 10], [x + 12, 22], [x, 22]]}


def test_rare_identity_keeps_its_polygon_and_common_identity_can_move():
    counts = Counter()
    rare = dict(shape(10), label="hotspot", reason="旁路異常")
    common = dict(shape(40), label="hotspot", reason="隱裂")
    assert .5 < update_existing(rare, shape(11), counts, protect_rare=True) < 1.
    assert rare["points"] == shape(10)["points"]
    update_existing(common, shape(41), counts)
    assert common["points"] == shape(41)["points"] and common["reason"] == "隱裂"
    assert counts == {"proposed_outline_changes": 2, "protected_rare_outlines": 1, "applied_outline_changes": 1}
    update_existing(rare, shape(11), counts)
    assert rare["points"] == shape(11)["points"]
    with pytest.raises(ValueError, match="identity"):
        update_existing(rare, shape(90), counts)


def test_new_hotspots_relabel_matching_normal_and_append_unseen_panel():
    objects = [dict(shape(10), label="solar_panel"), dict(shape(60), label="hotspot", reason="旁路")]
    selected = [shape(11), shape(100)]
    records = insert_new(objects, selected, ["H_hidden", "H_bypass"], {"H_hidden": "隱裂", "H_bypass": "旁路異常"})
    assert len(objects) == 3 and objects[1]["points"] == shape(60)["points"]
    assert [r["index"] for r in records] == [0, 2]
    assert [r["matched_v77_normal"] for r in records] == [True, False]
    assert [r["sentence_cause"] for r in records] == ["H_hidden", "H_bypass"]
