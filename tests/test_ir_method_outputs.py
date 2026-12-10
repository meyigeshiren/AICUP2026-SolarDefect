import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ir_method_outputs import apply_edits, write_methods
from build_method_bank import eo_changes
from fit_ir_camera_fusion import features, fit, predict


def test_export_keeps_large_demotions_and_treats_each_arm_independently(tmp_path):
    key = "test/IR/image/example.jpg"
    objs = [{"label":"hotspot", "reason":"旁路異常", "points":[[3*i, 0], [3*i+2, 2]]} for i in range(25)]
    objs.append({"label":"solar_panel", "points":[[100,0],[102,2]]})
    base = {key:objs}
    ref = tmp_path / "reference.json"
    ref.write_text(json.dumps(base), encoding="utf8")
    original = np.array([i < 25 for i in range(26)])
    output = tmp_path / "methods.json"
    write_methods(output, ref, [(key,i,o) for i,o in enumerate(objs)], original,
                  {"all_reversed": ~original, "unchanged": original})
    methods = json.loads(output.read_bytes())["methods"]
    updated = apply_edits(dict(base), methods["all_reversed"]["edits"])
    assert methods["all_reversed"]["positives"] == 1 and len(methods["all_reversed"]["edits"]) == 26
    assert updated[key][0]["label"] == "solar_panel" and "reason" not in updated[key][0]
    assert updated[key][-1]["label"] == "hotspot" and base[key][-1]["label"] == "solar_panel"
    assert not methods["unchanged"]["edits"]
    with pytest.raises(ValueError, match="Missing reference"):
        apply_edits(dict(base), [[key, [[500,0],[510,2]], True]])


def test_eo_restoration_reuses_each_target_outline_and_keeps_other_arms_intact():
    key = "test/EO/image/a.jpg"
    old = {key:[{"label":"solar_panel", "points":[[i,0],[i+5,5]]} for i in (0,20)]}
    target = {key:[dict(o, points=[[x+0.2,y] for x,y in o["points"]]) for o in old[key]]}
    changes = [["a.jpg",i,o["points"]] for i,o in enumerate(old[key])]
    actual = eo_changes(old, target, changes, "結構受損")
    assert [o["label"] for o in actual[key]] == ["crack","crack"]
    assert all(o["label"] == "solar_panel" for o in target[key])
    assert actual[key][1]["points"] == target[key][1]["points"]
    promoted = eo_changes(old, target, [["a.jpg",0,old[key][0]["points"],True]], "結構受損")
    demoted = eo_changes(promoted, promoted, [["a.jpg",0,promoted[key][0]["points"],False]], "結構受損")
    assert demoted == target and promoted[key][0]["label"] == "crack"


def test_camera_centering_is_within_each_photo_and_the_head_roundtrips():
    frames = ["a","a","b","b"]
    x = features(frames, [.1,.5,.7,.9], [.15,.7,.6,.85])
    assert np.allclose(x[:2,2:].mean(0), 0) and np.allclose(x[2:,2:].mean(0), 0)
    head = fit(x, np.array([False,True,False,True]))
    score = predict(json.loads(json.dumps(head)), x)
    assert score[0] < head["threshold"] <= score[1]
