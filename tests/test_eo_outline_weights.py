import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/folder) for folder in ("src","scripts")]
from eval_eo_outline_weights import apply_to_test, interpolate
from eo_native_routing import direct_panel_rules


def test_image_rule_changes_selected_class_and_preserves_incumbent_geometry():
    key = "test/EO/image/one.jpg"
    old = [[0,0],[20,0],[20,10],[0,10]]
    new = [[21,10],[1,10],[1,0],[21,0]]
    half = interpolate(old,new,.5)
    assert half == [[.5,0],[20.5,0],[20.5,10],[.5,10]]
    def rows(points):
        return {key:[{"label":label,"points":points} for label in ("solar_panel","crack")]}
    anchor = rows(half)
    anchor[key][1]["reason"] = "surface"
    rules = {"short_side":{"low":.5,"high":1.,"threshold":9}}
    out = apply_to_test(rows(old),rows(new),anchor,rules,"short_side",True)
    assert out[key][0]["points"] == new and out[key][1] == anchor[key][1]
    assert anchor[key][0]["points"] == half
    with pytest.raises(ValueError, match="midpoint"):
        apply_to_test(rows(old),rows(new),rows(old),rules,"short_side",True)


def test_direct_all_panel_rules_require_independent_photos_for_peer_support():
    frames = {f:[{"label":"solar_panel"} for _ in range(25)] for f in ("a","b")}
    nodes = {(f,i):1-i/30 for f in frames for i in range(25)}
    tracks = [[("a",0),("b",0)],[("a",1),("b",24)]]
    got = direct_panel_rules(frames,(nodes,nodes),dict.fromkeys(frames,"one"),tracks)
    assert got["joint-050-peer"] == {("a",0),("b",0)}
    assert len(got["joint-005"]) == 1 and len(got["joint-050"]) == 3
