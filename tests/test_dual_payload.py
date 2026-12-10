import copy
import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_dual_payload as merger
from merge_dual_payload import assign_reasons, clean_geometry, matches

IR = "test/IR/image/example.jpg"
EO = IR.replace("/IR/", "/EO/")
RARE = "旁路二極體異常"
SENTENCE = "面板表面破裂"
MATRIX = {SENTENCE: {c: .8 for c in ("C_struct", "C_surface", "C_impact", "H_hidden",
                                       "H_board", "H_bypass", "H_cellcrack")}}


def box(x, label="solar_panel", reason=None):
    row = {"label": label, "points": [[x, 0], [x + 8, 8]]}
    if reason is not None:
        row["reason"] = reason
    return row


def test_geometry_drops_only_unsupported_normal_line():
    line = [[2, 3], [2, 3], [2, 8], [2, 8]]
    data = {IR: [box(0), {"label": "solar_panel", "points": line}]}
    assert clean_geometry(data, {}) == [[IR, 1]]
    assert data[IR] == [box(0)]
    for points in (line, [[0, 0], [8, 8], [8, 0], [0, 8]]):
        with pytest.raises(ValueError):
            clean_geometry({IR: [dict(label="hotspot", points=points)]}, {})
    with pytest.raises(ValueError, match="outside"):
        clean_geometry({IR: [box(-.1)]}, {})


def test_partial_and_shifted_geometry_locks_target_one_to_one():
    old = [box(0), box(10, "hotspot", RARE), box(25, "hotspot", RARE)]
    new = [box(10.5), box(0)]
    assert matches(old, new) == {0: 1, 1: 0}
    data = {IR: copy.deepcopy(new), EO: []}
    ref = {IR: old, EO: []}
    changed = assign_reasons(data, ref, MATRIX, Path("."), True)
    assert data[IR] == [box(10.5, "hotspot", RARE), box(0), old[2]]
    assert changed["rare_added"] == changed["rare_restored"] == 1


def test_null_placeholders_allowed_only_before_reason_generation():
    data = {IR: [], EO: [dict(box(2, "crack"), reason=None)]}
    with pytest.raises(ValueError):
        clean_geometry(data, {})
    clean_geometry(data, {}, fill_missing=True)
    changed = assign_reasons(data, {IR: [], EO: []}, MATRIX, Path("."), False)
    assert changed["generated"] == 1
    assert data[EO][0]["reason"] == SENTENCE
    assert not clean_geometry(data, {})


def test_unlocked_variant_preserves_existing_sentences_and_new_classification():
    new = {IR: [box(1)], EO: [box(1, "crack", SENTENCE)]}
    pred = copy.deepcopy(new)
    assign_reasons(pred, {IR: [box(1, "hotspot", RARE)], EO: []}, MATRIX, Path("."), False)
    assert pred == new


def test_rare_lock_wins_over_common_duplicate():
    old = [box(2), box(3, "hotspot", RARE)]
    data = {IR: [box(2, "hotspot", SENTENCE)], EO: []}
    assign_reasons(data, {IR: old, EO: []}, MATRIX, Path("."), True)
    assert data[IR] == [box(2, "hotspot", RARE)]
    old[1]["points"] = old[0]["points"]
    assert matches(old, [box(2, "hotspot", RARE), box(2)], {1}) == {0: 1, 1: 0}


def test_nested_null_is_rejected():
    with pytest.raises(ValueError, match="Null"):
        clean_geometry({IR: [dict(box(0), extra={"confidence": None})]}, {})


def test_official_sparse_modalities_and_unavailable_telemetry(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "test_images.csv").write_text("filename\n" + EO + "\n" + IR + "\n", encoding="utf-8")
    (kit / "make_submission.py").write_text("print('fixture checked')", encoding="utf-8")
    def save(filename, data):
        path = tmp_path / filename
        path.write_text(json.dumps(data), encoding="utf-8")
        return path
    def unavailable(*_):
        raise ValueError("test error")
    monkeypatch.setattr(merger, "guard", unavailable)
    args = argparse.Namespace(ir=save("ir.json", {}), eo=save("eo.json", {EO: [box(1)]}),
                              reference=save("ref.json", {EO: [box(1)], IR: [box(1)]}),
                              matrix=save("matrix.json", {"matrix": MATRIX}), test_root=tmp_path,
                              kit=kit, clusters=tmp_path / "missing.json", lock_rare_reasons=False,
                              provenance=None, compare_reference=True, out=tmp_path / "candidate.json", manifest=tmp_path / "manifest.json")
    merger.build(args)
    assert json.loads(args.out.read_bytes()) == {IR: [], EO: [box(1)]}
    record = json.loads(args.manifest.read_bytes())
    assert record["omitted_source_frames"] == {"IR": 1, "EO": 0}
    assert record["guard"]["code"] == 1
    assert record["official"]["exit"] == 0


def test_palette_override_chooses_whole_frames_by_measured_color():
    other = IR.replace("example", "gray")
    assert merger.merge_ir_palette({other: [box(3)]}, {IR: [box(4)]}, [IR, other, EO],
                                   {"example.jpg": True, "gray.jpg": False}) == {IR: [box(4)], other: [box(3)]}
    with pytest.raises(ValueError):
        merger.merge_ir_palette({}, {}, [IR, other], {"example.jpg": True})
