import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_neighbor_guard import veto
from ir_neighbor_evidence import distinct_frame_similarity, fit_threshold, reference_rows, row_digest


def test_conservative_veto_protects_only_different_photos_and_stable_sites():
    current = np.array([1, 1, 1, 1, 1, 0], dtype=bool)
    margin = np.array([-.3, .1, -.3, -.2, -.01, .3])
    tracks = [np.array([0, 1]), np.array([2, 3])]
    out = veto(current, True, margin, -.15, tracks)
    assert out["source_p05"].tolist() == [1, 1, 0, 0, 1, 0]
    assert out["zero"].tolist() == [1, 1, 0, 0, 0, 0]
    assert out["photos_only"].tolist() == [1, 1, 0, 0, 1, 0]
    assert all(np.array_equal(current, mask) for mask in veto(current, False, margin, -.15, tracks).values())


def test_nearest_requires_distinct_frames():
    query = torch.tensor([[1., 0.]])
    bank = torch.tensor([[1., 0.], [.9, .1], [.6, .4], [.2, .8]])
    assert distinct_frame_similarity(query, bank, ["a", "a", "b", "c"]).item() == pytest.approx(.6)
    with pytest.raises(ValueError):
        distinct_frame_similarity(query, bank, ["a", "a", "b", "b"])


def test_source_threshold_removes_evaluation_site_from_both_stages():
    rows = [(f"{s}-{i}", j, {}, s, cause) for s in "abcd" for i in range(3)
            for j, cause in enumerate(("normal", "hot"))]
    feats = torch.eye(2).repeat(len(rows) // 2, 1)
    before = fit_threshold(feats, rows, {"a"}, "cpu")
    feats[:6] *= -8
    after = fit_threshold(feats, rows, {"a"}, "cpu")
    assert before == after
    assert set(before[1]) == {"b", "c", "d"}


def test_reference_keeps_all_defects_and_balances_normal_frames():
    truth = {}
    for frame in ["a", "b"]:
        truth[f"test/IR/image/{frame}.jpg"] = [{"label": "solar_panel"} for _ in range(150)]
    truth["test/IR/image/a.jpg"].append({"label": "hotspot", "reason": ""})
    a = reference_rows(truth, {"a": "G01", "b": "G01"})
    b = reference_rows(truth, {"a": "G01", "b": "G01"})
    assert len(a) == 97 and sum(row[4] != "normal" for row in a) == 1
    assert sum(row[0].endswith("b.jpg") for row in a) == 48
    assert row_digest(a) == row_digest(b)
    assert row_digest(a[::-1]) != row_digest(a)
