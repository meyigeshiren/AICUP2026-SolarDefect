from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_crossphoto_teacher import audit_promotions, balanced_source, cross_site_photos, pseudo_samples, selections


def test_pseudolabels_have_one_vote_per_module_and_never_cross_photo_folds():
    calls = np.array([True, True, True, False, False, True, False, False, False])
    tracks = [np.array(g) for g in ([0, 1, 2], [3, 4], [5, 6], [7, 8])]
    halves = np.array([0] * 7 + [1, 1])
    ids, labels, weights, counts = pseudo_samples(calls, tracks, halves, 0, 100)
    assert ids.tolist() == [3, 4, 0, 1, 2]
    assert np.isclose(weights[labels].sum(), 1.) and np.isclose(weights[~labels].sum(), 1.)
    assert counts["positive_tracks"] == counts["negative_tracks"] == 1
    assert not len(pseudo_samples(calls, tracks, halves, 1, 100)[0])
    with pytest.raises(ValueError, match="crosses"):
        pseudo_samples(calls, [np.array([0, 7])], halves, 0, 100)


def test_source_preserves_every_defect_and_balances_cause_and_class_mass():
    rows = [(None, i, None, g, c) for i, (g, c) in enumerate([
        ("A", "normal"), ("B", "normal"), ("A", "H_hidden"), ("A", "H_hidden"), ("B", "H_bypass")])]
    labels, weights = balanced_source(rows)
    assert labels.tolist() == [False, False, True, True, True]
    assert np.allclose(weights, [1.5, 1.5, .75, .75, 1.5])


def test_physical_support_requires_another_photograph_called_hot():
    teacher = np.array([True, False, False, False, False, False])
    scores = np.array([0., 1., 5., 4., 3., 2.])
    calls = selections(teacher, scores, scores, [np.array([0, 2])])
    assert not calls["crossphoto_veto"].any()
    assert calls["crossphoto_veto_and_supported_add"].tolist() == [False, False, True, False, False, False]


def test_cross_site_exclusion_expands_on_both_sides_of_the_bridge():
    groups = {"a": "G04", "b": "G04", "c": "G06", "d": "G06", "other": "G04"}
    pairs = [{"a": a + ".jpg", "b": b + ".jpg", "H": h} for a,b,h in (
        ("a", "b", [1]), ("b", "c", [1]), ("c", "d", [1]), ("a", "other", None))]
    assert cross_site_photos("G04", groups, pairs) == ({"a.jpg", "b.jpg"}, {"c.jpg", "d.jpg"})
    assert cross_site_photos("G01", groups, pairs) == (set(), set())


def test_two_repeated_modules_protect_unpaired_true_calls_and_singleton_cannot_vote():
    teacher = np.array([True, True, True, True, True, False, False, False, False, False, False, False])
    scores = np.arange(len(teacher), dtype=float)
    result = selections(teacher, scores, scores, [np.array([0, 1]), np.array([2, 3])], controls=True)
    assert not np.any(teacher & ~result["site_routed"])
    assert np.array_equal(result["two_other_views_unanimous"], teacher)
    track = [np.array([0, 1, 5]), np.array([2, 6]), np.array([7])]
    result = selections(teacher, scores, scores, track, controls=True)
    assert result["two_other_views_unanimous"][5] and not result["two_other_views_unanimous"][6]
    assert not result["other_views_unanimous"][7]


def test_guard_replay_copies_only_reasons_agreed_by_other_photographs(monkeypatch):
    reasons = [None, "旁路二極體異常", None, "旁路二極體異常", "單片裂紋"]
    calls = [{"label": "hotspot", "reason": s} if s else {"label": "solar_panel"} for s in reasons]
    rows = [(str(i), 0, o) for i, o in enumerate(calls)]
    anchor = {k: [o] for k, _, o in rows}
    original = np.array([bool(s) for s in reasons])
    checked = {}

    def check(path, *args):
        checked.update(json.loads(path.read_bytes()))
        return SimpleNamespace(exit_code=0, has_errors=False, items=[])

    monkeypatch.setattr("eval_ir_crossphoto_teacher.submission_guard", check)
    report = audit_promotions(anchor, rows, calls, original, np.ones(5, dtype=bool),
                              [np.array([0, 1]), np.array([2, 3, 4])], None, None, None)
    assert report["applied"] == 1 and report["counts"]["deferred_conflicting_causes"] == 1
    assert checked["0"][0] == checked["1"][0] and checked["2"][0] == {"label": "solar_panel"}


def test_historical_photo_rule_and_telemetry_independent_export(tmp_path, monkeypatch):
    sentence = "旁路二極體異常"
    calls = [{"label": "solar_panel"}, {"label": "hotspot", "reason": sentence},
             {"label": "hotspot", "reason": sentence}]
    rows = [("target", 0, calls[0]), ("same_photo", 0, calls[1]), ("same_photo", 1, calls[2])]
    anchor = {"target": calls[:1], "same_photo": calls[1:]}
    selected = np.ones(3, dtype=bool)
    original = np.array([False, True, True])
    tracks = [np.arange(3)]
    export = tmp_path / "candidate.json"
    monkeypatch.setattr("eval_ir_crossphoto_teacher.submission_guard",
                        lambda *args: SimpleNamespace(exit_code=2, has_errors=False, items=[("WARN", "c.coverage", "partial metadata")]))
    report = audit_promotions(anchor, rows, calls, original, selected, tracks, None, None, None,
                              min_other_photos=2, export=export)
    assert report["counts"]["deferred_limited_views"] == 1
    assert json.loads(export.read_bytes())["target"][0]["label"] == "solar_panel"
    rows[2] = ("other_photo", 0, calls[2])
    anchor = {"target": calls[:1], "same_photo": calls[1:2], "other_photo": calls[2:]}
    rejected = tmp_path / "rejected.json"
    monkeypatch.setattr("eval_ir_crossphoto_teacher.submission_guard",
                        lambda *args: SimpleNamespace(exit_code=1, has_errors=True, items=[]))
    report = audit_promotions(anchor, rows, calls, original, selected, tracks, None, None, None,
                              min_other_photos=2, export=rejected)
    assert report["applied"] == 1 and report["severity"] == 1
    assert json.loads(rejected.read_bytes())["target"][0]["label"] == "hotspot"
