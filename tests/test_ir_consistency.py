import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_ir_consistency as audit
import check_ir_consistency_test as test_diagnostic
from eval_ir_dino_verifier import verify_calls


def test_dino_verifier_preserves_stable_calls_and_limits_independent_rescues():
    prior = np.arange(50) < 20
    independent = np.ones(50, dtype=bool)
    independent[0] = False
    base = np.zeros(50)
    base[[21, 22, 45]] = .9
    adapted = np.arange(50, 0, -1, dtype=float) / 50
    stable = verify_calls(prior, False, independent, base, adapted)
    np.testing.assert_array_equal(stable['verify'], prior)
    np.testing.assert_array_equal(np.flatnonzero(stable['verify_and_rescue'] ^ prior), [21])
    switched = verify_calls(prior, True, independent, base, adapted)
    np.testing.assert_array_equal(np.flatnonzero(switched['verify'] ^ prior), [0])
    np.testing.assert_array_equal(switched['verify_and_rescue'], switched['verify'])
    assert prior.sum() == 20


def test_empty_jaccard_does_not_trigger_a_fallback_and_cutoff_is_strict():
    blank = np.zeros(4, dtype=bool)
    assert audit.jaccard(blank, blank) is None
    assert not audit.low_agreement(None)
    assert not audit.low_agreement(.80)
    assert audit.low_agreement(.79)


def test_physical_tracks_weight_modules_equally_and_drop_all_negative_tracks():
    calls = np.array([1, 1, 0, 1, 1, 0, 0], dtype=bool)
    tracks = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5, 6])]
    score, support = audit.physical_agreement(calls, tracks)
    assert support == 2 and np.isclose(score, (1 / 3 + 1) / 2)
    assert audit.physical_agreement(~np.ones(7, dtype=bool), tracks) == (None, 0)


def test_seed_under_evaluation_cannot_choose_its_own_peer_gate():
    rng = np.random.default_rng(15)
    base, tiny, small = [rng.random((3, 60, 2)).astype(np.float32) for _ in range(3)]
    routes, evidence = audit.route(base, tiny, small, [])[3:]
    for values in (base, tiny, small):
        values[0] = 1
    after, new_evidence = audit.route(base, tiny, small, [])[3:]
    assert evidence[0]["peers"] == [1, 2]
    for field in ("self_j", "mixed_j"):
        assert new_evidence[0][field] == evidence[0][field]
    assert after[0][audit.PRIMARY] == routes[0][audit.PRIMARY]
    assert not after[0]["physical_views"]


def test_tracks_reject_ambiguous_repeats_and_unscored_crops(monkeypatch):
    a, b = "test/IR/image/a.jpg", "test/IR/image/b.jpg"
    frames = {a: [], b: []}
    rows = [(a, 0, {}), (a, 1, {}), (b, 0, {})]
    groups = [[(a, 0), (b, 0)], [(a, 0), (a, 1), (b, 0)], [(a, 2), (b, 0)]]
    pairs = [{"a": "a.jpg", "b": "b.jpg", "H": [1]}, {"a": "a.jpg", "b": "other.jpg", "H": [1]}]

    def linked(selected_frames, selected_pairs):
        assert selected_frames == frames and selected_pairs == pairs[:1]
        return groups

    monkeypatch.setattr(audit, "components", linked)
    tracks, counts = audit.registered_tracks(frames, rows, pairs)
    assert [t.tolist() for t in tracks] == [[0, 2]]
    assert counts == {"pairs": 1, "components": 3, "valid_tracks": 1, "covered_crops": 2}


def test_virtual_site_applies_each_seed_switch_before_majority(monkeypatch):
    masks = np.array([[1, 1, 0], [1, 0, 1], [1, 0, 0]], dtype=bool)
    mixed = np.array([[0, 1, 1], [0, 0, 0], [0, 1, 0]], dtype=bool)
    choices = {s: {audit.PRIMARY: s != 1} for s in audit.SEEDS}
    monkeypatch.setattr(test_diagnostic, "route", lambda *args: (None, masks, mixed, choices, {}))
    monkeypatch.setattr(test_diagnostic, "registered_tracks", lambda *args: ([], {}))
    names = test_diagnostic.BASE + test_diagnostic.TINY + test_diagnostic.SMALL
    rows = [("a", i, {"views": {name: [.3, .7] for name in names}}) for i in range(3)]
    hot, self_only, info = test_diagnostic.predict_site(rows, {}, [])
    assert hot == {("a", 1), ("a", 2)}
    assert self_only == {("a", 0)}
    assert info["switch"] == [True, False, True]
    assert info["vote_histogram"] == [0, 1, 2, 0]


def test_demotion_counts_the_old_sentence_and_preserves_unchanged_data(monkeypatch):
    monkeypatch.setattr(test_diagnostic, "categorize", lambda label, text: text)
    pts = [[1, 1], [2, 1], [2, 2], [1, 2]]
    keep = {"label": "hotspot", "points": pts, "reason": "H_cellcrack"}
    sub = {"IR": [{"label": "hotspot", "points": pts, "reason": "H_bypass"}, keep],
           "EO": [{"label": "crack", "reason": "same"}]}
    changes = test_diagnostic.relabel_site(sub, {("IR", 1)}, [("IR", 0, {}), ("IR", 1, {})], None, {}, {})
    assert changes["demoted_sentence_causes"] == {"H_bypass": 1}
    assert changes["new_causes"] == {"H_cellcrack": 1}
    assert sub["IR"][0] == {"label": "solar_panel", "points": pts}
    assert sub["IR"][1] is keep and sub["EO"] == [{"label": "crack", "reason": "same"}]


def test_trace_distinguishes_fallback_from_default_rare_demotions(monkeypatch):
    monkeypatch.setattr(test_diagnostic, "categorize", lambda label, text: text)
    data = {"a": [{"reason": "H_hidden"}, {"reason": "H_cellcrack"}, {"reason": "H_bypass"}]}
    original = {("a", 0), ("a", 1), ("a", 2)}
    effect = test_diagnostic.switch_effect(data, original, {("a", 1), ("a", 2), ("a", 3)}, {("a", 2)})
    assert effect["removed_by_switch"] == 2
    assert effect["v70_removed_by_switch"] == {"H_cellcrack": 1}
    assert effect["v70_absent_with_or_without_switch"] == {"H_hidden": 1}
