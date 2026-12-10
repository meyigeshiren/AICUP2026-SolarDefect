import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_normal_sites import blocks, finite_cut, frame_relative, peer_evidence, replicated_tracks


def test_finite_cut_requires_enough_independent_calibration_units():
    assert finite_cut(range(18), .05) is None
    assert finite_cut(range(18), .10) == 17.
    assert finite_cut(range(23), .05) == 22.
    assert finite_cut(range(23), .10) == 21.
    assert finite_cut([], .10) is None


def test_photo_components_include_unpaired_frames_and_ignore_invalid_links():
    keys = ["test/IR/image/" + n for n in ("a", "b", "c", "d")]
    pairs = [{"a": a, "b": b, "H": h} for a, b, h in
             (("a", "b", True), ("c", "a", True), ("c", "d", None), ("c", "elsewhere", True))]
    assert {frozenset(x) for x in blocks(keys, pairs)} == {frozenset(keys[:3]), frozenset([keys[3]])}


def test_relative_logit_is_invariant_to_a_whole_frame_score_shift():
    z = np.array([[-3., -2., -.5, 1., -1.]])
    make_p = lambda a: 1 / (1 + np.exp(-a))
    rows = [(name, i, {}) for i, name in enumerate("aaabb")]
    rel, maxima = frame_relative(make_p(z), ["a", "b", "empty"], rows)
    shifted, _ = frame_relative(make_p(z + [2., 2., 2., -4., -4.]), ["a", "b", "empty"], rows)
    np.testing.assert_allclose(rel, shifted)
    np.testing.assert_allclose(maxima["a"], [1.5])
    assert maxima["empty"] == [0.]


def test_peer_gate_uses_the_other_seeds_and_photo_requires_a_second_positive():
    masks = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
    evidence, gate, photo = peer_evidence(masks, [np.array([0, 1])])
    np.testing.assert_allclose(evidence, [1 / 3, 1 / 3, 1.])
    assert gate.ravel().tolist() == [True, True, False]
    assert photo.tolist() == [[True, True, False, False], [True, True, False, False], [False, False, False, False]]


def test_many_positive_photographs_of_one_module_count_once():
    calls = np.array([1, 1, 1, 1, 0, 1, 0], dtype=bool)
    groups = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5, 6])]
    assert replicated_tracks(calls, groups) == 1
    calls[6] = True
    assert replicated_tracks(calls, groups) == 2
