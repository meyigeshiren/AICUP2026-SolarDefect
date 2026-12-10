import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ir_expert_test import mixed_track_support


def test_unanimity_across_both_members_and_photos_only_on_incumbent_disagreements():
    calls = np.array([1, 0, 1, 0, 1, 1, 1, 0], dtype=bool)
    expert = np.array([[1, 1, 0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 0, 1, 0]], dtype=bool)
    tracks = [np.array([i, i + 1]) for i in range(0, 8, 2)]
    assert mixed_track_support(calls, expert, tracks) == (3, [1], [2])
