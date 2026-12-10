import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/folder) for folder in ("src","scripts")]
from eval_ir_soft_targets import dense_scores


def test_held_out_photo_targets_cannot_affect_their_own_scores():
    source = np.array([[-2.],[-1.],[1.],[2.]])
    labels = np.array([False,False,True,True])
    query = np.array([[-1.4],[1.3],[-1.2],[1.6]])
    halves = np.array([0,0,1,1])
    targets = np.array([.04,.81,.07,.93])
    altered = targets.copy()
    altered[halves == 0] = 1 - altered[halves == 0]
    first, usage = dense_scores(source,labels,np.ones(4),query,targets,halves)
    second, _ = dense_scores(source,labels,np.ones(4),query,altered,halves)
    assert [d["trained_on"] for d in usage] == [2,2]
    np.testing.assert_allclose(first[:2], second[:2])
    assert not np.allclose(first[2:], second[2:])
    with pytest.raises(ValueError, match="probabilities"):
        dense_scores(source,labels,np.ones(4),query,targets+1,halves)
