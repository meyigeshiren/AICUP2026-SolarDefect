from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_real_ir_palette import ranking_calls


def test_list_scores_keep_the_exact_count_and_resolve_equal_scores_by_input_order():
    methods = ranking_calls([.7, .7, .7, .1], [.1, .5, .6, .9], .5)
    assert methods["v70_rank"][1].tolist() == [True, True, False, False]
    assert methods["raptor_rank"][1].tolist() == [False, False, True, True]
    assert all(np.count_nonzero(calls) == 2 for _, calls in methods.values())


def test_rank_fusion_rejects_misaligned_input():
    with pytest.raises(ValueError):
        ranking_calls([.1, .5], [.6], .5)
