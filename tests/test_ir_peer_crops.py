import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_peer_crops import epoch_ids, paired_crops


def test_alignment_preserves_a_warm_patch_only_present_in_the_target():
    image = np.zeros((100, 220), np.uint8)
    polygons = []
    for left in (4, 54, 104, 154):
        image[12:83, left:left + 36] = 70
        polygons.append([[left, 12], [left + 35, 12], [left + 35, 82], [left, 82]])
    image[34:52, 14:25] = 220
    x = paired_crops(image, polygons).astype(float)
    assert x.shape == (4, 2, 40, 24)
    assert (x[0, 0] - x[0, 1]).max() > 120
    assert np.max(np.abs(x[1:, 0] - x[1:, 1])) < 2


def test_epoch_includes_each_source_defect_and_balances_rare_causes():
    causes = np.array(["hidden", "hidden", "bypass", "normal", "normal", "hidden", "normal"])
    groups = np.array(["A", "A", "A", "A", "A", "B", "B"])
    sample = epoch_ids(causes, groups, "B", np.random.default_rng(0))
    assert set(sample) == {0, 1, 2, 3, 4}
    assert (causes[sample] == "bypass").sum() == (causes[sample] == "hidden").sum() == 2


def test_isolated_module_uses_its_own_scalar_median():
    image = np.arange(80 * 60, dtype=np.uint8).reshape(80, 60)
    pair = paired_crops(image, [[[8, 8], [32, 8], [32, 65], [8, 65]]])[0]
    assert np.ptp(pair[1]) == 0
    assert abs(float(pair[1, 0, 0]) - np.median(pair[0])) <= 1
