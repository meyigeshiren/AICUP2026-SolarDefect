import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_ir_field_border import calls_by_rule, field_contacts


def test_inner_black_margin_and_raster_border_have_different_meaning(tmp_path):
    image = np.zeros((100, 120, 3), np.uint8)
    image[20:90, 10:110] = 100
    assert cv2.imwrite(str(tmp_path / "frame.png"), image)
    rows = [("frame.png", i, {"points": p}) for i, p in enumerate((
        [[25,20],[35,20],[35,40],[25,40]], [[0,0],[12,0],[12,23],[0,23]]))]
    edge, corner, raster, _ = field_contacts(rows, tmp_path)
    assert edge.tolist() == [True, True] and corner.tolist() == [False, True]
    assert raster.tolist() == [False, True]


def test_raster_keeps_registered_and_does_not_change_stable_sites():
    ones = np.ones(3, bool)
    off = np.zeros(3, bool)
    covered = np.array([True, False, False])
    raster = np.array([True, True, False])
    assert calls_by_rule(ones, True, off, off, raster, covered)["switched_raster_untracked"].tolist() == [1,0,1]
    assert calls_by_rule(ones, False, off, off, raster, covered)["switched_raster_untracked"].all()
