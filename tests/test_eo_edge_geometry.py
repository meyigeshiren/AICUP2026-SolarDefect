import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_eo_edge_geometry import choose, halfway


def test_edges_use_image_evidence_and_halfway_aligns_reversed_vertices():
    old = np.float32([[10, 10], [40, 10], [40, 40], [10, 40]])
    new = old + [5, 5]
    np.testing.assert_allclose(halfway(old, np.float32(new[::-1])), old + 2.5)
    image = np.zeros((64, 64), np.uint8)
    cv2.fillPoly(image, [old.astype(np.int32)], 200)
    gx = cv2.Scharr(image, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(image, cv2.CV_32F, 0, 1)
    assert choose(old.tolist(), new.tolist(), gx, gy, "edge")[1] == "original"
    assert choose(new.tolist(), old.tolist(), gx, gy, "edge")[1] == "tta"
