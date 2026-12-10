import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ir_local_thermal_evidence import frame_features, local_peer_features


def test_single_panel_uses_zero_relative_features():
    data = np.array([[2., 3.]])
    np.testing.assert_array_equal(local_peer_features(data, [[0, 0]], [12]), [[2, 3, 0, 0, 0, 0]])


def test_constant_frame_has_no_thermal_residuals():
    image = np.full((160, 160), 80, dtype=np.uint8)
    polys = [[[10, 10], [50, 10], [50, 70], [10, 70]], [[61, 60], [101, 60], [101, 120], [61, 120]]]
    features = frame_features(image, polys, "cpu")
    np.testing.assert_allclose(features[:, 0], 80/255, atol=1e-6)
    np.testing.assert_allclose(features[:, 1:], 0, atol=2e-6)
