import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_ir_camera_palette import color_errors, decode, decoder, fit_curve, split_photos
from eval_ir_camera_colormap import camera_render, palette_score


def test_connected_photos_never_cross_the_color_calibration_split():
    frames = ["a", "b", "c", "d", "e", "f"]
    pairs = [{"a": a, "b": b, "H": h} for a, b, h in (("a", "b", True), ("b", "c", True), ("a", "d", None))]
    fit, heldout = split_photos(frames, pairs)
    assert set(fit) | set(heldout) == set(frames)
    assert not set(fit) & set(heldout)
    assert any(set("abc") <= set(part) for part in (fit, heldout))
    with pytest.raises(ValueError, match="two distinct|Two distinct"):
        split_photos(["a", "b"], pairs)


def test_smooth_color_fit_improves_an_independently_sampled_ramp():
    levels = np.arange(256, dtype=np.uint8)[:, None]
    source = cv2.applyColorMap(levels, cv2.COLORMAP_INFERNO).reshape(-1, 3)
    target = np.clip(source.astype(float) + [12, 4, -5], 0, 255).astype(np.uint8)
    fitted = fit_curve(np.tile(target[::2], (12, 1)), source)
    assert color_errors(fitted, target[1::2])["p75"] < color_errors(source, target[1::2])["p75"]
    assert fitted.shape == (256, 3)


def test_decoder_recovers_relative_levels_and_keeps_black_background():
    ramp = np.tile(np.arange(256, dtype=np.uint8)[:, None], (1, 3))
    lookup = decoder(ramp)
    image = np.uint8([[[0, 0, 0], [64, 64, 64], [180, 180, 180]]])
    result = decode(image, lookup)
    assert result[0, 0] == 0
    np.testing.assert_allclose(result[0, 1:], [64, 180], atol=2)


def test_camera_jpeg_preserves_black_cutouts_and_palette_ranking_uses_five_models():
    native = np.tile(np.arange(64, dtype=np.uint8)[:, None] * 4, (1, 64))
    native[:12] = 0
    table = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO).reshape(256, 3)
    rgb = camera_render(native, table)
    assert rgb.shape == (64, 64, 3) and rgb[:6].max() <= 3
    scores = {k: [[.2, .4], [.7, .9]] for k in ("tiny0", "tiny1", "tiny2", "small0", "small1")}
    scores["small2"] = [[1., 1.], [0., 0.]]
    np.testing.assert_allclose(palette_score(scores), [.3, .8], atol=1e-6)
