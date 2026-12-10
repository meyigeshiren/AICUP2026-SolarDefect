import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from resolution import reduce_detail


class ResolutionTests(unittest.TestCase):
    def test_fine_checkerboard_loses_detail_without_changing_shape(self):
        pattern = ((np.indices((32, 32)).sum(0) % 2) * 255).astype(np.uint8)
        image = np.stack([pattern] * 3, axis=-1)
        result = reduce_detail(image, .25)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, image.dtype)
        self.assertLess(result.var(), image.var() * .01)

    def test_constant_color_and_disabled_scale_are_preserved(self):
        image = np.full((17, 23, 3), [22, 97, 201], dtype=np.uint8)
        np.testing.assert_array_equal(reduce_detail(image, .25), image)
        self.assertIs(reduce_detail(image, 1), image)

    def test_invalid_scales_rejected(self):
        for value in (0, -1, 2):
            with self.assertRaises(ValueError):
                reduce_detail(np.zeros((10, 10, 3), np.uint8), value)


if __name__ == "__main__":
    unittest.main()
