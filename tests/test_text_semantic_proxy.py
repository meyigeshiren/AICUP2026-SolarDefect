import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from score_vlm_text import aggregate


class SemanticProxyTests(unittest.TestCase):
    def test_negative_sentence_scores_are_preserved_in_the_mean(self):
        metric = aggregate([-0.4, 0.8], ['same', 'same'])
        self.assertAlmostEqual(metric['harmonic_F1'], 0.2)
        self.assertEqual(metric['normalized_text_proxy'], 0.0)

    def test_nonpositive_cause_mean_zeroes_harmonic_score(self):
        metric = aggregate([0.9, -0.1], ['common', 'rare'])
        self.assertEqual(metric['harmonic_F1'], 0.0)

    def test_official_linear_rescale_after_harmonic_mean(self):
        metric = aggregate([0.525], ['one'])
        self.assertAlmostEqual(metric['normalized_text_proxy'], 0.5625)


if __name__ == '__main__':
    unittest.main()
