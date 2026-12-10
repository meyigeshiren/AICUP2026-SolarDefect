import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train_vlm import completion_labels, proxy_metrics


class CompletionLabelTests(unittest.TestCase):
    def test_visual_prompt_and_padding_never_contribute_loss(self):
        marker = [101, 102, 103]
        ids = torch.tensor([[4, 77, 77, 77, *marker, 12, 13, 99, 0],
                            [4, 77, *marker, 42, 99, 0, 0, 0, 0]])
        attention = torch.tensor([[1] * 10 + [0], [1] * 7 + [0] * 4])
        labels = completion_labels(ids, attention, marker)
        self.assertEqual(labels[0].tolist(), [-100] * 7 + [12, 13, 99, -100])
        self.assertEqual(labels[1].tolist(), [-100] * 5 + [42, 99] + [-100] * 4)
        self.assertFalse(bool((labels == 77).any()))

    def test_only_last_assistant_turn_is_supervised(self):
        ids = torch.tensor([[1, 2, 8, 99, 6, 1, 2, 9, 99]])
        labels = completion_labels(ids, torch.ones_like(ids), [1, 2])
        self.assertEqual(labels.tolist(), [[-100] * 7 + [9, 99]])

    def test_missing_assistant_marker_is_an_error(self):
        ids = torch.tensor([[4, 77, 8, 99]])
        with self.assertRaisesRegex(ValueError, 'marker missing'):
            completion_labels(ids, torch.ones_like(ids), [1, 2])

    def test_empty_completion_is_an_error(self):
        ids = torch.tensor([[4, 1, 2]])
        with self.assertRaisesRegex(ValueError, 'Empty assistant'):
            completion_labels(ids, torch.ones_like(ids), [1, 2])

    def test_high_micro_accuracy_does_not_hide_a_missing_cause(self):
        rows = [dict(inferred_cause='common', correct_group=True, correct_raw_group=True, reason='x') for _ in range(9)]
        rows.append(dict(inferred_cause='rare', correct_group=False, correct_raw_group=False, reason='x'))
        metric = proxy_metrics(rows)
        self.assertEqual(metric['group_accuracy'], 0.9)
        self.assertEqual(metric['group_harmonic_recall'], 0.0)
        self.assertTrue(metric['hold_submission'])

    def test_harmonic_cause_recall_differs_from_micro_accuracy(self):
        rows = [dict(inferred_cause='a', correct_group=value, correct_raw_group=value, reason='x') for value in [True, True, False, False]]
        rows.append(dict(inferred_cause='b', correct_group=True, correct_raw_group=True, reason='x'))
        metric = proxy_metrics(rows)
        self.assertAlmostEqual(metric['group_harmonic_recall'], 2 / 3)
        self.assertEqual(metric['group_accuracy'], 0.6)
        self.assertNotEqual(metric['group_accuracy'], metric['group_harmonic_recall'])
        self.assertFalse(metric['hold_submission'])

    def test_no_validation_records_cannot_claim_a_score(self):
        with self.assertRaisesRegex(ValueError, 'No validation'):
            proxy_metrics([])


if __name__ == '__main__':
    unittest.main()
