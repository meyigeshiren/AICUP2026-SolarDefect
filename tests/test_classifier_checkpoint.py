import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import train_cls
import torch
from infer import ModuleClassifier


class ClassifierCheckpointTests(unittest.TestCase):
    def test_weight_doubles_missed_defect_gradient_and_preserves_normal_gradient(self):
        targets = torch.tensor([1, 0])
        original = torch.tensor([[4.0, -4.0], [-4.0, 4.0]], requires_grad=True)
        weighted = original.detach().clone().requires_grad_(True)
        train_cls.classification_loss(original, targets).backward()
        train_cls.classification_loss(weighted, targets, 2.0).backward()
        torch.testing.assert_close(weighted.grad[0], original.grad[0] * 2)
        torch.testing.assert_close(weighted.grad[1], original.grad[1])
        torch.testing.assert_close(train_cls.classification_loss(original, targets),
                                   torch.nn.functional.cross_entropy(original, targets, label_smoothing=0.05))

    def test_balanced_binary_sampling_preserves_every_rare_defect(self):
        rows = [{'path': f'common_{i}', 'cls': 1, 'cause_cls': 1} for i in range(7)]
        rows += [{'path': 'rare', 'cls': 1, 'cause_cls': 2}]
        sampled = train_cls.anomaly_epoch_rows(rows, balance_causes=True)
        self.assertEqual({r['path'] for r in sampled}, {r['path'] for r in rows})
        self.assertEqual(sum(r['cause_cls'] == 1 for r in sampled), 28)
        self.assertEqual(sum(r['cause_cls'] == 2 for r in sampled), 28)
        self.assertEqual(train_cls.anomaly_epoch_rows(rows), rows * 4)
        self.assertEqual(train_cls.anomaly_epoch_rows([], balance_causes=True), [])

    def test_default_and_binary_model_output_sizes(self):
        with patch.object(train_cls.timm, 'create_model') as create:
            train_cls.make_model('IR', pretrained=False)
            self.assertEqual(create.call_args.kwargs['num_classes'], 5)
            train_cls.make_model('IR', pretrained=False, num_classes=2)
            self.assertEqual(create.call_args.kwargs['num_classes'], 2)

    def test_checkpoint_classes_control_loaded_model_dimensions(self):
        for classes in (train_cls.CLASSES['IR'], ['normal', 'hotspot']):
            with self.subTest(classes=classes):
                model = MagicMock()
                model.to.return_value = model
                model.eval.return_value = model
                checkpoint = {'classes': classes, 'state_dict': {}}
                with patch('torch.load', return_value=checkpoint), \
                     patch('torch.cuda.is_available', return_value=False), \
                     patch.object(train_cls, 'make_model', return_value=model) as make:
                    classifier = ModuleClassifier('fixture.pt', 'IR')
                    make.assert_called_once_with('IR', pretrained=False, num_classes=len(classes),
                                                 backbone=train_cls.DEFAULT_BACKBONE)
                    self.assertEqual(classifier.classes, classes)
                    model.load_state_dict.assert_called_once_with({})

    def test_checkpoint_backbone_is_restored(self):
        model = MagicMock()
        model.to.return_value = model
        model.eval.return_value = model
        checkpoint = {'classes': ['normal', 'hotspot'], 'state_dict': {},
                      'args': {'backbone': 'convnext_small.fb_in22k_ft_in1k'}}
        with patch('torch.load', return_value=checkpoint),              patch('torch.cuda.is_available', return_value=False),              patch.object(train_cls, 'make_model', return_value=model) as make:
            ModuleClassifier('fixture.pt', 'IR')
            make.assert_called_once_with('IR', pretrained=False, num_classes=2,
                                         backbone='convnext_small.fb_in22k_ft_in1k')


class FrameRelativeInputTest(unittest.TestCase):
    def test_reference_level_maps_to_mid_gray(self):
        import numpy as np
        crop = np.full((40, 60, 3), 90, np.uint8)
        x = train_cls.preprocess(crop, 'IR', reference=90.0)
        self.assertEqual(tuple(x.shape), (3, 40, 60))
        mid = (128 / 255 - train_cls.MEAN) / train_cls.STD
        # RGB order after the BGR flip: channel 0 is gray, channels 1-2 are relative views.
        self.assertTrue(np.allclose(x[1].numpy(), mid[1], atol=1e-5))
        self.assertTrue(np.allclose(x[2].numpy(), mid[2], atol=1e-5))

    def test_absolute_input_is_unchanged_without_reference(self):
        import numpy as np
        crop = np.full((8, 8, 3), 90, np.uint8)
        self.assertTrue(np.allclose(train_cls.preprocess(crop, 'IR').numpy(),
                                    train_cls.preprocess(crop.copy(), 'IR', None).numpy()))

    def test_frame_relative_rejects_eo(self):
        import numpy as np
        with self.assertRaises(ValueError):
            train_cls.preprocess(np.zeros((8, 8, 3), np.uint8), 'EO', reference=10.0)
