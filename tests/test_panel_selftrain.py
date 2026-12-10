import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panel_mask_fusion import MaskTile, geometry_metrics, native_probability_tiles, refine
from panel_selftrain import prepare, stable_links, trustworthy_crop
from replay_eo_panel_incumbent import audit, v25_outlines


def module(x=10, y=10, score=0.95):
    return {"label": "solar_panel", "score": score,
            "points": [[x, y], [x + 10, y], [x + 10, y + 12], [x, y + 12]]}


def pair(a, b):
    return {"a": a, "b": b, "eo_inliers": 120, "ir_inliers": 30, "H": np.eye(3).tolist(),
            "H_eo": None}


class TestPanelData(unittest.TestCase):
    def test_matches_require_real_registration_unique_frames_and_confidence(self):
        raw = {"a": [module(), module(35)], "b": [module(), module(35, score=.6)]}
        good, counts = stable_links(raw, [pair("a", "b")], "IR", .85, .75)
        self.assertEqual(dict(good), {"a": {0}, "b": {0}})
        self.assertEqual(counts["valid_tracks"], 1)
        self.assertFalse(stable_links(raw, [pair("a", "b")], "EO", .85, .75)[0])
        self.assertFalse(stable_links(raw, [dict(pair("a", "b"), ir_inliers=2)], "IR", .85, .75)[0])
        raw["b"].append(module())
        self.assertFalse(stable_links(raw, [pair("a", "b")], "IR", .85, .75)[0])

    def test_trusted_crop_excludes_unknown_proposals(self):
        raw = [module(30), module(47)]
        bounds, shapes = trustworthy_crop(raw, {0}, (80, 60))
        self.assertLessEqual(bounds[2], 47)
        self.assertEqual(len(shapes), 1)
        self.assertEqual(shapes[0].area, 120)
        self.assertIsNone(trustworthy_crop([module(), module()], {0}, (80, 60)))

    def test_prepare_preserves_causes_and_holds_out_teacher(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            groups = root / "supplement/SolarDefectDataset_supplement/train_groups.csv"
            groups.parent.mkdir(parents=True)
            with groups.open("w", newline="") as out:
                csv.writer(out).writerows([("frame_id", "group"), ("train_a", "G01"), ("train_b", "G03")])
            raw, annotations = {}, root / "9_16_train_set/train/IR"
            for d in (annotations / "label", annotations / "image", root / "9_30_test_set/test/IR/image"):
                d.mkdir(parents=True)
            for stem in ("train_a", "train_b"):
                cause = dict(module(), label="hotspot", reason="旁路")
                meta = {"imageWidth": 640, "imageHeight": 512, "shapes": [module(40), cause]}
                (annotations / "label" / (stem + ".json")).write_text(json.dumps(meta), encoding="utf-8")
                cv2.imwrite(str(annotations / "image" / (stem + ".jpg")), np.full((512, 640, 3), 100, np.uint8))
            for name in ("a.jpg", "b.jpg"):
                raw["test/IR/image/" + name] = [module()]
                cv2.imwrite(str(root / "9_30_test_set/test/IR/image" / name), np.full((512, 640, 3), 90, np.uint8))
            r, s, p = [root / n for n in ("raw.json", "split.json", "pairs.json")]
            r.write_text(json.dumps(raw))
            s.write_text(json.dumps({"train_groups": ["G01"]}))
            p.write_text(json.dumps([pair("a.jpg", "b.jpg")]))
            args = SimpleNamespace(mod="IR", data=root, out=root / "prepared", teacher_raw=r,
                                   teacher_split=s, holdout="G03", confidence=.85, min_iou=.75,
                                   palette_probability=1, seed=0, pairs=p)
            prepare(args)
            summary = json.loads((args.out / "manifest.json").read_text())
            self.assertEqual(summary["inferred_official_causes"]["train"]["H_bypass"], 1)
            self.assertEqual(summary["official_frames"]["val"], ["train_b"])
            self.assertEqual(summary["stats"]["augmented_frames"], 1)
            self.assertEqual(summary["stats"]["pseudo_labels"], 2)
            self.assertEqual(len((args.out / "labels/train/train_a.txt").read_text().splitlines()), 2)
            args.holdout, args.out = "G01", root / "leak"
            with self.assertRaisesRegex(ValueError, "Teacher trained"):
                prepare(args)
            self.assertFalse(args.out.exists())


class TestPanelMaskFusion(unittest.TestCase):
    def test_v25_outline_filters_and_normal_only_audit(self):
        crack = dict(module(), label="crack", score=.50, reason="外力")
        rows = [crack, module(), module(40, score=.25), module(70, score=.24)]
        result = v25_outlines(rows)
        self.assertEqual([o["label"] for o in result], ["solar_panel", "crack"])
        self.assertEqual(result[0]["points"], rows[2]["points"])
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = [Path(tmp) / f for f in ("a.json", "b.json")]
            key = "test/EO/image/test_001.jpg"
            base.write_text(json.dumps({key: rows[:2]}))
            new = [crack.copy(), dict(rows[1], points=module(12)["points"])]
            cand.write_text(json.dumps({key: new}))
            args = SimpleNamespace(base=base, candidate=cand)
            self.assertEqual(audit(args)["counts"]["EO_normal_geometry_changes"], 1)
            new[0]["points"] = module(13)["points"]
            cand.write_text(json.dumps({key: new}))
            with self.assertRaisesRegex(ValueError, "Protected object changed"):
                audit(args)

    def test_inverse_flips_are_native(self):
        orig = MaskTile(2, 4, np.array([[0.2, 0.7, 0.8], [0.1, 0.5, 0.9]]), .91)
        for flip in ("orig", "h", "v", "hv"):
            with self.subTest(flip=flip):
                t = orig.unflip(flip, (30, 17))
                restored = t.unflip(flip, (30, 17))
                self.assertEqual(restored.bounds, orig.bounds)
                self.assertTrue(np.array_equal(restored.probs, orig.probs))

    def test_native_mask_probabilities_match_ultralytics_binarization(self):
        import torch
        from ultralytics.utils.ops import process_mask_native
        generator = torch.Generator().manual_seed(19)
        for size in ((83, 57), (60, 80), (84, 64)):
            with self.subTest(size=size):
                w, h = size
                proto = torch.randn(3, 16, 20, generator=generator)
                pred = torch.zeros(2, 9)
                pred[:, 6:] = torch.randn(2, 3, generator=generator)
                boxes = torch.tensor([[1.2, 3.0, w - 1.2, h - 3.9], [10., 2.1, w / 2, h / 2]])
                reference = process_mask_native(proto, pred[:, 6:], boxes, (h, w)).numpy()
                tiles = native_probability_tiles(proto, pred, boxes, size)
                restored = np.zeros_like(reference)
                for i, t in enumerate(tiles):
                    x1, y1, x2, y2 = t.bounds
                    self.assertTrue(((t.probs > 0) & (t.probs < 1)).all())
                    restored[i, y1:y2, x1:x2] = t.probs > .5
                np.testing.assert_array_equal(reference, restored)
        self.assertEqual(native_probability_tiles(proto, pred[:0], boxes[:0], size), [])

    def test_only_matched_geometry_changes_and_new_panels_need_two_votes(self):
        old = [dict(module(), label="hotspot", reason="paired"), module(60, 30)]
        p = np.full((13, 11), .9, dtype=np.float32)
        tile, extra = MaskTile(11, 10, p, .93), MaskTile(40, 20, p, .99)
        candidates = [(1, [tile, extra]), (2, [tile, extra])]
        changed, counts = refine(old, candidates, (100, 80), .55, .2, 0, False)
        self.assertEqual(len(changed), 2)
        self.assertEqual(changed[0]["reason"], "paired")
        self.assertEqual(changed[1], old[1])
        self.assertEqual(counts["refined_hotspot"], 1)
        normal_only, _ = refine(old, candidates, (100, 80), .55, .2, 0, False, ["solar_panel"])
        self.assertEqual(normal_only, old)
        single, _ = refine(old, candidates[:1], (100, 80), .55, .2, 0, True)
        self.assertEqual(len(single), 2)
        multiple, _ = refine(old, candidates, (100, 80), .55, .2, 0, True)
        self.assertEqual([r["label"] for r in multiple], ["hotspot", "solar_panel", "solar_panel"])
        self.assertEqual(geometry_metrics({"k": old}, {"k": old})["all_module_F1_TIoU"], 1)


if __name__ == "__main__":
    unittest.main()
