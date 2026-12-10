"""Metric regression cases from the official kit, without downloading BERT."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import evaluate, iou, match, tiou_image, to_poly
from diagnose import diagnose


def obj(label="crack", points=None, group="A", reason="example"):
    return {"label": label, "points": points or [[0, 0], [10, 10]],
            "group": group, "reason": reason}


class FixedScorer:
    def score_many(self, reasons, refs):
        return [float(r) for r in reasons]


class MetricTests(unittest.TestCase):
    def test_matching_bounds_preserves_dense_greedy_order(self):
        gts = [None, to_poly([[0, 0], [7, 7]]), to_poly([[2, 2], [8, 8]]), to_poly([[20, 0], [40, 20]])]
        preds = [to_poly([[7, 0], [14, 7]]), to_poly([[1, 1], [8, 8]]), None,
                 to_poly([[20, 0], [40, 20]]), to_poly([[20, 0], [40, 20]])]
        candidates = sorted((-overlap, i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)
                            if (overlap := iou(g, p)[0]) >= .5)
        expected = []
        for _, i, j in candidates:
            if all(a != i and b != j for a, b in expected):
                expected.append((i, j))
        self.assertEqual(match(gts, preds), expected)

    def test_official_tiou_example(self):
        gs = [to_poly([[0, 0], [10, 10]]), to_poly([[10, 0], [20, 10]])]
        ps = [to_poly([[0, 0], [8, 10]]), to_poly([[0, 0], [5, 10]]),
              to_poly([[5, 0], [30, 10]])]
        recall, precision = tiou_image(gs, ps)
        self.assertAlmostEqual(recall, 1.04)
        self.assertAlmostEqual(precision, 1.12)
        result = evaluate({"im": [obj(points=[[0, 0], [10, 10]]), obj(points=[[10, 0], [20, 10]])]},
                          {"im": [obj(points=[[0, 0], [8, 10]]), obj(points=[[0, 0], [5, 10]]),
                                  obj(points=[[5, 0], [30, 10]])]}, text=False)
        self.assertAlmostEqual(result["TIoU_crack"], 0.43462686567164177)

    def test_duplicate_and_invalid_count_in_denominator(self):
        gt = {"im": [obj()]}
        pred = {"im": [obj(), obj(), obj(points=[[0, 0], [0, 0]])]}
        self.assertAlmostEqual(evaluate(gt, pred, text=False)["F1_TIoU"], 0.5)

    def test_matching_is_gt_then_prediction_on_ties(self):
        poly = to_poly([[0, 0], [10, 10]])
        self.assertEqual(match([poly, poly], [poly, poly]), [(0, 0), (1, 1)])

    def test_missing_cause_zeroes_text(self):
        gt = {"a": [obj(group="A")], "b": [obj(group="B")]}
        pred = {"a": [obj(reason="0.8")]}
        r = evaluate(gt, pred, scorer=FixedScorer())
        self.assertEqual(r["F1_TEXT"], 0)
        self.assertEqual(r["per_category"]["B"], (None, 0))

    def test_official_text_harmonic_example(self):
        gt, pred = {}, {}
        for i, (cat, value) in enumerate([("A", .8), ("A", .6), ("A", 0), ("B", .7), ("B", .5)]):
            gt[str(i)] = [obj(group=cat)]
            pred[str(i)] = [obj(reason=str(value))]
        self.assertAlmostEqual(evaluate(gt, pred, scorer=FixedScorer())["F1_TEXT"], .5625)

    def test_diagnose_separates_classification_from_geometry(self):
        r = diagnose({"im": [obj(group="C_surface")]}, {"im": [obj(label="solar_panel")]})
        self.assertEqual(r["confusion_gt_to_prediction"]["crack"]["solar_panel"], 1)
        self.assertEqual(r["metrics"]["class_agnostic_geometry_F1"], 1)
        self.assertEqual(r["unmatched_inferred_causes"], ["C_surface"])


if __name__ == "__main__":
    unittest.main()
