import sys
import json
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cloud_candidate import preserve_ir_predictions, check_feedback


class CandidateTests(unittest.TestCase):
    def test_known_failed_run_cannot_generate_another_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            check_feedback(path)
            (path / "official_feedback.json").write_text(json.dumps({"hold_submission": True}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "submission hold"):
                check_feedback(path)

    def test_ir_text_and_geometry_retained_while_eo_changes(self):
        ir, eo = "test/IR/image/test_1.jpg", "test/EO/image/test_1.jpg"
        base = {ir: [{"label": "hotspot", "points": [[0, 0], [10, 10]], "reason": "thermal model reason"}], eo: []}
        data = {ir: [{"label": "hotspot", "points": [[0, 0], [10, 10]], "reason": "uninformed scene prior"}],
                eo: [{"label": "crack", "points": [[0, 0], [10, 10]], "reason": "new EO model"}]}
        preserve_ir_predictions(data, base)
        self.assertEqual(data[ir], base[ir])
        self.assertEqual(data[eo][0]["reason"], "new EO model")
        self.assertIsNot(data[ir], base[ir])

    def test_unexpected_ir_changes_rejected(self):
        key = "test/IR/image/test_1.jpg"
        base = {key: [{"label": "hotspot", "points": [[0, 0], [10, 10]]}]}
        data = {key: [{"label": "solar_panel", "points": [[0, 0], [10, 10]]}]}
        with self.assertRaises(ValueError):
            preserve_ir_predictions(data, base)


if __name__ == "__main__":
    unittest.main()
