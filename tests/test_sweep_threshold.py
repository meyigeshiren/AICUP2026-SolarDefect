import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ThresholdTests(unittest.TestCase):
    def test_selects_tiou_improvement_without_changing_ir(self):
        key, ir = "test/EO/image/train_1.jpg", "test/IR/image/train_1.jpg"
        quad = [[0, 0], [10, 10]]
        gt = {key: [{"label": "crack", "points": quad, "reason": "表面破損", "group": "C_surface"}],
              ir: [{"label": "hotspot", "points": quad, "reason": "旁路異常", "group": "H_bypass"}]}
        baseline = {key: [{"label": "solar_panel", "points": quad}],
                    ir: [{"label": "hotspot", "points": quad}]}
        pred = {key: [{"label": "solar_panel", "points": quad, "score": .2}], ir: baseline[ir]}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, data in [("gt", gt), ("pred", pred), ("baseline", baseline)]:
                (d / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
            subprocess.run([sys.executable, str(ROOT / "src/sweep_threshold.py"),
                            "--gt", str(d / "gt.json"), "--pred", str(d / "pred.json"),
                            "--baseline", str(d / "baseline.json"), "--out", str(d / "report.json"),
                            "--thresholds", "0.1,0.5"], check=True, capture_output=True)
            report = json.loads((d / "report.json").read_text())
            self.assertTrue(report["improved"])
            self.assertEqual(report["best"]["threshold"], .1)
            selected = json.loads(Path(report["selected_prediction"]).read_text())
            self.assertEqual(selected[ir], baseline[ir])
            self.assertEqual(selected[key][0]["label"], "crack")


if __name__ == "__main__":
    unittest.main()
