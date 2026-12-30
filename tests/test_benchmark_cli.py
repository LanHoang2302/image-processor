"""Tests the real CLI exporting metrics for the original DSP algorithms."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestBenchmarkCLI(unittest.TestCase):
    def test_dataset_audit_rejects_invalid_polygon(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder)
            (dataset / "images/train").mkdir(parents=True)
            (dataset / "labels/train").mkdir(parents=True)
            (dataset / "images/train/coin.png").write_bytes(b"invalid image")
            (dataset / "labels/train/coin.txt").write_text("0 0.1 0.2 1.5 0.5 0.4 0.5")
            config = dataset / "data.yaml"
            config.write_text("train: images/train\nnames: {0: coin}\n")
            run = subprocess.run(
                [sys.executable, str(ROOT / "scripts/audit_dataset.py"), "--data", str(config)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(run.returncode, 0)

    def test_two_traditional_methods_export_eight_demo_images(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_benchmark.py"),
                 "--methods", "otsu", "hough-watershed", "--export", folder],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for method in ("otsu", "hough-watershed"):
                summary = json.loads((Path(folder) / f"{method}_summary.json").read_text())
                self.assertEqual(summary["num_images"], 8)
                self.assertGreaterEqual(summary["pixel_iou"], 0)
                self.assertLessEqual(summary["pixel_iou"], 1)
                self.assertTrue((Path(folder) / f"{method}_per_image.csv").is_file())


if __name__ == "__main__":
    unittest.main()
