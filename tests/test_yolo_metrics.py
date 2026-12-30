"""Imported metric and YOLO mask tests, adapted to the FastAPI coin pipeline."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src.evaluation import (
    compute_counting_metrics,
    compute_instance_metrics,
    compute_pixel_metrics,
    evaluate_dataset,
    parse_yolo_seg_label,
)
import main
from src.yolo_seg import YOLOCoinCounter, _clean_instance_mask, _ensure_bgr, _is_degenerate_rect_mask


def _make_coin_image(n_circles: int = 3) -> np.ndarray:
    img = np.full((360, 480, 3), 230, dtype=np.uint8)
    spots = [(110, 180, 42), (240, 180, 42), (370, 180, 42)]
    for cx, cy, r in spots[:n_circles]:
        cv2.circle(img, (cx, cy), r, (70, 145, 195), -1)
        cv2.circle(img, (cx, cy), r, (35, 35, 35), 2)
    return img


def _encode_png_bytes(img: np.ndarray) -> io.BytesIO:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return io.BytesIO(buf.tobytes())


class TestEvaluationMetrics(unittest.TestCase):
    def test_pixel_metrics_exact_and_partial(self):
        gt = np.zeros((10, 10), dtype=np.uint8)
        gt[2:6, 2:6] = 1
        exact = compute_pixel_metrics(gt, gt)
        self.assertEqual(exact["pixel_iou"], 1.0)
        self.assertEqual(exact["dice"], 1.0)
        self.assertEqual(exact["pixel_accuracy"], 1.0)

        empty_both = compute_pixel_metrics(np.zeros((5, 5), np.uint8), np.zeros((5, 5), np.uint8))
        self.assertEqual(empty_both["pixel_iou"], 1.0)
        self.assertEqual(empty_both["dice"], 1.0)

        pred = np.zeros((10, 10), dtype=np.uint8)
        pred[2:6, 4:8] = 1  # 8 px overlap, 24 px union
        partial = compute_pixel_metrics(pred, gt)
        self.assertAlmostEqual(partial["pixel_iou"], 8 / 24, places=4)
        self.assertAlmostEqual(partial["dice"], 16 / 32, places=4)

    def test_instance_metrics_hungarian(self):
        m1 = np.zeros((20, 20), dtype=np.uint8)
        m1[2:8, 2:8] = 1
        m2 = np.zeros((20, 20), dtype=np.uint8)
        m2[11:17, 11:17] = 1
        m3 = np.zeros((20, 20), dtype=np.uint8)
        m3[2:8, 12:18] = 1

        res = compute_instance_metrics([m1, m2], [m2, m1])
        self.assertEqual(res["instance_f1"], 1.0)
        self.assertEqual(res["mean_matched_iou"], 1.0)

        miss = compute_instance_metrics([m1, m3], [m1, m2])
        self.assertAlmostEqual(miss["instance_precision"], 0.5, places=4)
        self.assertAlmostEqual(miss["instance_recall"], 0.5, places=4)
        self.assertAlmostEqual(miss["instance_f1"], 0.5, places=4)

        self.assertEqual(compute_instance_metrics([], [])["instance_f1"], 1.0)
        self.assertEqual(compute_instance_metrics([], [m1])["instance_f1"], 0.0)

    def test_counting_metrics(self):
        res = compute_counting_metrics([3, 5, 4], [3, 4, 6])
        self.assertAlmostEqual(res["mae"], 1.0, places=4)
        self.assertAlmostEqual(res["rmse"], np.sqrt((0 + 1 + 4) / 3), places=4)
        self.assertAlmostEqual(res["exact_count_accuracy"], 1 / 3, places=4)

    def test_parse_yolo_seg_label(self):
        with tempfile.TemporaryDirectory() as td:
            lbl = Path(td) / "sample.txt"
            lbl.write_text("0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\nbad line\n", encoding="utf-8")
            combined, instances = parse_yolo_seg_label(lbl, 100, 100)
            self.assertEqual(len(instances), 1)
            self.assertGreater(int(combined.sum()), 1400)

            empty_lbl = Path(td) / "empty.txt"
            empty_lbl.write_text("", encoding="utf-8")
            comb_e, inst_e = parse_yolo_seg_label(empty_lbl, 100, 100, strict=True)
            self.assertEqual(len(inst_e), 0)
            self.assertEqual(int(comb_e.sum()), 0)

            with self.assertRaises(FileNotFoundError):
                parse_yolo_seg_label(Path(td) / "missing.txt", 100, 100, strict=True)

            comb_m, inst_m = parse_yolo_seg_label(Path(td) / "missing.txt", 100, 100, strict=False)
            self.assertEqual(len(inst_m), 0)
            self.assertEqual(int(comb_m.sum()), 0)

    def test_evaluate_dataset_raises_on_missing_labels(self):
        with tempfile.TemporaryDirectory() as td:
            img_dir = Path(td) / "images"
            lbl_dir = Path(td) / "labels"
            img_dir.mkdir()
            lbl_dir.mkdir()
            cv2.imwrite(str(img_dir / "coin_a.png"), _make_coin_image(1))

            with self.assertRaises(FileNotFoundError):
                evaluate_dataset(img_dir, lbl_dir, lambda im: main.segment_array(im, mode="coins", prediction_only=True), "trad")

            res = evaluate_dataset(
                img_dir,
                lbl_dir,
                lambda im: main.segment_array(im, mode="coins", prediction_only=True),
                "trad",
                allow_missing_labels=True,
            )
            self.assertEqual(res["summary"]["num_images"], 1)


class TestYOLOWrapperHelpers(unittest.TestCase):
    def test_ensure_bgr(self):
        gray = np.zeros((16, 16), dtype=np.uint8)
        bgra = np.zeros((16, 16, 4), dtype=np.uint8)
        self.assertEqual(_ensure_bgr(gray).shape, (16, 16, 3))
        self.assertEqual(_ensure_bgr(bgra).shape, (16, 16, 3))

    def test_clean_instance_mask_removes_speckles(self):
        m = np.zeros((60, 60), dtype=np.uint8)
        cv2.circle(m, (30, 30), 12, 1, -1)
        m[2:4, 2:4] = 1  # tiny 4px speckle
        cleaned = _clean_instance_mask(m)
        self.assertEqual(int(cleaned[2:4, 2:4].sum()), 0)
        self.assertGreater(int(cleaned.sum()), 400)

    def test_rectangular_false_positive_guard(self):
        # Solid interior rectangle -> rejected
        rect = np.ones((40, 20), dtype=np.uint8)
        self.assertTrue(_is_degenerate_rect_mask(rect, [100, 100, 20, 40], 800, 480, 640))

        # Interior thin gap strip (like #25 between red cards) -> rejected
        strip = np.zeros((42, 22), dtype=np.uint8)
        strip[1:41, 1:21] = 1
        self.assertTrue(_is_degenerate_rect_mask(strip, [200, 100, 22, 42], int(strip.sum()), 480, 640))

        # Normal interior circle -> kept
        circle = np.zeros((60, 60), dtype=np.uint8)
        cv2.circle(circle, (30, 30), 29, 1, -1)
        self.assertFalse(_is_degenerate_rect_mask(circle, [150, 150, 60, 60], int(circle.sum()), 480, 640))

        # Edge-cropped coin (half circle on border) -> kept
        half = np.zeros((60, 28), dtype=np.uint8)
        cv2.circle(half, (0, 30), 28, 1, -1)
        self.assertFalse(_is_degenerate_rect_mask(half, [0, 150, 28, 60], int(half.sum()), 480, 640))

    def test_missing_weights_returns_unavailable(self):
        counter = YOLOCoinCounter(weights_path="models/__does_not_exist__.pt")
        res = counter.predict(_make_coin_image(1))
        self.assertFalse(res["available"])
        self.assertEqual(res["count"], 0)
        self.assertIn("Không tìm thấy", res["error"])
