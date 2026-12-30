"""Regression and integration tests for the existing DSP app and YOLO extension."""
import asyncio
import base64
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

import main

ROOT = Path(__file__).resolve().parents[1]


def coin_image():
    img = np.full((240, 320, 3), 230, dtype=np.uint8)
    cv2.circle(img, (90, 120), 30, (40, 70, 100), -1)
    cv2.circle(img, (220, 120), 30, (40, 70, 100), -1)
    return img


def segment(mode):
    success, data = cv2.imencode(".png", coin_image())
    assert success
    upload = UploadFile(filename="test.png", file=io.BytesIO(data.tobytes()))
    return asyncio.run(main.segment_image(
        file=upload, mode=mode, block_size=31, C=5.0, invert=1,
        morph_op="open", morph_ksize=3, min_area=100, max_area=0,
        remove_bg=0, h_min=0, h_max=180, s_min=50, s_max=255, v_min=50, v_max=255,
    ))


class TestCoinIntegration(unittest.TestCase):
    def test_existing_otsu_route_still_returns_two_coins(self):
        self.assertEqual(segment("coins")["count"], 2)

    def test_yolo_route_returns_instance_cutouts_and_confidence(self):
        image = coin_image()
        masks = []
        for x in (90, 220):
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.circle(mask, (x, 120), 30, 1, -1)
            masks.append(mask)
        fake = {"available": True, "method": "yolo_seg", "count": 2,
                "instance_masks": masks, "combined_mask": np.maximum(*masks) * 255,
                "annotated_image": image, "inference_time_ms": 10.0, "imgsz": 416,
                "instances": [{"id": i, "confidence": .8, "area": int(m.sum()),
                               "bbox": [x-30, 90, 61, 61]}
                              for i, (x, m) in enumerate(zip((90, 220), masks), 1)]}
        # Replace only inference, not the route, image encoding or mask/cutout handling.
        with patch.object(main, "predict_yolo", return_value=fake, create=True):
            result = segment("coins_yolo")
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["objects"][0]["confidence"], .8)
        self.assertEqual(len(result["objects"]), 2)
        png = base64.b64decode(result["objects"][0]["image"].split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(decoded.shape, (61, 61, 4))
        self.assertEqual(decoded[0, 0, 3], 0)
        self.assertEqual(decoded[30, 30, 3], 255)

    def test_yolo_missing_weights_returns_503_not_zero_coins(self):
        with patch.object(main, "predict_yolo", return_value={"available": False, "error": "missing weights"}, create=True):
            with self.assertRaises(HTTPException) as caught:
                segment("coins_yolo")
        self.assertEqual(caught.exception.status_code, 503)

    def test_demo_benchmark_reports_unavailable_model_separately(self):
        with patch.object(main, "predict_yolo", return_value={"available": False, "error": "no model"}):
            result = asyncio.run(main.benchmark_demo())
        self.assertEqual(result["dataset"], "synthetic_demo")
        reports = result["reports"]
        self.assertEqual(set(reports), {"yolo", "yolo-hough-watershed", "hough-watershed"})
        self.assertEqual(reports["hough-watershed"]["summary"]["num_images"], 8)
        for name in ("yolo", "yolo-hough-watershed"):
            self.assertFalse(reports[name]["available"])
            self.assertIsNone(reports[name]["summary"])

    def test_benchmark_prediction_uses_same_accepted_contours(self):
        self.assertTrue(hasattr(main, "segment_array"), "missing shared benchmark pipeline")
        raw = main.segment_array(coin_image(), mode="coins", prediction_only=True)
        self.assertEqual(raw["count"], segment("coins")["count"])
        self.assertEqual(len(raw["instance_masks"]), 2)
        self.assertEqual(raw["combined_mask"].shape, (240, 320))
        self.assertEqual(raw["combined_mask"][120, 90], 255)
        self.assertEqual(raw["combined_mask"][0, 0], 0)


class TestBundledDataset(unittest.TestCase):
    def test_train_validation_demo_have_all_matching_polygon_labels(self):
        for dataset, split, expected in (
            ("coin_seg_dataset", "train", 140),
            ("coin_seg_dataset", "val", 24),
            ("demo_coins", "test", 8),
        ):
            base = ROOT / "data" / dataset
            images = sorted((base / "images" / split).glob("*"))
            labels = sorted((base / "labels" / split).glob("*.txt"))
            self.assertEqual(len(images), expected)
            self.assertEqual({p.stem for p in images}, {p.stem for p in labels})
            for label in labels:
                for line in label.read_text().splitlines():
                    values = line.split()
                    if not values:
                        continue
                    self.assertEqual(values[0], "0")
                    self.assertGreaterEqual(len(values), 7)
                    self.assertEqual((len(values)-1) % 2, 0)
                    self.assertTrue(all(math.isfinite(float(x)) and 0 <= float(x) <= 1 for x in values[1:]))
        self.assertTrue((ROOT / "models/coin_yolo11n_seg.pt").is_file())


if __name__ == "__main__":
    unittest.main()
