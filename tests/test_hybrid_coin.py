"""Hybrid integration tests: deterministic YOLO input, real Hough and watershed."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException

import main


def disk(image, x, y=120, r=30):
    cv2.circle(image, (x, y), r, (60, 130, 180), -1)
    cv2.circle(image, (x, y), r - 1, (25, 40, 50), 2)
    cv2.circle(image, (x, y), r - 6, (100, 155, 200), 2)
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, (x, y), r, 1, -1)
    return mask


def yolo_result(image, masks):
    union = np.zeros(image.shape[:2], np.uint8)
    instances = []
    for i, mask in enumerate(masks, 1):
        union[mask > 0] = 255
        instances.append({
            "id": i, "confidence": .8, "bbox": list(cv2.boundingRect(mask)),
            "area": int(mask.sum()),
        })
    return {"available": True, "method": "yolo_seg", "count": len(masks),
            "instance_masks": masks, "combined_mask": union, "instances": instances,
            "annotated_image": image.copy(), "inference_time_ms": 10.0, "imgsz": 416}


class TestHybridCoin(unittest.TestCase):
    def test_real_hough_splits_merged_yolo_mask_without_background_false_positive(self):
        image = np.full((240, 320, 3), 230, np.uint8)
        first = disk(image, 110)
        second = disk(image, 164)
        disk(image, 265)  # real circular distractor outside YOLO foreground
        merged = first | second
        raw_yolo = yolo_result(image, [merged])
        with patch.object(main, "predict_yolo", return_value=raw_yolo):
            result = main.segment_array(image, mode="coins_hybrid", prediction_only=True)

        self.assertEqual(result.get("method"), "yolo_hough_watershed")
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["marker_counts"]["hough"], 2)
        self.assertEqual(result["marker_counts"]["fallback"], 0)
        self.assertGreater(result["inference_time_ms"], 10.0)
        a, b = result["instance_masks"]
        self.assertFalse(np.any((a > 0) & (b > 0)))
        self.assertTrue(np.array_equal(result["combined_mask"] > 0, merged > 0))
        self.assertEqual(result["combined_mask"][120, 265], 0)
        self.assertNotEqual(bool(a[120, 110]), bool(a[120, 164]))
        # Counting two objects is insufficient: both basins must also match
        # the two independently generated visible coin regions.
        from src.evaluation import compute_instance_metrics
        metrics = compute_instance_metrics(result["instance_masks"], [first, second & ~first])
        self.assertEqual(metrics["instance_f1"], 1.0)
        self.assertGreater(metrics["mean_matched_iou"], .8)

    def test_yolo_fallback_preserves_instances_without_hough_edges(self):
        image = np.full((150, 200, 3), 200, np.uint8)
        masks = []
        for x in (45, 145):
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.circle(mask, (x, 75), 22, 1, -1)
            masks.append(mask)
        raw = yolo_result(image, masks)
        with patch.object(main, "predict_yolo", return_value=raw):
            result = main.segment_array(image, mode="coins_hybrid", prediction_only=True)
        self.assertEqual(result.get("method"), "yolo_hough_watershed")
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["marker_counts"]["hough"], 0)
        self.assertEqual(result["marker_counts"]["fallback"], 2)
        self.assertTrue(np.array_equal(result["combined_mask"], raw["combined_mask"]))

    def test_empty_yolo_foreground_does_not_invent_coins(self):
        image = np.full((240, 320, 3), 230, np.uint8)
        disk(image, 110)
        raw = yolo_result(image, [])
        with patch.object(main, "predict_yolo", return_value=raw):
            result = main.segment_array(image, mode="coins_hybrid", prediction_only=True)
        self.assertEqual(result.get("method"), "yolo_hough_watershed")
        self.assertEqual(result["count"], 0)
        self.assertFalse(np.any(result["combined_mask"]))

    def test_hybrid_missing_model_reports_unavailable(self):
        image = np.zeros((80, 80, 3), np.uint8)
        with patch.object(main, "predict_yolo", return_value={"available": False, "error": "missing model"}):
            result = main.segment_array(image, mode="coins_hybrid", prediction_only=True)
            self.assertFalse(result["available"])
            with self.assertRaises(HTTPException) as caught:
                main.segment_array(image, mode="coins_hybrid")
        self.assertEqual(caught.exception.status_code, 503)

    def test_hybrid_api_includes_mask_steps_and_instance_metadata(self):
        image = np.full((240, 320, 3), 230, np.uint8)
        merged = disk(image, 110) | disk(image, 164)
        with patch.object(main, "predict_yolo", return_value=yolo_result(image, [merged])):
            result = main.segment_array(image, mode="coins_hybrid")
        self.assertEqual(result.get("method"), "yolo_hough_watershed")
        self.assertEqual(result["count"], 2)
        self.assertTrue(result["foreground"].startswith("data:image/png;base64,"))
        self.assertTrue(result["cores"].startswith("data:image/png;base64,"))
        self.assertEqual(result["objects"][0]["marker_source"], "hough")


if __name__ == "__main__":
    unittest.main()
