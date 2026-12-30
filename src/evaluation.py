"""Quantitative evaluation & benchmarking suite (E1-E4 metrics)."""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def parse_yolo_seg_label(
    label_path: str | Path,
    img_h: int,
    img_w: int,
    strict: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Parse a YOLO segmentation .txt file into (combined_mask, instance_masks).

    An existing empty .txt file is valid (represents a negative image with 0 coins).
    When strict=True (default), a missing .txt file raises FileNotFoundError instead
    of silently returning an empty ground-truth mask.
    """
    combined = np.zeros((img_h, img_w), dtype=np.uint8)
    instances: List[np.ndarray] = []
    p = Path(label_path)
    if not p.exists():
        if strict:
            raise FileNotFoundError(f"Thiếu file nhãn Ground Truth: {p}")
        return combined, instances

    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:  # class_id + at least 3 (x, y) pairs
            continue
        coords = [float(v) for v in parts[1:]]
        pts = np.array(
            [[int(round(coords[i] * img_w)), int(round(coords[i + 1] * img_h))] for i in range(0, len(coords) - 1, 2)],
            dtype=np.int32,
        )
        inst = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(inst, [pts], 1)
        instances.append(inst)
        combined[inst == 1] = 1

    return combined, instances


def compute_pixel_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Compute pixel-level IoU, Dice, Accuracy, Precision, Recall."""
    pred = (pred_mask > 0).astype(np.uint8)
    gt = (gt_mask > 0).astype(np.uint8)

    tp = int(np.logical_and(pred == 1, gt == 1).sum())
    fp = int(np.logical_and(pred == 1, gt == 0).sum())
    fn = int(np.logical_and(pred == 0, gt == 1).sum())
    tn = int(np.logical_and(pred == 0, gt == 0).sum())

    total = tp + fp + fn + tn
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else (1.0 if tp == 0 else 0.0)
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else (1.0 if tp == 0 else 0.0)
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "pixel_iou": round(iou, 4),
        "dice": round(dice, 4),
        "pixel_accuracy": round(acc, 4),
        "pixel_precision": round(prec, 4),
        "pixel_recall": round(rec, 4),
    }


def compute_instance_metrics(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """One-to-one Hungarian matching between predicted and ground-truth instance masks."""
    n_pred = len(pred_masks)
    n_gt = len(gt_masks)
    if n_pred == 0 and n_gt == 0:
        return {"instance_precision": 1.0, "instance_recall": 1.0, "instance_f1": 1.0, "mean_matched_iou": 1.0}
    if n_pred == 0 or n_gt == 0:
        return {"instance_precision": 0.0, "instance_recall": 0.0, "instance_f1": 0.0, "mean_matched_iou": 0.0}

    iou_matrix = np.zeros((n_pred, n_gt), dtype=np.float32)
    for i, pm in enumerate(pred_masks):
        p_bin = pm > 0
        for j, gm in enumerate(gt_masks):
            g_bin = gm > 0
            inter = np.logical_and(p_bin, g_bin).sum()
            union = np.logical_or(p_bin, g_bin).sum()
            iou_matrix[i, j] = inter / union if union > 0 else 0.0

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_ious = [float(iou_matrix[r, c]) for r, c in zip(row_ind, col_ind) if iou_matrix[r, c] >= iou_threshold]
    tp = len(matched_ious)
    prec = tp / n_pred
    rec = tp / n_gt
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "instance_precision": round(prec, 4),
        "instance_recall": round(rec, 4),
        "instance_f1": round(f1, 4),
        "mean_matched_iou": round(mean_iou, 4),
    }


def compute_counting_metrics(pred_counts: List[int], gt_counts: List[int]) -> Dict[str, float]:
    """Compute MAE, RMSE, and Exact Count Accuracy."""
    if not gt_counts:
        return {"mae": 0.0, "rmse": 0.0, "exact_count_accuracy": 0.0}
    p = np.array(pred_counts, dtype=np.float64)
    g = np.array(gt_counts, dtype=np.float64)
    mae = float(np.mean(np.abs(p - g)))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    exact = float(np.mean(p == g))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "exact_count_accuracy": round(exact, 4),
    }


def evaluate_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    predictor_fn: Callable[[np.ndarray], Dict[str, Any]],
    method_name: str,
    export_dir: str | Path | None = None,
    allow_missing_labels: bool = False,
) -> Dict[str, Any]:
    """Evaluate a predictor on a directory of test images and YOLO segmentation labels."""
    img_dir = Path(images_dir)
    lbl_dir = Path(labels_dir)
    image_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    )

    if not allow_missing_labels:
        missing = [f"{p.stem}.txt" for p in image_paths if not (lbl_dir / f"{p.stem}.txt").exists()]
        if missing:
            preview = ", ".join(missing[:8])
            suffix = f" (và {len(missing) - 8} file khác)" if len(missing) > 8 else ""
            raise FileNotFoundError(
                f"Thiếu {len(missing)}/{len(image_paths)} file nhãn trong '{lbl_dir}': {preview}{suffix}."
            )

    per_image: List[Dict[str, Any]] = []
    pred_counts: List[int] = []
    gt_counts: List[int] = []
    times_ms: List[float] = []

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_combined, gt_instances = parse_yolo_seg_label(lbl_path, h, w, strict=not allow_missing_labels)

        res = predictor_fn(img)
        if res.get("available") is False:
            return {"method": method_name, "available": False, "error": res.get("error", "Model unavailable")}

        pix = compute_pixel_metrics(res["combined_mask"], gt_combined)
        inst = compute_instance_metrics(res["instance_masks"], gt_instances)

        p_cnt = int(res["count"])
        g_cnt = len(gt_instances)
        pred_counts.append(p_cnt)
        gt_counts.append(g_cnt)
        times_ms.append(float(res["inference_time_ms"]))

        per_image.append(
            {
                "image": img_path.name,
                "gt_count": g_cnt,
                "pred_count": p_cnt,
                "count_error": abs(p_cnt - g_cnt),
                "inference_time_ms": float(res["inference_time_ms"]),
                **pix,
                **inst,
            }
        )

    if not per_image:
        return {"method": method_name, "available": True, "num_images": 0, "summary": {}, "per_image": []}

    df = pd.DataFrame(per_image)
    mean_time = float(np.mean(times_ms))
    summary = {
        "method": method_name,
        "num_images": len(per_image),
        "pixel_iou": round(float(df["pixel_iou"].mean()), 4),
        "dice": round(float(df["dice"].mean()), 4),
        "pixel_precision": round(float(df["pixel_precision"].mean()), 4),
        "pixel_recall": round(float(df["pixel_recall"].mean()), 4),
        "instance_precision": round(float(df["instance_precision"].mean()), 4),
        "instance_recall": round(float(df["instance_recall"].mean()), 4),
        "instance_f1": round(float(df["instance_f1"].mean()), 4),
        **compute_counting_metrics(pred_counts, gt_counts),
        "mean_time_ms": round(mean_time, 2),
        "median_time_ms": round(float(np.median(times_ms)), 2),
        "std_time_ms": round(float(np.std(times_ms)), 2),
        "fps": round(1000.0 / mean_time, 2) if mean_time > 0 else 0.0,
    }

    if export_dir is not None:
        out = Path(export_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{method_name}_per_image.csv", index=False)
        (out / f"{method_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {"method": method_name, "available": True, "summary": summary, "per_image": per_image}
