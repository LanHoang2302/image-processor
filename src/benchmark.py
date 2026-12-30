"""Benchmark the actual DSP Studio coin modes against YOLO instance segmentation."""
from pathlib import Path

from src.evaluation import evaluate_dataset

ROOT = Path(__file__).resolve().parents[1]
DEMO_IMAGES = ROOT / "data/demo_coins/images/test"
DEMO_LABELS = ROOT / "data/demo_coins/labels/test"
METHODS = {"yolo": "coins_yolo", "yolo-hough-watershed": "coins_hybrid",
           "hough-watershed": "coins_touching"}
# Keep the old Otsu baseline available explicitly, outside the three primary methods.
ALL_METHODS = {**METHODS, "otsu": "coins"}


def benchmark_dataset(images_dir=DEMO_IMAGES, labels_dir=DEMO_LABELS,
                      methods=tuple(METHODS), export_dir=None,
                      conf=0.35, iou=0.45, weights=None, allow_missing_labels=False):
    # Local import avoids a cycle with the optional FastAPI benchmark endpoint.
    from main import segment_array
    from src.yolo_seg import YOLOCoinCounter

    custom_model = YOLOCoinCounter(weights_path=str(weights)) if weights else None
    reports = {}
    for method in methods:
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown benchmark method: {method}")

        def predict(image, selected=method):
            return segment_array(image, mode=ALL_METHODS[selected], prediction_only=True,
                                 yolo_conf=conf, yolo_iou=iou,
                                 yolo_predictor=custom_model.predict if custom_model is not None else None)

        reports[method] = evaluate_dataset(
            images_dir, labels_dir, predict, method, export_dir,
            allow_missing_labels=allow_missing_labels,
        )
    return reports
