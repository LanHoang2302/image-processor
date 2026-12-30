"""YOLO Instance Segmentation wrapper for Coin Counting."""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COIN_WEIGHTS = PROJECT_ROOT / "models" / "coin_yolo11n_seg.pt"


def _resolve_weights_path(weights_path: Optional[str]) -> str:
    """Resolve weights path relative to CWD or project root."""
    if weights_path is None or weights_path.strip() == "" or weights_path.strip().lower() == "auto":
        if DEFAULT_COIN_WEIGHTS.exists():
            return str(DEFAULT_COIN_WEIGHTS)
        return str(DEFAULT_COIN_WEIGHTS)

    raw = weights_path.strip()
    p = Path(raw)
    if p.exists():
        return str(p)
    rel_to_root = PROJECT_ROOT / raw
    if rel_to_root.exists():
        return str(rel_to_root)
    return raw


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Ensure input image is a 3-channel uint8 BGR array."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    return image


def _clean_instance_mask(mask_bin: np.ndarray) -> np.ndarray:
    """Remove tiny disconnected speckle blobs from a single instance mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    if num_labels <= 2:
        return mask_bin
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) else 0
    if max_area <= 0:
        return mask_bin
    # Keep the main body and any substantial piece (>= 15% of largest component and >= 24 px)
    keep_thresh = max(24, int(0.15 * max_area))
    cleaned = np.zeros_like(mask_bin)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= keep_thresh:
            cleaned[labels == lbl] = 1
    return cleaned


def _is_degenerate_rect_mask(
    mask_bin: np.ndarray,
    bbox: List[int],
    area: int,
    img_h: int,
    img_w: int,
) -> bool:
    """Reject sharp-cornered rectangular background artifacts that cannot be coins.

    Preserves edge-cropped coins (touching image border) and tilted/partially
    occluded coins while rejecting unrounded rectangular patches (e.g. gaps
    between display cards or wood-grain rectangles).
    """
    x, y, bw, bh = bbox
    box_area = bw * bh
    if bw <= 0 or bh <= 0 or box_area <= 0:
        return True
    extent = area / float(box_area)
    aspect = min(bw, bh) / float(max(bw, bh))
    touches_edge = x <= 2 or y <= 2 or (x + bw) >= (img_w - 2) or (y + bh) >= (img_h - 2)

    # Pure solid rectangle (virtually no rounded corners at all)
    if extent >= 0.96:
        return True
    # Interior rectangular strip / patch not clipped by image boundary
    if not touches_edge and (extent >= 0.92 or (aspect < 0.55 and extent >= 0.85)):
        return True
    return False


class YOLOCoinCounter:
    """Wrapper around Ultralytics YOLO Segmentation model."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: Optional[int] = None,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = _resolve_weights_path(weights_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz: Optional[int] = int(imgsz) if imgsz is not None else None
        self.device = device
        self._model = None
        self._load_error: Optional[str] = None
        self._load_warning: Optional[str] = None
        self._weights_mtime: Optional[float] = None
        self._resolved_imgsz: int = self.imgsz or 416

    def _current_mtime(self) -> Optional[float]:
        p = Path(self.weights_path)
        if p.exists() and p.is_file():
            return p.stat().st_mtime
        return None

    def _infer_model_imgsz(self) -> int:
        """Match inference imgsz to the checkpoint's training imgsz when available."""
        if self.imgsz is not None:
            return self.imgsz
        try:
            ckpt = getattr(self._model, "ckpt", None) or {}
            train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else None
            if isinstance(train_args, dict):
                sz = train_args.get("imgsz")
                if isinstance(sz, (int, float)) and 160 <= int(sz) <= 1280:
                    return int(sz)
        except Exception:
            pass
        return 416

    def load(self) -> bool:
        """Lazy-load the Ultralytics YOLO model (auto-reloads if weights file changed)."""
        cur_mtime = self._current_mtime()
        if self._model is not None and cur_mtime == self._weights_mtime:
            return True

        self._model = None
        self._load_error = None
        self._load_warning = None

        p = Path(self.weights_path)
        if not p.exists():
            self._load_error = (
                f"Không tìm thấy file trọng số YOLO: {self.weights_path}. "
                "Hãy huấn luyện mô hình (`python scripts/build_and_train_coin_yolo.py`) "
                "hoặc kiểm tra lại đường dẫn file `.pt`."
            )
            return False

        try:
            from ultralytics import YOLO
        except ImportError:
            self._load_error = (
                "Thư viện 'ultralytics' chưa được cài đặt. "
                "Chạy `pip install ultralytics` để sử dụng YOLO Segmentation."
            )
            return False

        try:
            model = YOLO(self.weights_path)
            task = getattr(model, "task", None)
            if task and task != "segment":
                self._load_error = (
                    f"File trọng số '{self.weights_path}' có task='{task}', "
                    "không phải mô hình YOLO Segmentation (`task='segment'`)."
                )
                return False

            names = getattr(model, "names", {}) or {}
            name_values = [str(v).lower() for v in (names.values() if isinstance(names, dict) else names)]
            if not any("coin" in n for n in name_values):
                self._load_warning = (
                    f"Cảnh báo: Mô hình '{p.name}' không chứa lớp 'coin' "
                    f"(các lớp hiện có: {len(name_values)} lớp, ví dụ {name_values[:5]}). "
                    "Kết quả đếm xu có thể không chính xác."
                )

            self._model = model
            self._weights_mtime = cur_mtime
            self._resolved_imgsz = self._infer_model_imgsz()
            return True
        except Exception as exc:
            self._load_error = f"Không thể nạp trọng số YOLO ({self.weights_path}): {exc}"
            return False

    @property
    def is_available(self) -> bool:
        return self.load()

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def load_warning(self) -> Optional[str]:
        return self._load_warning

    def model_size_mb(self) -> Optional[float]:
        p = Path(self.weights_path)
        if p.exists() and p.is_file():
            return round(p.stat().st_size / (1024 * 1024), 2)
        return None

    def _filter_duplicate_masks(
        self,
        candidates: List[Tuple[float, np.ndarray, List[int], int]],
    ) -> List[Tuple[float, np.ndarray, List[int], int]]:
        """Suppress duplicate or nested sub-masks belonging to an already kept higher-confidence coin."""
        candidates.sort(key=lambda item: item[0], reverse=True)
        kept: List[Tuple[float, np.ndarray, List[int], int]] = []
        for conf, mask_bin, bbox, area in candidates:
            is_dup = False
            x1, y1, bw1, bh1 = bbox
            for _, k_mask, k_bbox, k_area in kept:
                kx1, ky1, kbw, kbh = k_bbox
                # Fast bounding-box rejection before pixel overlap
                ix1, iy1 = max(x1, kx1), max(y1, ky1)
                ix2, iy2 = min(x1 + bw1, kx1 + kbw), min(y1 + bh1, ky1 + kbh)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                roi_a = mask_bin[iy1:iy2, ix1:ix2]
                roi_b = k_mask[iy1:iy2, ix1:ix2]
                inter = int(np.logical_and(roi_a == 1, roi_b == 1).sum())
                if inter == 0:
                    continue
                union = area + k_area - inter
                iou = inter / union if union > 0 else 0.0
                smaller = min(area, k_area)
                contain = inter / smaller if smaller > 0 else 0.0
                if iou > 0.55 or contain > 0.78:
                    is_dup = True
                    break
            if not is_dup:
                kept.append((conf, mask_bin, bbox, area))
        return kept

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run YOLO instance segmentation on a BGR image."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        eff_conf = self.conf_threshold if conf is None else float(conf)
        eff_iou = self.iou_threshold if iou is None else float(iou)

        img = _ensure_bgr(image_bgr)
        h, w = img.shape[:2]

        if not self.load():
            return {
                "method": "yolo_seg",
                "available": False,
                "error": self._load_error,
                "warning": None,
                "weights_path": self.weights_path,
                "imgsz": self._resolved_imgsz,
                "count": 0,
                "combined_mask": np.zeros((h, w), dtype=np.uint8),
                "instance_masks": [],
                "instances": [],
                "annotated_image": img.copy(),
                "inference_time_ms": 0.0,
            }

        t0 = time.perf_counter()
        results = self._model.predict(
            source=img,
            conf=eff_conf,
            iou=eff_iou,
            imgsz=self._resolved_imgsz,
            max_det=300,
            retina_masks=True,
            device=self.device,
            verbose=False,
        )
        res = results[0]
        raw_candidates: List[Tuple[float, np.ndarray, List[int], int]] = []
        if res.masks is not None and res.boxes is not None:
            masks_data = res.masks.data.cpu().numpy()
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()

            for m, box, conf in zip(masks_data, boxes_xyxy, confs):
                if m.shape != (h, w):
                    m_resized = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                else:
                    m_resized = m
                inst_mask = (m_resized > 0.5).astype(np.uint8)
                inst_mask = _clean_instance_mask(inst_mask)
                area = int(inst_mask.sum())
                if area < 16:
                    continue

                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                bbox = [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]
                if _is_degenerate_rect_mask(inst_mask, bbox, area, h, w):
                    continue
                raw_candidates.append((float(conf), inst_mask, bbox, area))

        kept = self._filter_duplicate_masks(raw_candidates)

        instance_masks: List[np.ndarray] = []
        instances: List[Dict[str, Any]] = []
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        vis = img.copy()
        overlay = img.copy()
        palette = [
            (0, 165, 255),
            (56, 189, 248),
            (74, 222, 128),
            (244, 114, 182),
            (250, 204, 21),
        ]
        font_scale = max(0.38, min(0.7, min(h, w) / 900.0))

        for idx, (conf, inst_mask, bbox, area) in enumerate(kept, start=1):
            instance_masks.append(inst_mask)
            combined_mask[inst_mask == 1] = 255
            instances.append(
                {
                    "id": idx,
                    "confidence": round(conf, 4),
                    "bbox": bbox,
                    "area": area,
                }
            )
            color = palette[(idx - 1) % len(palette)]
            overlay[inst_mask == 1] = color

        if kept:
            vis = cv2.addWeighted(overlay, 0.32, vis, 0.68, 0)
            for inst, inst_mask in zip(instances, instance_masks):
                color = palette[(inst["id"] - 1) % len(palette)]
                cnts, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, color, 2)
                x1, y1, bw, bh = inst["bbox"]
                label = f"#{inst['id']}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                tx = max(2, x1 + (bw - tw) // 2)
                ty = max(th + 2, y1 + (bh + th) // 2)
                # Dark outline for contrast on bright/shiny coins
                cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "method": "yolo_seg",
            "available": True,
            "error": None,
            "warning": self._load_warning,
            "weights_path": self.weights_path,
            "imgsz": self._resolved_imgsz,
            "count": len(instances),
            "combined_mask": combined_mask,
            "instance_masks": instance_masks,
            "instances": instances,
            "annotated_image": vis,
            "inference_time_ms": round(elapsed_ms, 2),
        }
