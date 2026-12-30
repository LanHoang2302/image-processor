"""YOLO-guided Hough and marker-controlled Watershed coin instance segmentation.

YOLO constrains the admissible foreground. Hough circles supply geometric seeds;
YOLO mask distance peaks provide fallback seeds. Watershed partitions each
connected foreground component, so it cannot introduce coins outside the ROI.
"""
import time
import heapq
from itertools import count
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from coin_segmentation import coin_markers


@dataclass
class Seed:
    x: int
    y: int
    radius: float
    source: str


def _distance(mask):
    """Include exterior background even for coins touching the image boundary."""
    padded = np.pad(mask.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _hough_seeds(image, foreground):
    _, _, circles = coin_markers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    h, w = foreground.shape
    depth = _distance(foreground)
    seeds = []
    for cx, cy, radius in circles:
        x, y, r = round(float(cx)), round(float(cy)), float(radius)
        if not (0 <= x < w and 0 <= y < h and foreground[y, x]) or r < 2:
            continue
        # Reject tiny texture circles inside a much larger foreground body.
        if r < 0.55 * depth[y, x]:
            continue
        rr = max(1, round(r))
        x0, x1 = max(0, x - rr), min(w, x + rr + 1)
        y0, y1 = max(0, y - rr), min(h, y + rr + 1)
        disk = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.circle(disk, (x - x0, y - y0), rr, 1, -1)
        support = np.count_nonzero(disk & foreground[y0:y1, x0:x1]) / max(1, np.count_nonzero(disk))
        if support < 0.55:
            continue
        if any(np.hypot(x - s.x, y - s.y) < 0.75 * min(r, s.radius) for s in seeds):
            continue
        seeds.append(Seed(x, y, r, "hough"))
    return seeds


def _fallback_seed(mask, seeds):
    depth = _distance(mask)
    available = mask.copy()
    # Avoid creating a duplicate seed at the centre of an already seeded coin.
    for s in seeds:
        if 0 <= s.y < mask.shape[0] and 0 <= s.x < mask.shape[1] and mask[s.y, s.x]:
            cv2.circle(available, (s.x, s.y), max(2, round(.6 * s.radius)), 0, -1)
    depth[available == 0] = 0
    _, value, _, (x, y) = cv2.minMaxLoc(depth)
    if value <= 0:
        return None
    return Seed(x, y, float(value), "yolo_fallback")


def _ensure_yolo_seeds(masks, seeds):
    """A shared Hough centre may only satisfy one YOLO instance."""
    assigned = set()
    if masks and seeds:
        scores = np.zeros((len(masks), len(seeds)), np.float32)
        for i, mask in enumerate(masks):
            depth = _distance(mask)
            for j, seed in enumerate(seeds):
                scores[i, j] = depth[seed.y, seed.x]
        rows, cols = linear_sum_assignment(-scores)
        assigned = {int(i) for i, j in zip(rows, cols) if scores[i, j] > 0}
    for i, mask in enumerate(masks):
        if i not in assigned:
            fallback = _fallback_seed(mask, seeds)
            if fallback is not None:
                seeds.append(fallback)
    return seeds


def _watershed_component(component, local_seeds):
    """Marker-controlled watershed of the negative distance transform.

    Flood the elevation surface from fixed labelled cores. The priority is the
    highest elevation met on a path; FIFO order resolves equal-height plateaus.
    Restrict flooding to the YOLO foreground (8-neighbour connectivity).
    """
    distance = _distance(component)
    labels = np.zeros(component.shape, np.int32)
    for idx, (x, y, _) in enumerate(local_seeds, 2):
        core = np.zeros(component.shape, np.uint8)
        radius = min(5, max(1, round(float(distance[y, x]) * .15)))
        cv2.circle(core, (x, y), radius, 1, -1)
        labels[(core > 0) & (component > 0) & (labels == 0)] = idx
    for idx, (x, y, _) in enumerate(local_seeds, 2):
        labels[y, x] = idx
    cores = (labels > 1).astype(np.uint8) * 255

    # With a single marker, the constrained watershed has only one basin.
    if len(local_seeds) == 1:
        labels[component > 0] = 2
        return labels, cores

    # Flood directly on the negative distance topography, not on the gradient of
    # an 8-bit visualization. This avoids one seed consuming most of a touching
    # neighbour's basin because its rim happens to have higher local contrast.
    elevation = -distance
    age = count()
    queue = []
    for y, x in np.argwhere(labels > 1):
        heapq.heappush(queue, (float(elevation[y, x]), next(age), int(y), int(x)))
    h, w = component.shape
    neighbours = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                  (0, 1), (1, -1), (1, 0), (1, 1))
    while queue:
        level, _, y, x = heapq.heappop(queue)
        label = labels[y, x]
        for dy, dx in neighbours:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and component[ny, nx] and not labels[ny, nx]:
                labels[ny, nx] = label
                priority = max(level, float(elevation[ny, nx]))
                heapq.heappush(queue, (priority, next(age), ny, nx))
    return labels, cores


def refine_yolo_coins(image: np.ndarray, prediction: dict) -> dict:
    """Refine YOLO masks into a disjoint, ROI-constrained instance partition."""
    if not prediction.get("available", True):
        return {**prediction, "method": "yolo_hough_watershed"}

    started = time.perf_counter()
    h, w = image.shape[:2]
    masks, metadata = [], []
    for mask, info in zip(prediction["instance_masks"], prediction["instances"]):
        binary = (mask > 0).astype(np.uint8)
        if binary.shape != (h, w):
            binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
        if np.any(binary):
            masks.append(binary)
            metadata.append(info)
    foreground = np.zeros((h, w), np.uint8)
    for mask in masks:
        foreground |= mask

    seeds = _ensure_yolo_seeds(masks, _hough_seeds(image, foreground)) if masks else []
    count, components, stats, _ = cv2.connectedComponentsWithStats(foreground)
    seed_groups = {}
    for seed in seeds:
        label = int(components[seed.y, seed.x])
        if label:
            seed_groups.setdefault(label, []).append(seed)

    result_masks, instances = [], []
    combined = np.zeros((h, w), np.uint8)
    all_cores = np.zeros((h, w), np.uint8)
    marker_counts = {"hough": 0, "fallback": 0}
    overlay = image.copy()
    palette = [(0, 165, 255), (56, 189, 248), (74, 222, 128), (244, 114, 182), (170, 210, 30)]
    for comp_id in range(1, count):
        x0, y0, cw, ch, _ = stats[comp_id]
        component = (components[y0:y0+ch, x0:x0+cw] == comp_id).astype(np.uint8)
        comp_seeds = seed_groups.get(comp_id, [])
        local_seeds = [(s.x - x0, s.y - y0, s) for s in comp_seeds]
        if not local_seeds:
            # A disconnected but valid YOLO foreground fragment must have a marker.
            _, r, _, (x, y) = cv2.minMaxLoc(_distance(component))
            seed = Seed(x + x0, y + y0, float(r), "yolo_fallback")
            local_seeds = [(x, y, seed)]
        labels, cores = _watershed_component(component, local_seeds)
        all_cores[y0:y0+ch, x0:x0+cw] |= cores

        for marker_id, (_, _, seed) in enumerate(local_seeds, 2):
            region = labels == marker_id
            if not np.any(region):
                continue
            instance_mask = np.zeros((h, w), np.uint8)
            instance_mask[y0:y0+ch, x0:x0+cw] = region.astype(np.uint8)
            combined[instance_mask > 0] = 255
            idx = len(instances) + 1
            # A hybrid basin inherits the confidence of the YOLO region with
            # largest overlap; it is not a newly calibrated DL confidence.
            parent = max(range(len(masks)), key=lambda j: np.count_nonzero(
                region & (masks[j][y0:y0+ch, x0:x0+cw] > 0)))
            info = metadata[parent]
            bbox = list(map(int, cv2.boundingRect(instance_mask)))
            item = {"id": idx, "bbox": bbox, "area": int(np.count_nonzero(region)),
                    "marker_source": seed.source, "center_px": [seed.x, seed.y],
                    "yolo_parent_id": info.get("id"),
                    "confidence": info.get("confidence")}
            if seed.source == "hough":
                item["hough_radius_px"] = round(seed.radius, 2)
                marker_counts["hough"] += 1
            else:
                marker_counts["fallback"] += 1
            instances.append(item)
            result_masks.append(instance_mask)
            overlay[instance_mask > 0] = palette[(idx - 1) % len(palette)]

    annotated = cv2.addWeighted(image, .68, overlay, .32, 0) if instances else image.copy()
    for item, mask in zip(instances, result_masks):
        color = palette[(item["id"] - 1) % len(palette)]
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, cnts, -1, color, 2)
        center = tuple(item["center_px"])
        cv2.circle(annotated, center, 3, (255, 255, 255), -1)
        cv2.putText(annotated, f"#{item['id']}", center, cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2, cv2.LINE_AA)

    return {
        "method": "yolo_hough_watershed", "available": True, "error": None,
        "warning": prediction.get("warning"), "imgsz": prediction.get("imgsz"),
        "yolo_count": len(masks), "count": len(instances),
        "marker_counts": marker_counts, "foreground": foreground * 255,
        "cores": all_cores, "combined_mask": combined,
        "instance_masks": result_masks, "instances": instances,
        "annotated_image": annotated,
        "inference_time_ms": round(float(prediction["inference_time_ms"]) + (time.perf_counter() - started) * 1000, 2),
    }
