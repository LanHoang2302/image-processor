"""Build a balanced multi-scale, tilt- & negative-aware YOLO11n-seg coin dataset and train."""

import argparse
import concurrent.futures
import json
import math
import shutil
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fetch_coin_sprites(out_dir: Path, target_count: int = 75) -> List[Path]:
    """Download diverse single-coin images from Francesco/coins-1apki and crop clean circular sprites."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("sprite_*.png"))
    if len(existing) >= target_count:
        return existing[:target_count]

    candidates: List[Tuple[str, List[float]]] = []
    for offset in (0, 100, 300, 700, 1200):
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=Francesco/coins-1apki&config=default&split=train&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            rows = json.loads(r.read().decode()).get("rows", [])
        for item in rows:
            row = item["row"]
            objs = row["objects"]
            if len(objs["category"]) == 1 and objs["category"][0] in (0, 1):
                x, y, bw, bh = objs["bbox"][0]
                if 0.85 <= bw / max(bh, 1.0) <= 1.18 and bw > 180:
                    candidates.append((row["image"]["src"], [x, y, bw, bh]))
        if len(candidates) >= target_count * 2:
            break

    def _download_one(idx_item):
        idx, (img_url, box) = idx_item
        dst = out_dir / f"sprite_{idx:03d}.png"
        if dst.exists():
            return dst
        try:
            ireq = urllib.request.Request(img_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(ireq, timeout=15) as ir:
                arr = np.frombuffer(ir.read(), np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is None:
                return None
            x, y, bw, bh = box
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(im.shape[1], int(x + bw)), min(im.shape[0], int(y + bh))
            crop = im[y1:y2, x1:x2]
            if crop.size == 0:
                return None
            crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
            alpha = np.zeros((160, 160), dtype=np.uint8)
            cv2.circle(alpha, (80, 80), 77, 255, -1, lineType=cv2.LINE_AA)
            bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = alpha
            cv2.imwrite(str(dst), bgra)
            return dst
        except Exception:
            return None

    saved: List[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_download_one, enumerate(candidates[: target_count + 20])):
            if res is not None:
                saved.append(res)
            if len(saved) >= target_count:
                break
    return sorted(out_dir.glob("sprite_*.png"))


def load_hard_negatives(neg_dir: Path) -> List[np.ndarray]:
    """Load real non-coin background images (if present) for hard-negative diversity."""
    if not neg_dir.exists():
        return []
    imgs = []
    for p in sorted(neg_dir.glob("*.jpg")) + sorted(neg_dir.glob("*.png")):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None and im.size > 0:
            imgs.append(im)
    return imgs


def _transform_coin_bgra(
    img: np.ndarray,
    angle_deg: float,
    out_w: int,
    out_h: int,
    tilt_deg: float = 0.0,
) -> np.ndarray:
    """Rotate sprite and resize to (out_w, out_h) — supports elliptical perspective tilt."""
    sh, sw = img.shape[:2]
    mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle_deg, 1.0)
    rot = cv2.warpAffine(
        img, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )
    rs = cv2.resize(rot, (out_w, out_h), interpolation=cv2.INTER_AREA)
    if abs(tilt_deg) > 1.0:
        # Place in padded square canvas before rotating the tilted ellipse
        pad = int(math.hypot(out_w, out_h)) + 4
        canvas = np.zeros((pad, pad, 4), dtype=np.uint8)
        ox, oy = (pad - out_w) // 2, (pad - out_h) // 2
        canvas[oy : oy + out_h, ox : ox + out_w] = rs
        rmat = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), tilt_deg, 1.0)
        rs = cv2.warpAffine(
            canvas, rmat, (pad, pad), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        )
    return rs


def _make_flat_coin_sprite(rng: np.random.Generator) -> np.ndarray:
    """Create a simple flat metallic coin sprite (for robustness on clean/synthetic icons)."""
    size = 160
    palette = [
        (60, 140, 190),
        (145, 145, 150),
        (70, 110, 165),
        (90, 165, 205),
        (170, 175, 180),
        (55, 125, 175),
    ]
    base_color = palette[int(rng.integers(0, len(palette)))]
    bgr = np.zeros((size, size, 3), dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(bgr, (80, 80), 77, base_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(bgr, (80, 80), 65, tuple(max(0, c - 28) for c in base_color), 3, lineType=cv2.LINE_AA)
    cv2.circle(bgr, (80, 80), 76, (40, 40, 40), 3, lineType=cv2.LINE_AA)
    cv2.circle(alpha, (80, 80), 77, 255, -1, lineType=cv2.LINE_AA)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra


def _augment_neg_crop(img: np.ndarray, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop, flip, brightness/contrast & tint from a real hard-negative image."""
    src = img.copy()
    if rng.random() < 0.5:
        src = cv2.flip(src, 1)
    if rng.random() < 0.5:
        src = cv2.flip(src, 0)
    sh, sw = src.shape[:2]
    crop_frac = float(rng.uniform(0.55, 1.0))
    ch, cw = max(64, int(sh * crop_frac)), max(64, int(sw * crop_frac))
    y0 = int(rng.integers(0, max(1, sh - ch + 1)))
    x0 = int(rng.integers(0, max(1, sw - cw + 1)))
    out = cv2.resize(src[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    gain = float(rng.uniform(0.75, 1.25))
    bias = float(rng.uniform(-22, 22))
    out = np.clip(out.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    return out


def _make_background(
    h: int,
    w: int,
    rng: np.random.Generator,
    neg_imgs: List[np.ndarray],
    force_hard_neg: bool = False,
) -> np.ndarray:
    """Generate diverse realistic backgrounds: solid, gradient, wood grain, fabric, stone, real clutter."""
    roll = rng.random()
    if neg_imgs and (force_hard_neg and roll < 0.55 or (not force_hard_neg and roll < 0.14)):
        return _augment_neg_crop(neg_imgs[int(rng.integers(0, len(neg_imgs)))], h, w, rng)

    style = rng.choice(["gradient", "wood", "fabric", "stone", "brushed", "grid"], p=[0.28, 0.24, 0.16, 0.12, 0.12, 0.08])

    if style == "gradient":
        base = rng.integers(25, 240, size=(3,), dtype=np.int16)
        bg = np.full((h, w, 3), base, dtype=np.float32)
        gx = np.linspace(-25, 25, w, dtype=np.float32)[None, :, None]
        gy = np.linspace(-20, 20, h, dtype=np.float32)[:, None, None]
        bg += gx * float(rng.uniform(-1, 1)) + gy * float(rng.uniform(-1, 1))
        bg += rng.normal(0, rng.uniform(2, 9), (h, w, 3))
        return np.clip(bg, 0, 255).astype(np.uint8)

    if style == "wood":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        if rng.random() < 0.5:
            yy, xx = xx, yy
        freq = float(rng.uniform(7.0, 20.0))
        wave = float(rng.uniform(20.0, 60.0))
        amp = float(rng.uniform(1.5, 4.5))
        pattern = np.sin(yy / freq + amp * np.sin(xx / wave))
        base = np.array([rng.uniform(35, 95), rng.uniform(75, 145), rng.uniform(115, 200)], dtype=np.float32)
        delta = np.array([rng.uniform(10, 28), rng.uniform(16, 36), rng.uniform(20, 42)], dtype=np.float32)
        bg = base[None, None, :] + pattern[:, :, None] * delta[None, None, :]
        bg += rng.normal(0, rng.uniform(3, 8), (h, w, 3))
        return np.clip(bg, 0, 255).astype(np.uint8)

    if style == "fabric":
        base = rng.integers(30, 210, size=(3,), dtype=np.int16).astype(np.float32)
        step = int(rng.integers(4, 12))
        yy, xx = np.mgrid[0:h, 0:w]
        weave = ((xx // step + yy // step) % 2).astype(np.float32) * rng.uniform(8, 22)
        bg = base[None, None, :] + weave[:, :, None] + rng.normal(0, rng.uniform(3, 7), (h, w, 3))
        return np.clip(bg, 0, 255).astype(np.uint8)

    if style == "stone":
        base = rng.integers(60, 200, size=(3,), dtype=np.int16).astype(np.float32)
        low = rng.normal(0, 24, (h // 8, w // 8, 3)).astype(np.float32)
        low_up = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = rng.normal(0, rng.uniform(6, 14), (h, w, 3)).astype(np.float32)
        return np.clip(base[None, None, :] + low_up + fine, 0, 255).astype(np.uint8)

    if style == "brushed":
        base = rng.integers(50, 200, size=(3,), dtype=np.int16).astype(np.float32)
        streaks = rng.normal(0, rng.uniform(6, 16), (h, 1, 1)).astype(np.float32)
        bg = base[None, None, :] + streaks + rng.normal(0, 4, (h, w, 3))
        if rng.random() < 0.5:
            bg = cv2.GaussianBlur(np.clip(bg, 0, 255).astype(np.uint8), (15, 3), 0).astype(np.float32)
        return np.clip(bg, 0, 255).astype(np.uint8)

    # grid / lined paper / tile background
    base = rng.integers(150, 245, size=(3,), dtype=np.int16).astype(np.uint8)
    bg = np.full((h, w, 3), base, dtype=np.uint8)
    line_col = tuple(int(max(0, c - int(rng.integers(25, 80)))) for c in base)
    gap = int(rng.integers(32, 80))
    for x in range(0, w, gap):
        cv2.line(bg, (x, 0), (x, h), line_col, 1)
    for y in range(0, h, gap):
        cv2.line(bg, (0, y), (w, y), line_col, 1)
    bg = np.clip(bg.astype(np.float32) + rng.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)
    return bg


def _paste_coin(
    canvas: np.ndarray,
    id_map: np.ndarray,
    sp_bgra: np.ndarray,
    cx: int,
    cy: int,
    coin_id: int,
    rng: np.random.Generator,
    tone_shift: Optional[np.ndarray],
) -> Tuple[int, int]:
    """Composite a coin sprite with soft shadow onto canvas and return (visible_clipped_full_area, raw_mask_sum)."""
    h, w = canvas.shape[:2]
    sh, sw = sp_bgra.shape[:2]
    x1, y1 = cx - sw // 2, cy - sh // 2
    x2, y2 = x1 + sw, y1 + sh

    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return 0, 0
    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

    gain = float(rng.uniform(0.78, 1.22))
    bias = float(rng.uniform(-18, 18))
    coin_f = sp_bgra[:, :, :3].astype(np.float32) * gain + bias
    if tone_shift is not None:
        coin_f *= tone_shift
    bgr_coin = np.clip(coin_f, 0, 255).astype(np.uint8)
    alpha = sp_bgra[:, :, 3].astype(np.float32) / 255.0

    # Soft drop shadow offset
    sh_ox, sh_oy = int(rng.integers(2, 7)), int(rng.integers(2, 7))
    sh_x1, sh_y1 = max(0, cx1 + sh_ox), max(0, cy1 + sh_oy)
    sh_x2, sh_y2 = min(w, cx2 + sh_ox), min(h, cy2 + sh_oy)
    if sh_x2 > sh_x1 and sh_y2 > sh_y1:
        sub_sx1 = max(0, sh_x1 - (x1 + sh_ox))
        sub_sy1 = max(0, sh_y1 - (y1 + sh_oy))
        sub_a = alpha[sub_sy1 : sub_sy1 + (sh_y2 - sh_y1), sub_sx1 : sub_sx1 + (sh_x2 - sh_x1)]
        sub_a = cv2.GaussianBlur(sub_a, (7, 7), 0)
        roi_sh = canvas[sh_y1:sh_y2, sh_x1:sh_x2].astype(np.float32)
        canvas[sh_y1:sh_y2, sh_x1:sh_x2] = np.clip(roi_sh * (1.0 - 0.38 * sub_a[:, :, None]), 0, 255).astype(np.uint8)

    a_crop = alpha[sy1:sy2, sx1:sx2][:, :, None]
    c_crop = bgr_coin[sy1:sy2, sx1:sx2]
    roi = canvas[cy1:cy2, cx1:cx2]
    canvas[cy1:cy2, cx1:cx2] = np.clip(c_crop * a_crop + roi * (1.0 - a_crop), 0, 255).astype(np.uint8)

    mask_bin = alpha[sy1:sy2, sx1:sx2] > 0.5
    id_roi = id_map[cy1:cy2, cx1:cx2]
    id_roi[mask_bin] = coin_id
    return int(mask_bin.sum()), int((alpha > 0.5).sum())


def _sample_layout(idx: int) -> str:
    """Balanced layout schedule covering close-up, few, tilted, sparse, dense, wall, and empty negatives."""
    m = idx % 20
    if m in (0, 1):
        return "fullframe"    # 10%
    if m in (2, 3, 4, 5):
        return "single_few"   # 20%
    if m in (6, 7, 8):
        return "tilted"       # 15%
    if m in (9, 10, 11, 12):
        return "sparse"       # 20%
    if m in (13, 14, 15):
        return "dense"        # 15%
    if m in (16, 17):
        return "wall"         # 10%
    return "negative"         # 10%


def generate_split(
    sprites: List[np.ndarray],
    neg_imgs: List[np.ndarray],
    out_img_dir: Path,
    out_lbl_dir: Path,
    num_images: int,
    seed: int,
) -> None:
    if out_img_dir.exists():
        shutil.rmtree(out_img_dir)
    if out_lbl_dir.exists():
        shutil.rmtree(out_lbl_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale Ultralytics label caches so new labels are always read
    cache_file = out_lbl_dir.parent / f"{out_lbl_dir.name}.cache"
    if cache_file.exists():
        cache_file.unlink()

    rng = np.random.default_rng(seed)
    h, w = 480, 640

    for idx in range(num_images):
        layout = _sample_layout(idx)
        canvas = _make_background(h, w, rng, neg_imgs, force_hard_neg=(layout == "negative"))
        id_map = np.zeros((h, w), dtype=np.int32)
        full_areas = {}
        tone_shift = None
        use_flat_demo = (layout in ("sparse", "single_few")) and (rng.random() < 0.14)

        if layout == "negative":
            # Add occasional non-coin geometric distractions (lines/rects) on synthetic negatives
            if rng.random() < 0.4:
                for _ in range(int(rng.integers(2, 6))):
                    col = tuple(int(c) for c in rng.integers(20, 230, size=3))
                    x1, y1 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
                    x2, y2 = min(w, x1 + int(rng.integers(30, 180))), min(h, y1 + int(rng.integers(20, 120)))
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1 if rng.random() < 0.4 else 2)
            lines: List[str] = []
        else:
            if layout == "fullframe":
                n_coins = 1 if rng.random() < 0.78 else 2
            elif layout == "single_few":
                n_coins = int(rng.integers(1, 7))
            elif layout == "tilted":
                n_coins = int(rng.integers(2, 13))
            elif layout == "sparse":
                n_coins = int(rng.integers(4, 20))
            elif layout == "dense":
                n_coins = int(rng.integers(22, 52))
            else:  # wall
                n_coins = int(rng.integers(60, 102))
                if rng.random() < 0.45:
                    tone_shift = rng.uniform(0.85, 1.15, size=(3,))

            placed: List[Tuple[int, int, int]] = []
            for coin_id in range(1, n_coins + 1):
                sp = _make_flat_coin_sprite(rng) if use_flat_demo else sprites[int(rng.integers(0, len(sprites)))]
                angle = float(rng.uniform(0, 360))

                if layout == "fullframe":
                    r = int(rng.integers(115, 222)) if n_coins == 1 else int(rng.integers(85, 135))
                    aspect = float(rng.uniform(0.80, 1.0))
                    tilt = float(rng.uniform(0, 180)) if aspect < 0.96 else 0.0
                    margin = max(8, min(r // 3, 45))
                    cx = int(rng.integers(max(margin, r - 35), max(margin + 1, w - r + 35)))
                    cy = int(rng.integers(max(margin, r - 35), max(margin + 1, h - r + 35)))
                    if n_coins == 2 and placed:
                        for _ in range(12):
                            tx = int(rng.integers(r // 2 + 20, w - r // 2 - 20))
                            ty = int(rng.integers(r // 2 + 20, h - r // 2 - 20))
                            if math.hypot(tx - placed[0][0], ty - placed[0][1]) > 0.72 * (r + placed[0][2]):
                                cx, cy = tx, ty
                                break
                elif layout == "single_few":
                    r = int(rng.integers(42, 132))
                    aspect = float(rng.uniform(0.82, 1.0))
                    tilt = float(rng.uniform(0, 180)) if aspect < 0.96 else 0.0
                    cx = int(rng.integers(min(w // 2, r + 6), max(w // 2 + 1, w - r - 6)))
                    cy = int(rng.integers(min(h // 2, r + 6), max(h // 2 + 1, h - r - 6)))
                    for _ in range(15):
                        if not any(math.hypot(cx - px, cy - py) < 0.78 * (r + pr) for px, py, pr in placed):
                            break
                        cx = int(rng.integers(min(w // 2, r + 6), max(w // 2 + 1, w - r - 6)))
                        cy = int(rng.integers(min(h // 2, r + 6), max(h // 2 + 1, h - r - 6)))
                elif layout == "tilted":
                    r = int(rng.integers(32, 108))
                    aspect = float(rng.uniform(0.55, 0.88))
                    tilt = float(rng.uniform(0, 180))
                    cx = int(rng.integers(min(w // 2, r + 4), max(w // 2 + 1, w - r - 4)))
                    cy = int(rng.integers(min(h // 2, r + 4), max(h // 2 + 1, h - r - 4)))
                    for _ in range(12):
                        if not any(math.hypot(cx - px, cy - py) < 0.72 * (r + pr) for px, py, pr in placed):
                            break
                        cx = int(rng.integers(min(w // 2, r + 4), max(w // 2 + 1, w - r - 4)))
                        cy = int(rng.integers(min(h // 2, r + 4), max(h // 2 + 1, h - r - 4)))
                elif layout == "sparse":
                    r = int(rng.integers(22, 62))
                    aspect = float(rng.uniform(0.90, 1.0))
                    tilt = float(rng.uniform(0, 180)) if aspect < 0.96 else 0.0
                    cx = int(rng.integers(r + 4, w - r - 4))
                    cy = int(rng.integers(r + 4, h - r - 4))
                    for _ in range(12):
                        if not any(math.hypot(cx - px, cy - py) < 0.82 * (r + pr) for px, py, pr in placed):
                            break
                        cx = int(rng.integers(r + 4, w - r - 4))
                        cy = int(rng.integers(r + 4, h - r - 4))
                elif layout == "dense":
                    r = int(rng.integers(24, 46))
                    aspect = float(rng.uniform(0.90, 1.0))
                    tilt = 0.0
                    cx = int(rng.integers(0, w))
                    cy = int(rng.integers(0, h))
                    if any(math.hypot(cx - px, cy - py) < 0.55 * (r + pr) for px, py, pr in placed[-20:]):
                        cx = int(rng.integers(0, w))
                        cy = int(rng.integers(0, h))
                else:  # wall
                    r = int(rng.integers(24, 40))
                    aspect = 1.0
                    tilt = 0.0
                    cx = int(rng.integers(0, w))
                    cy = int(rng.integers(0, h))
                    if any(math.hypot(cx - px, cy - py) < 0.55 * (r + pr) for px, py, pr in placed[-25:]):
                        cx = int(rng.integers(0, w))
                        cy = int(rng.integers(0, h))

                diam_w = max(16, 2 * r)
                diam_h = max(12, int(round(2 * r * aspect)))
                sp_t = _transform_coin_bgra(sp, angle, diam_w, diam_h, tilt_deg=tilt)
                clipped_area, _ = _paste_coin(canvas, id_map, sp_t, cx, cy, coin_id, rng, tone_shift)
                if clipped_area > 0:
                    full_areas[coin_id] = clipped_area
                    placed.append((cx, cy, r))

            # Extract occlusion-aware visible polygons
            lines = []
            for coin_id, f_area in full_areas.items():
                if f_area < 200:
                    continue
                vis_mask = (id_map == coin_id).astype(np.uint8)
                vis_area = int(vis_mask.sum())
                if vis_area < 0.35 * f_area or vis_area < 200:
                    continue
                contours, _ = cv2.findContours(vis_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                cnt = max(contours, key=cv2.contourArea)
                eps = 0.008 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, eps, True)
                if len(approx) < 5:
                    continue
                pts = approx.reshape(-1, 2)
                coords = " ".join(f"{min(1.0, max(0.0, px / w)):.6f} {min(1.0, max(0.0, py / h)):.6f}" for px, py in pts)
                lines.append(f"0 {coords}")

        # Mild realistic camera blur on a small fraction of images
        if rng.random() < 0.15:
            canvas = cv2.GaussianBlur(canvas, (3, 3), float(rng.uniform(0.4, 0.8)))

        jpeg_q = int(rng.integers(76, 97))
        stem = f"coin_synth_{idx:04d}"
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=140)
    parser.add_argument("--val-count", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--output-data", type=Path, default=PROJECT_ROOT / "data/coin_seg_generated")
    args = parser.parse_args()

    sprites_dir = PROJECT_ROOT / "data" / "coin_sprites"
    print("Loading real coin sprites...")
    sprite_paths = fetch_coin_sprites(sprites_dir, target_count=75)
    print(f"Loaded {len(sprite_paths)} real coin sprites.")

    sprites = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in sprite_paths]
    sprites = [s for s in sprites if s is not None and s.ndim == 3 and s.shape[2] == 4]

    # Disjoint sprite split to prevent train/val leakage
    split_rng = np.random.default_rng(2026)
    perm = split_rng.permutation(len(sprites))
    n_val_sprites = max(8, len(sprites) // 5)
    val_sprites = [sprites[i] for i in perm[:n_val_sprites]]
    train_sprites = [sprites[i] for i in perm[n_val_sprites:]]
    print(f"Sprite split: train={len(train_sprites)}, val={len(val_sprites)} (disjoint)")

    neg_imgs = load_hard_negatives(PROJECT_ROOT / "data" / "hard_negatives")
    if neg_imgs:
        n_val_neg = max(1, len(neg_imgs) // 5)
        val_negs = neg_imgs[:n_val_neg]
        train_negs = neg_imgs[n_val_neg:]
    else:
        val_negs, train_negs = [], []
    print(f"Hard negative images: train={len(train_negs)}, val={len(val_negs)}")

    ds_root = args.output_data.resolve()
    print("Generating balanced multi-scale, tilt-aware, hard-negative dataset...")
    generate_split(train_sprites, train_negs, ds_root / "images" / "train", ds_root / "labels" / "train", args.train_count, seed=303)
    generate_split(val_sprites, val_negs, ds_root / "images" / "val", ds_root / "labels" / "val", args.val_count, seed=404)

    data_yaml = ds_root / "data.yaml"
    data_yaml.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: coin\n",
        encoding="utf-8",
    )
    print(f"Dataset ready at {ds_root}")

    if args.skip_train:
        return

    from ultralytics import YOLO

    base_weights = PROJECT_ROOT / "yolo11n-seg.pt"
    model = YOLO(str(base_weights) if base_weights.exists() else "yolo11n-seg.pt")
    # Use absolute project path to avoid Ultralytics double-nesting runs/segment/runs/segment
    project_dir = (PROJECT_ROOT / "runs" / "segment").resolve()
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_dir),
        name="coin_yolo11n_seg",
        exist_ok=True,
        workers=0,
        mosaic=0.4,
        close_mosaic=8,
        scale=0.55,
        degrees=0.0,
        flipud=0.2,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    dst_pt = models_dir / "coin_yolo11n_seg.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, dst_pt)
        print(f"Saved trained coin segmentation weights to {dst_pt}")


if __name__ == "__main__":
    main()
