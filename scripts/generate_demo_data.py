"""Generate a small synthetic coin dataset with YOLO segmentation labels for quick testing."""

import math
from pathlib import Path
import cv2
import numpy as np


def generate_demo_dataset(base_dir: str = "data/demo_generated", num_images: int = 8) -> None:
    base = Path(base_dir)
    img_dir = base / "images" / "test"
    lbl_dir = base / "labels" / "test"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    h, w = 480, 640

    for idx in range(1, num_images + 1):
        # Light textured background
        bg_val = int(rng.integers(210, 240))
        img = np.full((h, w, 3), bg_val, dtype=np.uint8)
        noise = rng.normal(0, 4, (h, w, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        n_coins = int(rng.integers(3, 10))
        centers = []
        radii = []
        label_lines = []

        for _ in range(n_coins * 5):
            if len(centers) >= n_coins:
                break
            r = int(rng.integers(24, 46))
            cx = int(rng.integers(r + 15, w - r - 15))
            cy = int(rng.integers(r + 15, h - r - 15))
            # Allow occasional touching, avoid heavy overlap
            if any(math.hypot(cx - ox, cy - oy) < (r + orad) * 0.88 for (ox, oy), orad in zip(centers, radii)):
                continue
            centers.append((cx, cy))
            radii.append(r)

            # Draw metallic coin (gold/silver/copper tones)
            palette = [(60, 140, 190), (145, 145, 150), (70, 110, 165), (90, 165, 205)]
            color = palette[int(rng.integers(0, len(palette)))]
            cv2.circle(img, (cx, cy), r, color, -1)
            cv2.circle(img, (cx, cy), int(r * 0.85), tuple(max(0, c - 25) for c in color), 2)
            cv2.circle(img, (cx, cy), r, (40, 40, 40), 2)

            # Create 24-point normalized polygon for YOLO segmentation
            pts = []
            for k in range(24):
                ang = 2 * math.pi * k / 24
                px = (cx + r * math.cos(ang)) / w
                py = (cy + r * math.sin(ang)) / h
                pts.append(f"{px:.6f} {py:.6f}")
            label_lines.append("0 " + " ".join(pts))

        cv2.imwrite(str(img_dir / f"coin_{idx:02d}.png"), img)
        (lbl_dir / f"coin_{idx:02d}.txt").write_text("\n".join(label_lines), encoding="utf-8")

    yaml_text = (
        "test: images/test\n"
        "names:\n"
        "  0: coin\n"
    )
    (base / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Generated {num_images} demo images in {base}")


if __name__ == "__main__":
    generate_demo_dataset()
