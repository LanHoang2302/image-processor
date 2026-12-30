"""Audit YOLO coin polygons and image/label pairs; return nonzero on invalid data."""
import argparse
import math
from pathlib import Path

import cv2
import yaml


def audit_dataset(data_yaml: str) -> bool:
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml not found: {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = yaml_path.parent / root
    print(f"Auditing dataset at: {root}")
    print(f"Classes: {cfg.get('names')}")
    valid = True
    found_split = False
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        found_split = True
        img_dir = root / rel
        # Resolve the matching labels tree without replacing arbitrary substrings.
        label_rel = Path(rel)
        parts = list(label_rel.parts)
        if "images" not in parts:
            raise ValueError(f"Expected an images directory for {split}: {rel}")
        parts[parts.index("images")] = "labels"
        lbl_dir = root / Path(*parts)
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            print(f"[{split}] Missing image or label directory")
            valid = False
            continue
        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
        labels = list(lbl_dir.glob("*.txt"))
        missing = {p.stem for p in imgs} - {p.stem for p in labels}
        orphan = {p.stem for p in labels} - {p.stem for p in imgs}
        total_instances = invalid_polys = invalid_images = 0
        for img in imgs:
            if cv2.imread(str(img)) is None:
                invalid_images += 1
            lp = lbl_dir / f"{img.stem}.txt"
            if not lp.exists():
                continue
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    points = [float(v) for v in parts[1:]]
                    ok = (parts[0] == "0" and len(points) >= 6 and len(points) % 2 == 0
                          and all(math.isfinite(x) and 0 <= x <= 1 for x in points))
                except ValueError:
                    ok = False
                if ok:
                    total_instances += 1
                else:
                    invalid_polys += 1
        print(f"[{split}] images={len(imgs)}, missing_labels={len(missing)}, orphan_labels={len(orphan)}, "
              f"instances={total_instances}, invalid_images={invalid_images}, invalid_polygons={invalid_polys}")
        if not imgs or missing or orphan or invalid_polys or invalid_images:
            valid = False
    return valid and found_split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/coin_seg_dataset/data.yaml")
    args = parser.parse_args()
    raise SystemExit(0 if audit_dataset(args.data) else 1)
