"""Train YOLO11n-seg on a coin segmentation dataset."""

import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def train(data_yaml: str, model_name: str, epochs: int, imgsz: int, batch: int, device: str, export_dst: str) -> None:
    model = YOLO(model_name)
    project_dir = (PROJECT_ROOT / "runs" / "segment").resolve()
    results = model.train(
        data=str(Path(data_yaml).resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device if device else None,
        project=str(project_dir),
        name="coin_yolo11n_seg",
        exist_ok=True,
        workers=0,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if export_dst and best_pt.exists():
        dst = Path(export_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dst)
        print(f"Copied best weights to {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/coin_seg_dataset/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "yolo11n-seg.pt"), help="Pretrained YOLO seg model")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="", help="cpu, 0, etc.")
    parser.add_argument("--export", default=str(PROJECT_ROOT / "models/coin_yolo11n_seg.pt"), help="Destination path for best.pt")
    args = parser.parse_args()
    train(args.data, args.model, args.epochs, args.imgsz, args.batch, args.device, args.export)
