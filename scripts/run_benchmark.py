"""Run quantitative benchmark E1–E4, exporting per-image CSV and summary JSON."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import benchmark_dataset, DEMO_IMAGES, DEMO_LABELS, METHODS, ALL_METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default=str(DEMO_IMAGES))
    parser.add_argument("--labels", default=str(DEMO_LABELS))
    parser.add_argument("--methods", nargs="+", choices=tuple(ALL_METHODS), default=list(METHODS))
    parser.add_argument("--weights", help="Optional trusted local YOLO checkpoint; default: bundled coin model")
    parser.add_argument("--export", default=str(ROOT / "runs/benchmark"))
    parser.add_argument("--tag", default="synthetic_demo")
    parser.add_argument("--conf", type=float, default=.35)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--allow-missing-labels", action="store_true")
    args = parser.parse_args()
    if not (0.05 <= args.conf <= 0.95 and 0.10 <= args.iou <= 0.90):
        parser.error("conf must be in [0.05, 0.95] and iou in [0.10, 0.90]")
    print(f"Dataset: {args.tag} ({args.images})")
    if Path(args.images).resolve() == DEMO_IMAGES.resolve():
        print("NOTE: 8 synthetic demo images; not representative of real photographs.")
    reports = benchmark_dataset(args.images, args.labels, args.methods, args.export,
                                args.conf, args.iou, args.weights, args.allow_missing_labels)
    failed = []
    for method, report in reports.items():
        summary = report.get("summary")
        if not report.get("available") or not summary:
            print(f"{method}: unavailable / empty dataset: {report.get('error', '')}", file=sys.stderr)
            failed.append(method)
        else:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failed:
        print("Incomplete benchmark: " + ", ".join(failed), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
