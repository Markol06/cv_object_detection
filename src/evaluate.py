from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 model")
    parser.add_argument("--weights", type=str, default="runs/train/custom_yolov8/weights/best.pt", help="Path to model weights")
    parser.add_argument("--data", type=str, default="data/custom.yaml", help="Path to dataset YAML")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu, 0, 0,1")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset YAML was not found: {args.data}")

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, split=args.split, device=args.device, workers=args.workers)

    print("=== Validation Metrics ===")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
