from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on image(s)")
    parser.add_argument("--weights", type=str, default="runs/train/custom_yolov8/weights/best.pt", help="Path to model weights")
    parser.add_argument("--source", type=str, required=True, help="Path to image, folder, or URL")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--save", action="store_true", help="Save predicted images")
    parser.add_argument("--project", type=str, default="runs/predict", help="Output project folder")
    parser.add_argument("--name", type=str, default="custom_inference", help="Run name")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu, 0, 0,1")
    return parser.parse_args()


def validate_source(source: str) -> None:
    path = Path(source)
    if path.exists() and path.is_file() and path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image format: {path.suffix}")


def main() -> None:
    args = parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    validate_source(args.source)

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=args.save,
        project=args.project,
        name=args.name,
        device=args.device,
    )

    print(f"Processed {len(results)} frame(s).")
    if args.save:
        print(f"Saved outputs to: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
