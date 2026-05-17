from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


class SerialThreadPool:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def __enter__(self) -> "SerialThreadPool":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        return None

    def imap(self, func, iterable):
        for item in iterable:
            yield func(item)


def patch_ultralytics_threadpool() -> None:
    """
    In restricted Windows environments multiprocessing can fail with WinError 5
    during label caching. Replace Ultralytics ThreadPool with a serial fallback.
    """
    import ultralytics.data.dataset as yolo_dataset

    yolo_dataset.ThreadPool = SerialThreadPool


def configure_dataloader(pin_memory: bool) -> None:
    """Force Ultralytics DataLoader memory pinning behavior."""
    import ultralytics.data.build as data_build
    import ultralytics.data.utils as data_utils

    data_utils.PIN_MEMORY = pin_memory
    data_build.PIN_MEMORY = pin_memory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on a custom dataset")
    parser.add_argument("--data", type=str, default="data/custom.yaml", help="Path to dataset YAML")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Pretrained weights")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--project", type=str, default="runs/train", help="Output project folder")
    parser.add_argument("--name", type=str, default="custom_yolov8", help="Run name")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu, 0, 0,1")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (min 4)")
    parser.add_argument("--pin-memory", dest="pin_memory", action="store_true", help="Enable pinned host memory")
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false", help="Disable pinned host memory")
    parser.set_defaults(pin_memory=True)
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp augmentation probability")
    parser.add_argument("--copy-paste", type=float, default=0.0, help="Copy-paste augmentation probability")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic in the last N epochs")
    parser.add_argument("--multi-scale", action="store_true", help="Enable multi-scale training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset YAML was not found: {args.data}")

    patch_ultralytics_threadpool()
    configure_dataloader(args.pin_memory)

    workers = max(4, args.workers)
    if workers != args.workers:
        print(f"Adjusted workers from {args.workers} to {workers} (minimum is 4).")

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
        workers=workers,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        close_mosaic=args.close_mosaic,
        multi_scale=args.multi_scale,
        pretrained=True,
    )


if __name__ == "__main__":
    main()
