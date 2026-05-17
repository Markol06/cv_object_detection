from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on video")
    parser.add_argument("--weights", type=str, default="runs/train/custom_yolov8/weights/best.pt", help="Path to model weights")
    parser.add_argument("--source", type=str, required=True, help="Path to video file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--project", type=str, default="runs/predict", help="Output project folder")
    parser.add_argument("--name", type=str, default="video_inference", help="Run name")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu, 0, 0,1")
    parser.add_argument("--show", action="store_true", help="Show live inference window")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode to avoid accumulating all results in RAM",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Start inference from this second in the source video",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Stop after this many seconds of input video (e.g. 180 for 3 minutes)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many frames",
    )
    parser.add_argument(
        "--keep-temp-clip",
        action="store_true",
        help="Keep temporary clipped video when --start-seconds is used",
    )
    return parser.parse_args()


def resolve_frame_limit(source_path: Path, max_seconds: float | None, max_frames: int | None) -> int | None:
    if max_frames is not None and max_frames > 0:
        return max_frames

    if max_seconds is None or max_seconds <= 0:
        return None

    cap = cv2.VideoCapture(str(source_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()

    if fps <= 0:
        raise ValueError("Could not read FPS from video. Use --max-frames instead.")

    return int(max_seconds * fps)


def prepare_segment_if_needed(
    source_path: Path,
    start_seconds: float,
    frame_limit: int | None,
    project: Path,
    name: str,
) -> tuple[Path, Path | None]:
    if start_seconds <= 0 and frame_limit is None:
        return source_path, None

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {source_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read source video properties (fps/width/height).")

    start_frame = max(0, int(start_seconds * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    temp_dir = project / name / "_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_clip = temp_dir / "segment.mp4"

    writer = cv2.VideoWriter(
        str(temp_clip),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
        if frame_limit is not None and written >= frame_limit:
            break

    cap.release()
    writer.release()

    if written == 0:
        raise RuntimeError("No frames were written for selected segment. Check --start-seconds value.")

    return temp_clip, temp_clip


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    source_path = Path(args.source)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not source_path.exists():
        raise FileNotFoundError(f"Video not found: {source_path}")
    if source_path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported video format: {source_path.suffix}")

    project_path = Path(args.project)
    frame_limit = resolve_frame_limit(source_path, args.max_seconds, args.max_frames)

    effective_source, temp_clip = prepare_segment_if_needed(
        source_path,
        args.start_seconds,
        frame_limit,
        project_path,
        args.name,
    )

    # If we pre-clipped the source, stream=False is safe and avoids partial-write edge cases.
    use_stream = args.stream and temp_clip is None

    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(effective_source),
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=True,
        show=args.show,
        stream=use_stream,
        project=args.project,
        name=args.name,
        device=args.device,
    )

    if use_stream:
        for _ in results:
            pass

    if temp_clip is not None and not args.keep_temp_clip:
        try:
            temp_clip.unlink(missing_ok=True)
        except OSError:
            pass

    print(f"Saved video predictions to: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
