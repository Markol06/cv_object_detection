from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class Record:
    image_id: str
    gtboxes: list[dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert CrowdHuman annotations to YOLO format")
    parser.add_argument(
        "--crowdhuman-root",
        type=str,
        default="datasets/CrowdHuman",
        help="Path to CrowdHuman root with Images/ and annotation_*.odgt",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="datasets/crowdhuman_yolo",
        help="Output dataset root in YOLO layout",
    )
    parser.add_argument(
        "--min-box-size",
        type=float,
        default=2.0,
        help="Skip boxes where width/height is below this value in pixels",
    )
    return parser.parse_args()


def read_odgt(path: Path) -> list[Record]:
    records: list[Record] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(Record(image_id=obj["ID"], gtboxes=obj.get("gtboxes", [])))
    return records


def find_image(images_dir: Path, image_id: str) -> Path:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = images_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Image not found for ID={image_id} in {images_dir}")


def to_yolo_line(fbox: Iterable[float], img_w: int, img_h: int) -> str | None:
    x, y, w, h = [float(v) for v in fbox]
    if w <= 0 or h <= 0:
        return None

    x1 = max(0.0, min(x, img_w - 1.0))
    y1 = max(0.0, min(y, img_h - 1.0))
    x2 = max(0.0, min(x + w, img_w - 1.0))
    y2 = max(0.0, min(y + h, img_h - 1.0))

    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return None

    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0

    return f"0 {cx / img_w:.6f} {cy / img_h:.6f} {bw / img_w:.6f} {bh / img_h:.6f}"


def convert_split(records: list[Record], split: str, images_dir: Path, output_root: Path, min_box_size: float) -> tuple[int, int]:
    from PIL import Image

    out_img_dir = output_root / "images" / split
    out_lbl_dir = output_root / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    images_written = 0
    labels_written = 0

    for rec in records:
        src_img = find_image(images_dir, rec.image_id)
        dst_img = out_img_dir / src_img.name
        shutil.copy2(src_img, dst_img)

        with Image.open(src_img) as im:
            img_w, img_h = im.size

        lines: list[str] = []
        for gt in rec.gtboxes:
            if gt.get("tag") != "person":
                continue
            extra = gt.get("extra", {})
            if int(extra.get("ignore", 0)) == 1:
                continue
            fbox = gt.get("fbox")
            if not fbox or len(fbox) != 4:
                continue
            if float(fbox[2]) < min_box_size or float(fbox[3]) < min_box_size:
                continue
            line = to_yolo_line(fbox, img_w, img_h)
            if line:
                lines.append(line)

        label_path = out_lbl_dir / f"{src_img.stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

        images_written += 1
        labels_written += len(lines)

    return images_written, labels_written


def main() -> None:
    args = parse_args()
    root = Path(args.crowdhuman_root)
    output_root = Path(args.output_root)

    images_dir = root / "Images"
    train_odgt = root / "annotation_train.odgt"
    val_odgt = root / "annotation_val.odgt"

    if not images_dir.exists():
        raise FileNotFoundError(f"Missing folder: {images_dir}")
    if not train_odgt.exists() or not val_odgt.exists():
        raise FileNotFoundError("Missing annotation files: annotation_train.odgt / annotation_val.odgt")

    train_records = read_odgt(train_odgt)
    val_records = read_odgt(val_odgt)

    tr_imgs, tr_lbls = convert_split(train_records, "train", images_dir, output_root, args.min_box_size)
    va_imgs, va_lbls = convert_split(val_records, "val", images_dir, output_root, args.min_box_size)

    print("=== CrowdHuman -> YOLO complete ===")
    print(f"Train images: {tr_imgs}, labels: {tr_lbls}")
    print(f"Val images:   {va_imgs}, labels: {va_lbls}")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()
