"""Download and index the Kaggle 'Car License Plate Detection' dataset (andrewmvd/car-plate-detection)."""

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List


def parse_voc_xml(xml_path: Path) -> Dict:
    """Parse a PASCAL VOC XML annotation file into a structured dictionary."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename", default="")
    size = root.find("size")
    width = int(size.findtext("width", default="0")) if size is not None else 0
    height = int(size.findtext("height", default="0")) if size is not None else 0

    boxes: List[Dict] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", default="licence")
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = int(float(bnd.findtext("xmin", default="0")))
        ymin = int(float(bnd.findtext("ymin", default="0")))
        xmax = int(float(bnd.findtext("xmax", default="0")))
        ymax = int(float(bnd.findtext("ymax", default="0")))
        boxes.append({
            "label": name,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "bbox_xywh": [xmin, ymin, max(1, xmax - xmin), max(1, ymax - ymin)],
        })

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "boxes": boxes,
    }


def build_manifest(dataset_dir: Path) -> Path:
    """Index all images and PASCAL VOC annotations into a clean JSON manifest."""
    images_dir = dataset_dir / "images"
    ann_dir = dataset_dir / "annotations"

    records = []
    if ann_dir.exists():
        for xml_file in sorted(ann_dir.glob("*.xml")):
            parsed = parse_voc_xml(xml_file)
            img_path = images_dir / parsed["filename"]
            if img_path.exists():
                parsed["image_relpath"] = f"images/{parsed['filename']}"
                parsed["xml_relpath"] = f"annotations/{xml_file.name}"
                records.append(parsed)

    manifest_path = dataset_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "andrewmvd/car-plate-detection",
                "num_images": len(records),
                "total_plates": sum(len(r["boxes"]) for r in records),
                "records": records,
            },
            f,
            indent=2,
        )
    return manifest_path


def download_dataset(output_dir: Path) -> Path:
    """Download dataset via kagglehub and copy into `output_dir`."""
    import kagglehub

    print("Downloading 'andrewmvd/car-plate-detection' via kagglehub...")
    cached_path = Path(kagglehub.dataset_download("andrewmvd/car-plate-detection"))
    print(f"Downloaded to cache: {cached_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "annotations"):
        src = cached_path / sub
        dst = output_dir / sub
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    manifest = build_manifest(output_dir)
    print(f"Dataset ready at {output_dir} (manifest: {manifest})")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Kaggle Car License Plate Detection dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "kaggle_car_plates",
        help="Target directory for images and annotations.",
    )
    args = parser.parse_args()
    download_dataset(args.output_dir)


if __name__ == "__main__":
    main()
