"""Command-Line Interface (CLI) for Automated License Plate Recognition (ALPR)."""

import argparse
import csv
import json
from pathlib import Path
from typing import List
import cv2

from alpr import (
    ALPRConfig,
    ALPRPipeline,
    build_pipeline_summary_board,
    draw_detection_overlay,
)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def process_single_image(
    pipeline: ALPRPipeline,
    image_path: Path,
    save_board: Path = None,
    save_overlay: Path = None,
) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    result = pipeline.process_image(image)
    best = result.best_plate

    record = {
        "file": str(image_path),
        "plate_text": best.plate_text if best else "",
        "raw_text": best.raw_text if best else "",
        "ocr_confidence": best.ocr_confidence if best else 0.0,
        "detection_score": best.detection_score if best else 0.0,
        "bbox": list(best.bbox) if best else None,
        "pathway": best.pathway if best else "",
        "skew_angle_deg": best.skew_angle_deg if best else 0.0,
        "num_segments": best.num_segments if best else 0,
        "ocr_method": best.ocr_method if best else "",
        "total_ms": result.timings_ms.get("total_ms", 0.0),
    }

    if save_board is not None:
        board = build_pipeline_summary_board(image, result)
        save_board.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_board), board)

    if save_overlay is not None:
        overlay = draw_detection_overlay(image, result)
        save_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_overlay), overlay)

    return record


def run_webcam(pipeline: ALPRPipeline, camera_index: int = 0) -> None:
    """Run live ALPR inference on a webcam feed. Press 'q' to quit, 's' to save snapshot."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    print("Live ALPR Webcam Mode started. Press 's' to save snapshot, 'q' to quit.")
    snap_idx = 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipeline.process_image(frame)
            vis = draw_detection_overlay(frame, res)
            fps = 1000.0 / max(res.timings_ms.get("total_ms", 1.0), 1.0)
            cv2.putText(
                vis,
                f"FPS: {fps:.1f} | Press 's' save, 'q' quit",
                (12, vis.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("ALPR Live Demo", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                out_name = f"webcam_snapshot_{snap_idx:02d}.png"
                board = build_pipeline_summary_board(frame, res)
                cv2.imwrite(out_name, board)
                print(f"Saved snapshot: {out_name}")
                snap_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Optical Character Recognition (OCR) for License Plates CLI"
    )
    parser.add_argument("--image", type=Path, help="Path to a single input image.")
    parser.add_argument("--dir", type=Path, help="Directory of images for batch ALPR.")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam ALPR demo.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam device index.")
    parser.add_argument(
        "--region",
        type=str,
        default="AUTO",
        choices=["AUTO", "US", "EU", "UK", "GCC"],
        help="Regional license plate format hint.",
    )
    parser.add_argument("--output-dir", type=Path, help="Optional directory to save visual boards.")
    parser.add_argument("--csv-out", type=Path, help="Optional CSV output path for batch mode.")
    parser.add_argument("--tesseract-cmd", type=str, default=None, help="Explicit path to tesseract executable.")
    args = parser.parse_args()

    config = ALPRConfig(region=args.region, tesseract_cmd=args.tesseract_cmd)
    pipeline = ALPRPipeline(config)

    if args.webcam:
        run_webcam(pipeline, args.camera_index)
        return

    if args.image:
        board_path = (args.output_dir / f"{args.image.stem}_board.png") if args.output_dir else None
        overlay_path = (args.output_dir / f"{args.image.stem}_overlay.png") if args.output_dir else None
        rec = process_single_image(pipeline, args.image, save_board=board_path, save_overlay=overlay_path)
        print(json.dumps(rec, indent=2))
        return

    if args.dir:
        images: List[Path] = sorted(
            p for p in args.dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        rows = []
        for img_path in images:
            board_path = (args.output_dir / f"{img_path.stem}_board.png") if args.output_dir else None
            rec = process_single_image(pipeline, img_path, save_board=board_path)
            rows.append(rec)
            print(
                f"{img_path.name:40s} -> {rec['plate_text'] or '[NONE]':10s} "
                f"(conf={rec['ocr_confidence']*100:5.1f}%, {rec['total_ms']:6.1f} ms)"
            )

        if args.csv_out and rows:
            args.csv_out.parent.mkdir(parents=True, exist_ok=True)
            with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nSaved batch results CSV to {args.csv_out}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
