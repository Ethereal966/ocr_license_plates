"""Visualization utilities for annotated detections and multi-stage pipeline strips."""

from typing import Optional
import cv2
import numpy as np

from .pipeline import ALPRResult, PlateRecognitionOutput


def draw_detection_overlay(
    image_bgr: np.ndarray,
    result: ALPRResult,
    show_all_candidates: bool = False,
) -> np.ndarray:
    """Draw detected plate bounding box, quadrilateral, and recognized text onto a copy of the image."""
    vis = image_bgr.copy()

    if show_all_candidates:
        for cand in result.all_candidates:
            x, y, w, h = cand.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 180, 255), 1)

    best = result.best_plate
    if best is None:
        cv2.putText(
            vis,
            "No License Plate Detected",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 230),
            2,
            cv2.LINE_AA,
        )
        return vis

    x, y, w, h = best.bbox
    if best.quad is not None and len(best.quad) == 4:
        pts = best.quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (255, 190, 0), 2, cv2.LINE_AA)

    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 220, 60), 3)

    label = best.plate_text if best.plate_text else "[UNREAD]"
    tag = f"{label} ({best.ocr_confidence * 100:.0f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, min(1.0, vis.shape[1] / 850.0))
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, thickness)

    ty = max(th + 10, y - 8)
    cv2.rectangle(
        vis,
        (x, ty - th - 8),
        (x + tw + 12, ty + baseline + 2),
        (0, 175, 45),
        -1,
    )
    cv2.putText(
        vis,
        tag,
        (x + 6, ty - 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return vis


def draw_segmented_characters(plate_out: PlateRecognitionOutput) -> np.ndarray:
    """Visualize segmented character bounding boxes over the resized binary/denoised plate."""
    if plate_out.denoised_gray is not None:
        canvas = cv2.cvtColor(plate_out.denoised_gray, cv2.COLOR_GRAY2BGR)
    elif plate_out.deskewed_crop is not None:
        canvas = plate_out.deskewed_crop.copy()
    else:
        return np.zeros((110, 320, 3), dtype=np.uint8)

    for idx, seg in enumerate(plate_out.segments):
        sx, sy, sw, sh = seg.bbox
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (0, 220, 40), 2)
        cv2.putText(
            canvas,
            str(idx + 1),
            (sx, max(12, sy - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _fit_panel(img: np.ndarray, width: int, height: int, title: str) -> np.ndarray:
    """Place an image centered inside a titled dark-header panel."""
    header_h = 28
    panel = np.full((height + header_h, width, 3), 245, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width, header_h), (35, 47, 62), -1)
    cv2.putText(
        panel,
        title,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if img is None or img.size == 0:
        return panel

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ih, iw = bgr.shape[:2]
    scale = min((width - 12) / float(max(iw, 1)), (height - 12) / float(max(ih, 1)))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    ox = (width - nw) // 2
    oy = header_h + (height - nh) // 2
    panel[oy: oy + nh, ox: ox + nw] = resized
    cv2.rectangle(panel, (0, 0), (width - 1, height + header_h - 1), (200, 205, 212), 1)
    return panel


def build_pipeline_summary_board(
    image_bgr: np.ndarray,
    result: ALPRResult,
    ground_truth: Optional[str] = None,
) -> np.ndarray:
    """
    Create a publication-grade 2x3 visual board showing every pipeline stage:
      1. Input + Detected Plate Overlay
      2. Raw Localized Plate ROI
      3. Perspective / Skew Rectified ROI
      4. Bilateral + CLAHE Denoised Grayscale
      5. Adaptive/Otsu Binary Mask
      6. Character Segmentation + Final OCR Prediction
    """
    pw, ph = 360, 180
    overlay = draw_detection_overlay(image_bgr, result)
    p1 = _fit_panel(overlay, pw, ph, "1. Contour & Morph Plate Detection")

    best = result.best_plate
    if best is None:
        empty = np.full((ph, pw, 3), 235, dtype=np.uint8)
        p2 = _fit_panel(empty, pw, ph, "2. Localized Plate ROI")
        p3 = _fit_panel(empty, pw, ph, "3. Skew Correction")
        p4 = _fit_panel(empty, pw, ph, "4. Noise Reduction & CLAHE")
        p5 = _fit_panel(empty, pw, ph, "5. Adaptive/Otsu Binarization")
        p6 = _fit_panel(empty, pw, ph, "6. Character Segmentation & OCR")
    else:
        p2 = _fit_panel(best.raw_crop, pw, ph, f"2. Localized ROI ({best.pathway})")
        p3 = _fit_panel(
            best.deskewed_crop,
            pw,
            ph,
            f"3. Deskewed ({best.skew_angle_deg:+.1f} deg)",
        )
        p4 = _fit_panel(best.denoised_gray, pw, ph, "4. Bilateral + CLAHE Denoised")
        p5 = _fit_panel(best.binary_mask, pw, ph, "5. Clean Binary Mask")
        seg_vis = draw_segmented_characters(best)
        title6 = f"6. Segmented ({best.num_segments} chars) -> {best.plate_text or 'N/A'}"
        p6 = _fit_panel(seg_vis, pw, ph, title6)

    top_row = np.hstack([p1, p2, p3])
    bot_row = np.hstack([p4, p5, p6])
    grid = np.vstack([top_row, bot_row])

    # Footer banner with OCR prediction, optional GT comparison, and runtime
    footer_h = 44
    footer = np.full((footer_h, grid.shape[1], 3), (24, 34, 46), dtype=np.uint8)
    pred = best.plate_text if best and best.plate_text else "NONE"
    conf = best.ocr_confidence * 100.0 if best else 0.0
    total_ms = result.timings_ms.get("total_ms", 0.0)
    summary_text = f"Predicted: {pred}   |   OCR Conf: {conf:.1f}%   |   Time: {total_ms:.1f} ms"
    if ground_truth is not None:
        match_str = "EXACT MATCH" if pred == ground_truth else f"GT: {ground_truth}"
        summary_text += f"   |   {match_str}"
    cv2.putText(
        footer,
        summary_text,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (110, 245, 140) if (ground_truth is None or pred == ground_truth) else (90, 150, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([grid, footer])
