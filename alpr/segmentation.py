"""Character segmentation via connected components and vertical projection profiles."""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np

from .config import ALPRConfig


@dataclass
class CharacterSegment:
    """A single segmented character image and its bounding box on the plate ROI."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    image: np.ndarray                # Clean black-on-white padded character glyph
    binary_crop: np.ndarray          # Raw white-on-black binary glyph
    area: int


def _split_wide_blob_by_projection(
    blob_mask: np.ndarray,
    x_offset: int,
    y_offset: int,
    median_char_width: float,
) -> List[Tuple[int, int, int, int]]:
    """
    Split two or more touching/merged characters using local minima in the
    vertical projection profile sum_y B(y, x).
    """
    bh, bw = blob_mask.shape[:2]
    if median_char_width <= 0 or bw < median_char_width * 1.55:
        return [(x_offset, y_offset, bw, bh)]

    num_expected = max(2, int(round(bw / median_char_width)))
    if num_expected > 4:
        return [(x_offset, y_offset, bw, bh)]

    v_proj = np.sum(blob_mask > 0, axis=0).astype(np.float32)
    # Smooth projection slightly to avoid splitting on 1px serif notches
    if len(v_proj) >= 5:
        v_proj = np.convolve(v_proj, np.ones(3) / 3.0, mode="same")

    split_points = [0]
    for k in range(1, num_expected):
        expected_x = int(round((bw * k) / float(num_expected)))
        search_radius = max(3, int(round(bw * 0.12)))
        lo = max(split_points[-1] + 4, expected_x - search_radius)
        hi = min(bw - 4, expected_x + search_radius)
        if lo >= hi:
            continue
        valley_idx = int(lo + np.argmin(v_proj[lo:hi]))
        # Only split if valley is genuinely thin relative to character height
        if v_proj[valley_idx] <= bh * 0.42:
            split_points.append(valley_idx)
    split_points.append(bw)

    boxes = []
    for i in range(len(split_points) - 1):
        sx1, sx2 = split_points[i], split_points[i + 1]
        if sx2 - sx1 < 4:
            continue
        sub = blob_mask[:, sx1:sx2]
        ys, xs = np.where(sub > 0)
        if ys.size == 0:
            continue
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        boxes.append((x_offset + sx1 + x1, y_offset + y1, x2 - x1, y2 - y1))

    return boxes if boxes else [(x_offset, y_offset, bw, bh)]


def segment_characters(
    binary_plate: np.ndarray,
    config: ALPRConfig,
) -> List[CharacterSegment]:
    """
    Segment alphanumeric characters from a preprocessed white-on-black binary
    license plate image using:
      1. Connected-component analysis with geometric filtering (height, width, aspect ratio, fill).
      2. Vertical projection-profile splitting for wide touching character pairs.
      3. Vertical baseline & height-consistency outlier rejection (removes state logos,
         registration stickers, rivets, and tiny header text).
      4. Left-to-right spatial sorting and standardized glyph padding for OCR.
    """
    if not config.enable_segmentation:
        return []

    h, w = binary_plate.shape[:2]
    if h < 12 or w < 30:
        return []

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_plate, connectivity=8)

    raw_boxes: List[Tuple[int, int, int, int, int]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        h_ratio = bh / float(h)
        w_ratio = bw / float(w)
        ar = bw / float(max(bh, 1))
        fill = area / float(max(bw * bh, 1))

        if not (config.min_char_height_ratio <= h_ratio <= config.max_char_height_ratio):
            continue
        if w_ratio < config.min_char_width_ratio or w_ratio > config.max_char_width_ratio * 2.1:
            continue
        if ar < config.min_char_aspect_ratio or ar > config.max_char_aspect_ratio * 2.1:
            continue
        if not (config.min_char_fill_ratio <= fill <= config.max_char_fill_ratio):
            continue

        raw_boxes.append((x, y, bw, bh, lbl))

    if not raw_boxes:
        return []

    # Estimate typical single-character width from non-wide blobs
    normal_widths = [
        bw for (_, _, bw, bh, _) in raw_boxes
        if (bw / float(max(bh, 1))) <= config.max_char_aspect_ratio
    ]
    median_w = float(np.median(normal_widths)) if normal_widths else float(np.median([b[2] for b in raw_boxes]))

    # Step 2: Split touching/wide character pairs via vertical projection
    split_boxes: List[Tuple[int, int, int, int]] = []
    for x, y, bw, bh, lbl in raw_boxes:
        ar = bw / float(max(bh, 1))
        if ar > config.max_char_aspect_ratio * 1.15 and bw > median_w * 1.55:
            blob = np.where(labels[y: y + bh, x: x + bw] == lbl, 255, 0).astype(np.uint8)
            sub_boxes = _split_wide_blob_by_projection(blob, x, y, median_w)
            split_boxes.extend(sub_boxes)
        elif bw / float(w) <= config.max_char_width_ratio:
            split_boxes.append((x, y, bw, bh))

    if not split_boxes:
        return []

    # Step 3: Filter vertical consistency (characters on a single-line plate share
    # consistent height and vertical center y_c)
    heights = np.array([b[3] for b in split_boxes], dtype=np.float32)
    centers_y = np.array([b[1] + b[3] / 2.0 for b in split_boxes], dtype=np.float32)
    med_h = float(np.median(heights))
    med_cy = float(np.median(centers_y))

    consistent_boxes: List[Tuple[int, int, int, int]] = []
    for x, y, bw, bh in split_boxes:
        cy = y + bh / 2.0
        # Allow +-32% height variation (e.g., narrow '1' or slightly shorter glyphs)
        # and +-22% vertical center offset
        if (0.65 * med_h <= bh <= 1.35 * med_h) and (abs(cy - med_cy) <= 0.24 * h):
            consistent_boxes.append((x, y, bw, bh))

    # Fallback if consistency filter was too strict
    final_boxes = consistent_boxes if len(consistent_boxes) >= 3 else split_boxes

    # Remove boxes completely enclosed inside another box (e.g., hole of '0' or '8')
    filtered_nested: List[Tuple[int, int, int, int]] = []
    for i, (x1, y1, w1, h1) in enumerate(final_boxes):
        enclosed = False
        for j, (x2, y2, w2, h2) in enumerate(final_boxes):
            if i == j:
                continue
            if x1 >= x2 and y1 >= y2 and (x1 + w1) <= (x2 + w2) and (y1 + h1) <= (y2 + h2):
                enclosed = True
                break
        if not enclosed:
            filtered_nested.append((x1, y1, w1, h1))

    # Step 4: Sort left-to-right and build standardized OCR-ready character glyphs
    filtered_nested.sort(key=lambda b: b[0])

    segments: List[CharacterSegment] = []
    for x, y, bw, bh in filtered_nested:
        crop_bin = binary_plate[y: y + bh, x: x + bw].copy()
        area = int(np.count_nonzero(crop_bin))

        # Resize glyph to standardized 60px height with 14px white border (black text on white)
        target_ch = 60
        scale = target_ch / float(max(bh, 1))
        new_cw = max(8, int(round(bw * scale)))
        resized = cv2.resize(crop_bin, (new_cw, target_ch), interpolation=cv2.INTER_CUBIC)
        _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
        black_on_white = cv2.bitwise_not(resized)
        padded = cv2.copyMakeBorder(
            black_on_white, 14, 14, 16, 16, cv2.BORDER_CONSTANT, value=255
        )
        segments.append(
            CharacterSegment(
                bbox=(x, y, bw, bh),
                image=padded,
                binary_crop=crop_bin,
                area=area,
            )
        )

    return segments
