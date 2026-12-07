"""Multi-pathway OpenCV contour and morphological license plate detector."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np

from .config import ALPRConfig
from .preprocessing import apply_clahe, to_grayscale


@dataclass
class PlateCandidate:
    """A localized candidate license plate region."""

    bbox: Tuple[int, int, int, int]          # (x, y, w, h) in original image coords
    quad: Optional[np.ndarray]               # Optional (4, 2) float32 corner polygon
    score: float                             # Composite localization confidence [0, 1]
    pathway: str                             # Detection pathway name
    aspect_ratio: float                      # Width / height ratio
    angle: float = 0.0                       # MinAreaRect tilt angle (degrees)


def compute_iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Compute Intersection-over-Union (IoU) between two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / max(union, 1e-6))


def _clamp_bbox(
    x: int, y: int, w: int, h: int, img_w: int, img_h: int
) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x, img_w - 1))
    y1 = max(0, min(y, img_h - 1))
    x2 = max(x1 + 1, min(x + w, img_w))
    y2 = max(y1 + 1, min(y + h, img_h))
    return (x1, y1, x2 - x1, y2 - y1)


def _normalize_min_area_rect(
    rect: Tuple[Tuple[float, float], Tuple[float, float], float]
) -> Tuple[float, float, float]:
    """Return (width, height, horizontal_tilt_deg) with width >= height."""
    (_, _), (rw, rh), angle = rect
    if rw < rh:
        rw, rh = rh, rw
        angle = angle + 90.0
    # Normalize angle into [-90, 90]
    while angle > 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return float(rw), float(rh), float(angle)


class PlateDetector:
    """
    Multi-pathway classical OpenCV license plate detector combining:
      1. Edge + Quadrilateral Contour Detection (Canny + approxPolyDP)
      2. Morphological Blackhat/Tophat + Sobel-X Vertical Edge Density Contours
      3. High-Contrast Plate Color / Adaptive Contour Segmentation
    followed by character-density candidate scoring and Non-Maximum Suppression.
    """

    def __init__(self, config: Optional[ALPRConfig] = None) -> None:
        self.config = config or ALPRConfig()

    def _is_valid_geometry(
        self,
        w: float,
        h: float,
        img_area: int,
        rectangularity: float,
    ) -> bool:
        if w < 24 or h < 10:
            return False
        area = w * h
        if area < self.config.min_plate_area:
            return False
        if area > img_area * self.config.max_plate_area_ratio:
            return False
        ar = w / max(h, 1e-6)
        if not (self.config.min_aspect_ratio <= ar <= self.config.max_aspect_ratio):
            return False
        if rectangularity < self.config.min_rectangularity:
            return False
        return True

    def _score_candidate(
        self,
        gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
        rectangularity: float,
        has_quad: bool,
    ) -> float:
        """
        Compute a principled CV confidence score in [0, 1] for a candidate ROI
        based on text-like vertical edge energy, horizontal intensity transitions,
        character-like connected components, local contrast, and aspect-ratio prior.
        """
        x, y, w, h = bbox
        roi = gray[y: y + h, x: x + w]
        if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 25:
            return 0.0

        # Standardize ROI size for scale-invariant feature scoring
        target_h = 64
        target_w = max(40, min(420, int(round(w * (target_h / float(h))))))
        roi_std = cv2.resize(roi, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # 1. Local contrast score (plates have sharp dark/light separation)
        contrast = float(np.std(roi_std))
        contrast_score = min(1.0, contrast / 55.0)

        # 2. Vertical edge density (Sobel-X captures character strokes strongly)
        sobel_x = np.abs(cv2.Sobel(roi_std, cv2.CV_32F, 1, 0, ksize=3))
        sobel_y = np.abs(cv2.Sobel(roi_std, cv2.CV_32F, 0, 1, ksize=3))
        mean_sx = float(np.mean(sobel_x))
        mean_sy = float(np.mean(sobel_y)) + 1e-5
        edge_energy_score = min(1.0, mean_sx / 65.0)
        # License plates typically have stronger vertical strokes than pure horizontal bars
        vert_ratio_score = min(1.0, (mean_sx / mean_sy) / 1.4)

        # 3. Horizontal transition frequency along central band (35%..65% height)
        _, bin_roi = cv2.threshold(roi_std, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        band = bin_roi[int(target_h * 0.30): int(target_h * 0.70), :]
        transitions = np.sum(np.abs(np.diff(band.astype(np.int16), axis=1)) > 0, axis=1)
        avg_trans = float(np.mean(transitions)) if transitions.size > 0 else 0.0
        # 5-9 characters usually yield 10-32 edge transitions per scanline
        if 8.0 <= avg_trans <= 38.0:
            trans_score = 1.0 - abs(avg_trans - 18.0) / 28.0
            trans_score = max(0.35, min(1.0, trans_score))
        else:
            trans_score = max(0.0, 1.0 - abs(avg_trans - 18.0) / 36.0)

        # 4. Character-like connected components inside the ROI
        # Check both polarities (dark-on-light and light-on-dark)
        best_char_count = 0
        for mask in (bin_roi, cv2.bitwise_not(bin_roi)):
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            count = 0
            for lbl in range(1, n_lbl):
                cw = stats[lbl, cv2.CC_STAT_WIDTH]
                ch = stats[lbl, cv2.CC_STAT_HEIGHT]
                carea = stats[lbl, cv2.CC_STAT_AREA]
                if 0.30 * target_h <= ch <= 0.90 * target_h:
                    if 0.02 * target_w <= cw <= 0.25 * target_w:
                        if 0.12 <= (cw / max(ch, 1.0)) <= 1.1 and carea >= 25:
                            count += 1
            best_char_count = max(best_char_count, count)

        if 4 <= best_char_count <= 10:
            char_score = 1.0
        elif best_char_count in (3, 11, 12):
            char_score = 0.65
        else:
            char_score = max(0.05, min(0.45, best_char_count / 5.0))

        # 5. Aspect ratio prior (US ~2.0, EU/UK/GCC ~3.5-4.7)
        ar = w / float(h)
        ar_score = 1.0 if 1.8 <= ar <= 5.2 else 0.65

        quad_bonus = 0.08 if has_quad else 0.0
        score = (
            0.22 * edge_energy_score
            + 0.14 * vert_ratio_score
            + 0.20 * trans_score
            + 0.26 * char_score
            + 0.10 * contrast_score
            + 0.08 * min(1.0, rectangularity)
            + quad_bonus
        ) * (0.85 + 0.15 * ar_score)

        return float(max(0.0, min(1.0, score)))

    def _detect_quad_contours(
        self, gray: np.ndarray, img_w: int, img_h: int
    ) -> List[PlateCandidate]:
        """Pathway 1: Bilateral filtering + multi-threshold Canny + quadrilateral contours."""
        candidates: List[PlateCandidate] = []
        img_area = img_w * img_h
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)

        for low, high in ((30, 150), (50, 200)):
            edges = cv2.Canny(filtered, low, high)
            # Light closing bridges tiny 1-2px gaps in plate borders
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:80]

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self.config.min_plate_area * 0.6:
                    continue

                peri = cv2.arcLength(cnt, True)
                quad = None
                for eps_mult in (0.018, 0.028, 0.04):
                    approx = cv2.approxPolyDP(cnt, eps_mult * peri, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        quad = approx.reshape(4, 2).astype(np.float32)
                        break

                rect = cv2.minAreaRect(cnt)
                rw, rh, angle = _normalize_min_area_rect(rect)
                if abs(angle) > 32.0:
                    continue
                rect_area = max(rw * rh, 1.0)
                rectangularity = float(area / rect_area)

                if not self._is_valid_geometry(rw, rh, img_area, rectangularity):
                    continue

                x, y, bw, bh = cv2.boundingRect(cnt)
                bbox = _clamp_bbox(x, y, bw, bh, img_w, img_h)
                if quad is None and rectangularity >= 0.72:
                    quad = cv2.boxPoints(rect).astype(np.float32)

                score = self._score_candidate(gray, bbox, rectangularity, quad is not None)
                candidates.append(
                    PlateCandidate(
                        bbox=bbox,
                        quad=quad,
                        score=score,
                        pathway="quad_contour",
                        aspect_ratio=rw / max(rh, 1e-6),
                        angle=angle,
                    )
                )
        return candidates

    def _detect_morphological_sobel(
        self, gray: np.ndarray, img_w: int, img_h: int
    ) -> List[PlateCandidate]:
        """Pathway 2: Morphological Blackhat/Tophat + Sobel-X vertical edge clustering."""
        candidates: List[PlateCandidate] = []
        img_area = img_w * img_h
        enhanced = apply_clahe(gray, clip_limit=2.5)

        # Multi-scale morphological kernels handle both distant and close-up plates
        kw_small = max(11, int(round(img_w * 0.022)) | 1)
        kw_large = max(17, int(round(img_w * 0.042)) | 1)
        sq_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        for kw in sorted(set([kw_small, kw_large])):
            kh = max(5, int(round(kw * 0.28)) | 1)
            rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))

            for morph_op, mode_name in (
                (cv2.MORPH_BLACKHAT, "morph_blackhat"),
                (cv2.MORPH_TOPHAT, "morph_tophat"),
            ):
                morph = cv2.morphologyEx(enhanced, morph_op, rect_kernel)

                # Vertical edge emphasis via Sobel-X
                grad_x = cv2.Sobel(morph, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
                grad_x = np.absolute(grad_x)
                min_v, max_v = float(grad_x.min()), float(grad_x.max())
                if max_v - min_v < 1e-5:
                    continue
                grad_x = (255.0 * (grad_x - min_v) / (max_v - min_v)).astype(np.uint8)

                grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
                grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kernel)
                _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                # Clean noise and join neighboring characters into one plate blob
                thresh = cv2.erode(thresh, sq_kernel, iterations=1)
                thresh = cv2.dilate(thresh, sq_kernel, iterations=2)

                # Combine with light-region mask for blackhat (dark text on bright plate)
                if morph_op == cv2.MORPH_BLACKHAT:
                    light = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, sq_kernel)
                    _, light_mask = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    merged = cv2.bitwise_and(thresh, light_mask)
                    masks_to_scan = (thresh, merged)
                else:
                    masks_to_scan = (thresh,)

                for mask in masks_to_scan:
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:35]

                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area < self.config.min_plate_area * 0.5:
                            continue
                        rect = cv2.minAreaRect(cnt)
                        rw, rh, angle = _normalize_min_area_rect(rect)
                        if abs(angle) > 32.0:
                            continue
                        rectangularity = float(area / max(rw * rh, 1.0))

                        # Add small padding around tight text blobs so border characters aren't clipped
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        pad_x = max(4, int(round(bw * 0.06)))
                        pad_y = max(3, int(round(bh * 0.14)))
                        bbox = _clamp_bbox(x - pad_x, y - pad_y, bw + 2 * pad_x, bh + 2 * pad_y, img_w, img_h)

                        if not self._is_valid_geometry(bbox[2], bbox[3], img_area, max(rectangularity, 0.5)):
                            continue

                        score = self._score_candidate(gray, bbox, rectangularity, False)
                        candidates.append(
                            PlateCandidate(
                                bbox=bbox,
                                quad=None,
                                score=score,
                                pathway=mode_name,
                                aspect_ratio=bbox[2] / float(bbox[3]),
                                angle=angle,
                            )
                        )
        return candidates

    def _detect_color_plate_regions(
        self, image_bgr: np.ndarray, gray: np.ndarray, img_w: int, img_h: int
    ) -> List[PlateCandidate]:
        """Pathway 3: Bright white/yellow rectangular plate region segmentation in HSV."""
        candidates: List[PlateCandidate] = []
        if image_bgr.ndim != 3:
            return candidates

        img_area = img_w * img_h
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # White / light gray plates (low saturation, high value)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([180, 65, 255]))
        # Yellow plates (UK rear, EU taxis, Netherlands/Luxembourg)
        yellow_mask = cv2.inRange(hsv, np.array([15, 70, 120]), np.array([38, 255, 255]))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        for mask, mode_name in ((white_mask, "color_white"), (yellow_mask, "color_yellow")):
            clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self.config.min_plate_area * 0.7:
                    continue
                rect = cv2.minAreaRect(cnt)
                rw, rh, angle = _normalize_min_area_rect(rect)
                if abs(angle) > 32.0:
                    continue
                rectangularity = float(area / max(rw * rh, 1.0))
                if not self._is_valid_geometry(rw, rh, img_area, rectangularity):
                    continue

                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
                quad = approx.reshape(4, 2).astype(np.float32) if len(approx) == 4 else None

                x, y, bw, bh = cv2.boundingRect(cnt)
                bbox = _clamp_bbox(x, y, bw, bh, img_w, img_h)
                score = self._score_candidate(gray, bbox, rectangularity, quad is not None)
                candidates.append(
                    PlateCandidate(
                        bbox=bbox,
                        quad=quad,
                        score=score,
                        pathway=mode_name,
                        aspect_ratio=rw / max(rh, 1e-6),
                        angle=angle,
                    )
                )
        return candidates

    def _nms(self, candidates: List[PlateCandidate]) -> List[PlateCandidate]:
        """Greedy Non-Maximum Suppression sorted by descending composite score."""
        if not candidates:
            return []
        ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
        kept: List[PlateCandidate] = []
        for cand in ordered:
            if all(compute_iou(cand.bbox, k.bbox) < self.config.nms_iou_threshold for k in kept):
                kept.append(cand)
            if len(kept) >= self.config.max_candidates:
                break
        return kept

    def detect(self, image_bgr: np.ndarray) -> List[PlateCandidate]:
        """
        Detect candidate license plates in a full BGR vehicle image.
        Returns up to `config.max_candidates` non-overlapping PlateCandidate objects
        sorted by descending confidence score.
        """
        img_h, img_w = image_bgr.shape[:2]
        gray = to_grayscale(image_bgr)

        all_candidates: List[PlateCandidate] = []
        all_candidates.extend(self._detect_quad_contours(gray, img_w, img_h))
        all_candidates.extend(self._detect_morphological_sobel(gray, img_w, img_h))
        all_candidates.extend(self._detect_color_plate_regions(image_bgr, gray, img_w, img_h))

        kept = self._nms(all_candidates)

        # Fallback: if the input image itself is already a tight plate crop
        img_ar = img_w / float(max(img_h, 1))
        if not kept and 1.5 <= img_ar <= 6.5:
            kept.append(
                PlateCandidate(
                    bbox=(0, 0, img_w, img_h),
                    quad=None,
                    score=0.5,
                    pathway="full_image_fallback",
                    aspect_ratio=img_ar,
                    angle=0.0,
                )
            )

        return kept
