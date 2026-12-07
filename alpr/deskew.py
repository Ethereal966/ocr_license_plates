"""Perspective rectification and fine skew correction for license plates."""

from typing import Optional, Tuple
import cv2
import numpy as np

from .config import ALPRConfig


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 corner points consistently as:
      [top-left, top-right, bottom-right, bottom-left].
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left has smallest x+y
    rect[2] = pts[np.argmax(s)]  # bottom-right has largest x+y

    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]  # top-right has smallest y-x
    rect[3] = pts[np.argmax(diff)]  # bottom-left has largest y-x
    return rect


def four_point_perspective_warp(
    image: np.ndarray,
    quad: np.ndarray,
    margin_ratio: float = 0.02,
) -> np.ndarray:
    """
    Apply a 4-point homography perspective transform to rectify a tilted
    quadrilateral plate contour into a clean fronto-parallel rectangle.
    """
    rect = order_quad_points(quad)
    tl, tr, br, bl = rect

    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    max_width = max(int(round(max(width_top, width_bottom))), 20)

    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))
    max_height = max(int(round(max(height_left, height_right))), 12)

    # Slight outward expansion of destination or inward trim prevents clipping edges
    mx = int(round(max_width * margin_ratio))
    my = int(round(max_height * margin_ratio))

    dst = np.array(
        [
            [mx, my],
            [max_width - 1 + mx, my],
            [max_width - 1 + mx, max_height - 1 + my],
            [mx, max_height - 1 + my],
        ],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image,
        M,
        (max_width + 2 * mx, max_height + 2 * my),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def _rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate an image around its center by angle_deg (counter-clockwise positive)."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def estimate_skew_hough(gray: np.ndarray, max_angle: float = 25.0) -> Optional[float]:
    """
    Estimate plate skew angle using Probabilistic Hough Transform on Canny edges.
    Returns the median angle (degrees) of near-horizontal line segments, or None.
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_line_len = max(15, int(gray.shape[1] * 0.25))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=25,
        minLineLength=min_line_len,
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return None

    angles = []
    weights = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = np.hypot(dx, dy)
        if length < min_line_len:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= max_angle:
            angles.append(angle)
            weights.append(length)

    if not angles:
        return None

    # Weighted median via sorting
    order = np.argsort(angles)
    angles_sorted = np.array(angles)[order]
    weights_sorted = np.array(weights)[order]
    cum_w = np.cumsum(weights_sorted)
    median_idx = int(np.searchsorted(cum_w, cum_w[-1] * 0.5))
    return float(angles_sorted[min(median_idx, len(angles_sorted) - 1)])


def estimate_skew_projection(
    gray: np.ndarray,
    max_angle: float = 20.0,
    step: float = 0.5,
) -> float:
    """
    Estimate fine skew angle by maximizing the variance of the horizontal
    edge-projection profile across candidate rotation angles:
        theta* = argmax_theta Var( sum_x E_theta(y, x) )
    When text rows are perfectly horizontal, peaks and valleys in the row sum
    achieve maximum variance.
    """
    # Compute edge magnitude map (text strokes produce strong horizontal alignment)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 40, 140)
    if np.count_nonzero(edges) < 30:
        return 0.0

    # Downscale slightly for fast projection sweep if wide
    h, w = edges.shape[:2]
    if w > 240:
        scale = 240.0 / w
        edges_small = cv2.resize(edges, (240, max(20, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        edges_small = edges

    best_angle = 0.0
    best_score = -1.0

    # Coarse sweep first (2 deg steps) then fine sweep around peak
    coarse_angles = np.arange(-max_angle, max_angle + 0.1, 2.0)
    for angle in coarse_angles:
        rot = _rotate_image(edges_small, float(angle))
        proj = np.sum(rot, axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    fine_angles = np.arange(
        max(-max_angle, best_angle - 2.5),
        min(max_angle, best_angle + 2.5) + 0.01,
        step,
    )
    for angle in fine_angles:
        rot = _rotate_image(edges_small, float(angle))
        proj = np.sum(rot, axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle


def deskew_plate(
    plate_bgr: np.ndarray,
    config: ALPRConfig,
    quad: Optional[np.ndarray] = None,
    full_image: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Rectify and deskew a detected license plate ROI.

    Stage A: If a reliable 4-corner quadrilateral `quad` and `full_image` are
             available, apply four-point perspective homography warp.
    Stage B: Estimate residual skew using Hough line angle + horizontal
             projection variance maximization, and rotate to horizontal.

    Returns:
        (rectified_plate_bgr, applied_skew_angle_degrees)
    """
    if not config.enable_deskew:
        return plate_bgr.copy(), 0.0

    working = plate_bgr.copy()
    if quad is not None and full_image is not None and len(quad) == 4:
        warped = four_point_perspective_warp(full_image, quad)
        wh, ww = warped.shape[:2]
        if ww >= 25 and wh >= 10 and 1.3 <= (ww / float(wh)) <= 7.0:
            working = warped

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY) if working.ndim == 3 else working

    hough_angle = estimate_skew_hough(gray, max_angle=config.max_skew_angle)
    proj_angle = estimate_skew_projection(
        gray,
        max_angle=min(16.0, config.max_skew_angle),
        step=config.skew_angle_step,
    )

    # Fuse Hough and projection estimates cleanly:
    # If Hough found strong plate border lines and agrees closely with projection, blend them;
    # otherwise trust Hough when clearly non-trivial, else projection profile.
    if hough_angle is not None:
        if abs(hough_angle - proj_angle) <= 4.0:
            angle = 0.65 * hough_angle + 0.35 * proj_angle
        elif abs(hough_angle) <= 18.0:
            angle = hough_angle
        else:
            angle = proj_angle
    else:
        angle = proj_angle

    # Ignore micro-rotations (< 0.8 deg) to avoid unnecessary interpolation blur
    if abs(angle) < 0.8 or abs(angle) > config.max_skew_angle:
        return working, 0.0

    deskewed = _rotate_image(working, angle)
    return deskewed, float(round(angle, 2))
