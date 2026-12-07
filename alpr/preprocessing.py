"""Noise reduction, contrast enhancement, and adaptive binarization for ALPR."""

from typing import Tuple
import cv2
import numpy as np

from .config import ALPRConfig


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or BGRA image to single-channel grayscale."""
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def denoise_image(
    gray: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Edge-preserving noise reduction using bilateral filtering + mild median cleanup."""
    # Detect high impulse (salt-and-pepper) noise via Laplacian / extreme pixel ratio
    extreme_ratio = float(np.mean((gray <= 3) | (gray >= 252)))
    working = gray
    if extreme_ratio > 0.03:
        working = cv2.medianBlur(working, 3)
    return cv2.bilateralFilter(working, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def detect_and_crop_eu_band(plate_bgr: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Detect a blue EU/regional country strip on the left edge of a plate ROI
    and crop it off so the country letter (e.g., 'D', 'F', 'GB') is not confused
    with plate characters.

    Returns:
        (cropped_plate_bgr, x_offset)
    """
    if plate_bgr.ndim != 3 or plate_bgr.shape[1] < 80:
        return plate_bgr, 0

    h, w = plate_bgr.shape[:2]
    hsv = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)

    # Blue hue range in OpenCV HSV (H in [95, 135], moderate-to-high saturation)
    lower_blue = np.array([95, 70, 40], dtype=np.uint8)
    upper_blue = np.array([138, 255, 255], dtype=np.uint8)
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Inspect leftmost 18% of plate width
    inspect_w = max(8, int(w * 0.18))
    col_blue_ratio = np.mean(blue_mask[:, :inspect_w] > 0, axis=0)

    # A valid EU blue strip has >= 45% blue pixels per column starting near x=0
    blue_cols = np.where(col_blue_ratio > 0.42)[0]
    if len(blue_cols) >= max(4, int(w * 0.035)) and blue_cols[0] <= int(w * 0.06):
        cut_x = int(blue_cols[-1]) + 2
        # Never cut more than 18% of the plate width
        if 4 <= cut_x <= int(w * 0.18):
            return plate_bgr[:, cut_x:].copy(), cut_x

    return plate_bgr, 0


def resize_plate_roi(plate: np.ndarray, target_height: int = 110) -> np.ndarray:
    """Resize plate ROI preserving aspect ratio to a standardized height for OCR."""
    h, w = plate.shape[:2]
    if h == 0 or w == 0:
        return plate
    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(plate, (new_w, target_height), interpolation=interp)


def estimate_polarity_and_binarize(
    gray: np.ndarray,
    enable_preprocessing: bool = True,
) -> Tuple[np.ndarray, bool]:
    """
    Binarize a plate ROI so that characters are WHITE (255) on BLACK (0) background
    for character segmentation, while also returning whether the original plate was
    light-on-dark (inverted).

    Uses a fusion of Otsu global thresholding and local adaptive Gaussian thresholding
    to remain robust under uneven shadows and glare.
    """
    if not enable_preprocessing:
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return otsu, False

    # Illumination normalization via morphological background division (homomorphic-like)
    k_bg = max(15, (min(gray.shape[:2]) // 3) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg_bright = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
    normalized = cv2.divide(gray, np.maximum(bg_bright, 1), scale=255)

    # Blend normalized with CLAHE-enhanced original to preserve crisp edges
    enhanced = cv2.addWeighted(gray, 0.55, normalized, 0.45, 0)

    # Adaptive Gaussian threshold (characters dark on bright background -> BINARY_INV)
    block_size = max(15, (gray.shape[0] // 3) | 1)
    if block_size % 2 == 0:
        block_size += 1
    adaptive_inv = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        9,
    )
    _, otsu_inv = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Check plate polarity robustly using interior statistics:
    # A genuine dark-background (inverted) plate has dark interior median (< 95)
    # with bright foreground character strokes (p92 > 155). Checking interior
    # avoids being fooled by dark plastic plate frames on white plates.
    interior = gray[
        int(gray.shape[0] * 0.18): int(gray.shape[0] * 0.82),
        int(gray.shape[1] * 0.10): int(gray.shape[1] * 0.90),
    ]
    inverted = False
    if interior.size > 0 and np.median(interior) < 95 and np.percentile(interior, 92) > 155:
        # Dark background with bright characters (e.g., vintage or diplomatic plates)
        inverted = True
        adaptive_fg = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            -9,
        )
        _, otsu_fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.bitwise_and(adaptive_fg, otsu_fg)
    else:
        # Combine adaptive and Otsu using consensus where reasonable; fallback to adaptive if Otsu wipes text
        combined = cv2.bitwise_and(adaptive_inv, otsu_inv)
        fg_ratio = float(np.mean(combined > 0))
        if 0.06 <= fg_ratio <= 0.55:
            binary = combined
        else:
            binary = adaptive_inv

    # Remove tiny isolated speckle noise with a small morphological opening
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)

    # Clear frame borders connected to the image edges
    binary = clear_border_artifacts(binary)
    return binary, inverted


def clear_border_artifacts(binary: np.ndarray) -> np.ndarray:
    """
    Remove frame borders, bolts, and non-character blobs touching the outer edges
    of the plate ROI while keeping genuine characters intact.
    """
    h, w = binary.shape[:2]
    cleaned = binary.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        bw = stats[label, cv2.CC_STAT_WIDTH]
        bh = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        touches_h_edge = (y <= 1) or (y + bh >= h - 1)
        touches_v_edge = (x <= 1) or (x + bw >= w - 1)

        # Wide horizontal border bar touching top/bottom
        if touches_h_edge and bw > w * 0.45:
            cleaned[labels == label] = 0
        # Full-height vertical frame edge touching left/right
        elif touches_v_edge and bh > h * 0.85 and bw < w * 0.08:
            cleaned[labels == label] = 0
        # Tiny corner bolt / noise touching any edge
        elif (touches_h_edge or touches_v_edge) and area < (h * w * 0.004):
            cleaned[labels == label] = 0
        # Very thin horizontal header/footer text (e.g., state slogan / dealer frame)
        elif touches_h_edge and bh < h * 0.24:
            cleaned[labels == label] = 0

    return cleaned


def preprocess_plate_roi(
    plate_bgr: np.ndarray,
    config: ALPRConfig,
) -> dict:
    """
    Full preprocessing pipeline for a localized, deskewed license plate ROI.

    Returns a dictionary containing intermediate images for both OCR and visualization:
      - cropped_bgr: plate BGR after optional EU blue-band stripping
      - resized_bgr: standardized height BGR image
      - gray: grayscale ROI
      - denoised: bilateral-filtered & CLAHE-enhanced grayscale ROI
      - binary: clean white-on-black binary mask for character segmentation
      - ocr_ready: black-on-white padded grayscale/binary image optimized for Tesseract
      - inverted: whether the plate was dark-background with bright text
      - eu_band_offset: pixels cropped from the left for EU blue band
    """
    eu_offset = 0
    working_bgr = plate_bgr.copy()
    if config.strip_eu_blue_band and working_bgr.ndim == 3:
        working_bgr, eu_offset = detect_and_crop_eu_band(working_bgr)

    resized_bgr = resize_plate_roi(working_bgr, config.target_plate_height)
    gray = to_grayscale(resized_bgr)

    if config.enable_preprocessing:
        denoised = denoise_image(
            gray,
            d=config.bilateral_d,
            sigma_color=config.bilateral_sigma_color,
            sigma_space=config.bilateral_sigma_space,
        )
        enhanced = apply_clahe(
            denoised,
            clip_limit=config.clahe_clip_limit,
            tile_grid_size=config.clahe_tile_grid_size,
        )
    else:
        denoised = gray.copy()
        enhanced = gray.copy()

    binary, inverted = estimate_polarity_and_binarize(
        enhanced,
        enable_preprocessing=config.enable_preprocessing,
    )

    # Create black-text-on-white-background OCR image with generous white border
    # (Tesseract performs significantly better with a ~12px quiet zone)
    ocr_binary = cv2.bitwise_not(binary)
    ocr_ready = cv2.copyMakeBorder(
        ocr_binary, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=255
    )

    # Also prepare a clean grayscale version with quiet zone for Tesseract LSTM
    gray_for_ocr = cv2.bitwise_not(enhanced) if inverted else enhanced
    gray_for_ocr = cv2.copyMakeBorder(
        gray_for_ocr, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=255
    )

    return {
        "cropped_bgr": working_bgr,
        "resized_bgr": resized_bgr,
        "gray": gray,
        "denoised": enhanced,
        "binary": binary,
        "ocr_ready": ocr_ready,
        "ocr_gray": gray_for_ocr,
        "inverted": inverted,
        "eu_band_offset": eu_offset,
    }
