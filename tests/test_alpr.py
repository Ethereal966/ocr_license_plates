"""Unit and integration tests for the ALPR Python package."""

import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpr import (
    ALPRConfig,
    ALPRPipeline,
    PlateDetector,
    apply_regional_postprocessing,
    compute_iou,
    deskew_plate,
    four_point_perspective_warp,
    preprocess_plate_roi,
    resolve_tesseract_binary,
    segment_characters,
)


def _make_synthetic_plate_card(text: str = "ABC1234") -> np.ndarray:
    """Create a crisp synthetic plate mounted on a dark car-bumper background."""
    bg = np.full((360, 640, 3), 55, dtype=np.uint8)
    px, py, pw, ph = 180, 130, 280, 95
    cv2.rectangle(bg, (px, py), (px + pw, py + ph), (242, 244, 246), -1)
    cv2.rectangle(bg, (px, py), (px + pw, py + ph), (25, 25, 25), 3)
    cv2.putText(
        bg,
        text,
        (px + 22, py + 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.75,
        (20, 20, 20),
        4,
        cv2.LINE_AA,
    )
    return bg


def test_compute_iou_exact_and_disjoint():
    assert compute_iou((10, 10, 100, 50), (10, 10, 100, 50)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 50, 50), (100, 100, 50, 50)) == pytest.approx(0.0)
    # 50% overlap on width -> inter=2500, union=7500 -> 1/3
    assert compute_iou((0, 0, 100, 50), (50, 0, 100, 50)) == pytest.approx(1.0 / 3.0, rel=1e-3)


def test_four_point_perspective_warp_recovers_rectangle():
    img = _make_synthetic_plate_card("KPC1313")
    quad = np.array([[180, 130], [460, 130], [460, 225], [180, 225]], dtype=np.float32)
    warped = four_point_perspective_warp(img, quad)
    assert warped.shape[1] >= 250
    assert warped.shape[0] >= 80


def test_deskew_plate_corrects_rotation():
    card = _make_synthetic_plate_card("BMA2048")
    crop = card[125:230, 175:465]
    h, w = crop.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -10.0, 1.0)
    tilted = cv2.warpAffine(crop, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    cfg = ALPRConfig(enable_deskew=True)
    rectified, est_angle = deskew_plate(tilted, cfg)
    assert rectified.shape[:2] == tilted.shape[:2]
    assert abs(est_angle) >= 4.0


def test_preprocessing_and_character_segmentation():
    card = _make_synthetic_plate_card("ABC1234")
    crop = card[130:225, 180:460]
    cfg = ALPRConfig()
    prep = preprocess_plate_roi(crop, cfg)

    assert prep["binary"].ndim == 2
    assert prep["ocr_ready"].ndim == 2
    segments = segment_characters(prep["binary"], cfg)
    assert 5 <= len(segments) <= 8
    # Verify segments are ordered strictly left-to-right
    xs = [s.bbox[0] for s in segments]
    assert xs == sorted(xs)


def test_regional_postprocessing_disambiguates_confusable_glyphs():
    # US LLLDDDD: '0' in letter slot -> 'O', 'O' in digit slot -> '0'
    assert apply_regional_postprocessing("AB012O4", region="US") == "ABO1204"
    # UK LLDDLLL: 'I' in digit slot -> '1', '8' in letter slot -> 'B'
    assert apply_regional_postprocessing("AB1IC8E", region="UK") == "AB11CBE"
    # GCC DDDDLLL: 'S' in digit slot -> '5', '4' in letter slot -> 'A' (2 confusable edits)
    assert apply_regional_postprocessing("482SKS4", region="GCC") == "4825KSA"


def test_detector_localizes_synthetic_plate():
    card = _make_synthetic_plate_card("XY7890")
    detector = PlateDetector(ALPRConfig())
    cands = detector.detect(card)
    assert len(cands) >= 1
    best_iou = max(compute_iou(c.bbox, (180, 130, 280, 95)) for c in cands)
    assert best_iou >= 0.55


@pytest.mark.skipif(resolve_tesseract_binary() is None, reason="Tesseract OCR binary not installed")
def test_end_to_end_pipeline_on_sample_image():
    sample_path = ROOT / "data" / "sample_images" / "sample_01_us_clean.jpg"
    if not sample_path.exists():
        pytest.skip("Sample dataset not generated yet")
    pipeline = ALPRPipeline(ALPRConfig(region="US"))
    result = pipeline.process_file(str(sample_path))
    assert result.best_plate is not None
    assert result.best_plate.plate_text == "ABC1234"
    assert result.best_plate.ocr_confidence >= 0.50
