"""End-to-end Automated License Plate Recognition (ALPR) pipeline."""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import ALPRConfig
from .deskew import deskew_plate
from .detector import PlateCandidate, PlateDetector
from .ocr_engine import OCRResult, PlateOCREngine
from .preprocessing import preprocess_plate_roi
from .segmentation import CharacterSegment, segment_characters


@dataclass
class PlateRecognitionOutput:
    """Complete result for one detected and recognized license plate."""

    plate_text: str
    raw_text: str
    ocr_confidence: float
    detection_score: float
    combined_score: float
    bbox: Tuple[int, int, int, int]
    quad: Optional[np.ndarray]
    pathway: str
    skew_angle_deg: float
    ocr_method: str
    num_segments: int
    segments: List[CharacterSegment] = field(default_factory=list)
    # Intermediate stage images for debugging, visualization, and notebook inspection
    raw_crop: Optional[np.ndarray] = None
    deskewed_crop: Optional[np.ndarray] = None
    denoised_gray: Optional[np.ndarray] = None
    binary_mask: Optional[np.ndarray] = None
    ocr_ready_image: Optional[np.ndarray] = None


@dataclass
class ALPRResult:
    """Top-level result returned by ALPRPipeline.process_image()."""

    plates: List[PlateRecognitionOutput]
    best_plate: Optional[PlateRecognitionOutput]
    all_candidates: List[PlateCandidate]
    timings_ms: Dict[str, float]
    image_shape: Tuple[int, int]


class ALPRPipeline:
    """
    End-to-end classical + OCR Automated License Plate Recognition system.

    Pipeline stages:
      1. Multi-pathway OpenCV contour & morphological plate localization
      2. Four-point perspective rectification & Hough/projection skew correction
      3. Edge-preserving denoising (bilateral + CLAHE) & adaptive/Otsu binarization
      4. Connected-component & vertical-projection character segmentation
      5. Multi-representation Tesseract OCR fusion & regional post-processing
    """

    def __init__(self, config: Optional[ALPRConfig] = None) -> None:
        self.config = config or ALPRConfig()
        self.detector = PlateDetector(self.config)
        self.ocr_engine = PlateOCREngine(self.config)

    def process_plate_crop(
        self,
        plate_bgr: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        quad: Optional[np.ndarray] = None,
        full_image: Optional[np.ndarray] = None,
        detection_score: float = 1.0,
        pathway: str = "direct_crop",
    ) -> Tuple[PlateRecognitionOutput, Dict[str, float]]:
        """Run stages 2-5 directly on a localized plate ROI."""
        h, w = plate_bgr.shape[:2]
        if bbox is None:
            bbox = (0, 0, w, h)

        t0 = time.perf_counter()
        deskewed, skew_angle = deskew_plate(
            plate_bgr, self.config, quad=quad, full_image=full_image
        )
        t1 = time.perf_counter()

        prep = preprocess_plate_roi(deskewed, self.config)
        t2 = time.perf_counter()

        segments = segment_characters(prep["binary"], self.config)
        t3 = time.perf_counter()

        ocr_res: OCRResult = self.ocr_engine.recognize(
            ocr_binary=prep["ocr_ready"],
            ocr_gray=prep["ocr_gray"],
            segments=segments,
        )
        t4 = time.perf_counter()

        # Combined ranking score balances geometric detection quality, OCR confidence, and string completeness
        text_len_score = min(len(ocr_res.clean_text), 7) / 7.0 if 4 <= len(ocr_res.clean_text) <= 10 else 0.0
        combined = float(
            0.45 * detection_score + 0.40 * ocr_res.confidence + 0.15 * text_len_score
        )

        output = PlateRecognitionOutput(
            plate_text=ocr_res.clean_text,
            raw_text=ocr_res.raw_text,
            ocr_confidence=ocr_res.confidence,
            detection_score=float(round(detection_score, 4)),
            combined_score=float(round(min(1.0, combined), 4)),
            bbox=bbox,
            quad=quad,
            pathway=pathway,
            skew_angle_deg=skew_angle,
            ocr_method=ocr_res.method,
            num_segments=len(segments),
            segments=segments,
            raw_crop=plate_bgr,
            deskewed_crop=deskewed,
            denoised_gray=prep["denoised"],
            binary_mask=prep["binary"],
            ocr_ready_image=prep["ocr_ready"],
        )

        timings = {
            "deskew_ms": (t1 - t0) * 1000.0,
            "preprocess_ms": (t2 - t1) * 1000.0,
            "segment_ms": (t3 - t2) * 1000.0,
            "ocr_ms": (t4 - t3) * 1000.0,
        }
        return output, timings

    def process_image(
        self,
        image_bgr: np.ndarray,
        known_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> ALPRResult:
        """
        Run the complete ALPR pipeline on a BGR image.

        If `known_bbox` (x, y, w, h) is supplied, skips detection and evaluates
        rectification + preprocessing + segmentation + OCR directly on that box.
        """
        t_start = time.perf_counter()
        img_h, img_w = image_bgr.shape[:2]

        if known_bbox is not None:
            x, y, w, h = known_bbox
            candidates = [
                PlateCandidate(
                    bbox=(x, y, w, h),
                    quad=None,
                    score=1.0,
                    pathway="ground_truth_roi",
                    aspect_ratio=w / float(max(h, 1)),
                )
            ]
            detect_ms = 0.0
        else:
            t_det0 = time.perf_counter()
            candidates = self.detector.detect(image_bgr)
            detect_ms = (time.perf_counter() - t_det0) * 1000.0

        outputs: List[PlateRecognitionOutput] = []
        stage_totals = {
            "detect_ms": detect_ms,
            "deskew_ms": 0.0,
            "preprocess_ms": 0.0,
            "segment_ms": 0.0,
            "ocr_ms": 0.0,
        }

        for cand in candidates:
            x, y, w, h = cand.bbox
            crop = image_bgr[y: y + h, x: x + w].copy()
            if crop.size == 0:
                continue
            out, t_sub = self.process_plate_crop(
                plate_bgr=crop,
                bbox=cand.bbox,
                quad=cand.quad,
                full_image=image_bgr,
                detection_score=cand.score,
                pathway=cand.pathway,
            )
            for k, v in t_sub.items():
                stage_totals[k] += v
            outputs.append(out)

            # Early-exit optimization: stop running Tesseract on lower-ranked distractors
            # once a high-confidence candidate produces a strong valid plate reading
            seg_ok = (not self.config.enable_segmentation) or (out.num_segments >= 4)
            if (
                out.detection_score >= 0.70
                and out.ocr_confidence >= self.config.early_exit_confidence
                and 5 <= len(out.plate_text) <= 10
                and seg_ok
            ):
                break

        # Rank recognized plates: prefer geometrically strong candidates with valid-length OCR
        outputs.sort(
            key=lambda o: (
                1 if (len(o.plate_text) >= 4 and o.detection_score >= 0.45) else 0,
                o.combined_score,
                o.detection_score,
            ),
            reverse=True,
        )

        best = outputs[0] if outputs else None
        stage_totals["total_ms"] = (time.perf_counter() - t_start) * 1000.0
        stage_totals = {k: round(v, 2) for k, v in stage_totals.items()}

        return ALPRResult(
            plates=outputs,
            best_plate=best,
            all_candidates=candidates,
            timings_ms=stage_totals,
            image_shape=(img_h, img_w),
        )

    def process_file(self, image_path: str) -> ALPRResult:
        """Load an image from disk and run the full ALPR pipeline."""
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.process_image(image)
