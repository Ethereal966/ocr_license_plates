"""Automated Optical Character Recognition (OCR) for License Plates (ALPR)."""

from .config import ALPRConfig, REGIONAL_SPECS, RegionalPlateSpec
from .deskew import deskew_plate, four_point_perspective_warp
from .detector import PlateCandidate, PlateDetector, compute_iou
from .ocr_engine import OCRResult, PlateOCREngine, apply_regional_postprocessing, resolve_tesseract_binary
from .pipeline import ALPRPipeline, ALPRResult, PlateRecognitionOutput
from .preprocessing import preprocess_plate_roi
from .segmentation import CharacterSegment, segment_characters
from .visualizer import build_pipeline_summary_board, draw_detection_overlay, draw_segmented_characters

__all__ = [
    "ALPRConfig",
    "REGIONAL_SPECS",
    "RegionalPlateSpec",
    "PlateCandidate",
    "PlateDetector",
    "compute_iou",
    "deskew_plate",
    "four_point_perspective_warp",
    "preprocess_plate_roi",
    "CharacterSegment",
    "segment_characters",
    "OCRResult",
    "PlateOCREngine",
    "apply_regional_postprocessing",
    "resolve_tesseract_binary",
    "PlateRecognitionOutput",
    "ALPRResult",
    "ALPRPipeline",
    "draw_detection_overlay",
    "draw_segmented_characters",
    "build_pipeline_summary_board",
]
