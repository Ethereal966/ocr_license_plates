"""Configuration dataclasses and regional plate format specifications for ALPR."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class RegionalPlateSpec:
    """Specification for a regional license plate format."""

    name: str
    aspect_ratio_range: Tuple[float, float]
    min_chars: int
    max_chars: int
    # Regex patterns representing valid plate structures (spaces/hyphens stripped)
    patterns: List[str] = field(default_factory=list)
    # Character position type hint templates: 'L' = letter, 'D' = digit, 'A' = alphanumeric
    templates: List[str] = field(default_factory=list)


REGIONAL_SPECS: Dict[str, RegionalPlateSpec] = {
    "AUTO": RegionalPlateSpec(
        name="Universal / Auto-Detect",
        aspect_ratio_range=(1.5, 6.2),
        min_chars=4,
        max_chars=10,
        patterns=[
            r"^[A-Z]{2,3}[0-9]{3,4}$",          # US standard (ABC1234)
            r"^[0-9][A-Z]{3}[0-9]{3}$",         # California (7ABC123)
            r"^[A-Z]{1,3}[A-Z]{1,2}[0-9]{1,4}$",  # German/EU (KPC1313, BMA2048)
            r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$",      # UK (AB12CDE)
            r"^[A-Z]{2}[0-9]{3}[A-Z]{2}$",      # French/Italian (AB123CD)
            r"^[0-9]{4}[A-Z]{3}$",              # Gulf/Spanish (4829KSA, 1234BCD)
            r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$",  # Indian standard (KL01CA2555)
            r"^[A-Z0-9]{4,10}$",                # Generic fallback
        ],
        templates=[
            "LLLDDDD",
            "DLLLDDD",
            "LLDDLLL",
            "LLDDDLL",
            "DDDDLLL",
            "LLLDDD",
            "LLDDLLDDDD",
            "LLDDLDDDD",
        ],
    ),
    "US": RegionalPlateSpec(
        name="United States Standard (12x6 in)",
        aspect_ratio_range=(1.7, 3.0),
        min_chars=5,
        max_chars=8,
        patterns=[
            r"^[A-Z]{3}[0-9]{4}$",
            r"^[A-Z]{3}[0-9]{3}$",
            r"^[0-9][A-Z]{3}[0-9]{3}$",
            r"^[A-Z0-9]{5,8}$",
        ],
        templates=["LLLDDDD", "DLLLDDD", "LLLDDD"],
    ),
    "EU": RegionalPlateSpec(
        name="European Union Standard (520x110 mm)",
        aspect_ratio_range=(3.0, 5.8),
        min_chars=5,
        max_chars=9,
        patterns=[
            r"^[A-Z]{1,3}[A-Z]{1,2}[0-9]{1,4}$",
            r"^[A-Z]{2}[0-9]{3}[A-Z]{2}$",
            r"^[A-Z0-9]{5,9}$",
        ],
        templates=["LLLDDDD", "LLDDDLL", "LLDDDD"],
    ),
    "UK": RegionalPlateSpec(
        name="United Kingdom Standard",
        aspect_ratio_range=(3.0, 5.6),
        min_chars=6,
        max_chars=7,
        patterns=[
            r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$",
            r"^[A-Z0-9]{6,7}$",
        ],
        templates=["LLDDLLL"],
    ),
    "GCC": RegionalPlateSpec(
        name="Gulf / Middle East Latin Alphanumeric",
        aspect_ratio_range=(2.0, 5.5),
        min_chars=5,
        max_chars=7,
        patterns=[
            r"^[0-9]{3,4}[A-Z]{3}$",
            r"^[A-Z]{3}[0-9]{3,4}$",
            r"^[A-Z0-9]{5,7}$",
        ],
        templates=["DDDDLLL", "DDDLLL", "LLLDDDD"],
    ),
}


@dataclass
class ALPRConfig:
    """Master configuration controlling every stage of the ALPR pipeline."""

    # General
    region: str = "AUTO"
    tesseract_cmd: Optional[str] = None

    # Stage 1: Plate Localization (OpenCV Contour + Morphological Detector)
    min_plate_area: int = 350
    max_plate_area_ratio: float = 0.45
    min_aspect_ratio: float = 1.5
    max_aspect_ratio: float = 6.2
    min_rectangularity: float = 0.42
    nms_iou_threshold: float = 0.35
    max_candidates: int = 4
    early_exit_confidence: float = 0.78

    # Stage 2: Noise Reduction & Contrast Enhancement
    enable_preprocessing: bool = True
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    clahe_clip_limit: float = 2.5
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    target_plate_height: int = 110

    # Stage 3: Skew Correction & Perspective Rectification
    enable_deskew: bool = True
    max_skew_angle: float = 25.0
    skew_angle_step: float = 0.5

    # Stage 4: Character Segmentation
    enable_segmentation: bool = True
    min_char_height_ratio: float = 0.32
    max_char_height_ratio: float = 0.92
    min_char_width_ratio: float = 0.025
    max_char_width_ratio: float = 0.25
    min_char_aspect_ratio: float = 0.14
    max_char_aspect_ratio: float = 1.15
    min_char_fill_ratio: float = 0.12
    max_char_fill_ratio: float = 0.92

    # Stage 5: OCR & Post-Processing
    enable_postprocessing: bool = True
    ocr_whitelist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    tesseract_oem: int = 3
    use_segmented_char_fusion: bool = True
    strip_eu_blue_band: bool = True
