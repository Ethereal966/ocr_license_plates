"""Tesseract OCR engine integration, character fusion, and regional post-processing."""

import os
import re
import shutil
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
import pytesseract

from .config import ALPRConfig, REGIONAL_SPECS
from .segmentation import CharacterSegment


# Visually confusable character pairs for format-aware post-processing
DIGIT_TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

LETTER_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "T": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "B": "8",
}


@dataclass
class OCRResult:
    """Structured OCR prediction from a single plate ROI."""

    raw_text: str
    clean_text: str
    confidence: float            # Normalized [0, 1]
    method: str                  # e.g., 'tesseract_full_binary', 'tesseract_fused'
    char_predictions: List[Tuple[str, float]]


def resolve_tesseract_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate the Tesseract executable across PATH and common Windows/Linux paths."""
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    found = shutil.which("tesseract")
    if found:
        return found

    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def sanitize_plate_text(text: str) -> str:
    """Keep only uppercase A-Z and digits 0-9."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def apply_regional_postprocessing(text: str, region: str = "AUTO") -> str:
    """
    Apply format-aware confusion disambiguation (e.g., O<->0, I<->1, B<->8, S<->5)
    when a candidate matches a known regional plate template with at most 2
    visually-confusable substitutions.
    """
    cleaned = sanitize_plate_text(text)
    if len(cleaned) < 4:
        return cleaned

    spec = REGIONAL_SPECS.get(region.upper(), REGIONAL_SPECS["AUTO"])

    # If already matching a valid regex cleanly, keep as-is
    for pattern in spec.patterns[:-1]:  # Exclude generic fallback
        if re.match(pattern, cleaned):
            return cleaned

    # Check if a template of identical length matches with minimal confusable edits
    best_candidate = cleaned
    best_edits = 999

    for tmpl in spec.templates:
        if len(tmpl) != len(cleaned):
            continue
        chars = list(cleaned)
        edits = 0
        possible = True
        for i, (ch, expected_type) in enumerate(zip(chars, tmpl)):
            if expected_type == "L" and ch.isdigit():
                if ch in DIGIT_TO_LETTER:
                    chars[i] = DIGIT_TO_LETTER[ch]
                    edits += 1
                else:
                    possible = False
                    break
            elif expected_type == "D" and ch.isalpha():
                if ch in LETTER_TO_DIGIT:
                    chars[i] = LETTER_TO_DIGIT[ch]
                    edits += 1
                else:
                    possible = False
                    break
        if possible and edits <= 2 and edits < best_edits:
            best_edits = edits
            best_candidate = "".join(chars)

    return best_candidate


class PlateOCREngine:
    """
    Tesseract OCR wrapper supporting multi-representation recognition
    (binarized ROI + grayscale ROI + segmented single-character verification)
    and confidence-weighted fusion with regional post-processing.
    """

    def __init__(self, config: Optional[ALPRConfig] = None) -> None:
        self.config = config or ALPRConfig()
        tess_path = resolve_tesseract_binary(self.config.tesseract_cmd)
        if tess_path:
            pytesseract.pytesseract.tesseract_cmd = tess_path
        self.tesseract_available = tess_path is not None

    def _run_tesseract_line(
        self, image: np.ndarray, psm: int = 7
    ) -> Tuple[str, float]:
        """Run Tesseract on a single plate line image and return (text, confidence in [0,1])."""
        cfg = (
            f"--oem {self.config.tesseract_oem} --psm {psm} "
            f"-c tessedit_char_whitelist={self.config.ocr_whitelist}"
        )
        try:
            data = pytesseract.image_to_data(
                image, config=cfg, output_type=pytesseract.Output.DICT
            )
            tokens: List[str] = []
            confs: List[float] = []
            for txt, conf in zip(data.get("text", []), data.get("conf", [])):
                s = sanitize_plate_text(str(txt))
                if not s:
                    continue
                try:
                    c_val = float(conf)
                except (TypeError, ValueError):
                    c_val = -1.0
                if c_val >= 0:
                    tokens.append(s)
                    confs.append(c_val / 100.0)
            if tokens:
                joined = "".join(tokens)
                avg_conf = float(np.mean(confs)) if confs else 0.0
                return joined, avg_conf

            # Fallback to simple string read if image_to_data returned empty
            raw = pytesseract.image_to_string(image, config=cfg)
            cleaned = sanitize_plate_text(raw)
            return cleaned, 0.45 if cleaned else 0.0
        except Exception:
            return "", 0.0

    def _recognize_segmented_chars(
        self, segments: List[CharacterSegment]
    ) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Recognize each segmented character individually using Tesseract PSM 10."""
        if not segments:
            return "", 0.0, []

        preds: List[Tuple[str, float]] = []
        cfg = (
            f"--oem {self.config.tesseract_oem} --psm 10 "
            f"-c tessedit_char_whitelist={self.config.ocr_whitelist}"
        )
        for seg in segments:
            ch = ""
            conf = 0.0
            try:
                data = pytesseract.image_to_data(
                    seg.image, config=cfg, output_type=pytesseract.Output.DICT
                )
                for txt, c in zip(data.get("text", []), data.get("conf", [])):
                    s = sanitize_plate_text(str(txt))
                    if s:
                        ch = s[0]
                        try:
                            conf = max(0.0, float(c) / 100.0)
                        except (TypeError, ValueError):
                            conf = 0.4
                        break
                if not ch:
                    raw = sanitize_plate_text(pytesseract.image_to_string(seg.image, config=cfg))
                    if raw:
                        ch = raw[0]
                        conf = 0.35
            except Exception:
                pass
            if ch:
                preds.append((ch, conf))

        text = "".join(p[0] for p in preds)
        avg_conf = float(np.mean([p[1] for p in preds])) if preds else 0.0
        return text, avg_conf, preds

    def _build_stitched_segments_image(
        self, segments: List[CharacterSegment]
    ) -> Optional[np.ndarray]:
        """
        Reconstruct a clean, uniformly spaced plate strip from segmented
        character glyphs. Removing inter-character clutter (seals, hyphens,
        bolts, state graphics) dramatically improves Tesseract line recognition.
        """
        if len(segments) < 3:
            return None
        glyphs = []
        target_h = 64
        for seg in segments:
            bh, bw = seg.binary_crop.shape[:2]
            scale = target_h / float(max(bh, 1))
            nw = max(8, int(round(bw * scale)))
            resized = cv2.resize(seg.binary_crop, (nw, target_h), interpolation=cv2.INTER_CUBIC)
            _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
            glyphs.append(cv2.bitwise_not(resized))

        spacer = np.full((target_h, 12), 255, dtype=np.uint8)
        pieces = []
        for idx, g in enumerate(glyphs):
            if idx > 0:
                pieces.append(spacer)
            pieces.append(g)
        strip = np.hstack(pieces)
        return cv2.copyMakeBorder(strip, 16, 16, 22, 22, cv2.BORDER_CONSTANT, value=255)

    def _score_ocr_hypothesis(self, text: str, conf: float, region: str) -> float:
        """Rank competing OCR hypotheses by length plausibility, format match, and confidence."""
        if not text:
            return 0.0
        spec = REGIONAL_SPECS.get(region.upper(), REGIONAL_SPECS["AUTO"])
        length_ok = spec.min_chars <= len(text) <= spec.max_chars
        length_factor = 1.0 if length_ok else (0.55 if 3 <= len(text) <= 10 else 0.25)

        format_bonus = 0.0
        for pattern in spec.patterns[:-1]:
            if re.match(pattern, text):
                format_bonus = 0.18
                break

        return float(conf * length_factor + format_bonus)

    def recognize(
        self,
        ocr_binary: np.ndarray,
        ocr_gray: Optional[np.ndarray] = None,
        segments: Optional[List[CharacterSegment]] = None,
    ) -> OCRResult:
        """
        Run OCR across multiple representations of the preprocessed plate and
        fuse hypotheses via format- and confidence-aware selection.
        """
        if not self.tesseract_available:
            return OCRResult(
                raw_text="",
                clean_text="",
                confidence=0.0,
                method="tesseract_unavailable",
                char_predictions=[],
            )

        hypotheses: List[Tuple[str, float, str, List[Tuple[str, float]]]] = []

        # Hypothesis 1: Full preprocessed binary plate (PSM 7 single text line)
        txt_bin, conf_bin = self._run_tesseract_line(ocr_binary, psm=7)
        if txt_bin:
            hypotheses.append((txt_bin, conf_bin, "tesseract_binary_psm7", []))

        # Hypothesis 2: Clean grayscale plate (PSM 7 — preserves anti-aliased strokes for LSTM)
        if ocr_gray is not None:
            txt_gray, conf_gray = self._run_tesseract_line(ocr_gray, psm=7)
            if txt_gray:
                hypotheses.append((txt_gray, conf_gray, "tesseract_gray_psm7", []))

        # Hypothesis 3: Reconstructed clean strip from segmented characters
        if self.config.use_segmented_char_fusion and segments:
            stitched = self._build_stitched_segments_image(segments)
            if stitched is not None:
                txt_stitch, conf_stitch = self._run_tesseract_line(stitched, psm=7)
                if txt_stitch:
                    hypotheses.append((txt_stitch, conf_stitch, "tesseract_stitched_segments", []))

            # Hypothesis 4: Individual character recognition (PSM 10) when line reads are weak
            best_so_far = max((h[1] for h in hypotheses), default=0.0)
            if best_so_far < 0.72 or not hypotheses:
                txt_seg, conf_seg, char_preds = self._recognize_segmented_chars(segments)
                if txt_seg:
                    hypotheses.append((txt_seg, conf_seg, "tesseract_char_psm10", char_preds))

        # Hypothesis 5: Sparse-text fallback (PSM 6) if PSM 7 missed everything
        if not hypotheses:
            txt_psm6, conf_psm6 = self._run_tesseract_line(ocr_binary, psm=6)
            if txt_psm6:
                hypotheses.append((txt_psm6, conf_psm6, "tesseract_binary_psm6", []))

        if not hypotheses:
            return OCRResult(
                raw_text="",
                clean_text="",
                confidence=0.0,
                method="no_text_detected",
                char_predictions=[],
            )

        # Pick highest-ranked hypothesis; boost consensus if two methods agree exactly
        text_votes = {}
        for txt, _, _, _ in hypotheses:
            text_votes[txt] = text_votes.get(txt, 0) + 1

        best_hyp = max(
            hypotheses,
            key=lambda h: (
                self._score_ocr_hypothesis(h[0], h[1], self.config.region)
                + (0.12 if text_votes.get(h[0], 0) >= 2 else 0.0)
            ),
        )

        raw_text, conf, method, char_preds = best_hyp
        clean_text = (
            apply_regional_postprocessing(raw_text, self.config.region)
            if self.config.enable_postprocessing
            else raw_text
        )

        return OCRResult(
            raw_text=raw_text,
            clean_text=clean_text,
            confidence=float(round(min(1.0, conf), 4)),
            method=method,
            char_predictions=char_preds,
        )
