"""Container gate OCR pipeline.

Trigger-burst stills -> container-code region detection (YOLOX-s fine-tuned
on container-number data) -> deskew -> PP-OCRv4 EN recognizer via RapidOCR
(Apache-2.0, ONNX Runtime, no Paddle framework) -> regex
``^[A-Z]{3}[UJZ]\\d{7}$`` -> ISO 6346 check digit -> FAIL-CLOSED to the
human-review queue on any mismatch. Target < 1 s/truck on 4-core x86.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from ..detectors.base import Detector, DetectorError
from ..iso6346 import DEFAULT_OWNER_LEXICON, extract_code, parse_code

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateReadResult:
    status: str  # "confirmed" | "needs-review"
    code: str | None
    confidence: float
    check_digit_valid: bool
    owner_lexicon_match: str | None
    raw_text: str
    reason: str


class RapidOcrRecognizer:
    """PP-OCRv4 EN recognizer via RapidOCR (ONNX Runtime, CPU)."""

    def __init__(self):
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        except Exception as exc:
            raise DetectorError(f"RapidOCR init failed: {exc}") from exc

    @property
    def model_version(self) -> str:
        return "pp-ocrv4-en-rapidocr"

    def recognize(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        """Return [(text, confidence)] for recognized lines."""
        try:
            result, _ = self._engine(image_bgr)
        except Exception as exc:
            raise DetectorError(f"OCR inference failed: {exc}") from exc
        if not result:
            return []
        return [(line[1], float(line[2])) for line in result]


def deskew_region(region_bgr: np.ndarray) -> np.ndarray:
    """Deskew a cropped code region using its dominant text-edge orientation.

    Uses minAreaRect over thresholded dark-text pixels; safe no-op when the
    skew cannot be estimated (returns the original crop)."""
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 20:
        return region_bgr
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle >= 45 else -angle
    if abs(angle) < 0.5 or abs(angle) > 30:
        return region_bgr
    h, w = region_bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        region_bgr, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def enhance_low_light(frame_bgr: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel — low-light/harmattan preconditioning."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


class GateOcrPipeline:
    """Per-truck burst -> single fail-closed gate read."""

    def __init__(
        self,
        region_detector: Detector,
        recognizer: RapidOcrRecognizer,
        *,
        max_burst_frames: int = 5,
        min_region_confidence: float = 0.4,
        owner_lexicon: tuple[str, ...] = DEFAULT_OWNER_LEXICON,
    ):
        self._detector = region_detector
        self._recognizer = recognizer
        self._max_burst = max_burst_frames
        self._min_region_conf = min_region_confidence
        self._lexicon = owner_lexicon

    @property
    def model_version(self) -> str:
        return f"{self._detector.model_version}+{self._recognizer.model_version}"

    def read_burst(self, frames: list[np.ndarray]) -> GateReadResult:
        """Process a trigger burst; returns one fail-closed result.

        Every frame is attempted; the first check-digit-valid code wins. Any
        failure mode (no region, no OCR line, regex/check-digit mismatch)
        produces ``needs-review`` — never a guessed code.
        """
        best_raw, best_conf = "", 0.0
        review_reason = "no code region detected in burst"
        for frame in frames[: self._max_burst]:
            enhanced = enhance_low_light(frame)
            try:
                detections = self._detector.detect(enhanced)
            except DetectorError as exc:
                raise  # model failure -> caller marks camera degraded
            regions = [d for d in detections if d.score >= self._min_region_conf]
            if regions:
                review_reason = "no check-digit-valid code in burst"
            for det in sorted(regions, key=lambda d: -d.score):
                x1, y1 = max(0, int(det.x1)), max(0, int(det.y1))
                x2, y2 = min(frame.shape[1], int(det.x2)), min(frame.shape[0], int(det.y2))
                if x2 - x1 < 10 or y2 - y1 < 5:
                    continue
                crop = deskew_region(enhanced[y1:y2, x1:x2])
                try:
                    lines = self._recognizer.recognize(crop)
                except DetectorError:
                    raise
                for text, conf in lines:
                    if conf > best_conf:
                        best_raw, best_conf = text, conf
                    code = extract_code(text)
                    if code is not None:
                        parsed = parse_code(code, self._lexicon)
                        return GateReadResult(
                            status="confirmed",
                            code=code,
                            confidence=conf,
                            check_digit_valid=True,
                            owner_lexicon_match=parsed.owner_lexicon_match,
                            raw_text=text,
                            reason="",
                        )
        if not best_raw:
            best_raw = ""
        return GateReadResult(
            status="needs-review",
            code=None,
            confidence=best_conf,
            check_digit_valid=False,
            owner_lexicon_match=None,
            raw_text=best_raw,
            reason=review_reason,
        )
