"""ISO 6346 container-code OCR pipeline (topic ``cv.container-code.v1``).

Consumes gate camera frame events (same frame contract as ``frames.py``,
input topic ``CV_CONTAINER_INPUT_TOPIC``, default
``cv.container-frames.v1``), runs OCR (rapidocr-onnxruntime, already a
dependency), extracts ISO 6346 container codes, validates the check digit,
and produces one signed envelope v1.0 event per distinct code read.

Consumer contract (singlewindow server/cvContainerConsumer.ts): the event
resource carries ``cameraId``, ``code`` (normalized 11-char ISO 6346),
``status`` ("confirmed" | "needs-review"), ``confidence``,
``checkDigitValid`` and ``modelVersion``. Reads with a bad check digit are
still emitted (status "needs-review", checkDigitValid=false) — the OCR
read is real evidence; the consumer decides the risk signal.

Fail-closed doctrine:
- enabled only via CV_CONTAINER_OCR_ENABLED=true; when enabled, rapidocr
  must import and initialize or startup aborts with
  CV_CONTAINER_OCR_UNAVAILABLE — the service never claims an OCR pipeline
  it cannot run;
- a frame with no decodable code produces ZERO events, never a guess;
- poison frames are rejected (CV_FRAME_INVALID), logged and skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from cvservice.errors import CV_CONTAINER_OCR_UNAVAILABLE, CVServiceError

# ── ISO 6346 ─────────────────────────────────────────────────────────────────

# Letter -> value per ISO 6346: A=10, then +1 per letter, skipping multiples
# of 11 (11, 22, 33 are not used).
_LETTER_VALUES: dict[str, int] = {}
_v = 10
for _ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    if _v % 11 == 0:
        _v += 1
    _LETTER_VALUES[_ch] = _v
    _v += 1

_CODE_RE = re.compile(r"^[A-Z]{3}[UJZ][0-9]{7}$")


def normalize_container_code(text: str) -> str:
    """Strip separators and uppercase — AAAU999999C form."""
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def iso6346_check_digit_valid(code: str) -> bool:
    """Validate the ISO 6346 check digit of a normalized 11-char code.
    Returns False (never raises) for malformed input — a malformed read is
    simply an invalid read."""
    if not _CODE_RE.match(code):
        return False
    total = 0
    for i, ch in enumerate(code[:10]):
        value = _LETTER_VALUES[ch] if ch.isalpha() else int(ch)
        total += value * (1 << i)
    check = total % 11
    if check == 10:
        check = 0
    return check == int(code[10])


def is_container_code_candidate(code: str) -> bool:
    """Structural match only (owner+category+serial+check-digit shape)."""
    return bool(_CODE_RE.match(code))


# ── OCR extraction ───────────────────────────────────────────────────────────

# Confidence at/above which a check-digit-valid read is "confirmed"; below
# it (or any invalid check digit) is "needs-review". Mirrors the 0.8 review
# threshold in the singlewindow consumer.
CONFIRMED_CONFIDENCE_THRESHOLD = 0.8


@dataclass(frozen=True)
class OcrToken:
    text: str
    confidence: float


@dataclass(frozen=True)
class ContainerCodeRead:
    code: str  # normalized 11-char ISO 6346
    confidence: float  # OCR confidence of the source token (0..1)
    check_digit_valid: bool

    @property
    def status(self) -> str:
        if self.check_digit_valid and self.confidence >= CONFIRMED_CONFIDENCE_THRESHOLD:
            return "confirmed"
        return "needs-review"


class ContainerOcrEngine(Protocol):
    """Minimal OCR surface; the production engine is RapidOcrEngine."""

    def read(self, image: np.ndarray) -> list[OcrToken]: ...


class RapidOcrEngine:
    """rapidocr-onnxruntime wrapper. Construction fails closed when the
    OCR runtime/models are unavailable — an OCR pipeline that cannot run
    is reported, never silently skipped."""

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except Exception as exc:
            raise CVServiceError(
                CV_CONTAINER_OCR_UNAVAILABLE,
                f"rapidocr-onnxruntime not importable: {exc}",
            ) from exc
        try:
            self._ocr = RapidOCR()
        except Exception as exc:
            raise CVServiceError(
                CV_CONTAINER_OCR_UNAVAILABLE,
                f"rapidocr init failed (models unavailable?): {exc}",
            ) from exc

    def read(self, image: np.ndarray) -> list[OcrToken]:
        result, _elapse = self._ocr(image)
        if not result:
            return []
        tokens: list[OcrToken] = []
        for _box, text, score in result:
            if text and isinstance(score, (int, float)):
                tokens.append(OcrToken(text=str(text), confidence=float(score)))
        return tokens


def extract_container_reads(tokens: list[OcrToken]) -> list[ContainerCodeRead]:
    """Extract distinct container-code reads from OCR tokens. Each token is
    normalized and matched against the ISO 6346 shape; the best-confidence
    read wins per distinct code. No code in the image -> empty list (a real
    result, never a fabricated read)."""
    best: dict[str, ContainerCodeRead] = {}
    for token in tokens:
        normalized = normalize_container_code(token.text)
        if not is_container_code_candidate(normalized):
            continue
        confidence = min(max(token.confidence, 0.0), 1.0)
        existing = best.get(normalized)
        if existing is None or confidence > existing.confidence:
            best[normalized] = ContainerCodeRead(
                code=normalized,
                confidence=confidence,
                check_digit_valid=iso6346_check_digit_valid(normalized),
            )
    return [best[code] for code in sorted(best)]
