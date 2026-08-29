"""ISO 6346 container-code parsing and check-digit validation.

Structure: 3-letter owner code (BIC) + 1 category letter (U/J/Z) + 6-digit
serial + 1 check digit. Check digit algorithm (per the CV stack brief
reference implementation):

- letters map to 10-38 in alphabetical order SKIPPING multiples of 11
  (A=10, B=12, ..., K=21, L=23, ..., U=32, V=34, ..., Z=38); digits keep
  their face value;
- each value is multiplied by 2^position (1, 2, 4, ..., 512);
- the sum mod 11 is the check digit, with 10 represented as 0.

Validation is FAIL-CLOSED: a code that fails the check digit must never be
emitted as a confirmed read; it goes to the human-review queue.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ^[A-Z]{3}[UJZ]\d{7}$ — 3 owner letters, category U/J/Z, 6 serial digits,
# 1 check digit.
CONTAINER_CODE_RE = re.compile(r"^[A-Z]{3}[UJZ]\d{7}$")


def _letter_values() -> dict[str, int]:
    vals, n = {}, 10
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        vals[ch] = n
        n += 1
        if n % 11 == 0:
            n += 1
    return vals


LETTER_VALUES = _letter_values()

# Owner codes common at Lagos (Apapa/Tin Can) and Onne — fuzzy-match lexicon.
DEFAULT_OWNER_LEXICON: tuple[str, ...] = (
    "MAEU",  # Maersk
    "MSCU",  # MSC
    "CMAU",  # CMA CGM
    "COSU",  # COSCO
    "HLCU",  # Hapag-Lloyd
    "ONEY",  # ONE
)


def iso6346_check_digit(code10: str) -> int:
    """Compute the check digit for the first 10 characters of a code.

    Reference algorithm (must not diverge):
    letters->10-38 skipping multiples of 11, weights 2^i, sum mod 11, 10->0.
    """
    if len(code10) != 10:
        raise ValueError("check digit input must be exactly 10 characters")
    total = sum(
        (LETTER_VALUES[c] if c.isalpha() else int(c)) * (1 << i)
        for i, c in enumerate(code10)
    )
    return (total % 11) % 10


def normalize_ocr_text(text: str) -> str:
    """Normalize raw OCR text for container-code extraction.

    Uppercases, strips whitespace/separators, and applies conservative
    OCR-confusable substitutions only where the position demands a digit
    (positions 5-11 of a candidate 11-char window are digits/serial+check).
    Confusable fixes are applied per-candidate in :func:`extract_code`.
    """
    return re.sub(r"[^A-Za-z0-9]", "", text.upper())


# Position-aware OCR confusables: index 3 is the category letter (U/J/Z),
# indices 4-10 are digits. Only applied when forming a *candidate*; the
# candidate still must pass regex + check digit, so a wrong fix fails closed.
_LETTER_AS_DIGIT = {"O": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "Q": "0", "T": "7"}
_DIGIT_AS_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}


def extract_code(text: str) -> str | None:
    """Extract the first regex- AND check-digit-valid ISO 6346 code from OCR
    text, or None (fail closed) if none validates.

    Slides an 11-character window over the normalized text; for each window
    applies position-aware confusable fixes, then requires the canonical
    regex and the check digit to agree. No candidate is ever returned on
    regex or check-digit failure.
    """
    normalized = normalize_ocr_text(text)
    for start in range(0, max(0, len(normalized) - 10)):
        window = normalized[start : start + 11]
        candidate = _fix_confusables(window)
        if CONTAINER_CODE_RE.match(candidate) and validate_code(candidate):
            return candidate
    return None


def _fix_confusables(window: str) -> str:
    chars = list(window)
    for i in range(3):  # owner code: letters
        if chars[i] in _DIGIT_AS_LETTER:
            chars[i] = _DIGIT_AS_LETTER[chars[i]]
    if chars[3] in _DIGIT_AS_LETTER and _DIGIT_AS_LETTER[chars[3]] in "UJZ":
        chars[3] = _DIGIT_AS_LETTER[chars[3]]
    for i in range(4, 11):  # serial + check: digits
        if chars[i] in _LETTER_AS_DIGIT:
            chars[i] = _LETTER_AS_DIGIT[chars[i]]
    return "".join(chars)


def validate_code(code: str) -> bool:
    """True iff ``code`` matches the ISO 6346 pattern and its check digit."""
    if not CONTAINER_CODE_RE.match(code):
        return False
    return iso6346_check_digit(code[:10]) == int(code[10])


@dataclass(frozen=True)
class ParsedCode:
    code: str
    owner_code: str
    category: str
    serial: str
    check_digit: int
    owner_lexicon_match: str | None  # canonical lexicon entry or None


def parse_code(code: str, owner_lexicon: tuple[str, ...] = DEFAULT_OWNER_LEXICON) -> ParsedCode:
    """Parse a check-digit-valid code; fuzzy-match the owner code against the
    lexicon. Raises ValueError on any validation failure (fail closed)."""
    if not validate_code(code):
        raise ValueError(f"invalid ISO 6346 code: {code!r}")
    owner = code[:4]  # owner (3) + category letter forms the BIC prefix
    lexicon_match = _fuzzy_owner_match(owner, owner_lexicon)
    return ParsedCode(
        code=code,
        owner_code=code[:3],
        category=code[3],
        serial=code[4:10],
        check_digit=int(code[10]),
        owner_lexicon_match=lexicon_match,
    )


def _fuzzy_owner_match(owner4: str, lexicon: tuple[str, ...]) -> str | None:
    """Exact match first; otherwise accept edit distance <= 1."""
    from .textmatch import levenshtein

    if owner4 in lexicon:
        return owner4
    best, best_dist = None, 2
    for entry in lexicon:
        dist = levenshtein(owner4, entry)
        if dist < best_dist:
            best, best_dist = entry, dist
    return best
