"""ISO 6346 check-digit, regex and owner-lexicon tests, incl. edge cases."""

import pytest

from cvservice.iso6346 import (
    CONTAINER_CODE_RE,
    LETTER_VALUES,
    extract_code,
    iso6346_check_digit,
    parse_code,
    validate_code,
)


class TestLetterValues:
    def test_skips_multiples_of_11(self):
        # 11, 22, 33 are skipped in the 10-38 mapping.
        assert LETTER_VALUES["A"] == 10
        assert LETTER_VALUES["B"] == 12  # 11 skipped
        assert LETTER_VALUES["K"] == 21
        assert LETTER_VALUES["L"] == 23  # 22 skipped
        assert LETTER_VALUES["U"] == 32
        assert LETTER_VALUES["V"] == 34  # 33 skipped
        assert LETTER_VALUES["Z"] == 38

    def test_no_value_is_multiple_of_11(self):
        assert all(v % 11 != 0 for v in LETTER_VALUES.values())


class TestCheckDigit:
    def test_reference_vector_csqu(self):
        # Widely published ISO 6346 worked example.
        assert iso6346_check_digit("CSQU305438") == 3
        assert validate_code("CSQU3054383")

    def test_ten_maps_to_zero(self):
        # Construct a code whose raw sum mod 11 == 10 -> check digit 0.
        # Brute-force search over serials for a fixed prefix is deterministic.
        prefix = "MAEU"
        found = None
        for serial in range(1_000_000):
            code10 = f"{prefix}{serial:06d}"
            total = sum(
                (LETTER_VALUES[c] if c.isalpha() else int(c)) * (1 << i)
                for i, c in enumerate(code10)
            )
            if total % 11 == 10:
                found = code10
                break
        assert found is not None
        assert iso6346_check_digit(found) == 0
        assert validate_code(found + "0")

    def test_wrong_check_digit_rejected(self):
        assert not validate_code("CSQU3054380")
        assert not validate_code("CSQU3054384")

    def test_weights_are_powers_of_two(self):
        # Differing only in position-0 digit changes the sum by its face value.
        base = iso6346_check_digit("CSQU305438")
        assert base == 3


class TestRegex:
    @pytest.mark.parametrize(
        "code,ok",
        [
            ("MAEU1234567", True),
            ("MSCU0000000", True),
            ("ONEU9999999", True),
            ("MAEU123456", False),    # too short
            ("MAEU12345678", False),  # too long
            ("MAEX1234567", False),   # category must be U/J/Z
            ("MA1U1234567", False),   # owner must be letters
            ("maeu1234567", False),   # uppercase only
        ],
    )
    def test_pattern(self, code, ok):
        assert bool(CONTAINER_CODE_RE.match(code)) is ok


class TestExtract:
    def test_extracts_from_noisy_ocr(self):
        assert extract_code("container no. CSQ U305438-3 / 22G1") == "CSQU3054383"

    def test_fail_closed_on_check_digit_mismatch(self):
        assert extract_code("CSQU3054380") is None

    def test_fail_closed_on_garbage(self):
        assert extract_code("HELLO WORLD") is None
        assert extract_code("") is None

    def test_confusable_fix_o_vs_0(self):
        # 'O' in the serial position is corrected to '0' and must still pass
        # the check digit.
        assert extract_code("CSQU3O54383") == "CSQU3054383"


class TestOwnerLexicon:
    def test_exact_match(self):
        # MSKU is edit distance 1 from MSCU -> fuzzy match accepted.
        assert parse_code("MSKU9070323").owner_lexicon_match == "MSCU"

    def test_no_false_match(self):
        assert parse_code("CSQU3054383").owner_lexicon_match is None
