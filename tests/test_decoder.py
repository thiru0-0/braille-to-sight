"""
Unit tests for the Braille decoder.
Tests all 26 letter mappings and edge cases.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from vision.braille_decoder import (
    decode_pattern,
    decode_patterns,
    get_pattern_confidence,
    get_all_patterns,
    BRAILLE_TO_LETTER,
    LETTER_TO_BRAILLE,
)


class TestDecodePattern:
    """Tests for single pattern decoding."""

    def test_letter_a(self):
        assert decode_pattern("100000") == "A"

    def test_letter_b(self):
        assert decode_pattern("110000") == "B"

    def test_letter_c(self):
        assert decode_pattern("100100") == "C"

    def test_letter_d(self):
        assert decode_pattern("100110") == "D"

    def test_letter_e(self):
        assert decode_pattern("100010") == "E"

    def test_letter_f(self):
        assert decode_pattern("110100") == "F"

    def test_letter_g(self):
        assert decode_pattern("110110") == "G"

    def test_letter_h(self):
        assert decode_pattern("110010") == "H"

    def test_letter_i(self):
        assert decode_pattern("010100") == "I"

    def test_letter_j(self):
        assert decode_pattern("010110") == "J"

    def test_letter_k(self):
        assert decode_pattern("101000") == "K"

    def test_letter_l(self):
        assert decode_pattern("111000") == "L"

    def test_letter_m(self):
        assert decode_pattern("101100") == "M"

    def test_letter_n(self):
        assert decode_pattern("101110") == "N"

    def test_letter_o(self):
        assert decode_pattern("101010") == "O"

    def test_letter_p(self):
        assert decode_pattern("111100") == "P"

    def test_letter_q(self):
        assert decode_pattern("111110") == "Q"

    def test_letter_r(self):
        assert decode_pattern("111010") == "R"

    def test_letter_s(self):
        assert decode_pattern("011100") == "S"

    def test_letter_t(self):
        assert decode_pattern("011110") == "T"

    def test_letter_u(self):
        assert decode_pattern("101001") == "U"

    def test_letter_v(self):
        assert decode_pattern("111001") == "V"

    def test_letter_w(self):
        assert decode_pattern("010111") == "W"

    def test_letter_x(self):
        assert decode_pattern("101101") == "X"

    def test_letter_y(self):
        assert decode_pattern("101111") == "Y"

    def test_letter_z(self):
        assert decode_pattern("101011") == "Z"

    def test_space(self):
        assert decode_pattern("000000") == " "

    def test_unknown_pattern(self):
        assert decode_pattern("111111") is None

    def test_invalid_length(self):
        assert decode_pattern("10000") is None  # 5 chars
        assert decode_pattern("1000000") is None  # 7 chars

    def test_empty_string(self):
        assert decode_pattern("") is None

    def test_none_input(self):
        assert decode_pattern(None) is None


class TestDecodePatterns:
    """Tests for sequence decoding."""

    def test_hello(self):
        """Test decoding H-E-L-L-O."""
        patterns = ["110010", "100010", "111000", "111000", "101010"]
        result = decode_patterns(patterns)
        assert result == "HELLO"

    def test_with_space(self):
        """Test decoding with space between words."""
        patterns = ["110010", "010100", "000000", "100000"]  # HI A
        result = decode_patterns(patterns)
        assert result == "HI A"

    def test_empty_list(self):
        assert decode_patterns([]) == ""

    def test_unknown_patterns_become_question_marks(self):
        result = decode_patterns(["100000", "111111", "110000"])
        assert result == "A?B"


class TestLookupTable:
    """Tests for lookup table completeness."""

    def test_all_26_letters_present(self):
        """Verify all 26 letters A-Z are in the lookup table."""
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            assert letter in BRAILLE_TO_LETTER.values(), f"Missing letter: {letter}"

    def test_all_patterns_are_6_bits(self):
        """Verify all patterns are exactly 6 characters."""
        for pattern in BRAILLE_TO_LETTER.keys():
            assert len(pattern) == 6, f"Bad pattern length: {pattern}"

    def test_all_patterns_are_binary(self):
        """Verify all patterns contain only '0' and '1'."""
        for pattern in BRAILLE_TO_LETTER.keys():
            assert all(c in '01' for c in pattern), f"Non-binary pattern: {pattern}"

    def test_reverse_lookup_exists(self):
        """Verify reverse lookup is complete."""
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            assert letter in LETTER_TO_BRAILLE

    def test_no_duplicate_patterns(self):
        """Verify no two letters share the same pattern (except space)."""
        patterns = [p for p, l in BRAILLE_TO_LETTER.items() if l != " "]
        assert len(patterns) == len(set(patterns))

    def test_get_all_patterns(self):
        """Test get_all_patterns returns a copy."""
        patterns = get_all_patterns()
        assert len(patterns) == 27  # 26 letters + space
        patterns["test"] = "test"
        assert "test" not in BRAILLE_TO_LETTER


class TestPatternConfidence:
    """Tests for confidence checking."""

    def test_known_pattern(self):
        assert get_pattern_confidence("100000") == "high"

    def test_unknown_pattern(self):
        assert get_pattern_confidence("111111") == "none"
