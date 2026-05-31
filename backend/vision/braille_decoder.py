"""
BrailleVision — Braille Decoder

Contains the Grade 1 Braille lookup table and decoding logic.
Maps 6-bit binary patterns to English letters.

Braille Cell Layout:
    ┌───┐
    │1 4│
    │2 5│
    │3 6│
    └───┘

Each dot position is either raised (1) or flat (0).
The pattern string reads positions 1-2-3-4-5-6 left-to-right, top-to-bottom.
Example: "100000" = only dot 1 raised = letter "A"

This module serves as the fallback decoder when YOLO confidence is below
the threshold (0.7). It is also used as the primary decoder when YOLO
model is not available.
"""

from typing import List, Optional


# Grade 1 Braille lookup table
# Key: 6-bit pattern string (dots 1-2-3-4-5-6)
# Value: English letter
BRAILLE_TO_LETTER = {
    "100000": "A",
    "110000": "B",
    "100100": "C",
    "100110": "D",
    "100010": "E",
    "110100": "F",
    "110110": "G",
    "110010": "H",
    "010100": "I",
    "010110": "J",
    "101000": "K",
    "111000": "L",
    "101100": "M",
    "101110": "N",
    "101010": "O",
    "111100": "P",
    "111110": "Q",
    "111010": "R",
    "011100": "S",
    "011110": "T",
    "101001": "U",
    "111001": "V",
    "010111": "W",
    "101101": "X",
    "101111": "Y",
    "101011": "Z",
    "000000": " ",  # Space / empty cell
}

# Reverse lookup: letter → pattern
LETTER_TO_BRAILLE = {v: k for k, v in BRAILLE_TO_LETTER.items()}

# Number indicator: dots 3-4-5-6 raised
NUMBER_INDICATOR = "001111"

# Braille numbers use the same patterns as letters A-J with a number indicator
BRAILLE_TO_NUMBER = {
    "100000": "1",  # Same pattern as A
    "110000": "2",  # Same pattern as B
    "100100": "3",  # Same pattern as C
    "100110": "4",  # Same pattern as D
    "100010": "5",  # Same pattern as E
    "110100": "6",  # Same pattern as F
    "110110": "7",  # Same pattern as G
    "110010": "8",  # Same pattern as H
    "010100": "9",  # Same pattern as I
    "010110": "0",  # Same pattern as J
}


def decode_pattern(pattern: str) -> Optional[str]:
    """
    Decode a single 6-bit Braille pattern to its English letter.

    Args:
        pattern: 6-character string of '0' and '1' (dots 1-6)

    Returns:
        The corresponding letter, or None if pattern is not recognized
    """
    if not pattern or len(pattern) != 6:
        return None

    # Normalize: ensure only '0' and '1' characters
    pattern = "".join("1" if c == "1" else "0" for c in pattern)

    return BRAILLE_TO_LETTER.get(pattern)


def decode_patterns(patterns: List[str]) -> str:
    """
    Decode a sequence of 6-bit patterns into a text string.

    Handles:
    - Standard letter patterns
    - Space patterns (all zeros)
    - Unknown patterns (replaced with '?')

    Args:
        patterns: List of 6-character pattern strings

    Returns:
        Decoded English text string
    """
    if not patterns:
        return ""

    result = []
    for pattern in patterns:
        letter = decode_pattern(pattern)
        if letter is not None:
            result.append(letter)
        else:
            result.append("?")  # Unknown pattern marker

    # Join and clean up multiple spaces
    text = "".join(result)
    text = " ".join(text.split())  # Normalize whitespace

    return text


def get_pattern_confidence(pattern: str) -> str:
    """
    Check if a pattern exists in the lookup table.

    Returns:
        "high" if exact match found, "none" if not recognized
    """
    if pattern in BRAILLE_TO_LETTER:
        return "high"
    return "none"


def get_all_patterns() -> dict:
    """Return the complete Braille-to-letter lookup table."""
    return BRAILLE_TO_LETTER.copy()
