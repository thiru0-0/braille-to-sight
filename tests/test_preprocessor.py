"""
Unit tests for the image preprocessing pipeline.
"""

import sys
import os
import base64
import numpy as np
import cv2
import pytest

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from vision.preprocessor import decode_base64_image, preprocess_image


class TestDecodeBase64Image:
    """Tests for base64 image decoding."""

    def _create_test_image_b64(self, width=100, height=100, color=(128, 128, 128)):
        """Create a test image and return its base64 encoding."""
        img = np.full((height, width, 3), color, dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', img)
        return base64.b64encode(buffer).decode('utf-8')

    def test_decode_plain_base64(self):
        """Test decoding a plain base64 string (no data URL prefix)."""
        b64 = self._create_test_image_b64(100, 100)
        image = decode_base64_image(b64)
        assert image is not None
        assert image.shape[:2] == (100, 100)
        assert len(image.shape) == 3  # BGR

    def test_decode_data_url_base64(self):
        """Test decoding a data URL formatted base64 string."""
        b64 = self._create_test_image_b64(200, 150)
        data_url = f"data:image/jpeg;base64,{b64}"
        image = decode_base64_image(data_url)
        assert image is not None
        assert image.shape[:2] == (150, 200)

    def test_decode_invalid_base64(self):
        """Test that invalid base64 raises ValueError."""
        with pytest.raises(Exception):
            decode_base64_image("not_valid_base64_at_all")


class TestPreprocessImage:
    """Tests for the full preprocessing pipeline."""

    def _create_braille_test_image_b64(self):
        """Create a synthetic image with dot-like features."""
        img = np.full((200, 300, 3), 240, dtype=np.uint8)  # Light background

        # Draw dark circles (simulating Braille dots)
        cv2.circle(img, (50, 50), 10, (40, 40, 40), -1)
        cv2.circle(img, (50, 100), 10, (40, 40, 40), -1)
        cv2.circle(img, (100, 50), 10, (40, 40, 40), -1)

        _, buffer = cv2.imencode('.jpg', img)
        return base64.b64encode(buffer).decode('utf-8')

    def test_returns_all_keys(self):
        """Test that preprocess returns binary, grayscale, original, and dimensions."""
        b64 = self._create_braille_test_image_b64()
        result = preprocess_image(b64)

        assert "binary" in result
        assert "grayscale" in result
        assert "original" in result
        assert "dimensions" in result

    def test_binary_is_binary(self):
        """Test that the binary output only contains 0 and 255."""
        b64 = self._create_braille_test_image_b64()
        result = preprocess_image(b64)
        binary = result["binary"]

        unique_values = np.unique(binary)
        assert all(v in [0, 255] for v in unique_values)

    def test_grayscale_is_single_channel(self):
        """Test that grayscale output is single channel."""
        b64 = self._create_braille_test_image_b64()
        result = preprocess_image(b64)
        grayscale = result["grayscale"]

        assert len(grayscale.shape) == 2

    def test_dimensions_correct(self):
        """Test that dimensions match the actual image."""
        b64 = self._create_braille_test_image_b64()
        result = preprocess_image(b64)
        h, w = result["dimensions"]
        assert result["grayscale"].shape == (h, w)
        assert result["binary"].shape == (h, w)

    def test_original_is_color(self):
        """Test that original is a 3-channel color image."""
        b64 = self._create_braille_test_image_b64()
        result = preprocess_image(b64)
        assert len(result["original"].shape) == 3
        assert result["original"].shape[2] == 3
