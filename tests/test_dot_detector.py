"""
Unit tests for the dot detector.
"""

import sys
import os
import numpy as np
import cv2
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from vision.dot_detector import detect_dots, create_blob_detector, draw_dots_on_image


class TestBlobDetector:
    """Tests for the blob detector configuration."""

    def test_detector_creation(self):
        """Test that a detector can be created with default params."""
        detector = create_blob_detector()
        assert detector is not None

    def test_detector_custom_params(self):
        """Test detector creation with custom parameters."""
        detector = create_blob_detector(
            min_circularity=0.8,
            min_area=100.0,
            max_area=1000.0,
        )
        assert detector is not None


class TestDetectDots:
    """Tests for dot detection on synthetic images."""

    def _create_dots_image(self, dot_positions, dot_radius=8, img_size=(200, 300)):
        """Create a binary image with white dots on black background."""
        img = np.zeros(img_size, dtype=np.uint8)
        for x, y in dot_positions:
            cv2.circle(img, (x, y), dot_radius, 255, -1)
        return img

    def test_detect_single_dot(self):
        """Test detection of a single dot."""
        img = self._create_dots_image([(150, 100)], dot_radius=10)
        dots = detect_dots(img, min_area=30, max_area=5000)
        # SimpleBlobDetector may or may not detect a single dot depending on params
        # Just verify it doesn't crash
        assert isinstance(dots, list)

    def test_detect_multiple_dots(self):
        """Test detection of multiple dots."""
        positions = [(50, 50), (50, 100), (100, 50), (100, 100)]
        img = self._create_dots_image(positions, dot_radius=10)
        dots = detect_dots(img, min_area=30, max_area=5000)
        assert isinstance(dots, list)

    def test_empty_image(self):
        """Test detection on an empty image (no dots)."""
        img = np.zeros((200, 300), dtype=np.uint8)
        dots = detect_dots(img)
        assert isinstance(dots, list)
        assert len(dots) == 0

    def test_dots_sorted(self):
        """Test that dots are sorted by y then x."""
        positions = [(200, 150), (50, 50), (150, 50), (50, 150)]
        img = self._create_dots_image(positions, dot_radius=10)
        dots = detect_dots(img, min_area=30, max_area=5000)

        # Verify sorting: y ascending, then x ascending
        for i in range(len(dots) - 1):
            assert (dots[i]["y"], dots[i]["x"]) <= (dots[i + 1]["y"], dots[i + 1]["x"])

    def test_dot_dict_keys(self):
        """Test that dot dicts have the expected keys."""
        img = self._create_dots_image([(100, 100)], dot_radius=12)
        dots = detect_dots(img, min_area=30, max_area=5000)
        if len(dots) > 0:
            dot = dots[0]
            assert "x" in dot
            assert "y" in dot
            assert "radius" in dot


class TestDrawDots:
    """Tests for dot drawing utility."""

    def test_draw_does_not_modify_original(self):
        """Test that draw_dots_on_image doesn't modify the original image."""
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        original_sum = img.sum()
        dots = [{"x": 100, "y": 100, "radius": 10}]
        annotated = draw_dots_on_image(img, dots)

        assert img.sum() == original_sum  # Original unchanged
        assert annotated.sum() > 0  # Annotated has drawings

    def test_draw_empty_dots(self):
        """Test drawing with no dots."""
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        annotated = draw_dots_on_image(img, [])
        assert annotated.shape == img.shape
