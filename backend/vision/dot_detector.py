"""
BrailleVision — Dot Detector

Uses OpenCV's SimpleBlobDetector with parameters tuned for Braille dot sizes.
Takes a binary image from the preprocessor and returns a list of detected
dot center coordinates and radii.

Typical Braille dots appear as circular blobs with:
- Circularity > 0.6 (perfect circle = 1.0)
- Area between 50 and 2000 pixels (varies with camera distance)
- Dark blobs on light background (after THRESH_BINARY_INV)
"""

import cv2
import numpy as np
from typing import List, Tuple


def create_blob_detector(
    min_circularity: float = 0.6,
    min_area: float = 50.0,
    max_area: float = 2000.0,
    min_convexity: float = 0.8,
    min_inertia_ratio: float = 0.5,
) -> cv2.SimpleBlobDetector:
    """
    Create a SimpleBlobDetector with parameters tuned for Braille dots.

    Args:
        min_circularity: Minimum circularity (0.0 - 1.0). Higher = rounder dots only.
        min_area: Minimum blob area in pixels
        max_area: Maximum blob area in pixels
        min_convexity: Minimum convexity (filters irregular shapes)
        min_inertia_ratio: Minimum inertia ratio (filters elongated shapes)

    Returns:
        Configured SimpleBlobDetector instance
    """
    params = cv2.SimpleBlobDetector_Params()

    # Filter by color — detect dark blobs (dots) on light background
    # After THRESH_BINARY_INV, dots are white (255) on black (0)
    params.filterByColor = True
    params.blobColor = 255

    # Filter by area — Braille dots have a predictable size range
    params.filterByArea = True
    params.minArea = min_area
    params.maxArea = max_area

    # Filter by circularity — Braille dots are roughly circular
    params.filterByCircularity = True
    params.minCircularity = min_circularity

    # Filter by convexity — dots should be convex shapes
    params.filterByConvexity = True
    params.minConvexity = min_convexity

    # Filter by inertia ratio — dots should not be elongated
    params.filterByInertia = True
    params.minInertiaRatio = min_inertia_ratio

    detector = cv2.SimpleBlobDetector_create(params)
    return detector


def detect_dots(
    binary_image: np.ndarray,
    min_circularity: float = 0.6,
    min_area: float = 50.0,
    max_area: float = 2000.0,
) -> List[dict]:
    """
    Detect Braille dots in a binary image.

    Args:
        binary_image: Binary (thresholded) image from preprocessor
        min_circularity: Minimum blob circularity
        min_area: Minimum blob area
        max_area: Maximum blob area

    Returns:
        List of dicts with keys: "x", "y", "radius"
        Coordinates are in pixel space of the input image.
    """
    detector = create_blob_detector(
        min_circularity=min_circularity,
        min_area=min_area,
        max_area=max_area,
    )

    # Detect blobs (keypoints)
    keypoints = detector.detect(binary_image)

    dots = []
    for kp in keypoints:
        dots.append({
            "x": float(kp.pt[0]),
            "y": float(kp.pt[1]),
            "radius": float(kp.size / 2.0),
        })

    # Sort dots by y first (top to bottom), then x (left to right)
    # This helps the clusterer produce correct reading order
    dots.sort(key=lambda d: (d["y"], d["x"]))

    return dots


def draw_dots_on_image(
    image: np.ndarray,
    dots: List[dict],
    color: Tuple[int, int, int] = (29, 158, 117),  # Teal #1D9E75 in BGR
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw detected dots on an image for visualization/debugging.

    Args:
        image: BGR image to draw on (will be copied)
        dots: List of dot dicts from detect_dots()
        color: BGR color tuple for dot circles
        thickness: Line thickness

    Returns:
        Copy of the image with dots drawn
    """
    annotated = image.copy()
    for dot in dots:
        center = (int(dot["x"]), int(dot["y"]))
        radius = max(int(dot["radius"]), 3)
        cv2.circle(annotated, center, radius, color, thickness)
    return annotated
