"""
BrailleVision — Image Preprocessor

Takes a raw base64-encoded image string and produces a clean binary image
optimized for Braille dot detection. The preprocessing pipeline is:

1. Decode base64 → numpy array
2. Convert to grayscale
3. CLAHE contrast normalization (critical for embossed dot visibility)
4. Gaussian blur to reduce paper texture noise
5. Adaptive thresholding → binary image

Returns both the binary image (for dot detection) and the grayscale
original (for view detection shadow analysis).
"""

import base64
import cv2
import numpy as np


def decode_base64_image(base64_string: str) -> np.ndarray:
    """Decode a base64-encoded image string to a numpy array (BGR)."""
    # Handle data URL prefix if present (e.g., "data:image/jpeg;base64,...")
    if "," in base64_string:
        base64_string = base64_string.split(",", 1)[1]

    image_bytes = base64.b64decode(base64_string)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Failed to decode image from base64 string")

    return image


def preprocess_image(
    base64_string: str,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: tuple = (8, 8),
    blur_kernel: tuple = (5, 5),
    threshold_block_size: int = 11,
    threshold_c: int = 2,
) -> dict:
    """
    Full preprocessing pipeline for Braille dot detection.

    Args:
        base64_string: Base64-encoded image string
        clahe_clip_limit: CLAHE contrast limit (higher = more contrast)
        clahe_tile_grid: CLAHE tile grid size
        blur_kernel: Gaussian blur kernel size
        threshold_block_size: Adaptive threshold block size (must be odd)
        threshold_c: Adaptive threshold constant subtracted from mean

    Returns:
        dict with keys:
            - "binary": Binary (thresholded) image for dot detection
            - "grayscale": Grayscale image for view detection
            - "original": Original BGR image for annotation
            - "dimensions": (height, width) of the image
    """
    # Step 1: Decode base64 to BGR image
    original = decode_base64_image(base64_string)

    # Step 2: Convert to grayscale
    grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # Step 3: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # This is the most critical step — embossed Braille dots create subtle
    # shadows that CLAHE makes dramatically more visible
    clahe = cv2.createCLAHE(
        clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid
    )
    enhanced = clahe.apply(grayscale)

    # Step 4: Gaussian blur to reduce paper texture noise
    # Without this, paper fibers create false dot candidates
    blurred = cv2.GaussianBlur(enhanced, blur_kernel, 0)

    # Step 5: Adaptive thresholding → binary image
    # Gaussian method handles uneven lighting better than mean
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        threshold_block_size,
        threshold_c,
    )

    height, width = grayscale.shape

    return {
        "binary": binary,
        "grayscale": grayscale,
        "original": original,
        "dimensions": (height, width),
    }
