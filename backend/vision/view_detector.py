"""
BrailleVision — View Detector

Determines whether a Braille photo was taken from the front or back
of the paper by analyzing shadow direction of the embossed dots.

Front view: dots protrude toward the camera, shadows fall below/right
Back view: dots are indented away from camera, shadows fall above/left

If back-view is detected, the cell reading order within each row must
be reversed before decoding (mirror correction).

Detection confidence:
- >= 0.8: Automatic correction applied
- < 0.8: Returns "uncertain", UI shows manual toggle
"""

import cv2
import numpy as np
from typing import List


def detect_view(
    grayscale_image: np.ndarray,
    dots: List[dict],
) -> dict:
    """
    Analyze shadow direction to determine front vs back view.

    For each detected dot, we sample pixels in the four cardinal
    directions and compare brightness. Embossed dots create highlights
    on one side and shadows on the other. The dominant direction
    of the brighter side indicates the viewing angle.

    Args:
        grayscale_image: Grayscale numpy array
        dots: List of dot dicts with "x", "y", "radius" keys

    Returns:
        dict with keys:
            - "view": "front" | "back" | "uncertain"
            - "confidence": float (0.0 - 1.0)
            - "shadow_direction": "below-right" | "above-left" | "mixed"
    """
    if not dots or len(dots) < 2:
        return {
            "view": "uncertain",
            "confidence": 0.0,
            "shadow_direction": "mixed",
        }

    h, w = grayscale_image.shape[:2]
    front_votes = 0
    back_votes = 0
    total_votes = 0

    for dot in dots:
        x, y = int(dot["x"]), int(dot["y"])
        r = max(int(dot["radius"] * 1.5), 4)  # Sample slightly outside the dot

        # Skip dots too close to image edges
        if x - r < 0 or x + r >= w or y - r < 0 or y + r >= h:
            continue

        # Sample brightness in four directions around the dot
        above = float(grayscale_image[max(0, y - r), x])
        below = float(grayscale_image[min(h - 1, y + r), x])
        left = float(grayscale_image[y, max(0, x - r)])
        right = float(grayscale_image[y, min(w - 1, x + r)])

        # Center brightness
        center = float(grayscale_image[y, x])

        # Front view: light comes from top-left typically
        # Dots protruding → highlight on top-left, shadow on bottom-right
        # So above+left should be brighter than below+right
        top_left_brightness = (above + left) / 2
        bottom_right_brightness = (below + right) / 2

        diff = top_left_brightness - bottom_right_brightness

        if abs(diff) > 5:  # Minimum difference threshold to count as a vote
            total_votes += 1
            if diff > 0:
                # Brighter on top-left → highlight → front view
                front_votes += 1
            else:
                # Brighter on bottom-right → highlight → back view
                back_votes += 1

    # Calculate confidence and determine view
    if total_votes == 0:
        return {
            "view": "uncertain",
            "confidence": 0.0,
            "shadow_direction": "mixed",
        }

    front_ratio = front_votes / total_votes
    back_ratio = back_votes / total_votes

    if front_ratio > back_ratio:
        confidence = front_ratio
        view = "front" if confidence >= 0.8 else "uncertain"
        shadow_dir = "below-right"
    else:
        confidence = back_ratio
        view = "back" if confidence >= 0.8 else "uncertain"
        shadow_dir = "above-left"

    return {
        "view": view,
        "confidence": round(confidence, 3),
        "shadow_direction": shadow_dir,
    }


def apply_view_correction(
    cells: List[dict],
    view: str,
    image_width: int,
) -> List[dict]:
    """
    If back-view is detected, reverse cell order within each row.

    When photographing Braille from the back of the paper, the dots
    are mirrored horizontally. We correct this by reversing the
    left-to-right order within each horizontal line of cells.

    Args:
        cells: List of cell dicts (already sorted in reading order)
        view: "front", "back", or "uncertain"
        image_width: Width of the original image (for mirror calculation)

    Returns:
        Corrected list of cell dicts
    """
    if view != "back" or not cells:
        return cells

    # Group cells into lines (same logic as cell_clusterer)
    if len(cells) <= 1:
        return cells

    avg_height = np.mean([c["bbox"][3] for c in cells])
    line_threshold = avg_height * 0.5

    lines = []
    current_line = [cells[0]]
    current_y = cells[0]["center"][1]

    for cell in cells[1:]:
        if abs(cell["center"][1] - current_y) < line_threshold:
            current_line.append(cell)
        else:
            lines.append(current_line)
            current_line = [cell]
            current_y = cell["center"][1]
    lines.append(current_line)

    # Reverse each line and also mirror the pattern within each cell
    corrected = []
    for line in lines:
        line.reverse()  # Reverse reading order within the line
        for cell in line:
            # Mirror the 6-bit pattern: swap columns
            # Original: 1 4 → Mirrored: 4 1
            #           2 5 →           5 2
            #           3 6 →           6 3
            p = cell["pattern"]
            if len(p) == 6:
                cell["pattern"] = p[3] + p[4] + p[5] + p[0] + p[1] + p[2]
        corrected.extend(line)

    return corrected
