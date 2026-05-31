"""
BrailleVision — Cell Clusterer

Groups detected dot coordinates into Braille cell clusters using DBSCAN.
Each cluster represents one Braille character cell with a 2×3 dot grid.

For each cluster:
1. Determine the bounding box
2. Fit dots to the 2×3 grid positions (dots 1-6)
3. Generate a 6-bit binary pattern string
4. Sort cells left-to-right, top-to-bottom for reading order

Grid layout per cell:
    ┌───┐
    │1 4│
    │2 5│
    │3 6│
    └───┘
"""

import numpy as np
from sklearn.cluster import DBSCAN
from typing import List, Tuple, Optional


def cluster_dots(
    dots: List[dict],
    eps: float = 30.0,
    min_samples: int = 2,
) -> List[dict]:
    """
    Group dots into Braille cell clusters using DBSCAN.

    Args:
        dots: List of dot dicts with "x", "y", "radius" keys
        eps: DBSCAN neighborhood radius. Controls how close dots need to be
             to belong to the same cell. Tune based on image resolution.
        min_samples: Minimum dots to form a cluster. Set to 2 since some
                     Braille letters have only 1 dot, but DBSCAN needs at
                     least min_samples to form a core point.

    Returns:
        List of cell dicts, each containing:
            - "dots": list of dot dicts in this cell
            - "pattern": 6-bit binary pattern string
            - "bbox": [x, y, w, h] bounding box
            - "center": (cx, cy) center of the cell
    """
    if not dots or len(dots) == 0:
        return []

    # Extract coordinates for DBSCAN
    coords = np.array([[d["x"], d["y"]] for d in dots])

    # Handle single dot case — DBSCAN can't cluster a single point well
    if len(dots) == 1:
        r = dots[0]["radius"]
        cell_width = r * 4
        cell_height = r * 6
        return [{
            "dots": dots,
            "pattern": _assign_grid_positions(dots, dots[0]["x"] - cell_width / 2,
                                               dots[0]["y"] - cell_height / 2,
                                               cell_width, cell_height),
            "bbox": [
                int(dots[0]["x"] - cell_width / 2),
                int(dots[0]["y"] - cell_height / 2),
                int(cell_width),
                int(cell_height),
            ],
            "center": (dots[0]["x"], dots[0]["y"]),
        }]

    # Run DBSCAN clustering
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(coords)
    labels = clustering.labels_

    # Group dots by cluster label
    clusters = {}
    noise_dots = []

    for i, label in enumerate(labels):
        if label == -1:
            # Noise point — might be an isolated single-dot letter
            noise_dots.append(dots[i])
        else:
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(dots[i])

    # Build cell info for each cluster
    cells = []

    for label, cluster_dots_list in clusters.items():
        cell = _build_cell(cluster_dots_list)
        if cell is not None:
            cells.append(cell)

    # Handle noise dots — each could be a single-dot letter (e.g., "A" = dot 1 only)
    for noise_dot in noise_dots:
        r = noise_dot["radius"]
        cell_width = r * 4
        cell_height = r * 6
        cell = {
            "dots": [noise_dot],
            "pattern": _assign_grid_positions(
                [noise_dot],
                noise_dot["x"] - cell_width / 2,
                noise_dot["y"] - cell_height / 2,
                cell_width, cell_height,
            ),
            "bbox": [
                int(noise_dot["x"] - cell_width / 2),
                int(noise_dot["y"] - cell_height / 2),
                int(cell_width),
                int(cell_height),
            ],
            "center": (noise_dot["x"], noise_dot["y"]),
        }
        cells.append(cell)

    # Sort cells in reading order: top-to-bottom, left-to-right
    cells = sort_cells_reading_order(cells)

    return cells


def _build_cell(dots: List[dict]) -> Optional[dict]:
    """Build a cell dict from a cluster of dots."""
    if not dots:
        return None

    # Calculate bounding box of the cluster
    xs = [d["x"] for d in dots]
    ys = [d["y"] for d in dots]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Add padding based on average dot radius
    avg_radius = np.mean([d["radius"] for d in dots])
    padding = avg_radius * 1.5

    bbox_x = min_x - padding
    bbox_y = min_y - padding
    bbox_w = (max_x - min_x) + 2 * padding
    bbox_h = (max_y - min_y) + 2 * padding

    # Assign dots to grid positions
    pattern = _assign_grid_positions(dots, bbox_x, bbox_y, bbox_w, bbox_h)

    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    return {
        "dots": dots,
        "pattern": pattern,
        "bbox": [int(bbox_x), int(bbox_y), int(bbox_w), int(bbox_h)],
        "center": (center_x, center_y),
    }


def _assign_grid_positions(
    dots: List[dict],
    cell_x: float,
    cell_y: float,
    cell_w: float,
    cell_h: float,
) -> str:
    """
    Assign dots to the 2×3 Braille grid and return a 6-bit pattern.

    The cell is divided into a 2-column × 3-row grid:
        Position 1 (top-left)     Position 4 (top-right)
        Position 2 (mid-left)     Position 5 (mid-right)
        Position 3 (bot-left)     Position 6 (bot-right)

    Each dot is assigned to the nearest grid position.
    """
    # Initialize 6-bit pattern (all dots flat)
    grid = [0, 0, 0, 0, 0, 0]

    if cell_w == 0:
        cell_w = 1
    if cell_h == 0:
        cell_h = 1

    # Grid position centers (normalized 0-1 within the cell)
    # Column: left=0.25, right=0.75
    # Row: top=0.167, mid=0.5, bot=0.833
    grid_positions = [
        (0.25, 0.167),  # Position 1 (top-left)
        (0.25, 0.500),  # Position 2 (mid-left)
        (0.25, 0.833),  # Position 3 (bot-left)
        (0.75, 0.167),  # Position 4 (top-right)
        (0.75, 0.500),  # Position 5 (mid-right)
        (0.75, 0.833),  # Position 6 (bot-right)
    ]

    for dot in dots:
        # Normalize dot position within the cell
        norm_x = (dot["x"] - cell_x) / cell_w
        norm_y = (dot["y"] - cell_y) / cell_h

        # Clamp to [0, 1]
        norm_x = max(0.0, min(1.0, norm_x))
        norm_y = max(0.0, min(1.0, norm_y))

        # Find the nearest grid position
        min_dist = float("inf")
        best_pos = 0
        for i, (gx, gy) in enumerate(grid_positions):
            dist = (norm_x - gx) ** 2 + (norm_y - gy) ** 2
            if dist < min_dist:
                min_dist = dist
                best_pos = i

        grid[best_pos] = 1

    return "".join(str(b) for b in grid)


def sort_cells_reading_order(
    cells: List[dict],
    line_threshold_factor: float = 0.5,
) -> List[dict]:
    """
    Sort cells in reading order: top-to-bottom rows, left-to-right within rows.

    Cells on the same horizontal line (within threshold) are grouped into
    the same row. Threshold is based on average cell height.
    """
    if not cells:
        return []

    # Calculate average cell height for line grouping threshold
    avg_height = np.mean([c["bbox"][3] for c in cells])
    line_threshold = avg_height * line_threshold_factor

    # Sort by Y position first
    cells_sorted = sorted(cells, key=lambda c: c["center"][1])

    # Group into lines
    lines = []
    current_line = [cells_sorted[0]]
    current_y = cells_sorted[0]["center"][1]

    for cell in cells_sorted[1:]:
        if abs(cell["center"][1] - current_y) < line_threshold:
            current_line.append(cell)
        else:
            lines.append(current_line)
            current_line = [cell]
            current_y = cell["center"][1]
    lines.append(current_line)

    # Sort each line left-to-right, then flatten
    result = []
    for line in lines:
        line.sort(key=lambda c: c["center"][0])
        result.extend(line)

    return result
