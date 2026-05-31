"""
BrailleVision — YOLO Detector

Loads the trained YOLOv8 model and runs inference on preprocessed images.
This is the primary recognition engine. Returns detected Braille cells
with their bounding boxes, predicted letter labels, and confidence scores.

Confidence logic:
- Score >= 0.7: Use YOLO result directly (high confidence)
- Score < 0.7: Fall back to lookup table from cell_clusterer + braille_decoder

The model file (best.pt) is loaded once at startup and kept in memory.
"""

import os
import logging
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)

# Global model reference — loaded once, reused across requests
_model = None
_model_loaded = False


def load_model(model_path: str = None) -> bool:
    """
    Load the YOLOv8 model from disk.

    Args:
        model_path: Path to the .pt weights file. Defaults to model/best.pt
                    relative to the project root.

    Returns:
        True if model loaded successfully, False otherwise
    """
    global _model, _model_loaded

    if model_path is None:
        # Default path: braillevision/model/best.pt
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(base_dir, "model", "best.pt")

    if not os.path.exists(model_path):
        logger.warning(f"Model file not found at {model_path}. YOLO detection will be disabled.")
        _model = None
        _model_loaded = False
        return False

    try:
        import torch
        orig_load = torch.load
        def custom_load(*args, **kwargs):
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False
            return orig_load(*args, **kwargs)
        torch.load = custom_load

        from ultralytics import YOLO
        _model = YOLO(model_path)
        
        torch.load = orig_load
        
        _model_loaded = True
        logger.info(f"YOLOv8 model loaded from {model_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to load YOLOv8 model: {e}")
        _model = None
        _model_loaded = False
        return False


def is_model_loaded() -> bool:
    """Check if the YOLO model is loaded and ready for inference."""
    return _model_loaded and _model is not None


def detect_cells(
    image: np.ndarray,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> List[dict]:
    """
    Run YOLO inference on an image to detect Braille cells.

    Args:
        image: BGR or grayscale numpy array
        confidence_threshold: Minimum confidence for detection
        iou_threshold: IoU threshold for NMS (non-maximum suppression)

    Returns:
        List of cell dicts with keys:
            - "letter": Predicted letter (A-Z)
            - "confidence": Confidence score (0.0 - 1.0)
            - "bbox": [x, y, w, h] bounding box
            - "class_id": YOLO class index
    """
    if not is_model_loaded():
        logger.warning("YOLO model not loaded. Returning empty results.")
        return []

    try:
        # Run prediction
        results = _model.predict(
            source=image,
            conf=confidence_threshold,
            iou=iou_threshold,
            verbose=False,
        )

        if not results or len(results) == 0:
            return []

        result = results[0]
        cells = []

        # Class names from the model (A-Z mapped to indices 0-25)
        class_names = result.names if hasattr(result, "names") else {}

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                # Get bounding box in xyxy format, convert to xywh
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w = x2 - x1
                h = y2 - y1

                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())

                # Map class ID to letter
                letter = class_names.get(cls_id, f"class_{cls_id}")

                cells.append({
                    "letter": letter,
                    "confidence": round(conf, 3),
                    "bbox": [int(x1), int(y1), int(w), int(h)],
                    "class_id": cls_id,
                })

        # Sort by x position (left to right) for reading order
        cells.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))

        return cells

    except Exception as e:
        logger.error(f"YOLO detection failed: {e}")
        return []


def get_high_confidence_results(
    yolo_results: List[dict],
    threshold: float = 0.7,
) -> tuple:
    """
    Split YOLO results into high-confidence and low-confidence groups.

    High-confidence results are used directly. Low-confidence results
    should be supplemented by the lookup table fallback.

    Args:
        yolo_results: List of cell dicts from detect_cells()
        threshold: Confidence threshold for "high" confidence

    Returns:
        Tuple of (high_confidence_cells, low_confidence_cells)
    """
    high = [c for c in yolo_results if c["confidence"] >= threshold]
    low = [c for c in yolo_results if c["confidence"] < threshold]
    return high, low
