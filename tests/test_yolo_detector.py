"""
Unit tests for the YOLO detector.
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from vision.yolo_detector import load_model, is_model_loaded, detect_cells, get_high_confidence_results


def test_yolo_model_loading():
    """Verify the YOLO model loads successfully from model/best.pt."""
    # Resolve the default model path relative to the test location
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "model", "best.pt")
    
    assert os.path.exists(model_path), f"best.pt not found at {model_path}"
    
    loaded = load_model(model_path)
    assert loaded is True
    assert is_model_loaded() is True


def test_yolo_inference_dummy_image():
    """Verify that calling detect_cells on a dummy image works without error."""
    # Ensure model is loaded
    if not is_model_loaded():
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "model", "best.pt")
        load_model(model_path)
        
    assert is_model_loaded() is True
    
    # Create a dummy image (e.g. 640x640 grayscale image)
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # Run cell detection
    results = detect_cells(dummy_img)
    
    # Verify the output format
    assert isinstance(results, list)
    # On an all-black image, we should expect zero detections (or at least it shouldn't crash)
    for cell in results:
        assert "letter" in cell
        assert "confidence" in cell
        assert "bbox" in cell
        assert "class_id" in cell
        assert len(cell["bbox"]) == 4


def test_get_high_confidence_results():
    """Verify splitting results by confidence works correctly."""
    dummy_results = [
        {"letter": "A", "confidence": 0.85, "bbox": [10, 10, 20, 20], "class_id": 0},
        {"letter": "B", "confidence": 0.55, "bbox": [30, 30, 20, 20], "class_id": 1},
        {"letter": "C", "confidence": 0.72, "bbox": [50, 50, 20, 20], "class_id": 2},
    ]
    
    high, low = get_high_confidence_results(dummy_results, threshold=0.7)
    
    assert len(high) == 2
    assert high[0]["letter"] == "A"
    assert high[1]["letter"] == "C"
    
    assert len(low) == 1
    assert low[0]["letter"] == "B"
