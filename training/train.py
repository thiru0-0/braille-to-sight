"""
BrailleVision — YOLOv8 Training Script

Trains YOLOv8n (nano variant) on the Braille Detection V2 dataset from Roboflow.
Optimized for Apple M4 Pro with 18-36GB unified memory.

Usage:
    cd training
    python train.py

Output:
    training/braillevision/weights/best.pt  — best model weights
    training/braillevision/weights/last.pt  — last epoch weights
    training/braillevision/results.csv      — training metrics
    training/braillevision/confusion_matrix.png — confusion matrix
"""

import os
import shutil
from ultralytics import YOLO


def train():
    # Use YOLOv8n (nano) — fastest variant, good for real-time inference
    # YOLOv8s (small) can be used for higher accuracy if speed is acceptable
    model = YOLO("yolov8n.pt")  # Downloads pretrained COCO weights

    # Data config pointing to the Roboflow dataset
    data_yaml = os.path.join(os.path.dirname(__file__), "data.yaml")

    print("=" * 60)
    print("BrailleVision — YOLOv8 Training")
    print("=" * 60)
    print(f"Model:    YOLOv8n (nano)")
    print(f"Dataset:  {data_yaml}")
    print(f"Epochs:   50")
    print(f"ImgSize:  640×640")
    print(f"Batch:    16")
    print("=" * 60)

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        device="mps",
        project=os.path.dirname(__file__),
        name="braillevision",
        patience=10,       # Early stopping if no improvement for 10 epochs
        save=True,
        save_period=10,     # Save checkpoint every 10 epochs
        plots=True,         # Generate training plots
        verbose=True,
    )

    # Copy best.pt to the model/ directory
    best_pt = os.path.join(results.save_dir, "weights", "best.pt")
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)

    if os.path.exists(best_pt):
        dest = os.path.join(model_dir, "best.pt")
        shutil.copy2(best_pt, dest)
        print(f"\n✓ Model weights copied to {dest}")
    else:
        print(f"\n✗ best.pt not found at {best_pt}")

    print("\nTraining complete! Check training/braillevision/ for all results.")
    return results


if __name__ == "__main__":
    train()
