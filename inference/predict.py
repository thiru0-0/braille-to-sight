"""
BrailleVision — Batch Prediction

Process a folder of Braille images and print results for each one.

Usage:
    python predict.py <folder_path> [--model model/best.pt] [--conf 0.25]

Example:
    python predict.py dataset/sample_images/
"""

import argparse
import os
import sys
import glob

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="BrailleVision — Batch Prediction")
    parser.add_argument("folder", help="Path to a folder of Braille images")
    parser.add_argument("--model", default=None, help="Path to YOLOv8 weights (default: model/best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--save", action="store_true", help="Save annotated images")
    args = parser.parse_args()

    # Validate folder
    if not os.path.isdir(args.folder):
        print(f"Error: Folder not found: {args.folder}")
        sys.exit(1)

    # Set model path
    model_path = args.model
    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "best.pt")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Train the model first: cd training && python train.py")
        sys.exit(1)

    # Find images
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp')
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(args.folder, ext)))
        image_files.extend(glob.glob(os.path.join(args.folder, ext.upper())))

    image_files = sorted(set(image_files))

    if not image_files:
        print(f"No images found in {args.folder}")
        sys.exit(1)

    # Load model
    from ultralytics import YOLO
    model = YOLO(model_path)
    print(f"Model loaded: {model_path}")
    print(f"Processing {len(image_files)} images from {args.folder}\n")

    # Process each image
    total_cells = 0
    results_summary = []

    for img_path in image_files:
        filename = os.path.basename(img_path)

        results = model.predict(
            source=img_path,
            conf=args.conf,
            save=args.save,
            verbose=False,
        )

        if not results or len(results) == 0:
            print(f"  {filename}: No detections")
            results_summary.append((filename, "", 0))
            continue

        result = results[0]
        class_names = result.names

        letters = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes_sorted = sorted(
                zip(result.boxes.cls, result.boxes.conf),
                key=lambda b: float(b[1]),
                reverse=True,
            )

            for cls, conf in boxes_sorted:
                class_id = int(cls)
                letter = class_names.get(class_id, "?")
                letters.append(letter)

            text = "".join(letters)
            total_cells += len(letters)
            print(f"  {filename}: \"{text}\" ({len(letters)} cells)")
            results_summary.append((filename, text, len(letters)))
        else:
            print(f"  {filename}: No detections")
            results_summary.append((filename, "", 0))

    # Summary
    print(f"\n{'='*50}")
    print(f"Processed: {len(image_files)} images")
    print(f"Total cells detected: {total_cells}")
    detected_count = sum(1 for _, text, _ in results_summary if text)
    print(f"Images with detections: {detected_count}/{len(image_files)}")


if __name__ == "__main__":
    main()
