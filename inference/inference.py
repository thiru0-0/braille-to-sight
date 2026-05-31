"""
BrailleVision — Single Image Inference

Run the trained YOLOv8 model on a single Braille image from the terminal.
Prints detected letters and saves an annotated output image.

Usage:
    python inference.py <image_path> [--model model/best.pt] [--conf 0.25]

Example:
    python inference.py dataset/sample_images/braille_hello.jpg
"""

import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="BrailleVision — Single Image Inference")
    parser.add_argument("image", help="Path to a Braille image file")
    parser.add_argument("--model", default=None, help="Path to YOLOv8 weights (default: model/best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--output", default=None, help="Output annotated image path (default: <input>_annotated.jpg)")
    args = parser.parse_args()

    # Validate input image
    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    # Set model path
    model_path = args.model
    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "best.pt")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Train the model first: cd training && python train.py")
        sys.exit(1)

    # Load model
    from ultralytics import YOLO
    model = YOLO(model_path)
    print(f"Model loaded: {model_path}")

    # Run prediction
    results = model.predict(
        source=args.image,
        conf=args.conf,
        save=False,
        verbose=False,
    )

    if not results or len(results) == 0:
        print("No detections found.")
        return

    result = results[0]
    class_names = result.names

    # Print results
    print(f"\nImage: {args.image}")
    print(f"{'='*50}")

    letters = []
    if result.boxes is not None and len(result.boxes) > 0:
        # Sort by x position for reading order
        boxes_sorted = sorted(
            zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls),
            key=lambda b: (float(b[0][1]), float(b[0][0]))
        )

        for i, (box, conf, cls) in enumerate(boxes_sorted, 1):
            x1, y1, x2, y2 = [float(v) for v in box]
            confidence = float(conf)
            class_id = int(cls)
            letter = class_names.get(class_id, f"class_{class_id}")
            letters.append(letter)

            print(f"  [{i}] {letter} (confidence: {confidence:.2f}) "
                  f"bbox: ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")

        decoded_text = "".join(letters)
        print(f"\n{'='*50}")
        print(f"Decoded text: {decoded_text}")
        print(f"Total cells: {len(letters)}")
    else:
        print("No Braille cells detected.")

    # Save annotated image
    output_path = args.output
    if output_path is None:
        base, ext = os.path.splitext(args.image)
        output_path = f"{base}_annotated{ext}"

    annotated = result.plot()
    import cv2
    cv2.imwrite(output_path, annotated)
    print(f"\nAnnotated image saved: {output_path}")


if __name__ == "__main__":
    main()
