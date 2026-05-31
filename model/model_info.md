# BrailleVision — Model Information

## Architecture
- **Model**: YOLOv8n (nano variant)
- **Framework**: Ultralytics YOLOv8
- **Base weights**: COCO-pretrained `yolov8n.pt`
- **Model Size**: 6.26 MB (optimized & stripped of optimizer states)

## Training Configuration
| Parameter | Value |
| :--- | :--- |
| **Dataset** | Braille Detection V2 (Roboflow Universe) |
| **Total Images** | 1,324 (1,059 train, 132 validation, 133 test) |
| **Classes** | 26 (letters A–Z) |
| **Image Size** | 640 × 640 |
| **Epochs** | 50 |
| **Batch Size** | 16 |
| **Optimizer** | AdamW |
| **Hardware** | Apple M4 Pro (Apple Silicon GPU acceleration via `device="mps"`) |

## Dataset Source
- **Platform**: Roboflow Universe
- **Project**: `braille-detection-v2-xpwue`
- **Workspace**: `braille-jjezl`
- **Version**: 1
- **License**: CC BY 4.0
- **URL**: [Roboflow Braille Detection V2 Dataset](https://universe.roboflow.com/braille-jjezl/braille-detection-v2-xpwue/dataset/1)

## Training Time & Speed
- **Hardware Acceleration**: PyTorch MPS (Metal Performance Shaders) on Apple M4 Pro
- **Active Compute Duration per Epoch**: **~65 seconds** (including train step and validation)
- **Total Active Compute Time**: **~54 minutes**
- **Speedup vs CPU**: **~3.5x speedup** compared to CPU-only training (which averaged ~229 seconds per epoch)

## Download Model Weights

`best.pt` is not stored in this repository due to file size.

Download here: [best.pt — Google Drive](https://drive.google.com/file/d/14n_f72sdC2tJsvu0uLjLIndawItIB7X6/view?usp=sharing)

After downloading, place it at: `model/best.pt`

## Performance Metrics (Trained Model)
Evaluation of the best-performing weights (`best.pt`) on the validation set:
- **Precision**: `0.828 (82.8%)`
- **Recall**: `0.843 (84.3%)`
- **mAP@0.5 (mAP50)**: `0.888 (88.8%)` (Exceeded the `0.70+` benchmark target)
- **mAP@0.5-0.95 (mAP50-95)**: `0.657 (65.7%)`
- **Inference Speed**: **45.0 ms** per image on M4 Pro (Preprocess: `1.7 ms`, Inference: `45.0 ms`, Postprocess: `46.3 ms`)

## Class-Wise Limitations & Fallback Mitigation
- **Class `W` Limitation**:
  - The letter `W` showed lower recall (`18.8%`) and mAP50 (`37.2%`) during validation. This is attributed to class imbalance (only 32 validation instances) and the asymmetrical nature of the `W` Braille cell pattern compared to other standard Latin characters.
- **Mitigation & Fallback**:
  - The BrailleVision backend uses a **two-stage hybrid CV/ML pipeline** defined in `yolo_detector.py` and `main.py`.
  - For any detected cell where the YOLOv8 confidence score is less than `0.70`, the backend falls back to classical Computer Vision decoding:
    1. OpenCV Adaptive Thresholding and SimpleBlobDetector locate physical embossed dot coordinates.
    2. DBSCAN clustering groups dots into distinct cells.
    3. The 2×3 grid mapper checks the cell dot locations (6-bit binary pattern) and performs a Grade 1 lookup table mapping.
  - This ensures that if YOLOv8 misses or exhibits low confidence on the letter `W`, the classical CV pipeline recovers the character correctly from its dot coordinates.

## How to Load & Run
```python
from ultralytics import YOLO

# Load the trained model weights
model = YOLO("model/best.pt")

# Perform inference on a sample image
results = model.predict("path/to/braille_image.jpg", conf=0.25)
```
