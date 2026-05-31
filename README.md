# BrailleVision

A web application that scans physical embossed Braille paper using a device camera and converts it to English text and speech in real time. Fully offline after setup. No cloud API. No special hardware.

---

## Problem

Over 250 million visually impaired people use Braille. Most sighted people — caregivers, teachers, parents — cannot read it. Existing solutions require expensive hardware or trained professionals. There is no accessible, real-time solution that works with a standard camera.

---

## Solution

BrailleVision combines classical computer vision (OpenCV) for dot detection with a trained YOLOv8 model for pattern recognition. The two-stage pipeline makes it faster and more accurate than either approach alone:

1. **Stage 1**: OpenCV preprocessing (CLAHE, blur, threshold) → blob detection → DBSCAN clustering → lookup table decoding
2. **Stage 2**: YOLOv8 inference for high-confidence letter recognition
3. **Fallback**: When YOLO confidence is low (<0.7), the lookup table result is used instead

---

## Architecture

```
Browser (React)                FastAPI Backend               Model
┌──────────────┐    base64    ┌───────────────────┐    ┌──────────┐
│ Camera Feed  │───────────→  │ Preprocessor      │    │ best.pt  │
│ Canvas       │              │ Dot Detector      │    │ (YOLOv8n)│
│ TTS Output   │              │ DBSCAN Clusterer  │←──→│          │
│ Controls     │  ←─── JSON   │ Braille Decoder   │    └──────────┘
└──────────────┘              │ YOLO Detector     │
                              │ View Detector     │
                              └───────────────────┘
```

Nothing leaves the device. All processing is local.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Frontend | React, Vite, Vanilla CSS |
| Camera | getUserMedia API |
| TTS | Web Speech API |
| Backend | Python 3.11, FastAPI, Uvicorn |
| Computer Vision | OpenCV, scikit-image, NumPy, scikit-learn |
| ML Model | YOLOv8n via Ultralytics |
| Clustering | DBSCAN (scikit-learn) |

---

## Key Features

- Real-time Braille scanning via device camera
- Two-stage recognition: YOLOv8 primary + lookup table fallback
- Front/back view detection with automatic correction
- Text-to-speech output via Web Speech API
- Annotated camera overlay showing detected cell bounding boxes
- High contrast mode for low-vision users
- Adjustable TTS rate
- Copy to clipboard
- 100% offline after initial setup
- WCAG AA accessible

---

## Quick Start

```bash
# Backend
pip install -r requirements.txt
cd backend && uvicorn main:app --reload --port 8000

# Frontend (new terminal)
cd frontend && npm install && npm run dev

# Open http://localhost:5173
```

Model weights are not included in this repo. Download `best.pt` here and place it at `model/best.pt`:
https://drive.google.com/file/d/14n_f72sdC2tJsvu0uLjLIndawItIB7X6/view?usp=sharing
See [setup_instructions.md](setup_instructions.md) for detailed setup.

---

## Project Structure

```
braillevision/
├── README.md
├── requirements.txt
├── ai_tools_disclosure.md
├── setup_instructions.md
├── frontend/               # React + Vite web app
├── backend/                 # FastAPI + OpenCV + YOLO
│   ├── main.py
│   └── vision/
│       ├── preprocessor.py
│       ├── dot_detector.py
│       ├── yolo_detector.py
│       ├── cell_clusterer.py
│       ├── braille_decoder.py
│       └── view_detector.py
├── model/                   # Trained YOLOv8 weights
├── training/                # Training script + config
├── inference/               # CLI inference tools
├── tests/                   # Unit tests
├── dataset/                 # Dataset documentation
└── demo/                    # Demo video + screenshots
```

---

## Training

The YOLOv8 model was trained on the [Braille Detection V2 dataset](https://universe.roboflow.com/braille-jjezl/braille-detection-v2-xpwue/dataset/1) from Roboflow Universe (1,324 images, 26 classes, CC BY 4.0).

```bash
cd training
python train.py
```

Training takes ~30-60 minutes on Apple M4 Pro. See [model/model_info.md](model/model_info.md) for details.

---

## Screenshots

<!-- Add screenshots here before submission -->

---

## Limitations

- Grade 1 Braille only (Grade 2 requires NLP contraction handling)
- OpenCV parameters may need tuning per camera resolution and lighting
- DBSCAN clustering struggles with heavily curved or densely packed pages

---

## License

This project uses the Braille Detection V2 dataset under CC BY 4.0 license.
