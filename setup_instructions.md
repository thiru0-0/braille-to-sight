# BrailleVision — Setup Instructions

Follow these steps to get BrailleVision running locally. Estimated time: **5–10 minutes**.

---

## Prerequisites

| Tool | Version | Check |
|---|---|---|
| Python | 3.11+ | `python3 --version` |
| Node.js | 18+ | `node --version` |
| npm | 9+ | `npm --version` |
| pip | 23+ | `pip3 --version` |

---

## Step 1 — Clone the Repository

```bash
git clone <repository-url>
cd braillevision
```

---

## Step 2 — Install Python Dependencies

```bash
pip3 install -r requirements.txt
```

This installs FastAPI, OpenCV, Ultralytics (YOLOv8), scikit-learn, and other backend dependencies.

---

## Step 3 — Verify the Model File

Ensure `model/best.pt` exists. This is the trained YOLOv8 weights file.

```bash
ls model/best.pt
```

If missing, you can train it yourself (see Step 6) or download it from the provided link in `model/model_info.md`.

---

## Step 4 — Start the Backend Server

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Verify it's running:
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "ok", "model_loaded": true}
```

---

## Step 5 — Install and Start the Frontend

Open a **new terminal**:

```bash
cd frontend
npm install
npm run dev
```

The app will open at **http://localhost:5173**

---

## Step 6 — (Optional) Train the Model Yourself

If you want to retrain the YOLOv8 model:

```bash
cd training
python3 train.py
```

Training takes approximately 30–60 minutes on an Apple M4 Pro. The trained weights will be saved to `training/braillevision/weights/best.pt`. Copy this to `model/best.pt`.

---

## Usage

1. Open **http://localhost:5173** in Chrome or Firefox
2. Grant camera permission when prompted
3. Position a Braille paper in front of your camera
4. Tap **Capture** to scan
5. Read the translated text in the output panel
6. Use **Speak** for text-to-speech or **Copy** to clipboard

---

## Troubleshooting

| Issue | Fix |
|---|---|
| Camera not working | Check browser permissions. Use HTTPS or localhost only. |
| Backend won't start | Ensure port 8000 is free: `lsof -i :8000` |
| Model not found | Check `model/best.pt` exists |
| CORS errors | Backend CORS is configured for localhost:5173 by default |
| Slow processing | Ensure no other heavy processes are running |
