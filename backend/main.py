"""
BrailleVision — FastAPI Backend Server

Endpoints:
    POST /analyze  — Receives base64 image, runs full vision pipeline, returns JSON
    GET  /health   — Server status and YOLO model availability check

The full pipeline:
    1. Preprocess image (CLAHE, blur, threshold)
    2. Detect dots (OpenCV blob detection)
    3. Cluster dots into cells (DBSCAN)
    4. Run YOLO detection (primary engine)
    5. Decode with lookup table (fallback for low-confidence YOLO results)
    6. Detect view (front/back) and apply correction
    7. Return assembled text + annotated image
"""

import base64
import logging
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from vision.preprocessor import preprocess_image
from vision.dot_detector import detect_dots, draw_dots_on_image
from vision.cell_clusterer import cluster_dots
from vision.braille_decoder import decode_pattern, decode_patterns
from vision.yolo_detector import load_model, is_model_loaded, detect_cells, get_high_confidence_results
from vision.view_detector import detect_view, apply_view_correction

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="BrailleVision API",
    description="Real-time Braille-to-English translation using computer vision",
    version="1.0.0",
)

# CORS middleware — allow frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request / Response Models ----------

class AnalyzeRequest(BaseModel):
    image: str  # Base64-encoded image string
    view: Optional[str] = "auto"  # "front", "back", or "auto" (detect automatically)


class CellResult(BaseModel):
    id: int
    pattern: str
    letter: str
    confidence: str  # "high" (YOLO) or "lookup" (fallback)
    bbox: list


class AnalyzeResponse(BaseModel):
    text: str
    cells: list
    cell_count: int
    confidence: str  # Overall: "high", "medium", "low"
    view_detected: str  # "front", "back", or "uncertain"
    processing_time_ms: int
    annotated_image: Optional[str] = None  # Base64 annotated image


# ---------- Startup Event ----------

@app.on_event("startup")
async def startup_event():
    """Load the YOLO model on server start."""
    logger.info("BrailleVision backend starting...")
    model_loaded = load_model()
    if model_loaded:
        logger.info("✓ YOLO model loaded successfully")
    else:
        logger.warning("✗ YOLO model not found — using lookup table fallback only")


# ---------- Endpoints ----------

@app.get("/health")
async def health_check():
    """Server health check with model status."""
    return {
        "status": "ok",
        "model_loaded": is_model_loaded(),
        "version": "1.0.0",
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_image(request: AnalyzeRequest):
    """
    Full Braille analysis pipeline.

    Receives a base64-encoded image and returns detected Braille text
    along with cell-level details and an annotated image.
    """
    start_time = time.time()

    try:
        # --- Step 1: Preprocess ---
        preprocessed = preprocess_image(request.image)
        binary = preprocessed["binary"]
        grayscale = preprocessed["grayscale"]
        original = preprocessed["original"]
        height, width = preprocessed["dimensions"]

        logger.info(f"Image preprocessed: {width}x{height}")

        # --- Step 2: Detect dots ---
        dots = detect_dots(binary)
        logger.info(f"Detected {len(dots)} dots")

        if len(dots) == 0:
            # No dots found — return empty result
            elapsed = int((time.time() - start_time) * 1000)
            return AnalyzeResponse(
                text="",
                cells=[],
                cell_count=0,
                confidence="low",
                view_detected="uncertain",
                processing_time_ms=elapsed,
                annotated_image=None,
            )

        # --- Step 3: Detect view (front/back) ---
        if request.view == "auto":
            view_result = detect_view(grayscale, dots)
            detected_view = view_result["view"]
        else:
            detected_view = request.view

        # --- Step 4: Try YOLO detection (primary) ---
        yolo_cells = []
        if is_model_loaded():
            yolo_cells = detect_cells(original)
            logger.info(f"YOLO detected {len(yolo_cells)} cells")

        # --- Step 5: Cluster dots and decode with lookup table (fallback) ---
        clustered_cells = cluster_dots(dots)

        # Apply view correction to clustered cells
        if detected_view == "back":
            clustered_cells = apply_view_correction(clustered_cells, detected_view, width)

        logger.info(f"Clustered into {len(clustered_cells)} cells")

        # --- Step 6: Merge YOLO + lookup results ---
        final_cells = []
        cell_id = 1

        if yolo_cells:
            # Split YOLO results by confidence
            high_conf, low_conf = get_high_confidence_results(yolo_cells, threshold=0.7)

            # Use high-confidence YOLO results directly
            for yc in high_conf:
                final_cells.append(CellResult(
                    id=cell_id,
                    pattern="",  # YOLO doesn't produce patterns
                    letter=yc["letter"],
                    confidence="high",
                    bbox=yc["bbox"],
                ))
                cell_id += 1

            # For low-confidence YOLO results, try to match with clustered cells
            for yc in low_conf:
                # Find the closest clustered cell by bounding box overlap
                best_match = _find_closest_cluster(yc, clustered_cells)
                if best_match:
                    decoded_letter = decode_pattern(best_match["pattern"])
                    letter = decoded_letter if decoded_letter else yc["letter"]
                    final_cells.append(CellResult(
                        id=cell_id,
                        pattern=best_match["pattern"],
                        letter=letter,
                        confidence="medium",
                        bbox=yc["bbox"],
                    ))
                else:
                    final_cells.append(CellResult(
                        id=cell_id,
                        pattern="",
                        letter=yc["letter"],
                        confidence="medium",
                        bbox=yc["bbox"],
                    ))
                cell_id += 1
        else:
            # No YOLO — use lookup table only
            for cc in clustered_cells:
                decoded_letter = decode_pattern(cc["pattern"])
                letter = decoded_letter if decoded_letter else "?"
                final_cells.append(CellResult(
                    id=cell_id,
                    pattern=cc["pattern"],
                    letter=letter,
                    confidence="lookup",
                    bbox=cc["bbox"],
                ))
                cell_id += 1

        # --- Step 7: Assemble text ---
        text = "".join(c.letter for c in final_cells)
        text = " ".join(text.split())  # Normalize whitespace

        # --- Step 8: Generate annotated image ---
        annotated = original.copy()
        # Draw dot markers
        annotated = draw_dots_on_image(annotated, dots)
        # Draw cell bounding boxes with labels
        for cell in final_cells:
            x, y, w, h = cell.bbox
            color = (29, 158, 117)  # Teal #1D9E75 in BGR
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            # Label above the box
            label = f"{cell.letter} ({cell.confidence})"
            cv2.putText(annotated, label, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Encode annotated image to base64
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        annotated_b64 = base64.b64encode(buffer).decode("utf-8")

        # --- Step 9: Calculate overall confidence ---
        if final_cells:
            high_count = sum(1 for c in final_cells if c.confidence == "high")
            ratio = high_count / len(final_cells)
            if ratio >= 0.7:
                overall_confidence = "high"
            elif ratio >= 0.3:
                overall_confidence = "medium"
            else:
                overall_confidence = "low"
        else:
            overall_confidence = "low"

        elapsed = int((time.time() - start_time) * 1000)
        logger.info(f"Analysis complete: '{text}' ({len(final_cells)} cells, {elapsed}ms)")

        return AnalyzeResponse(
            text=text,
            cells=[c.dict() for c in final_cells],
            cell_count=len(final_cells),
            confidence=overall_confidence,
            view_detected=detected_view,
            processing_time_ms=elapsed,
            annotated_image=annotated_b64,
        )

    except ValueError as e:
        logger.error(f"Image decode error: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


def _find_closest_cluster(yolo_cell: dict, clustered_cells: list) -> dict:
    """Find the clustered cell closest to a YOLO detection by center distance."""
    if not clustered_cells:
        return None

    yx, yy, yw, yh = yolo_cell["bbox"]
    yolo_cx = yx + yw / 2
    yolo_cy = yy + yh / 2

    best_dist = float("inf")
    best_cell = None

    for cc in clustered_cells:
        ccx, ccy = cc["center"]
        dist = (yolo_cx - ccx) ** 2 + (yolo_cy - ccy) ** 2
        if dist < best_dist:
            best_dist = dist
            best_cell = cc

    return best_cell


# ---------- Serve Frontend Build ----------

# Check if frontend build exists and serve it
frontend_build_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "frontend", "dist"
)

if os.path.exists(frontend_build_path):
    app.mount("/assets", StaticFiles(directory=os.path.join(frontend_build_path, "assets")), name="assets")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(os.path.join(frontend_build_path, "index.html"))
