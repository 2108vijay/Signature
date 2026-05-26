"""
FastAPI REST API for Signature Detection POC
Endpoints: upload image → detect → verify → retrieve results
"""

import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

from src.detection.pipeline import SignaturePipeline

app = FastAPI(
    title="Signature Detection API",
    description="YOLOv8-based signature detection, enhancement, and verification",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
_pipeline: SignaturePipeline = None


def get_pipeline() -> SignaturePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = SignaturePipeline()
    return _pipeline


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    minio_connected: bool
    version: str = "0.1.0"


@app.get("/health", response_model=HealthResponse)
def health():
    pipeline = get_pipeline()
    return HealthResponse(
        status="ok",
        model_loaded=pipeline.detector.model is not None,
        minio_connected=pipeline.storage is not None and pipeline.storage.is_connected,
    )


@app.post("/detect")
async def detect(
    file: UploadFile = File(..., description="Image file (JPG, PNG)"),
    pipeline: SignaturePipeline = Depends(get_pipeline),
):
    """
    Upload an image, run quality assessment + enhancement + YOLOv8 detection.
    Returns full detection report including bounding boxes and verification status.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, f"Expected an image, got: {file.content_type}")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "Could not decode image")

    with tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        result = pipeline.run(tmp_path)
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        raise HTTPException(500, f"Detection failed: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return JSONResponse(content=result)


@app.post("/verify")
async def verify(
    file: UploadFile = File(...),
    pipeline: SignaturePipeline = Depends(get_pipeline),
):
    """
    Simplified endpoint: returns just the verification verdict.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "Could not decode image")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        result = pipeline.run(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    detection = result.get("detection", {})
    return {
        "verified": detection.get("verified", False),
        "has_signature": detection.get("has_signature", False),
        "signature_count": detection.get("signature_count", 0),
        "max_confidence": max(
            (d["confidence"] for d in detection.get("detections", []) if d["class_id"] == 0),
            default=0.0,
        ),
        "quality_grade": result.get("quality", {}).get("grade", "?"),
        "enhanced": result.get("quality", {}).get("enhanced", False),
    }


@app.get("/runs")
def list_runs(pipeline: SignaturePipeline = Depends(get_pipeline)):
    """List all detection runs stored in MinIO."""
    if pipeline.storage and pipeline.storage.is_connected:
        return pipeline.storage.list_runs()
    return []


@app.get("/storage/health")
def storage_health(pipeline: SignaturePipeline = Depends(get_pipeline)):
    if pipeline.storage:
        return pipeline.storage.health_check()
    return {"status": "disabled"}


if __name__ == "__main__":
    import os
    uvicorn.run(
        "api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=True,
        log_level="info",
    )
