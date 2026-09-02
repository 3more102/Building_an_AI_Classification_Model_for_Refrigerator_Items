"""FastAPI inference API."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.inference.predict import RefrigeratorPredictor
from src.utils.config import load_config
from src.utils.logging import logger


# Initialize app
config = load_config("inference")
api_config = config.get("api", {})

app = FastAPI(
    title=api_config.get("title", "Refrigerator Items Classifier API"),
    description=api_config.get("description", "AI-powered classification of refrigerator items"),
    version=api_config.get("version", "1.0.0"),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor
predictor: RefrigeratorPredictor | None = None


class PredictionResult(BaseModel):
    predicted_class: str
    confidence: float
    is_confident: bool
    top_k: list[dict[str, Any]]
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_classes: int | None


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global predictor
    try:
        predictor = RefrigeratorPredictor()
        predictor.load_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        predictor = None


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    model_loaded = predictor is not None and predictor.model is not None
    num_classes = None
    if model_loaded and predictor.class_mapping:
        num_classes = predictor.class_mapping.get("num_classes")

    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        num_classes=num_classes,
    )


@app.post("/predict", response_model=PredictionResult)
async def predict(
    file: UploadFile = File(...),
    top_k: int = 5,
):
    """Predict class for uploaded image."""
    if predictor is None or predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Read image
        image_bytes = await file.read()
        from PIL import Image
        import io
        image = Image.open(io.BytesIO(image_bytes))

        # Make prediction
        start_time = time.time()
        result = predictor.predict(image, top_k=top_k)
        processing_time = (time.time() - start_time) * 1000

        return PredictionResult(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            is_confident=result["is_confident"],
            top_k=result["top_k"],
            processing_time_ms=processing_time,
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-top-k")
async def predict_top_k(
    file: UploadFile = File(...),
    top_k: int = 10,
):
    """Get top-k predictions for uploaded image."""
    if predictor is None or predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        image_bytes = await file.read()
        from PIL import Image
        import io
        image = Image.open(io.BytesIO(image_bytes))

        result = predictor.predict(image, top_k=top_k)
        return result

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def start_api(host: str = "0.0.0.0", port: int = 8000):
    """Start the API server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_api()
