import logging
import time
import json
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from features.feature_engineering import FeaturePipeline
from models.model_factory import ModelFactory

logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    user_id: str
    ad_id: str
    campaign_id: str
    advertiser_id: str
    site_id: str
    device_type: str
    browser: str
    os: str
    geo_location: str
    hour_of_day: int
    day_of_week: int
    user_age: Optional[float] = None
    ad_size_width: Optional[int] = None
    ad_size_height: Optional[int] = None
    session_duration_sec: Optional[float] = None
    pages_viewed: Optional[int] = None
    user_historical_ctr: Optional[float] = None
    ad_bid_price: Optional[float] = None
    time_since_last_click_hrs: Optional[float] = None
    request_id: Optional[str] = None


class BatchPredictionRequest(BaseModel):
    instances: List[PredictionRequest]
    return_features: bool = False


class PredictionResponse(BaseModel):
    click_probability: float
    prediction: int
    threshold: float = 0.5
    model_version: str
    inference_time_ms: float
    request_id: Optional[str] = None
    calibrated: bool = False


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: Optional[str] = None
    uptime_seconds: float
    total_predictions: int


class ModelServer:
    def __init__(self, config_path: str):
        import yaml
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.feature_pipeline: Optional[FeaturePipeline] = None
        self.model = None
        self.model_type: Optional[str] = None
        self.model_version: str = "unknown"
        self.threshold: float = 0.5
        self.total_predictions = 0
        self.start_time = time.time()
        self.calibrator = None

    def load_model(
        self,
        model_path: str,
        model_type: str = "lr",
        threshold: float = 0.5,
        local_mode: bool = True,
    ):
        self.model_type = model_type
        self.threshold = threshold
        if local_mode:
            # Use compact hashing bucket count matching trained weights
            self.config["features"]["hashing"]["num_buckets"] = 1000
        self.model = ModelFactory.create(model_type, self.config)
        self.model.load(model_path)
        from pathlib import Path
        self.model_version = Path(model_path).parent.name or "local"

        # Try to load the pre-fitted feature pipeline from the same run directory
        pipeline_path = Path(model_path).parent / "feature_pipeline.pkl"
        if pipeline_path.exists():
            import pickle
            with open(pipeline_path, "rb") as f:
                self.feature_pipeline = pickle.load(f)
            logger.info(f"Loaded pre-fitted feature pipeline from {pipeline_path}")
        else:
            # Fallback: create a new pipeline (needs fitting before use)
            self.feature_pipeline = FeaturePipeline(self.config)
            logger.warning(
                "No feature_pipeline.pkl found — pipeline not pre-fitted. "
                "Predictions may fail if the pipeline was not fit on training data."
            )

        logger.info(
            f"Loaded {model_type} model (v{self.model_version}) from {model_path}"
        )

    def load_calibrator(self, calibrator_path: str):
        import cloudpickle as pickle
        with open(calibrator_path, "rb") as f:
            self.calibrator = pickle.load(f)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self.total_predictions += 1
        feats = self.feature_pipeline.transform(features)
        combined = np.hstack([feats["hashed_features"], feats["numerical"]])

        if self.model_type in ("deepfm",):
            proba = self.model.predict_proba(
                cat_indices=np.array(
                    list(feats["categorical_indices"].values())
                ).T,
                numerical=feats["numerical"],
            )
        else:
            proba = self.model.predict_proba(combined)

        if self.calibrator is not None:
            proba = self.calibrator.calibrate(proba)

        return proba


server_state: Optional[ModelServer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global server_state
    server_state = ModelServer("config/config.yaml")
    yield


app = FastAPI(
    title="CTR Prediction API",
    description="Production-grade Click-Through Rate prediction service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    global server_state
    if server_state is None:
        raise HTTPException(503, "Server not initialized")
    return HealthResponse(
        status="healthy" if server_state.model is not None else "degraded",
        model_loaded=server_state.model is not None,
        model_type=server_state.model_type,
        uptime_seconds=time.time() - server_state.start_time,
        total_predictions=server_state.total_predictions,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    global server_state
    if server_state is None or server_state.model is None:
        raise HTTPException(503, "Model not loaded")

    start = time.time()
    try:
        df = pd.DataFrame([request.model_dump()])
        proba = server_state.predict(df)
        inference_time = (time.time() - start) * 1000

        return PredictionResponse(
            click_probability=float(proba[0]),
            prediction=int(proba[0] >= server_state.threshold),
            threshold=server_state.threshold,
            model_version=server_state.model_version,
            inference_time_ms=round(inference_time, 2),
            request_id=request.request_id,
            calibrated=server_state.calibrator is not None,
        )
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(500, f"Prediction error: {str(e)}")


@app.post("/batch_predict")
async def batch_predict(request: BatchPredictionRequest):
    global server_state
    if server_state is None or server_state.model is None:
        raise HTTPException(503, "Model not loaded")

    start = time.time()
    try:
        records = [r.model_dump() for r in request.instances]
        df = pd.DataFrame(records)
        probas = server_state.predict(df)
        inference_time = (time.time() - start) * 1000

        results = []
        for i, proba in enumerate(probas):
            result = {
                "click_probability": float(proba),
                "prediction": int(proba >= server_state.threshold),
                "inference_time_ms": round(inference_time / len(probas), 2),
            }
            if request.return_features:
                result["features"] = records[i]
            results.append(result)

        return {
            "predictions": results,
            "model_version": server_state.model_version,
            "total_inference_time_ms": round(inference_time, 2),
            "num_instances": len(probas),
        }
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(500, f"Batch prediction error: {str(e)}")


@app.post("/reload")
async def reload_model(model_path: str, model_type: str = "lr", threshold: float = 0.5):
    global server_state
    if server_state is None:
        raise HTTPException(503, "Server not initialized")
    try:
        server_state.load_model(model_path, model_type, threshold)
        return {"status": "ok", "model": model_type, "path": model_path}
    except Exception as e:
        raise HTTPException(500, f"Reload failed: {str(e)}")


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = str(round((time.time() - start) * 1000, 2))
    return response
