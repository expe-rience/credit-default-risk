"""FastAPI scoring service.

Run:  uvicorn credit_default.api:app --host 0.0.0.0 --port 8000
Env:  MODEL_PATH (default models/model.joblib), MODEL_METADATA_PATH
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from credit_default import __version__
from credit_default.predict import load_bundle, score_frame
from credit_default.schemas import Applicant, BatchRequest, BatchResponse, Prediction

log = logging.getLogger("credit_default.api")


def create_app(model_path: str | None = None, metadata_path: str | None = None) -> FastAPI:
    model_path = model_path or os.environ.get("MODEL_PATH", "models/model.joblib")
    metadata_path = metadata_path or os.environ.get(
        "MODEL_METADATA_PATH", "models/model_metadata.json"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = None
        app.state.metadata = None
        if Path(model_path).exists():
            app.state.bundle = load_bundle(model_path)
            if Path(metadata_path).exists():
                app.state.metadata = json.loads(Path(metadata_path).read_text())
            log.info("Loaded model %s", app.state.bundle["model_version"])
        else:
            log.error("Model file not found at %s", model_path)
        yield

    app = FastAPI(title="Credit Default Risk API", version=__version__, lifespan=lifespan)

    def _bundle(request: Request) -> dict:
        if request.app.state.bundle is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return request.app.state.bundle

    def _predict(bundle: dict, rows: list[Applicant]) -> list[Prediction]:
        df = pd.DataFrame([r.model_dump() for r in rows])
        scored = score_frame(bundle, df)
        return [
            Prediction(
                default_probability=float(p),
                predicted_default=bool(d),
                decision_threshold=bundle["threshold"],
                model_version=bundle["model_version"],
            )
            for p, d in zip(scored["default_probability"], scored["predicted_default"], strict=True)
        ]

    @app.get("/health", tags=["ops"])
    def health() -> dict:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(request: Request) -> dict:
        """Readiness: the model is loaded and can serve traffic."""
        b = _bundle(request)
        return {"status": "ready", "model_version": b["model_version"]}

    @app.get("/model-info", tags=["ops"])
    def model_info(request: Request) -> dict:
        b = _bundle(request)
        md = request.app.state.metadata or {}
        return {
            "model_version": b["model_version"],
            "decision_threshold": b["threshold"],
            "trained_at_utc": md.get("trained_at_utc"),
            "git_commit": md.get("git_commit"),
            "test_metrics": {
                k: md.get("metrics_tuned_threshold", {}).get(k)
                for k in ("roc_auc", "gini", "ks", "pr_auc", "precision", "recall")
            },
        }

    @app.post("/predict", response_model=Prediction, tags=["scoring"])
    def predict(applicant: Applicant, request: Request) -> Prediction:
        return _predict(_bundle(request), [applicant])[0]

    @app.post("/predict/batch", response_model=BatchResponse, tags=["scoring"])
    def predict_batch(body: BatchRequest, request: Request) -> BatchResponse:
        return BatchResponse(predictions=_predict(_bundle(request), body.applicants))

    return app


app = create_app()
