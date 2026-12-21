from __future__ import annotations

import logging
import os
import time
from urllib import response
import uuid

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from hci import __version__
from hci.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ClaimPredictionRequest,
    ClaimPredictionResponse,
    ModelReason,
)
from hci.features.engineering import engineer_features
from hci.root_cause.engine import generate_recommendations


PROJECT_ROOT = Path(
    os.getenv("HCI_PROJECT_ROOT", str(Path(__file__).resolve().parents[3]))
)

PREPROCESSOR_PATH = (
    PROJECT_ROOT / "data/processed/features/preprocessor.joblib"
)
MODEL_PATH = PROJECT_ROOT / "reports/models/random_forest.joblib"

DECISION_THRESHOLD = 0.30
MODEL_NAME = "random_forest"

logger = logging.getLogger("hci.api")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(
    title="Healthcare Claims Intelligence API",
    description="Claim denial risk prediction and root cause intelligence.",
    version=__version__,
)


@app.middleware("http")
async def request_tracking_middleware(
    request: Request,
    call_next,
):
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        logger.exception(
            "unhandled_exception request_id=%s method=%s path=%s",
            request_id,
            request.method,
            request.url.path,
        )

        response = JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": request_id,
            },
        )

    duration_ms = (time.perf_counter() - start_time) * 1000

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_completed request_id=%s method=%s path=%s "
        "status_code=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )

    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    request_id = getattr(request.state, "request_id", "unknown")

    return JSONResponse(
        status_code=422,
        content={
            "error": "Request validation failed",
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    request_id = getattr(request.state, "request_id", "unknown")

    logger.exception(
        "unhandled_exception request_id=%s method=%s path=%s",
        request_id,
        request.method,
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "request_id": request_id,
        },
    )


@lru_cache(maxsize=1)
def load_artifacts():
    """Load the trained preprocessor, classifier, and SHAP explainer once."""

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor artifact not found: {PREPROCESSOR_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    explainer = shap.TreeExplainer(model)

    return preprocessor, model, explainer


def prepare_claim_features(
    request: ClaimPredictionRequest,
) -> pd.DataFrame:
    """Convert validated API input into the original training feature format."""

    claim = request.model_dump()

    # The date must be a pandas datetime column because the feature
    # engineering function extracts year, month, quarter, and weekday.
    claim["service_date"] = pd.to_datetime(claim["service_date"])

    # Keep all four columns because they were present during preprocessor fit.
    raw_df = pd.DataFrame([claim])

    return engineer_features(raw_df)


def extract_shap_reasons(
    explainer,
    transformed_features: pd.DataFrame,
) -> tuple[list[ModelReason], str]:
    """Return the strongest positive SHAP contributions when available."""

    try:
        shap_values = explainer.shap_values(transformed_features)

        if isinstance(shap_values, list):
            values = np.asarray(shap_values[1])
        else:
            values = np.asarray(shap_values)

            if values.ndim == 3:
                values = values[:, :, 1]

        row_values = values[0]

        contributions = pd.DataFrame(
            {
                "feature": transformed_features.columns,
                "shap_value": row_values,
            }
        )

        # Positive contributions increase the model's denial prediction.
        contributions = contributions[
            contributions["shap_value"] > 0
        ].sort_values("shap_value", ascending=False)

        reasons = [
            ModelReason(
                feature=str(row.feature),
                shap_value=float(row.shap_value),
            )
            for row in contributions.head(5).itertuples()
        ]

        return reasons, "available"

    except Exception:
        # Prediction must remain available if optional explanation fails.
        return [], "unavailable"


def predict_claim(
    request: ClaimPredictionRequest,
) -> ClaimPredictionResponse:
    """Run preprocessing, prediction, explanation, and operational rules."""

    try:
        preprocessor, model, explainer = load_artifacts()

        raw_features = prepare_claim_features(request)

        transformed_array = preprocessor.transform(raw_features)

        feature_names = preprocessor.get_feature_names_out()

        transformed_features = pd.DataFrame(
            transformed_array,
            columns=feature_names,
        )

        probabilities = model.predict_proba(transformed_features)[0]

        positive_class_index = list(model.classes_).index(1)
        probability = float(probabilities[positive_class_index])

        predicted_denial = probability >= DECISION_THRESHOLD

        if probability >= 0.60:
            risk_level = "high"
        elif probability >= DECISION_THRESHOLD:
            risk_level = "medium"
        else:
            risk_level = "low"

        model_reasons, explanation_status = extract_shap_reasons(
            explainer,
            transformed_features,
        )

        operational_recommendations = generate_recommendations(
            pd.Series(request.model_dump())
        )

        return ClaimPredictionResponse(
            claim_id=request.claim_id,
            denial_probability=probability,
            threshold=DECISION_THRESHOLD,
            predicted_denial=predicted_denial,
            risk_level=risk_level,
            recommendations=operational_recommendations,
            model_reasons=model_reasons,
            explanation_status=explanation_status,
            model=MODEL_NAME,
        )

    except FileNotFoundError as exc:
        logger.error(
            "Required model artifact is unavailable",
            exc_info=True,
        )
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready",
        ) from exc


@app.get("/health", tags=["system"])
def health() -> dict:
    return {
        "status": "ok",
        "service": "healthcare-claims-intelligence",
        "version": __version__,
    }


@app.get("/ready", tags=["system"])
def ready() -> dict:
    artifacts_available = (
        PREPROCESSOR_PATH.exists() and MODEL_PATH.exists()
    )

    return {
        "status": "ready" if artifacts_available else "not_ready",
        "phase": 3,
        "components": {
            "claims_ingestion": True,
            "document_extraction": True,
            "preprocessor": PREPROCESSOR_PATH.exists(),
            "random_forest_model": MODEL_PATH.exists(),
            "llm": "not_configured",
            "vector_store": "not_configured",
        },
    }


@app.get("/model/info", tags=["model"])
def model_info() -> dict:
    return {
        "model": MODEL_NAME,
        "decision_threshold": DECISION_THRESHOLD,
        "positive_class": 1,
        "preprocessor": PREPROCESSOR_PATH.name,
        "prediction_type": "pre-adjudication denial risk",
        "label_warning": (
            "The current model was trained on synthetic rule-generated labels. "
            "Predictions are not validated clinical or payer outcomes."
        ),
    }


@app.post(
    "/predict",
    response_model=ClaimPredictionResponse,
    tags=["prediction"],
)
def predict(request: ClaimPredictionRequest):
    return predict_claim(request)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["prediction"],
)
def predict_batch(request: BatchPredictionRequest):
    results = [
        predict_claim(claim)
        for claim in request.claims
    ]

    predicted_denials = sum(
        result.predicted_denial for result in results
    )

    return BatchPredictionResponse(
        predictions=results,
        total_claims=len(results),
        predicted_denials=predicted_denials,
    )