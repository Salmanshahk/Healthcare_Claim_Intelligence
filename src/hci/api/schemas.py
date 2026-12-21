from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


BinaryFlag = Annotated[int, Field(ge=0, le=1)] | None


class ClaimPredictionRequest(BaseModel):
    """Pre-adjudication claim data accepted by the prediction API."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1, max_length=100)
    service_date: date
    payer: str = Field(min_length=1, max_length=100)
    procedure_code: str | None = Field(default=None, max_length=50)
    diagnosis_code: str | None = Field(default=None, max_length=50)
    billed_amount: float = Field(ge=0, allow_inf_nan=False)

    prior_auth_required: BinaryFlag = None
    prior_auth_present: BinaryFlag = None
    coding_mismatch_flag: BinaryFlag = None
    duplicate_flag: BinaryFlag = None


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimPredictionRequest] = Field(min_length=1, max_length=100)


class ModelReason(BaseModel):
    feature: str
    shap_value: float


class ClaimPredictionResponse(BaseModel):
    claim_id: str
    denial_probability: float
    threshold: float
    predicted_denial: bool
    risk_level: str
    recommendations: list[str]
    model_reasons: list[ModelReason]
    explanation_status: str
    model: str


class BatchPredictionResponse(BaseModel):
    predictions: list[ClaimPredictionResponse]
    total_claims: int
    predicted_denials: int
