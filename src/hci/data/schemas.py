from datetime import date
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClaimRecord(BaseModel):
    """Canonical project claim shape; denial label provenance is always explicit."""

    model_config = ConfigDict(extra="allow")

    claim_id: str = Field(min_length=1)
    patient_id: str = Field(min_length=1)
    service_date: date
    provider_id: str = Field(min_length=1)
    payer: str = Field(min_length=1)
    procedure_code: str | None = None
    diagnosis_code: str | None = None
    billed_amount: float = Field(ge=0)
    allowed_amount: float | None = Field(default=None, ge=0)
    paid_amount: float | None = Field(default=None, ge=0)
    claim_status: str = "unknown"
    denial_label: int | None = Field(default=None, ge=0, le=1)
    label_source: str = "unlabelled"
    data_source: str = "unknown"

    @field_validator("claim_status")
    @classmethod
    def normalize_status(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("label_source")
    @classmethod
    def valid_label_source(cls, value: str) -> str:
        allowed = {"unlabelled", "synthetic_rule", "public_observed", "human_review"}
        value = value.strip().lower()
        if value not in allowed:
            raise ValueError(f"label_source must be one of {sorted(allowed)}")
        return value
