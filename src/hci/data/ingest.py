from pathlib import Path
import logging
import pandas as pd
from pydantic import ValidationError
from hci.data.schemas import ClaimRecord

logger = logging.getLogger(__name__)
REQUIRED_COLUMNS = {"claim_id", "patient_id", "service_date", "provider_id", "payer", "billed_amount"}


def ingest_claims_csv(input_path: Path, output_path: Path) -> dict:
    """Validate canonical CSV rows and write accepted rows to a normalized CSV."""
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    df = pd.read_csv(input_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    accepted, rejected = [], []
    for row_number, row in enumerate(df.to_dict(orient="records"), start=2):
        try:
            # Pandas represents blank CSV cells as NaN; convert them to null before Pydantic validation.
            clean_row = {key: (None if pd.isna(value) else value) for key, value in row.items()}
            # Numeric-only procedure/diagnosis codes are inferred as integers by CSV readers.
            for code_field in ("procedure_code", "diagnosis_code"):
                if clean_row.get(code_field) is not None:
                    clean_row[code_field] = str(clean_row[code_field])
            accepted.append(ClaimRecord.model_validate(clean_row).model_dump(mode="json"))
        except ValidationError as exc:
            rejected.append({"row": row_number, "errors": exc.errors(include_url=False)})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(accepted).to_csv(output_path, index=False)
    report = {"input_rows": len(df), "accepted_rows": len(accepted), "rejected_rows": len(rejected), "rejections": rejected[:20]}
    logger.info("Ingestion complete: %s", report)
    return report
