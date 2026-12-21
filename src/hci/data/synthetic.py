from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_claims(output_path: Path, n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create clearly synthetic training/demo records with a rule-derived target."""
    if n_rows < 1:
        raise ValueError("n_rows must be at least 1")
    rng = np.random.default_rng(seed)
    service_dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 365, size=n_rows), unit="D"
    )
    billed = np.round(rng.lognormal(mean=6.2, sigma=0.8, size=n_rows), 2)
    prior_auth_required = rng.binomial(1, 0.28, size=n_rows)
    prior_auth_present = np.where(prior_auth_required == 1, rng.binomial(1, 0.72, n_rows), 1)
    coding_mismatch = rng.binomial(1, 0.12, size=n_rows)
    duplicate_flag = rng.binomial(1, 0.035, size=n_rows)
    # This is a deterministic synthetic label, not a learned or real payer decision.
    denial = ((prior_auth_required & (1 - prior_auth_present)) | coding_mismatch | duplicate_flag).astype(int)
    df = pd.DataFrame({
        "claim_id": [f"SYN-CLM-{i:06d}" for i in range(1, n_rows + 1)],
        "patient_id": [f"SYN-PAT-{x:06d}" for x in rng.integers(1, max(2, n_rows // 2), n_rows)],
        "service_date": service_dates.date.astype(str),
        "provider_id": [f"SYN-PROV-{x:04d}" for x in rng.integers(1, 80, n_rows)],
        "payer": rng.choice(["Payer-A", "Payer-B", "Payer-C"], n_rows),
        "procedure_code": rng.choice(["99213", "99214", "93000", "80053", "71046"], n_rows),
        "diagnosis_code": rng.choice(["I10", "E11.9", "J06.9", "M54.5", "R51.9"], n_rows),
        "billed_amount": billed,
        "allowed_amount": np.round(billed * rng.uniform(0.55, 0.9, n_rows), 2),
        "paid_amount": np.round(billed * rng.uniform(0.0, 0.8, n_rows) * (1 - denial), 2),
        "claim_status": np.where(denial == 1, "denied", "paid"),
        "denial_label": denial,
        "label_source": "synthetic_rule",
        "data_source": "project_synthetic_generator",
        "prior_auth_required": prior_auth_required,
        "prior_auth_present": prior_auth_present,
        "coding_mismatch_flag": coding_mismatch,
        "duplicate_flag": duplicate_flag,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
