from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from hci.features.engineering import (
    OPTIONAL_OPERATIONAL_FLAGS,
    engineer_features,
)


PROJECT_ROOT = Path.cwd()

DEFAULT_FEATURE_DIR = PROJECT_ROOT / "data/processed/features"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "reports/models"

REQUIRED_PREDICTION_FIELDS = {
    "service_date",
    "payer",
    "procedure_code",
    "diagnosis_code",
    "billed_amount",
}

EXCLUDED_POST_ADJUDICATION_FIELDS = {
    "allowed_amount",
    "paid_amount",
    "claim_status",
    "denial_label",
    "label_source",
    "data_source",
}


class PredictionAgent:
    """
    Predict pre-adjudication claim denial risk.

    This agent produces a model-based risk estimate. It does not
    approve, reject, or adjudicate claims.
    """

    def __init__(
        self,
        feature_dir: Path = DEFAULT_FEATURE_DIR,
        model_dir: Path = DEFAULT_MODEL_DIR,
    ) -> None:
        self.feature_dir = Path(feature_dir)
        self.model_dir = Path(model_dir)

        preprocessor_path = self.feature_dir / "preprocessor.joblib"
        model_path = self.model_dir / "random_forest.joblib"
        results_path = self.model_dir / "baseline_results.json"

        for path in (preprocessor_path, model_path, results_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Required prediction artifact not found: {path}"
                )

        self.preprocessor = joblib.load(preprocessor_path)
        self.model = joblib.load(model_path)

        with results_path.open(encoding="utf-8") as file:
            results = json.load(file)

        try:
            self.threshold = float(
                results["models"]["random_forest"]
                ["validation_threshold"]["threshold"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Could not load the Random Forest validation threshold."
            ) from exc

        if not 0 < self.threshold < 1:
            raise ValueError(
                f"Invalid prediction threshold: {self.threshold}"
            )

        self.feature_names = list(
            self.preprocessor.get_feature_names_out()
        )

        model_feature_names = getattr(
            self.model,
            "feature_names_in_",
            None,
        )

        if model_feature_names is not None:
            if self.feature_names != list(model_feature_names):
                raise ValueError(
                    "Preprocessor and model feature order do not match."
                )

        if len(self.feature_names) != self.model.n_features_in_:
            raise ValueError(
                "Preprocessor output dimension does not match model input."
            )

        if 1 not in self.model.classes_:
            raise ValueError(
                "Random Forest does not contain the positive denial class."
            )

        self.positive_class_index = list(self.model.classes_).index(1)

    @staticmethod
    def _prepare_claim(claim: dict[str, Any]) -> pd.DataFrame:
        """Validate and prepare one raw claim for feature engineering."""

        if not isinstance(claim, dict):
            raise TypeError("Claim must be supplied as a dictionary.")

        missing = REQUIRED_PREDICTION_FIELDS - set(claim)
        if missing:
            raise ValueError(
                f"Missing required prediction fields: {sorted(missing)}"
            )

        raw_claim = {
            key: claim.get(key)
            for key in REQUIRED_PREDICTION_FIELDS
        }

        # Preserve optional operational flags. Missing values are
        # imputed by the already-fitted training preprocessor.
        for flag in OPTIONAL_OPERATIONAL_FLAGS:
            raw_claim[flag] = claim.get(flag, np.nan)

        df = pd.DataFrame([raw_claim])

        df["service_date"] = pd.to_datetime(
            df["service_date"],
            errors="coerce",
        )

        if df["service_date"].isna().any():
            raise ValueError("service_date is missing or invalid.")

        df["billed_amount"] = pd.to_numeric(
            df["billed_amount"],
            errors="coerce",
        )

        if (
            df["billed_amount"].isna().any()
            or not np.isfinite(df["billed_amount"]).all()
        ):
            raise ValueError("billed_amount must be a valid finite number.")

        if (df["billed_amount"] < 0).any():
            raise ValueError("billed_amount cannot be negative.")

        for flag in OPTIONAL_OPERATIONAL_FLAGS:
            values = pd.to_numeric(df[flag], errors="coerce")
            observed = set(values.dropna().unique())

            if not observed.issubset({0, 1}):
                raise ValueError(
                    f"{flag} must contain only binary values (0/1)."
                )

            df[flag] = values

        return df

    def predict(self, claim: dict[str, Any]) -> dict[str, Any]:
        """Return a denial-risk assessment for a single claim."""

        raw_df = self._prepare_claim(claim)

        engineered = engineer_features(raw_df)

        transformed = self.preprocessor.transform(engineered)

        model_input = pd.DataFrame(
            transformed,
            columns=self.feature_names,
        )

        probabilities = self.model.predict_proba(model_input)

        risk_score = float(
            probabilities[0][self.positive_class_index]
        )

        predicted_denial_risk = risk_score >= self.threshold

        return {
            "claim_id": claim.get("claim_id"),
            "prediction_type": "pre_adjudication_denial_risk",
            "risk_score": round(risk_score, 6),
            "risk_percentage": round(risk_score * 100, 2),
            "risk_category": (
                "high" if predicted_denial_risk else "low"
            ),
            "predicted_denial_risk": predicted_denial_risk,
            "decision_threshold": self.threshold,
            "model": "random_forest",
            "model_feature_count": len(self.feature_names),
            "excluded_post_adjudication_fields": sorted(
                EXCLUDED_POST_ADJUDICATION_FIELDS
            ),
            "warnings": [
                (
                    "This is a model-based risk estimate, "
                    "not a payer adjudication decision."
                ),
                (
                    "The model was trained on synthetic rule-generated "
                    "labels and is not validated for real-world claims."
                ),
            ],
        }
