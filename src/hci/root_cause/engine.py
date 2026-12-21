from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


def load_original_claims(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if "claim_id" not in df:
        raise ValueError("claim_id is required.")

    if df["claim_id"].duplicated().any():
        raise ValueError("Duplicate claim IDs found.")

    return df


def load_model_features(path: Path) -> pd.DataFrame:
    X = pd.read_csv(path)

    if "source_row_index" not in X:
        raise ValueError("source_row_index is missing.")

    return X.drop(columns=["source_row_index"])


def generate_recommendations(claim: pd.Series) -> list[str]:
    recommendations = []

    if claim.get("coding_mismatch_flag", 0) == 1:
        recommendations.append(
            "Review coding consistency between diagnosis and procedure codes."
        )

    if (
        claim.get("prior_auth_required", 0) == 1
        and claim.get("prior_auth_present", 0) == 0
    ):
        recommendations.append(
            "Verify prior authorization before claim submission."
        )

    if claim.get("duplicate_flag", 0) == 1:
        recommendations.append(
            "Investigate potential duplicate claim submission."
        )

    if not recommendations:
        recommendations.append(
            "No configured operational rule was triggered. "
            "Review payer requirements and supporting documentation."
        )

    return recommendations


def generate_root_cause_report(
    original_claims_path: Path,
    feature_dir: Path,
    model_path: Path,
    output_dir: Path,
    threshold: float = 0.30,
):
    original = load_original_claims(original_claims_path)

    X_all = load_model_features(feature_dir / "X_test.csv")
    y_test = pd.read_csv(feature_dir / "y_test.csv")

    if len(X_all) != len(y_test):
        raise ValueError("Test features and labels are misaligned.")

    source_indices = y_test["source_row_index"].astype(int)

    if source_indices.min() < 0 or source_indices.max() >= len(original):
        raise ValueError("Source row index is outside original dataset.")

    claims = original.iloc[source_indices.to_numpy()].reset_index(drop=True)

    model = joblib.load(model_path)

    probabilities = model.predict_proba(X_all)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_all)

    if isinstance(shap_values, list):
        values = shap_values[1]
    elif shap_values.ndim == 3:
        values = shap_values[:, :, 1]
    else:
        values = shap_values

    output_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for i, claim in claims.iterrows():
        contributions = pd.DataFrame(
            {
                "feature": X_all.columns,
                "shap_value": values[i],
            }
        )

        # Positive SHAP contribution means higher denial prediction.
        contributions = contributions.sort_values(
            "shap_value",
            ascending=False,
        )

        top_reasons = contributions[
            contributions["shap_value"] > 0
        ].head(5)

        if predictions[i] == 1:
            risk_status = "high_predicted_denial_risk"
        else:
            risk_status = "low_predicted_denial_risk"

        recommendations = generate_recommendations(claim)

        records.append(
            {
                "claim_id": str(claim["claim_id"]),
                "predicted_denial_probability": float(probabilities[i]),
                "decision_threshold": threshold,
                "predicted_denial": int(predictions[i]),
                "risk_status": risk_status,
                "actual_denial_label": int(
                    y_test.iloc[i]["denial_label"]
                ),
                "top_model_reasons": json.dumps(
                    [
                        {
                            "feature": row.feature,
                            "shap_value": float(row.shap_value),
                        }
                        for row in top_reasons.itertuples()
                    ]
                ),
                "operational_recommendations": json.dumps(
                    recommendations
                ),
            }
        )

    report = pd.DataFrame(records)

    report.to_csv(
        output_dir / "claim_root_cause_report.csv",
        index=False,
    )

    summary = {
        "claims_analyzed": len(report),
        "predicted_denials": int(report["predicted_denial"].sum()),
        "threshold": threshold,
        "model": model_path.name,
        "warning": (
            "Synthetic labels and rules are used. Model explanations "
            "are not confirmed real-world denial causes."
        ),
    }

    with (output_dir / "root_cause_summary.json").open("w") as file:
        json.dump(summary, file, indent=2)

    print("Root-cause report generated.")
    print(json.dumps(summary, indent=2))
    print(report.head(10).to_string(index=False))

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Generate claim-level root-cause explanations."
    )

    parser.add_argument(
        "--claims",
        type=Path,
        default=Path("data/synthetic/claims_synthetic.csv"),
    )

    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/processed/features"),
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("reports/models/random_forest.joblib"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/root_cause"),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.30,
    )

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    generate_root_cause_report(
        args.claims,
        args.features,
        args.model,
        args.output,
        args.threshold,
    )


if __name__ == "__main__":
    main()
