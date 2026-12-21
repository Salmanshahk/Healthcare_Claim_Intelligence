from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from hci.models.baseline import load_split


def positive_class_shap_values(values):
    """Normalize SHAP output to a 2D matrix for binary classification."""
    if isinstance(values, list):
        values = values[1]

    values = np.asarray(values)

    if values.ndim == 3:
        # Common shape: samples x features x classes.
        values = values[:, :, 1]

    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP value dimensions: {values.shape}")

    return values


def positive_class_base_value(base_values):
    """Extract the expected value for the positive class."""
    values = np.asarray(base_values)

    if values.ndim == 0:
        return float(values)

    if values.ndim == 1:
        return float(values[1]) if len(values) > 1 else float(values[0])

    if values.ndim == 2:
        return values[:, 1]

    raise ValueError(f"Unexpected SHAP base-value dimensions: {values.shape}")


def explain_logistic_regression(model, X_train, X_test):
    """Explain a Logistic Regression model inside its scaling pipeline."""
    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    background = scaler.transform(X_train)
    observations = scaler.transform(X_test)

    explainer = shap.LinearExplainer(classifier, background)
    explanation = explainer(observations)

    values = positive_class_shap_values(explanation.values)
    base_value = positive_class_base_value(explanation.base_values)

    return values, base_value, observations


def explain_random_forest(model, X_train, X_test):
    """Explain a Random Forest using Tree SHAP."""
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_test)

    values = positive_class_shap_values(explanation.values)
    base_value = positive_class_base_value(explanation.base_values)

    return values, base_value, X_test.to_numpy()


def feature_category(feature: str) -> str:
    """Map model features to operational investigation categories."""
    if feature in {
        "prior_auth_required",
        "prior_auth_present",
    }:
        return "Prior authorization"

    if feature == "coding_mismatch_flag":
        return "Coding quality"

    if feature == "duplicate_flag":
        return "Duplicate claim"

    if feature.startswith("payer_"):
        return "Payer"

    if feature.startswith("procedure_code_"):
        return "Procedure coding"

    if feature.startswith("diagnosis_code_"):
        return "Diagnosis coding"

    if feature.startswith("billed_amount"):
        return "Financial"

    if feature.startswith("service_"):
        return "Service date"

    return "Other"


def create_root_cause_report(
    X_test: pd.DataFrame,
    shap_values: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    """Create per-claim explanations from positive SHAP contributions."""
    rows = []

    for row_number in range(len(X_test)):
        contributions = pd.DataFrame(
            {
                "feature": X_test.columns,
                "feature_value": X_test.iloc[row_number].to_numpy(),
                "shap_contribution": shap_values[row_number],
            }
        )

        # Positive contributions increase the model's denial score.
        positive = contributions[
            contributions["shap_contribution"] > 0
        ].sort_values("shap_contribution", ascending=False)

        record = {"test_row_number": row_number}

        for rank in range(3):
            if rank < len(positive):
                item = positive.iloc[rank]
                record[f"top_{rank + 1}_feature"] = item["feature"]
                record[f"top_{rank + 1}_value"] = item["feature_value"]
                record[f"top_{rank + 1}_contribution"] = float(
                    item["shap_contribution"]
                )
                record[f"top_{rank + 1}_category"] = feature_category(
                    item["feature"]
                )
            else:
                record[f"top_{rank + 1}_feature"] = None
                record[f"top_{rank + 1}_value"] = None
                record[f"top_{rank + 1}_contribution"] = None
                record[f"top_{rank + 1}_category"] = None

        rows.append(record)

    report = pd.DataFrame(rows)
    report.to_csv(output_path, index=False)

    return report


def generate_explanations(
    data_dir: Path,
    model_dir: Path,
    output_dir: Path,
    max_explain_rows: int = 75,
) -> dict:
    """Generate global SHAP plots and claim-level root-cause reports."""
    X_train, _, _ = load_split(data_dir, "train")
    X_test, y_test, test_indices = load_split(data_dir, "test")

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and test feature columns differ.")

    output_dir.mkdir(parents=True, exist_ok=True)

    X_explain = X_test.iloc[:max_explain_rows].copy()
    explained_indices = test_indices.iloc[:max_explain_rows].reset_index(drop=True)
    explained_labels = y_test.iloc[:max_explain_rows].reset_index(drop=True)

    results = {}

    model_configs = {
        "logistic_regression": explain_logistic_regression,
        "random_forest": explain_random_forest,
    }

    for model_name, explain_function in model_configs.items():
        model_path = model_dir / f"{model_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        model = joblib.load(model_path)

        shap_values, base_value, explanation_data = explain_function(
            model,
            X_train,
            X_explain,
        )

        if shap_values.shape != X_explain.shape:
            raise ValueError(
                f"{model_name}: SHAP shape {shap_values.shape} "
                f"does not match features {X_explain.shape}."
            )

        model_output_dir = output_dir / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        # Global feature importance.
        importance = pd.DataFrame(
            {
                "feature": X_explain.columns,
                "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
                "mean_shap": shap_values.mean(axis=0),
            }
        ).sort_values("mean_absolute_shap", ascending=False)

        importance.to_csv(
            model_output_dir / "global_feature_importance.csv",
            index=False,
        )

        # Global SHAP bar plot.
        plt.figure()
        shap.summary_plot(
            shap_values,
            X_explain,
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(
            model_output_dir / "shap_summary_bar.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close("all")

        # SHAP beeswarm plot.
        plt.figure()
        shap.summary_plot(
            shap_values,
            X_explain,
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(
            model_output_dir / "shap_beeswarm.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close("all")

        # Local explanation for the first explained claim.
        first_base_value = (
            float(base_value[0])
            if isinstance(base_value, np.ndarray)
            and base_value.ndim > 0
            else float(base_value)
        )

        local_explanation = shap.Explanation(
            values=shap_values[0],
            base_values=first_base_value,
            data=np.asarray(explanation_data)[0],
            feature_names=X_explain.columns.tolist(),
        )

        plt.figure()
        shap.plots.waterfall(
            local_explanation,
            max_display=15,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(
            model_output_dir / "first_claim_waterfall.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close("all")

        # Per-claim positive SHAP contributors.
        root_cause = create_root_cause_report(
            X_explain,
            shap_values,
            model_output_dir / "claim_root_causes.csv",
        )

        root_cause.insert(
            1,
            "source_row_index",
            explained_indices.to_numpy(),
        )
        root_cause.insert(
            2,
            "actual_denial_label",
            explained_labels.to_numpy(),
        )
        root_cause.to_csv(
            model_output_dir / "claim_root_causes.csv",
            index=False,
        )

        results[model_name] = {
            "explained_claims": len(X_explain),
            "feature_count": len(X_explain.columns),
            "top_features": importance.head(10).to_dict(orient="records"),
            "output_directory": str(model_output_dir),
        }

        print(f"Generated SHAP reports for {model_name}.")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate SHAP explanations and denial root-cause reports."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/features"),
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("reports/models"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/explainability"),
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=75,
    )
    args = parser.parse_args()

    results = generate_explanations(
        data_dir=args.data,
        model_dir=args.models,
        output_dir=args.output,
        max_explain_rows=args.max_rows,
    )

    print("\nExplainability completed.")
    for model_name, details in results.items():
        print(f"\n{model_name}")
        for feature in details["top_features"][:5]:
            print(
                f"  {feature['feature']}: "
                f"{feature['mean_absolute_shap']:.5f}"
            )


if __name__ == "__main__":
    main()
