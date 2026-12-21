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


def load_model_and_test_data(
    model_path: Path,
    data_dir: Path,
):
    model = joblib.load(model_path)

    X = pd.read_csv(data_dir / "X_test.csv")
    y = pd.read_csv(data_dir / "y_test.csv")

    X = X.drop(columns=["source_row_index"])

    if len(X) != len(y):
        raise ValueError("Test features and labels are misaligned.")

    return model, X, y


def explain_logistic_regression(
    model,
    feature_names: list[str],
    output_dir: Path,
):
    """Export standardized logistic regression coefficients."""
    classifier = model.named_steps["classifier"]

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": classifier.coef_[0],
        }
    )

    importance["absolute_coefficient"] = (
        importance["coefficient"].abs()
    )

    importance = importance.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    importance.to_csv(
        output_dir / "logistic_regression_coefficients.csv",
        index=False,
    )

    plot_data = importance.head(15).sort_values("coefficient")

    plt.figure(figsize=(10, 7))
    plt.barh(
        plot_data["feature"],
        plot_data["coefficient"],
    )
    plt.axvline(0, linestyle="--")
    plt.title("Logistic Regression Coefficients")
    plt.xlabel("Standardized coefficient")
    plt.tight_layout()
    plt.savefig(
        output_dir / "logistic_regression_coefficients.png",
        dpi=150,
    )
    plt.close()

    return importance


def explain_random_forest(
    model,
    feature_names: list[str],
    output_dir: Path,
):
    """Export Random Forest impurity-based feature importance."""
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importance.to_csv(
        output_dir / "random_forest_feature_importance.csv",
        index=False,
    )

    plot_data = importance.head(15).sort_values("importance")

    plt.figure(figsize=(10, 7))
    plt.barh(
        plot_data["feature"],
        plot_data["importance"],
    )
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Impurity-based importance")
    plt.tight_layout()
    plt.savefig(
        output_dir / "random_forest_feature_importance.png",
        dpi=150,
    )
    plt.close()

    return importance


def explain_with_shap(
    model,
    X: pd.DataFrame,
    output_dir: Path,
):
    """Calculate SHAP explanations for the Random Forest model."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Handle SHAP versions that return a list or a 3D array.
    if isinstance(shap_values, list):
        values = shap_values[1]
    elif shap_values.ndim == 3:
        values = shap_values[:, :, 1]
    else:
        values = shap_values

    mean_absolute = np.abs(values).mean(axis=0)

    importance = pd.DataFrame(
        {
            "feature": X.columns,
            "mean_absolute_shap": mean_absolute,
        }
    ).sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    importance.to_csv(
        output_dir / "shap_global_importance.csv",
        index=False,
    )

    plt.figure()
    shap.summary_plot(
        values,
        X,
        show=False,
        max_display=15,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_summary.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # Explain one example claim.
    explanation = pd.DataFrame(
        {
            "feature": X.columns,
            "feature_value": X.iloc[0].values,
            "shap_value": values[0],
        }
    )

    explanation["absolute_shap"] = (
        explanation["shap_value"].abs()
    )

    explanation = explanation.sort_values(
        "absolute_shap",
        ascending=False,
    )

    explanation.to_csv(
        output_dir / "sample_claim_explanation.csv",
        index=False,
    )

    return importance, explanation


def run_explainability(
    model_dir: Path,
    data_dir: Path,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_data = pd.read_csv(data_dir / "X_test.csv")
    feature_names = [
        column
        for column in feature_data.columns
        if column != "source_row_index"
    ]

    lr_model = joblib.load(
        model_dir / "logistic_regression.joblib"
    )

    rf_model, X_test, _ = load_model_and_test_data(
        model_dir / "random_forest.joblib",
        data_dir,
    )

    lr_importance = explain_logistic_regression(
        lr_model,
        feature_names,
        output_dir,
    )

    rf_importance = explain_random_forest(
        rf_model,
        feature_names,
        output_dir,
    )

    shap_importance, sample_explanation = explain_with_shap(
        rf_model,
        X_test,
        output_dir,
    )

    print("\nTop Logistic Regression features:")
    print(lr_importance.head(10).to_string(index=False))

    print("\nTop Random Forest features:")
    print(rf_importance.head(10).to_string(index=False))

    print("\nTop SHAP features:")
    print(shap_importance.head(10).to_string(index=False))

    print("\nSample claim explanation:")
    print(sample_explanation.head(10).to_string(index=False))

    print("\nExplainability artifacts saved to:", output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Generate model explainability reports."
    )

    parser.add_argument(
        "--models",
        type=Path,
        default=Path("reports/models"),
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/features"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/explainability"),
    )

    args = parser.parse_args()

    run_explainability(
        args.models,
        args.data,
        args.output,
    )


if __name__ == "__main__":
    main()
