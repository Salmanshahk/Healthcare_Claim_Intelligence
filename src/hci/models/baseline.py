from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_split(data_dir: Path, split: str):
    """Load a feature split and its labels, excluding traceability columns."""
    X_path = data_dir / f"X_{split}.csv"
    y_path = data_dir / f"y_{split}.csv"

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Missing {split} feature or label file.")

    X_df = pd.read_csv(X_path)
    y_df = pd.read_csv(y_path)

    if "source_row_index" not in X_df or "source_row_index" not in y_df:
        raise ValueError(f"{split} data must contain source_row_index.")

    if not X_df["source_row_index"].equals(y_df["source_row_index"]):
        raise ValueError(f"{split} feature and label row indices do not match.")

    if "denial_label" not in y_df:
        raise ValueError(f"{split} labels must contain denial_label.")

    # The source row index is for auditability only, never a model feature.
    X = X_df.drop(columns=["source_row_index"])
    y = y_df["denial_label"].astype(int)

    if X.empty or len(X) != len(y):
        raise ValueError(f"Invalid {split} feature/label dimensions.")

    if X.isna().any().any():
        raise ValueError(f"{split} features contain missing values.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{split} target is not binary.")

    return X, y, y_df["source_row_index"]


def choose_threshold(y_true, probabilities, beta: float = 2.0):
    """Choose the validation threshold that maximizes F-beta."""
    thresholds = np.unique(
        np.concatenate(
            [
                np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]),
                probabilities,
            ]
        )
    )

    candidates = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f2 = fbeta_score(
            y_true, predictions, beta=beta, zero_division=0
        )

        candidates.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f2_score": float(f2),
            }
        )

    # Prefer higher precision if multiple thresholds have equal F2.
    best = max(
        candidates,
        key=lambda row: (row["f2_score"], row["precision"]),
    )

    return best, candidates


def evaluate_model(y_true, probabilities, threshold: float):
    """Evaluate a classifier at a selected decision threshold."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "f2_score": float(
            fbeta_score(y_true, predictions, beta=2, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
    }


def get_models():
    """Return reproducible baseline classifiers."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


def train_baselines(data_dir: Path, output_dir: Path) -> dict:
    """Train baseline models, tune thresholds on validation, and evaluate test."""
    X_train, y_train, _ = load_split(data_dir, "train")
    X_val, y_val, _ = load_split(data_dir, "validation")
    X_test, y_test, test_indices = load_split(data_dir, "test")

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Training and validation feature columns differ.")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and test feature columns differ.")

    if y_train.nunique() != 2 or y_val.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Each split must contain both target classes.")

    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset": {
            "train_rows": len(X_train),
            "validation_rows": len(X_val),
            "test_rows": len(X_test),
            "feature_count": X_train.shape[1],
            "target": "denial_label",
            "traceability_column_excluded": "source_row_index",
        },
        "models": {},
        "warning": (
            "All labels originate from synthetic rules. Metrics measure "
            "performance on this synthetic dataset, not real-world payer behavior."
        ),
    }

    comparison_rows = []

    for model_name, model in get_models().items():
        print(f"Training {model_name}...")

        model.fit(X_train, y_train)

        val_probabilities = model.predict_proba(X_val)[:, 1]
        best_threshold, threshold_candidates = choose_threshold(
            y_val.to_numpy(),
            val_probabilities,
        )

        test_probabilities = model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_model(
            y_test.to_numpy(),
            test_probabilities,
            best_threshold["threshold"],
        )

        joblib.dump(model, output_dir / f"{model_name}.joblib")

        pd.DataFrame(threshold_candidates).to_csv(
            output_dir / f"{model_name}_thresholds.csv",
            index=False,
        )

        predictions = pd.DataFrame(
            {
                "source_row_index": test_indices.to_numpy(),
                "actual_denial_label": y_test.to_numpy(),
                "predicted_probability": test_probabilities,
                "predicted_denial": (
                    test_probabilities >= best_threshold["threshold"]
                ).astype(int),
            }
        )
        predictions.to_csv(
            output_dir / f"{model_name}_test_predictions.csv",
            index=False,
        )

        results["models"][model_name] = {
            "validation_threshold": best_threshold,
            "test_metrics": test_metrics,
        }

        comparison_rows.append(
            {
                "model": model_name,
                **test_metrics,
            }
        )

        print(
            f"{model_name}: "
            f"precision={test_metrics['precision']:.3f}, "
            f"recall={test_metrics['recall']:.3f}, "
            f"F2={test_metrics['f2_score']:.3f}, "
            f"PR-AUC={test_metrics['pr_auc']:.3f}"
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)

    with (output_dir / "baseline_results.json").open("w") as file:
        json.dump(results, file, indent=2)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate baseline claim-denial models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/features"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/models"),
    )
    args = parser.parse_args()

    results = train_baselines(args.data, args.output)

    print("\nBaseline training completed.")
    print("Results:", args.output / "baseline_results.json")
    print("Comparison:", args.output / "model_comparison.csv")


if __name__ == "__main__":
    main()
