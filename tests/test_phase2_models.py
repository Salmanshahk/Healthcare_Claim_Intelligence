import numpy as np
import pandas as pd
import pytest

from hci.models.baseline import (
    choose_threshold,
    evaluate_model,
    load_split,
    train_baselines,
)


def test_load_split_excludes_traceability_column(tmp_path):
    pd.DataFrame(
        {
            "source_row_index": [1, 2, 3, 4],
            "amount": [100, 200, 300, 400],
        }
    ).to_csv(tmp_path / "X_train.csv", index=False)

    pd.DataFrame(
        {
            "source_row_index": [1, 2, 3, 4],
            "denial_label": [0, 1, 0, 1],
        }
    ).to_csv(tmp_path / "y_train.csv", index=False)

    X, y, indices = load_split(tmp_path, "train")

    assert list(X.columns) == ["amount"]
    assert y.tolist() == [0, 1, 0, 1]
    assert indices.tolist() == [1, 2, 3, 4]


def test_load_split_rejects_misaligned_rows(tmp_path):
    pd.DataFrame(
        {
            "source_row_index": [1, 2],
            "amount": [100, 200],
        }
    ).to_csv(tmp_path / "X_train.csv", index=False)

    pd.DataFrame(
        {
            "source_row_index": [2, 1],
            "denial_label": [0, 1],
        }
    ).to_csv(tmp_path / "y_train.csv", index=False)

    with pytest.raises(ValueError, match="row indices do not match"):
        load_split(tmp_path, "train")


def test_threshold_selection_returns_valid_threshold():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.9])

    best, candidates = choose_threshold(y_true, probabilities)

    assert 0 <= best["threshold"] <= 1
    assert best["recall"] == 1.0
    assert best["f2_score"] > 0
    assert len(candidates) > 0


def test_evaluation_reports_required_metrics():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.9])

    metrics = evaluate_model(y_true, probabilities, threshold=0.5)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f2_score",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    ]:
        assert metric in metrics

    assert metrics["recall"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_training_creates_model_artifacts(tmp_path):
    data_dir = tmp_path / "features"
    output_dir = tmp_path / "models"
    data_dir.mkdir()

    rng = np.random.default_rng(42)

    for split, count in [
        ("train", 100),
        ("validation", 30),
        ("test", 30),
    ]:
        labels = np.array([0, 1] * (count // 2))
        amount = labels * 500 + rng.normal(100, 10, count)

        X = pd.DataFrame(
            {
                "source_row_index": np.arange(count),
                "amount": amount,
                "other_feature": rng.normal(size=count),
            }
        )
        y = pd.DataFrame(
            {
                "source_row_index": np.arange(count),
                "denial_label": labels,
            }
        )

        X.to_csv(data_dir / f"X_{split}.csv", index=False)
        y.to_csv(data_dir / f"y_{split}.csv", index=False)

    results = train_baselines(data_dir, output_dir)

    assert "logistic_regression" in results["models"]
    assert "random_forest" in results["models"]

    assert (output_dir / "logistic_regression.joblib").exists()
    assert (output_dir / "random_forest.joblib").exists()
    assert (output_dir / "model_comparison.csv").exists()
    assert (output_dir / "baseline_results.json").exists()
