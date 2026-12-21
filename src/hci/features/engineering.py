from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE_OF_REMAINDER = 0.1764705882

REQUIRED_COLUMNS = {
    "claim_id",
    "service_date",
    "payer",
    "procedure_code",
    "diagnosis_code",
    "billed_amount",
    "denial_label",
}

# These fields are generated before adjudication in this synthetic dataset.
OPTIONAL_OPERATIONAL_FLAGS = [
    "prior_auth_required",
    "prior_auth_present",
    "coding_mismatch_flag",
    "duplicate_flag",
]

# Explicitly excluded: identifiers, target provenance and post-adjudication fields.
EXCLUDED_COLUMNS = [
    "claim_id",
    "patient_id",
    "provider_id",
    "allowed_amount",
    "paid_amount",
    "claim_status",
    "label_source",
    "data_source",
]


def load_claims(input_path: Path) -> pd.DataFrame:
    """Load and validate the input claims dataset."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Input dataset is empty.")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    if df["service_date"].isna().any():
        raise ValueError("service_date contains missing or invalid dates.")

    df["billed_amount"] = pd.to_numeric(
        df["billed_amount"], errors="coerce"
    )
    if df["billed_amount"].isna().any():
        raise ValueError("billed_amount contains missing or invalid values.")
    if (df["billed_amount"] < 0).any():
        raise ValueError("billed_amount cannot be negative.")

    df["denial_label"] = pd.to_numeric(
        df["denial_label"], errors="coerce"
    )
    if df["denial_label"].isna().any():
        raise ValueError("denial_label contains missing or invalid values.")

    labels = set(df["denial_label"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"denial_label must be binary (0/1); found {labels}")

    df["denial_label"] = df["denial_label"].astype(int)

    if df["claim_id"].duplicated().any():
        raise ValueError("Duplicate claim_id values found. Resolve duplicates first.")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create only features intended to be available before adjudication."""
    features = pd.DataFrame(index=df.index)

    # Financial feature
    features["billed_amount"] = df["billed_amount"].astype(float)
    features["billed_amount_log1p"] = np.log1p(features["billed_amount"])

    # Service-date features
    features["service_year"] = df["service_date"].dt.year
    features["service_month"] = df["service_date"].dt.month
    features["service_quarter"] = df["service_date"].dt.quarter
    features["service_dayofweek"] = df["service_date"].dt.dayofweek
    features["service_is_weekend"] = (
        df["service_date"].dt.dayofweek >= 5
    ).astype(int)

    # Categorical features. Convert codes to strings to preserve code formatting.
    for column in ["payer", "procedure_code", "diagnosis_code"]:
        features[column] = df[column].fillna("UNKNOWN").astype(str)

    # Include operational flags only when present in the source.
    for column in OPTIONAL_OPERATIONAL_FLAGS:
        if column not in df.columns:
            continue

        values = pd.to_numeric(df[column], errors="coerce")
        observed = set(values.dropna().unique())

        if not observed.issubset({0, 1}):
            raise ValueError(f"{column} must contain only binary values (0/1).")

        features[column] = values

    return features


def build_preprocessor(
    categorical_columns: list[str],
    numeric_columns: list[str],
) -> ColumnTransformer:
    """Build preprocessing steps that will be fitted on training data only."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def generate_feature_dataset(
    input_path: Path,
    output_dir: Path,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Engineer features, split data, fit preprocessing on train, and save outputs."""
    df = load_claims(input_path)
    X = engineer_features(df)
    y = df["denial_label"]

    class_counts = y.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 3:
        raise ValueError(
            "At least three examples of each denial class are required "
            "for stratified train/validation/test splitting."
        )

    # First isolate the test set.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=y,
    )

    # Split the remaining data to obtain approximately 70/15/15 overall.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE_OF_REMAINDER,
        random_state=random_state,
        stratify=y_train_val,
    )

    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    preprocessor = build_preprocessor(
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
    )

    # Critical: fit only on training data. Validation/test are transform-only.
    X_train_array = preprocessor.fit_transform(X_train)
    X_val_array = preprocessor.transform(X_val)
    X_test_array = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save transformed feature matrices with their original row indices.
    for name, matrix, labels, original_index in [
        ("train", X_train_array, y_train, X_train.index),
        ("validation", X_val_array, y_val, X_val.index),
        ("test", X_test_array, y_test, X_test.index),
    ]:
        feature_df = pd.DataFrame(
            matrix,
            columns=feature_names,
            index=original_index,
        )
        feature_df.insert(0, "source_row_index", original_index)
        feature_df.to_csv(output_dir / f"X_{name}.csv", index=False)

        label_df = pd.DataFrame(
            {
                "source_row_index": original_index,
                "denial_label": labels.to_numpy(),
            }
        )
        label_df.to_csv(output_dir / f"y_{name}.csv", index=False)

    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

    metadata = {
        "input_path": str(input_path),
        "random_state": random_state,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "class_distribution": {
            str(int(label)): int(count)
            for label, count in y.value_counts().sort_index().items()
        },
        "split_class_distribution": {
            split_name: {
                str(int(label)): int(count)
                for label, count in labels.value_counts().sort_index().items()
            }
            for split_name, labels in [
                ("train", y_train),
                ("validation", y_val),
                ("test", y_test),
            ]
        },
        "input_features": X.columns.tolist(),
        "categorical_features": categorical_columns,
        "numeric_features": numeric_columns,
        "transformed_feature_count": len(feature_names),
        "transformed_feature_names": feature_names,
        "excluded_columns": EXCLUDED_COLUMNS,
        "target": "denial_label",
        "target_provenance": (
            df["label_source"].value_counts(dropna=False).to_dict()
            if "label_source" in df.columns
            else {"unknown": len(df)}
        ),
        "warning": (
            "Synthetic rule-generated labels are suitable for pipeline testing, "
            "not claims about real-world payer denial performance."
        ),
    }

    with (output_dir / "feature_metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2, default=str)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe ML features and dataset splits."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/synthetic/claims_synthetic.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/features"),
    )
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    metadata = generate_feature_dataset(
        input_path=args.input,
        output_dir=args.output,
        random_state=args.random_state,
    )

    print("Feature engineering completed.")
    print("Split sizes:", metadata["split_sizes"])
    print("Transformed features:", metadata["transformed_feature_count"])
    print("Output directory:", args.output)


if __name__ == "__main__":
    main()
