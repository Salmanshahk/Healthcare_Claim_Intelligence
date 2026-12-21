from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "claim_id",
    "patient_id",
    "service_date",
    "provider_id",
    "payer",
    "billed_amount",
}


def profile_claims(input_path: Path, output_dir: Path) -> dict:
    """Generate reproducible data-quality and profiling reports."""

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Input claims dataset is empty.")

    missing_required = sorted(REQUIRED_COLUMNS - set(df.columns))

    missing = df.isna().sum()
    missing_report = pd.DataFrame({
        "column": missing.index,
        "missing_count": missing.values,
        "missing_percentage": (
            missing.values / len(df) * 100
        ).round(2),
    })

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_summary = df[numeric_columns].describe().round(2)
    categorical_summary = {
        column: df[column].value_counts(dropna=False).head(10).to_dict()
        for column in categorical_columns
    }

    duplicate_claim_ids = (
        int(df["claim_id"].duplicated().sum())
        if "claim_id" in df.columns else None
    )

    duplicate_rows = int(df.duplicated().sum())

    date_summary = {}
    if "service_date" in df.columns:
        dates = pd.to_datetime(df["service_date"], errors="coerce")
        date_summary = {
            "valid_dates": int(dates.notna().sum()),
            "invalid_dates": int(dates.isna().sum()),
            "earliest_service_date": (
                str(dates.min().date()) if dates.notna().any() else None
            ),
            "latest_service_date": (
                str(dates.max().date()) if dates.notna().any() else None
            ),
        }

    label_summary = {}
    if "denial_label" in df.columns:
        label_summary["distribution"] = (
            df["denial_label"].value_counts(dropna=False).to_dict()
        )

    if "label_source" in df.columns:
        label_summary["provenance"] = (
            df["label_source"].value_counts(dropna=False).to_dict()
        )

    report = {
        "dataset": str(input_path),
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": df.columns.tolist(),
        "missing_required_columns": missing_required,
        "duplicate_rows": duplicate_rows,
        "duplicate_claim_ids": duplicate_claim_ids,
        "missing_values": missing_report.to_dict(orient="records"),
        "numeric_summary": numeric_summary.to_dict(),
        "categorical_summary": categorical_summary,
        "date_summary": date_summary,
        "label_summary": label_summary,
    }

    # Save machine-readable reports.
    with (output_dir / "claims_profile.json").open("w") as file:
        json.dump(report, file, indent=2, default=str)

    missing_report.to_csv(
        output_dir / "missing_values.csv", index=False
    )

    numeric_summary.to_csv(
        output_dir / "numeric_summary.csv"
    )

    if duplicate_claim_ids:
        df[df["claim_id"].duplicated(keep=False)].to_csv(
            output_dir / "duplicate_claims.csv", index=False
        )

    # Save a human-readable Markdown report.
    lines = [
        "# Healthcare Claims Data Profiling Report",
        "",
        f"- **Dataset:** `{input_path}`",
        f"- **Total rows:** {len(df)}",
        f"- **Total columns:** {len(df.columns)}",
        f"- **Duplicate rows:** {duplicate_rows}",
        f"- **Duplicate claim IDs:** {duplicate_claim_ids}",
        f"- **Missing required columns:** {missing_required}",
        "",
        "## Missing values",
        "",
        missing_report.to_markdown(index=False),
        "",
        "## Numeric summary",
        "",
        numeric_summary.to_markdown(),
        "",
        "## Date summary",
        "",
        f"```json\n{json.dumps(date_summary, indent=2)}\n```",
        "",
        "## Denial label summary",
        "",
        f"```json\n{json.dumps(label_summary, indent=2, default=str)}\n```",
        "",
        "## Data quality observations",
        "",
    ]

    if missing_required:
        lines.append("- Required columns are missing.")
    else:
        lines.append("- All required columns are present.")

    if missing_report["missing_count"].sum() == 0:
        lines.append("- No missing values were detected.")
    else:
        lines.append("- Missing values were detected; review missing_values.csv.")

    if duplicate_claim_ids:
        lines.append("- Duplicate claim IDs require investigation.")
    else:
        lines.append("- No duplicate claim IDs were detected.")

    lines.extend([
        "",
        "> This report describes the supplied data. It does not establish "
        "clinical validity or real-world payer denial performance.",
    ])

    (output_dir / "claims_profile.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Profile a healthcare claims CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/synthetic/claims_synthetic.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/data_quality"),
    )

    args = parser.parse_args()

    report = profile_claims(args.input, args.output)

    print("Claims profiling completed.")
    print("Rows:", report["row_count"])
    print("Columns:", report["column_count"])
    print("Duplicate claim IDs:", report["duplicate_claim_ids"])
    print("Reports saved to:", args.output)


if __name__ == "__main__":
    main()
