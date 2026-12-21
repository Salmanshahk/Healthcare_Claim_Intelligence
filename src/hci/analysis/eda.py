from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def load_claims(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Claims dataset is empty.")

    required = {"claim_id", "billed_amount", "service_date"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["service_date"] = pd.to_datetime(
        df["service_date"], errors="coerce"
    )

    return df


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def generate_eda(input_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_claims(input_path)

    summary = {
        "total_claims": int(len(df)),
        "total_billed_amount": float(df["billed_amount"].sum()),
        "average_billed_amount": float(df["billed_amount"].mean()),
        "median_billed_amount": float(df["billed_amount"].median()),
    }

    # 1. Billed amount distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(df["billed_amount"].dropna(), bins=30, kde=True)
    plt.title("Distribution of Billed Claim Amounts")
    plt.xlabel("Billed amount")
    plt.ylabel("Number of claims")
    save_plot(output_dir / "billed_amount_distribution.png")

    # 2. Billed amount boxplot
    plt.figure(figsize=(9, 4))
    sns.boxplot(x=df["billed_amount"])
    plt.title("Billed Claim Amount Outlier Analysis")
    plt.xlabel("Billed amount")
    save_plot(output_dir / "billed_amount_boxplot.png")

    # 3. Denial distribution
    if "denial_label" in df.columns:
        counts = df["denial_label"].value_counts(dropna=False).sort_index()

        plt.figure(figsize=(7, 5))
        sns.barplot(x=counts.index.astype(str), y=counts.values)
        plt.title("Synthetic Denial Label Distribution")
        plt.xlabel("Denial label")
        plt.ylabel("Number of claims")
        save_plot(output_dir / "denial_distribution.png")

        summary["denial_distribution"] = {
            str(k): int(v) for k, v in counts.items()
        }

    # 4. Payer distribution
    if "payer" in df.columns:
        payer_counts = df["payer"].value_counts()

        plt.figure(figsize=(8, 5))
        sns.barplot(
            x=payer_counts.index,
            y=payer_counts.values,
        )
        plt.title("Claims by Payer")
        plt.xlabel("Payer")
        plt.ylabel("Number of claims")
        plt.xticks(rotation=20)
        save_plot(output_dir / "claims_by_payer.png")

    # 5. Denial rate by payer
    if {"payer", "denial_label"}.issubset(df.columns):
        valid = df.dropna(subset=["payer", "denial_label"])

        payer_rates = (
            valid.groupby("payer")["denial_label"]
            .agg(["mean", "count"])
            .reset_index()
        )

        payer_rates["denial_rate_percent"] = (
            payer_rates["mean"] * 100
        ).round(2)

        payer_rates.to_csv(
            output_dir / "denial_rate_by_payer.csv", index=False
        )

        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=payer_rates,
            x="payer",
            y="denial_rate_percent",
        )
        plt.title("Synthetic Denial Rate by Payer")
        plt.xlabel("Payer")
        plt.ylabel("Synthetic denial rate (%)")
        save_plot(output_dir / "denial_rate_by_payer.png")

    # 6. Procedure code distribution
    if "procedure_code" in df.columns:
        procedure_counts = (
            df["procedure_code"].fillna("Unknown").value_counts().head(10)
        )

        plt.figure(figsize=(9, 5))
        sns.barplot(
            x=procedure_counts.values,
            y=procedure_counts.index,
        )
        plt.title("Top Procedure Codes by Claim Volume")
        plt.xlabel("Number of claims")
        plt.ylabel("Procedure code")
        save_plot(output_dir / "procedure_code_distribution.png")

    # 7. Monthly claims trend
    monthly = (
        df.dropna(subset=["service_date"])
        .set_index("service_date")
        .resample("ME")
        .size()
    )

    monthly.rename("claim_count").to_csv(
        output_dir / "monthly_claim_volume.csv"
    )

    plt.figure(figsize=(10, 5))
    plt.plot(monthly.index, monthly.values, marker="o")
    plt.title("Monthly Claim Volume")
    plt.xlabel("Service month")
    plt.ylabel("Number of claims")
    plt.xticks(rotation=30)
    save_plot(output_dir / "monthly_claim_volume.png")

    # 8. Correlation heatmap
    numeric = df.select_dtypes(include="number")

    if len(numeric.columns) >= 2:
        plt.figure(figsize=(9, 7))
        sns.heatmap(
            numeric.corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            square=True,
        )
        plt.title("Numerical Feature Correlation")
        save_plot(output_dir / "correlation_heatmap.png")

    # 9. Numeric descriptive statistics
    df.describe(include="all").transpose().to_csv(
        output_dir / "descriptive_statistics.csv"
    )

    summary["data_source"] = (
        df["data_source"].value_counts(dropna=False).to_dict()
        if "data_source" in df.columns else {}
    )

    summary["label_source"] = (
        df["label_source"].value_counts(dropna=False).to_dict()
        if "label_source" in df.columns else {}
    )

    summary["interpretation"] = (
        "All denial patterns are based on synthetic rule-derived labels. "
        "They are not real payer denial statistics."
    )

    with (output_dir / "eda_summary.json").open("w") as file:
        json.dump(summary, file, indent=2, default=str)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Generate healthcare claims EDA reports."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/synthetic/claims_synthetic.csv"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/figures"),
    )

    args = parser.parse_args()

    summary = generate_eda(args.input, args.output)

    print("\nEDA completed successfully.")
    print(json.dumps(summary, indent=2))
    print("\nReports saved to:", args.output)


if __name__ == "__main__":
    main()
