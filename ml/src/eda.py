"""
Exploratory data analysis for the raw transactions dataset.

Prints a summary to stdout, writes ml/reports/eda_summary.md, and saves
figures (matplotlib/seaborn, non-interactive Agg backend so this runs
headless) to ml/reports/figures/.

Run:
    cd ml && python -m src.eda
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_RAW_PATH, FIGURES_DIR, NUMERIC_FEATURES, REPORTS_DIR, TARGET

sns.set_theme(style="whitegrid")


def iqr_outliers(series: pd.Series) -> tuple[int, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return int(mask.sum()), float(mask.mean())


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_RAW_PATH, parse_dates=["timestamp"])
    lines = ["# EDA Summary\n", f"**Shape:** {df.shape[0]:,} rows x {df.shape[1]} columns\n"]

    lines.append("\n## Data types\n")
    lines.append(df.dtypes.astype(str).to_frame("dtype").to_markdown())

    missing = df.isna().sum()
    lines.append("\n\n## Missing values\n")
    lines.append("No missing values.\n" if missing.sum() == 0
                 else missing[missing > 0].to_frame("missing_count").to_markdown())

    dup_count = int(df.duplicated().sum())
    lines.append(f"\n\n## Duplicate rows: {dup_count:,}\n")

    fraud_counts = df[TARGET].value_counts()
    fraud_pct = df[TARGET].mean() * 100
    lines.append("\n## Class distribution\n")
    lines.append(f"Legitimate: {fraud_counts.get(0, 0):,} | Fraudulent: {fraud_counts.get(1, 0):,} "
                  f"| Fraud rate: {fraud_pct:.2f}%\n")

    lines.append("\n## Numeric feature summary\n")
    lines.append(df[NUMERIC_FEATURES].describe().T.to_markdown())

    lines.append("\n\n## Outlier analysis (IQR, 1.5x rule)\n")
    outlier_cols = [c for c in NUMERIC_FEATURES if c != "is_foreign_transaction"]
    for col in outlier_cols:
        count, pct = iqr_outliers(df[col])
        lines.append(f"- `{col}`: {count:,} outliers ({pct:.2%})")

    corr = df[NUMERIC_FEATURES + [TARGET]].corr()
    lines.append("\n\n## Correlation with is_fraud\n")
    lines.append(corr[TARGET].sort_values(ascending=False).to_frame("correlation").to_markdown())

    fraud_by_type = df.groupby("transaction_type")[TARGET].mean().sort_values(ascending=False)
    lines.append("\n\n## Fraud rate by transaction type\n")
    lines.append((fraud_by_type * 100).round(2).to_frame("fraud_rate_pct").to_markdown())

    # --- Figures ---------------------------------------------------------
    plt.figure(figsize=(6, 4.5))
    sns.countplot(x=TARGET, data=df, hue=TARGET, palette=["#4C72B0", "#C44E52"], legend=False)
    plt.title("Class distribution (0 = legitimate, 1 = fraud)")
    plt.xlabel("is_fraud")
    plt.savefig(FIGURES_DIR / "class_distribution.png", bbox_inches="tight", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    sns.histplot(df["amount"], bins=60)
    plt.yscale("log")
    plt.title("Transaction amount distribution (log-scale y-axis)")
    plt.savefig(FIGURES_DIR / "amount_distribution.png", bbox_inches="tight", dpi=120)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    sns.boxplot(x=TARGET, y="amount", data=df, hue=TARGET, palette=["#4C72B0", "#C44E52"], legend=False)
    plt.yscale("log")
    plt.title("Transaction amount: fraud vs legitimate")
    plt.savefig(FIGURES_DIR / "amount_by_class.png", bbox_inches="tight", dpi=120)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    plt.savefig(FIGURES_DIR / "correlation_matrix.png", bbox_inches="tight", dpi=120)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    sns.barplot(x=fraud_by_type.index, y=fraud_by_type.values, hue=fraud_by_type.index,
                palette="rocket", legend=False)
    plt.ylabel("Fraud rate")
    plt.title("Fraud rate by transaction type")
    plt.savefig(FIGURES_DIR / "fraud_rate_by_type.png", bbox_inches="tight", dpi=120)
    plt.close()

    with open(REPORTS_DIR / "eda_summary.md", "w") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print(f"\nFigures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
