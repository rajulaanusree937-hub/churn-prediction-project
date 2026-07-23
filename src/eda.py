"""
eda.py

Exploratory Data Analysis for the ChurnGuard dataset.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_cleaning import load_and_clean_data

# -------------------------------------------------------------------
# Project Paths
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "churnguard_data.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

sns.set_theme(style="whitegrid")


def check_class_balance(df: pd.DataFrame):

    counts = df["Churn"].value_counts()
    rates = df["Churn"].value_counts(normalize=True) * 100

    print("\nClass Balance\n")

    for label in counts.index:
        print(f"{label}: {counts[label]} ({rates[label]:.2f}%)")

    ratio = counts.max() / counts.min()

    if ratio >= 1.5:
        print("\nDataset is imbalanced.")


def plot_churn_by_contract(df):

    rate = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(6, 4))

    sns.barplot(
        x=rate.index,
        y=rate.values,
        hue=rate.index,
        palette="Reds_r",
        legend=False,
    )

    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (%)")
    plt.title("Churn by Contract")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "churn_by_contract.png",
        dpi=150,
    )

    plt.close()


def plot_tenure_distribution(df):

    plt.figure(figsize=(6, 4))

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30,
        multiple="stack",
        palette="Set2",
    )

    plt.title("Tenure Distribution")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "tenure_distribution.png",
        dpi=150,
    )

    plt.close()


def plot_monthly_charges(df):

    plt.figure(figsize=(6, 4))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        hue="Churn",
        palette="Set2",
        legend=False,
    )

    plt.title("Monthly Charges vs Churn")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "monthly_charges_by_churn.png",
        dpi=150,
    )

    plt.close()


def plot_correlation(df):

    numeric_df = df.copy()

    numeric_df["Churn"] = (
        numeric_df["Churn"] == "Yes"
    ).astype(int)

    cols = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        numeric_df[cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "correlation_heatmap.png",
        dpi=150,
    )

    plt.close()


def main():

    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("Loading dataset...")

    df = load_and_clean_data(DATA_PATH)

    print(f"Dataset Shape : {df.shape}")

    check_class_balance(df)

    print("\nGenerating charts...")

    plot_churn_by_contract(df)
    plot_tenure_distribution(df)
    plot_monthly_charges(df)
    plot_correlation(df)

    print("\nEDA completed successfully.")

    print(f"\nCharts saved in:\n{FIGURES_DIR}")


if __name__ == "__main__":
    main()