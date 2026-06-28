"""
Exploratory Data Analysis (EDA) Module

Generates:
1. Lithology Distribution
2. Missing Values
3. Correlation Heatmap

All figures are saved inside:

reports/
    figures/
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# ------------------------------
# Create output directory
# ------------------------------
FIGURE_DIR = "reports/figures"
os.makedirs(FIGURE_DIR, exist_ok=True)


# ------------------------------
# Lithology Distribution
# ------------------------------
def plot_lithology_distribution(df):

    plt.figure(figsize=(10,6))

    df["FORCE_2020_LITHOFACIES_LITHOLOGY"]\
        .value_counts()\
        .sort_index()\
        .plot(kind="bar")

    plt.title("Lithology Distribution")
    plt.xlabel("Lithology Code")
    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(f"{FIGURE_DIR}/1_lithology_distribution.png")
    plt.close()


# ------------------------------
# Missing Values
# ------------------------------
def plot_missing_values(df):

    plt.figure(figsize=(14,6))

    missing = df.isnull().sum().sort_values(ascending=False)

    sns.barplot(
        x=missing.index,
        y=missing.values
    )

    plt.xticks(rotation=90)

    plt.ylabel("Missing Values")

    plt.title("Missing Values per Feature")

    plt.tight_layout()

    plt.savefig(f"{FIGURE_DIR}/2_missing_values.png")

    plt.close()


# ------------------------------
# Correlation Matrix
# ------------------------------
def plot_correlation(df):

    logs = [
        "GR",
        "SGR",
        "RHOB",
        "NPHI",
        "RDEP",
        "RMED",
        "RSHA",
        "PEF",
        "DTC",
        "DTS",
        "SP",
        "DRHO",
    ]

    logs = [c for c in logs if c in df.columns]

    plt.figure(figsize=(12,10))

    sns.heatmap(
        df[logs].corr(),
        cmap="coolwarm",
        annot=True,
        fmt=".2f"
    )

    plt.title("Correlation Matrix")

    plt.tight_layout()

    plt.savefig(f"{FIGURE_DIR}/3_correlation_heatmap.png")

    plt.close()


# ------------------------------
# Run everything
# ------------------------------
def generate_eda(df):

    print("="*60)
    print("Generating EDA...")
    print("="*60)

    plot_lithology_distribution(df)

    plot_missing_values(df)

    plot_correlation(df)

    print("EDA Completed.")
    print(f"Figures saved in {FIGURE_DIR}")