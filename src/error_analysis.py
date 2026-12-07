"""Analyze prediction errors on the official NASA test set."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    # Load predictions created by evaluate_test.py
    file_path = Path("reports/test_predictions.csv")

    if not file_path.exists():
        raise FileNotFoundError(
            "Run python -m src.evaluate_test first."
        )

    df = pd.read_csv(file_path)

    # Calculate signed prediction error
    df["error"] = df["predicted_RUL"] - df["actual_RUL"]

    # Sort engines by largest absolute error
    worst_engines = df.sort_values(
        "absolute_error", ascending=False
    )

    print("\n===== TOP 10 ENGINES WITH LARGEST ERRORS =====")
    print(
        worst_engines[
            ["engine_id", "actual_RUL",
             "predicted_RUL", "absolute_error"]
        ].head(10).to_string(index=False)
    )

    # Analyze prediction direction
    overestimates = (df["error"] > 0).sum()
    underestimates = (df["error"] < 0).sum()
    exact_predictions = (df["error"] == 0).sum()

    print("\n===== ERROR SUMMARY =====")
    print(f"Overestimations: {overestimates}")
    print(f"Underestimations: {underestimates}")
    print(f"Exact predictions: {exact_predictions}")
    print(f"Mean absolute error: {df['absolute_error'].mean():.4f}")
    print(f"Mean signed error: {df['error'].mean():.4f}")

    # Create output folder
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Distribution of signed errors
    plt.figure(figsize=(9, 5))
    plt.hist(df["error"], bins=20, edgecolor="black")
    plt.axvline(0, linestyle="--")
    plt.title("Distribution of Prediction Errors")
    plt.xlabel("Predicted RUL - Actual RUL")
    plt.ylabel("Number of Engines")
    plt.tight_layout()
    plt.savefig(output_dir / "error_distribution.png")
    plt.close()

    # Plot 2: Top 10 largest errors
    top_10 = worst_engines.head(10).sort_values("absolute_error")

    plt.figure(figsize=(9, 5))
    plt.barh(
        top_10["engine_id"].astype(str),
        top_10["absolute_error"],
    )
    plt.title("Top 10 Engines by Absolute Prediction Error")
    plt.xlabel("Absolute Error")
    plt.ylabel("Engine ID")
    plt.tight_layout()
    plt.savefig(output_dir / "top_10_errors.png")
    plt.close()

    print("\nGraphs saved in reports/figures/")


if __name__ == "__main__":
    main()