
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"


def main():

    # Load results from all three algorithms
    lr = pd.read_csv(
        METRIC_DIR / "logistic_regression_comparison.csv"
    )

    svm = pd.read_csv(
        METRIC_DIR / "svm_comparison.csv"
    )

    rf = pd.read_csv(
        METRIC_DIR / "random_forest_comparison.csv"
    )

    # Combine all experiments
    results = pd.concat(
        [lr, svm, rf],
        ignore_index=True
    )

    # Save unified comparison
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        METRIC_DIR / "all_models_comparison.csv",
        index=False
    )

    print("\nCOMPLETE ML EXPERIMENT COMPARISON")
    print("=" * 75)

    print(
        results[
            [
                "model",
                "accuracy",
                "macro_f1",
                "balanced_accuracy"
            ]
        ].sort_values(
            "macro_f1",
            ascending=False
        ).to_string(index=False)
    )

    # Find best experiment
    best = results.loc[
        results["macro_f1"].idxmax()
    ]

    print("\nBEST OVERALL EXPERIMENT")
    print("-" * 45)

    print("Model:", best["model"])
    print("Accuracy:", round(best["accuracy"], 4))
    print("Macro F1:", round(best["macro_f1"], 4))
    print(
        "Balanced accuracy:",
        round(best["balanced_accuracy"], 4)
    )

    # Best configuration per algorithm
    results["algorithm"] = results["model"].str.split("_").str[0]

    best_per_algorithm = (
        results.sort_values("macro_f1", ascending=False)
        .groupby("algorithm")
        .first()
        .reset_index()
    )

    print("\nBEST CONFIGURATION PER ALGORITHM")
    print("-" * 45)

    print(
        best_per_algorithm[
            [
                "algorithm",
                "model",
                "accuracy",
                "macro_f1",
                "balanced_accuracy"
            ]
        ].to_string(index=False)
    )

    # Plot all experiments
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))

    plt.bar(
        results["model"],
        results["macro_f1"] * 100
    )

    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Macro F1 (%)")
    plt.xlabel("Experiments")
    plt.title("Comparison of All Classical ML Experiments")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "all_models_macro_f1.png",
        dpi=300
    )

    plt.close()

    # Plot best model per algorithm
    plt.figure(figsize=(8, 5))

    plt.bar(
        best_per_algorithm["algorithm"],
        best_per_algorithm["macro_f1"] * 100
    )

    plt.ylabel("Macro F1 (%)")
    plt.xlabel("ML Algorithm")
    plt.title("Best Performance of Each ML Algorithm")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "best_model_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nSaved:")
    print("results/metrics/all_models_comparison.csv")
    print("results/figures/all_models_macro_f1.png")
    print("results/figures/best_model_comparison.png")


if __name__ == "__main__":
    main()
