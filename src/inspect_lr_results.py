
import pandas as pd
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "results" / "metrics"
SPLIT_PATH = ROOT / "results" / "splits" / "subject_split.json"


def main():

    # 1. Display experiment comparison
    results_path = (
        METRIC_DIR / "logistic_regression_comparison.csv"
    )

    results = pd.read_csv(results_path)

    print("\nLOGISTIC REGRESSION COMPARISON")
    print("=" * 65)

    print(
        results.sort_values(
            "macro_f1", ascending=False
        ).to_string(index=False)
    )

    # 2. Inspect best model
    best_model = results.loc[
        results["macro_f1"].idxmax(), "model"
    ]

    print("\nBest model:", best_model)

    cm_path = (
        METRIC_DIR
        / f"{best_model}_confusion_matrix.csv"
    )

    cm = pd.read_csv(cm_path, index_col=0)

    print("\nBEST MODEL CONFUSION MATRIX")
    print("=" * 45)
    print(cm)

    # 3. Inspect participant split
    with open(SPLIT_PATH, "r") as file:
        split = json.load(file)

    print("\nPARTICIPANT SPLIT")
    print("=" * 45)

    print(
        "Training participants:",
        len(split["training_subjects"])
    )

    print(
        "Testing participants:",
        len(split["testing_subjects"])
    )

    print("Training IDs:", split["training_subjects"])
    print("Testing IDs:", split["testing_subjects"])

    print("\nDiagnostic inspection completed.")


if __name__ == "__main__":
    main()
