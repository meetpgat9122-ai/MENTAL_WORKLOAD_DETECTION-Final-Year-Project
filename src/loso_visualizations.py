
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import confusion_matrix


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

CLASS_NAMES = ["NW", "LW", "MW", "HW"]

MODEL_NAMES = {
    "Logistic_Regression": "Logistic Regression",
    "SVM": "Support Vector Machine",
    "Random_Forest": "Random Forest"
}

METRICS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1-score",
    "balanced_accuracy": "Balanced Accuracy"
}


# ==================================================
# 2. LOAD LOSO COMPARISON
# ==================================================

def load_comparison():

    path = METRIC_DIR / "LOSO_model_comparison.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"LOSO comparison file not found: {path}"
        )

    df = pd.read_csv(path)

    required = [
        "model",
        "accuracy",
        "macro_f1",
        "balanced_accuracy"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in comparison file: {missing}"
        )

    if df["model"].duplicated().any():
        raise ValueError("Duplicate model entries found.")

    if set(df["model"]) != set(MODEL_NAMES):
        raise ValueError(
            "Expected results for all three LOSO models."
        )

    return df


# ==================================================
# 3. PLOT MODEL PERFORMANCE
# ==================================================

def plot_metric_comparison(df, metric, title, filename):

    data = df.copy()

    data["display_name"] = data["model"].map(
        MODEL_NAMES
    )

    data = data.sort_values(
        metric,
        ascending=False
    )

    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        data["display_name"],
        data[metric] * 100
    )

    # Add values above bars
    for bar, value in zip(bars, data[metric]):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{value * 100:.2f}%",
            ha="center",
            fontsize=10
        )

    plt.ylabel("Performance (%)")
    plt.xlabel("Classification Model")
    plt.title(title)

    plt.ylim(
        0,
        max(data[metric] * 100) + 8
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# ==================================================
# 4. LOAD LOSO PREDICTIONS
# ==================================================

def load_predictions(model_name):

    path = (
        METRIC_DIR
        / f"LOSO_{model_name}_predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    df = pd.read_csv(path)

    required = [
        "subject_id",
        "actual",
        "predicted"
    ]

    if not set(required).issubset(df.columns):
        raise ValueError(
            f"Invalid prediction file: {path}"
        )

    if df[required].isna().any().any():
        raise ValueError(
            f"Missing prediction values in {path}"
        )

    if not set(df["actual"].unique()).issubset(range(4)):
        raise ValueError("Unexpected actual class values.")

    if not set(df["predicted"].unique()).issubset(range(4)):
        raise ValueError("Unexpected predicted class values.")

    return df


# ==================================================
# 5. NORMALIZED CONFUSION MATRICES
# ==================================================

def plot_normalized_confusion_matrix(
    predictions,
    model_name,
    display_name
):

    cm = confusion_matrix(
        predictions["actual"],
        predictions["predicted"],
        labels=[0, 1, 2, 3]
    )

    # Normalize each actual class row
    row_totals = cm.sum(axis=1, keepdims=True)

    normalized_cm = cm / row_totals

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        normalized_cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        vmin=0,
        vmax=1,
        cbar_kws={
            "label": "Proportion"
        }
    )

    plt.xlabel("Predicted Workload")
    plt.ylabel("Actual Workload")

    plt.title(
        f"{display_name} - LOSO Confusion Matrix"
    )

    plt.tight_layout()

    filename = (
        f"LOSO_{model_name}_normalized_confusion_matrix.png"
    )

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# ==================================================
# 6. MAIN EXECUTION
# ==================================================

def main():

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLOSO VISUALIZATION PIPELINE")
    print("=" * 60)

    # Load comparison
    comparison = load_comparison()

    print("\nLOSO PERFORMANCE TABLE")

    print(
        comparison[
            [
                "model",
                "accuracy",
                "macro_f1",
                "balanced_accuracy"
            ]
        ].to_string(index=False)
    )

    # Generate three performance graphs
    print("\nGenerating performance graphs...")

    plot_metric_comparison(
        comparison,
        "accuracy",
        "LOSO Accuracy Comparison",
        "LOSO_accuracy_comparison.png"
    )

    plot_metric_comparison(
        comparison,
        "macro_f1",
        "LOSO Macro F1 Comparison",
        "LOSO_macro_f1_comparison.png"
    )

    plot_metric_comparison(
        comparison,
        "balanced_accuracy",
        "LOSO Balanced Accuracy Comparison",
        "LOSO_balanced_accuracy_comparison.png"
    )

    # Generate three normalized confusion matrices
    print("\nGenerating confusion matrices...")

    for model_name, display_name in MODEL_NAMES.items():

        predictions = load_predictions(model_name)

        print(
            f"\nProcessing {display_name}: "
            f"{len(predictions)} predictions"
        )

        plot_normalized_confusion_matrix(
            predictions,
            model_name,
            display_name
        )

    print("\n" + "=" * 60)
    print("ALL LOSO VISUALIZATIONS COMPLETED!")
    print("=" * 60)

    print("\nSaved inside results/figures/")


if __name__ == "__main__":
    main()
