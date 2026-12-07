
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

CLASS_NAMES = ["NW", "LW", "MW", "HW"]

BEST_MODELS = {
    "Logistic Regression": "LR_absolute_log",
    "SVM": "SVM_absolute_scaled",
    "Random Forest": "RF_relative"
}


# --------------------------------------------------
# 2. LOAD CONFUSION MATRIX
# --------------------------------------------------

def load_confusion_matrix(model_name):

    path = (
        METRIC_DIR
        / f"{model_name}_confusion_matrix.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Confusion matrix not found: {path}"
        )

    cm = pd.read_csv(path, index_col=0)

    return cm.loc[CLASS_NAMES, CLASS_NAMES]


# --------------------------------------------------
# 3. GENERATE GRAPHS
# --------------------------------------------------

def plot_confusion_matrix(
    cm,
    model_name,
    display_name,
    normalized=False
):

    if normalized:

        # Normalize each actual class row
        row_totals = cm.sum(axis=1).replace(0, 1)

        matrix = cm.div(row_totals, axis=0)

        values = matrix.to_numpy()
        fmt = ".2f"

        title = (
            f"{display_name} - Normalized Confusion Matrix"
        )

        suffix = "normalized"

        cbar_label = "Proportion"

    else:

        values = cm.to_numpy()
        fmt = "d"

        title = (
            f"{display_name} - Confusion Matrix"
        )

        suffix = "raw"

        cbar_label = "Number of Windows"

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        values,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        cbar_kws={"label": cbar_label}
    )

    plt.xlabel("Predicted Workload")
    plt.ylabel("Actual Workload")
    plt.title(title)

    plt.tight_layout()

    filename = (
        f"{model_name}_{suffix}_confusion_matrix.png"
    )

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# --------------------------------------------------
# 4. MAIN
# --------------------------------------------------

def main():

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nCONFUSION MATRIX VISUALIZATION")
    print("=" * 55)

    for display_name, model_name in BEST_MODELS.items():

        print(f"\nProcessing {display_name}...")

        cm = load_confusion_matrix(model_name)

        print("\nRaw matrix:")
        print(cm)

        # Raw confusion matrix
        plot_confusion_matrix(
            cm,
            model_name,
            display_name,
            normalized=False
        )

        # Normalized confusion matrix
        plot_confusion_matrix(
            cm,
            model_name,
            display_name,
            normalized=True
        )

    print("\nAll confusion matrix graphs generated!")


if __name__ == "__main__":
    main()
