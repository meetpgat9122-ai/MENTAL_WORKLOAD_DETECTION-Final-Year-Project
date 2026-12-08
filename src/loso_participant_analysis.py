
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

MODELS = [
    "Logistic_Regression",
    "SVM",
    "Random_Forest"
]


# ==================================================
# 2. LOAD PARTICIPANT RESULTS
# ==================================================

def load_participant_results():

    all_results = []

    for model in MODELS:

        path = (
            METRIC_DIR
            / f"LOSO_{model}_subjects.csv"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = [
            "subject_id",
            "accuracy",
            "macro_f1",
            "balanced_accuracy"
        ]

        if not set(required).issubset(df.columns):
            raise ValueError(
                f"Missing columns in {path}"
            )

        df["model"] = model

        all_results.append(df)

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    if combined.duplicated(
        ["subject_id", "model"]
    ).any():
        raise ValueError("Duplicate subject-model results.")

    if combined["subject_id"].nunique() != 40:
        raise ValueError("Expected 40 participants.")

    return combined


# ==================================================
# 3. PARTICIPANT-WISE MODEL COMPARISON
# ==================================================

def create_comparison_table(df):

    comparison = df.pivot(
        index="subject_id",
        columns="model",
        values="accuracy"
    ).reset_index()

    comparison.columns.name = None

    comparison["best_model"] = (
        comparison[MODELS]
        .idxmax(axis=1)
    )

    comparison["best_accuracy"] = (
        comparison[MODELS].max(axis=1)
    )

    comparison["clean_noisy_group"] = (
        comparison["subject_id"]
        .apply(
            lambda x:
            "Clean" if int(x.replace("sub", "")) <= 30
            else "Noisy"
        )
    )

    return comparison


# ==================================================
# 4. TOP AND BOTTOM PARTICIPANTS
# ==================================================

def analyse_participants(df):

    rf = df[
        df["model"] == "Random_Forest"
    ].copy()

    rf = rf.sort_values(
        "accuracy",
        ascending=False
    )

    print("\nTOP 5 PARTICIPANTS - RANDOM FOREST")

    print(
        rf.head(5)[
            ["subject_id", "accuracy", "macro_f1"]
        ].to_string(index=False)
    )

    print("\nBOTTOM 5 PARTICIPANTS - RANDOM FOREST")

    print(
        rf.tail(5)[
            ["subject_id", "accuracy", "macro_f1"]
        ].sort_values("accuracy").to_string(index=False)
    )

    return rf


# ==================================================
# 5. MODEL-WISE STATISTICS
# ==================================================

def calculate_model_statistics(df):

    stats = (
        df.groupby("model")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_balanced_accuracy=(
                "balanced_accuracy", "mean"
            )
        )
        .reset_index()
    )

    print("\nPARTICIPANT-WISE MODEL STATISTICS")

    print(stats.to_string(index=False))

    return stats


# ==================================================
# 6. CLEAN VS NOISY DESCRIPTIVE ANALYSIS
# ==================================================

def analyse_groups(comparison):

    grouped = comparison.groupby(
        "clean_noisy_group"
    )[MODELS].agg(
        ["mean", "std", "count"]
    )

    print("\nCLEAN VS NOISY GROUP ANALYSIS")

    print(grouped.to_string())

    return grouped


# ==================================================
# 7. VISUALIZATIONS
# ==================================================

def generate_graphs(df, comparison):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Graph 1: Participant-wise accuracy by model
    plt.figure(figsize=(12, 6))

    sns.boxplot(
        data=df,
        x="model",
        y="accuracy"
    )

    plt.title(
        "Participant-wise Accuracy Distribution"
    )

    plt.xlabel("Model")
    plt.ylabel("Accuracy")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "LOSO_participant_accuracy.png",
        dpi=300
    )

    plt.close()

    # Graph 2: RF top 10 participants
    rf = df[
        df["model"] == "Random_Forest"
    ].sort_values(
        "accuracy",
        ascending=False
    ).head(10)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=rf,
        x="accuracy",
        y="subject_id"
    )

    plt.title(
        "Top 10 Participants - Random Forest"
    )

    plt.xlabel("Accuracy")
    plt.ylabel("Participant")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "LOSO_top_10_participants.png",
        dpi=300
    )

    plt.close()

    # Graph 3: RF bottom 10 participants
    rf_bottom = df[
        df["model"] == "Random_Forest"
    ].sort_values(
        "accuracy",
        ascending=True
    ).head(10)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=rf_bottom,
        x="accuracy",
        y="subject_id"
    )

    plt.title(
        "Bottom 10 Participants - Random Forest"
    )

    plt.xlabel("Accuracy")
    plt.ylabel("Participant")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "LOSO_bottom_10_participants.png",
        dpi=300
    )

    plt.close()

    # Graph 4: Model-wise participant accuracy
    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=df,
        x="subject_id",
        y="accuracy",
        hue="model",
        marker="o"
    )

    plt.xticks(rotation=90)

    plt.title(
        "Model Performance Across 40 Participants"
    )

    plt.xlabel("Participant")
    plt.ylabel("Accuracy")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "LOSO_all_participant_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nAll participant graphs saved!")


# ==================================================
# 8. SAVE RESULTS
# ==================================================

def save_results(
    df,
    comparison,
    rf,
    stats
):

    df.to_csv(
        METRIC_DIR / "LOSO_all_participant_results.csv",
        index=False
    )

    comparison.to_csv(
        METRIC_DIR / "LOSO_participant_comparison.csv",
        index=False
    )

    rf.to_csv(
        METRIC_DIR / "LOSO_RF_participant_ranking.csv",
        index=False
    )

    stats.to_csv(
        METRIC_DIR / "LOSO_participant_statistics.csv",
        index=False
    )

    print("\nAll participant analysis tables saved!")


# ==================================================
# 9. MAIN
# ==================================================

def main():

    print("\nLOSO PARTICIPANT ANALYSIS")
    print("=" * 60)

    df = load_participant_results()

    comparison = create_comparison_table(df)

    rf = analyse_participants(df)

    stats = calculate_model_statistics(df)

    analyse_groups(comparison)

    generate_graphs(
        df,
        comparison
    )

    save_results(
        df,
        comparison,
        rf,
        stats
    )

    print("\nPARTICIPANT ANALYSIS COMPLETED!")



if __name__ == "__main__":
    main()


# Display top and bottom 5 participants

df = pd.read_csv(
    "results/metrics/LOSO_RF_participant_ranking.csv"
)

print("\nTOP 5 PARTICIPANTS")
print(
    df.head(5)[
        ["subject_id", "accuracy", "macro_f1"]
    ]
)

print("\nBOTTOM 5 PARTICIPANTS")
print(
    df.tail(5).sort_values("accuracy")[
        ["subject_id", "accuracy", "macro_f1"]
    ]
)
