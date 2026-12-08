
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS AND CONSTANTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "eeg_final_features.csv"
)

WORKLOAD_CLASSES = ["NW", "LW", "MW", "HW"]

METADATA_COLUMNS = [
    "subject_id",
    "workload",
    "window_index",
    "start_time",
    "source_file",
]


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_dataset() -> pd.DataFrame:

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at: {DATA_PATH}"
        )

    print("Loading iNCog-EEG feature dataset...")

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("The feature dataset is empty.")

    print("Dataset loaded successfully!")

    return df


# --------------------------------------------------
# 3. IDENTIFY FEATURE COLUMNS
# --------------------------------------------------

def identify_features(df):

    missing_metadata = [
        col for col in METADATA_COLUMNS
        if col not in df.columns
    ]

    if missing_metadata:
        raise ValueError(
            f"Missing metadata columns: {missing_metadata}"
        )

    absolute_features = [
        col for col in df.columns
        if col.endswith("_absolute")
    ]

    relative_features = [
        col for col in df.columns
        if col.endswith("_relative")
    ]

    if len(absolute_features) != 160:
        raise ValueError(
            f"Expected 160 absolute features, "
            f"found {len(absolute_features)}"
        )

    if len(relative_features) != 160:
        raise ValueError(
            f"Expected 160 relative features, "
            f"found {len(relative_features)}"
        )

    combined_features = (
        absolute_features + relative_features
    )

    return (
        absolute_features,
        relative_features,
        combined_features,
    )


# --------------------------------------------------
# 4. DATASET VALIDATION
# --------------------------------------------------

def validate_dataset(df):

    print("\n" + "=" * 55)
    print("             DATASET VALIDATION")
    print("=" * 55)

    print("\nDataset shape:", df.shape)

    absolute, relative, combined = identify_features(df)

    print("\nFeature information:")
    print("Absolute features:", len(absolute))
    print("Relative features:", len(relative))
    print("Combined features:", len(combined))

    print("\nUnique participants:",
          df["subject_id"].nunique())

    print("\nWorkload distribution:")
    print(
        df["workload"]
        .value_counts()
        .reindex(WORKLOAD_CLASSES, fill_value=0)
    )

    # Check missing values
    missing = df.isnull().sum().sum()

    # Check infinite values
    numerical = df.select_dtypes(include=np.number)

    infinite = np.isinf(numerical.to_numpy()).sum()

    # Check duplicates
    duplicate_rows = df.duplicated().sum()

    duplicate_windows = df.duplicated(
        subset=[
            "subject_id",
            "workload",
            "window_index"
        ]
    ).sum()

    print("\nData quality:")
    print("Missing values:", missing)
    print("Infinite values:", infinite)
    print("Duplicate rows:", duplicate_rows)
    print("Duplicate windows:", duplicate_windows)

    # Check labels
    unexpected_labels = (
        set(df["workload"].unique())
        - set(WORKLOAD_CLASSES)
    )

    if unexpected_labels:
        raise ValueError(
            f"Unexpected workload labels: {unexpected_labels}"
        )

    # Check participant coverage
    participant_coverage = (
        df.groupby("subject_id")["workload"]
        .nunique()
    )

    incomplete_subjects = participant_coverage[
        participant_coverage != 4
    ]

    print(
        "\nParticipants with all four classes:",
        len(participant_coverage) - len(incomplete_subjects),
        "/",
        len(participant_coverage)
    )

    if missing or infinite:
        raise ValueError(
            "Dataset contains missing or infinite values."
        )

    if duplicate_windows:
        raise ValueError(
            "Duplicate subject/workload/window identifiers found."
        )

    if len(incomplete_subjects):
        print(
            "WARNING: Participants missing workload conditions:",
            incomplete_subjects.index.tolist()
        )

    print("\nDataset validation completed.")

    return absolute, relative, combined


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    df = load_dataset()

    absolute, relative, combined = validate_dataset(df)

    print("\n" + "=" * 55)
    print("              FEATURE SUMMARY")
    print("=" * 55)

    print("\nAbsolute power statistics:")
    print(df[absolute].describe().loc[["mean", "std", "min", "max"]])

    print("\nRelative power statistics:")
    print(df[relative].describe().loc[["mean", "std", "min", "max"]])

    print("\nAll checks completed successfully!")


if __name__ == "__main__":
    main()
