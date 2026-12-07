
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import (
    load_dataset,
    identify_features,
    WORKLOAD_CLASSES
)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = PROJECT_ROOT / "results" / "splits"

RANDOM_STATE = 42
TEST_SIZE = 0.25

LABEL_MAPPING = {
    "NW": 0,
    "LW": 1,
    "MW": 2,
    "HW": 3
}


# --------------------------------------------------
# 2. IDENTIFY PARTICIPANT GROUP
# --------------------------------------------------

def get_participant_group(subject_id):

    subject_number = int(
        str(subject_id).replace("sub", "")
    )

    if 1 <= subject_number <= 30:
        return "clean"

    elif 31 <= subject_number <= 40:
        return "noisy"

    else:
        raise ValueError(
            f"Unexpected participant ID: {subject_id}"
        )


# --------------------------------------------------
# 3. PREPARE FEATURES AND LABELS
# --------------------------------------------------

def prepare_features(df):

    absolute, relative, combined = identify_features(df)

    X_absolute = df[absolute].copy()

    X_relative = df[relative].copy()

    X_combined = df[combined].copy()

    y = df["workload"].map(LABEL_MAPPING)

    groups = df["subject_id"].copy()

    if y.isna().any():
        raise ValueError("Invalid workload labels found.")

    print("\nFEATURE PREPARATION")
    print("-" * 45)

    print("Absolute feature shape:", X_absolute.shape)
    print("Relative feature shape:", X_relative.shape)
    print("Combined feature shape:", X_combined.shape)

    print("\nLabel mapping:")
    print(LABEL_MAPPING)

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    print("\nUnique participants:", groups.nunique())

    return {
        "absolute": X_absolute,
        "relative": X_relative,
        "combined": X_combined,
        "y": y,
        "groups": groups
    }


# --------------------------------------------------
# 4. SUBJECT-WISE TRAIN TEST SPLIT
# --------------------------------------------------

def create_subject_split(df):

    subjects = np.sort(
        df["subject_id"].unique()
    )

    subject_groups = [
        get_participant_group(subject)
        for subject in subjects
    ]

    train_subjects, test_subjects = train_test_split(
        subjects,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=subject_groups
    )

    train_subjects = sorted(train_subjects.tolist())
    test_subjects = sorted(test_subjects.tolist())

    # Verify no participant leakage
    overlap = set(train_subjects) & set(test_subjects)

    if overlap:
        raise ValueError(
            f"Participant leakage detected: {overlap}"
        )

    # Create row-level masks
    train_mask = df["subject_id"].isin(train_subjects)
    test_mask = df["subject_id"].isin(test_subjects)

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    # Verify all four classes exist in both partitions
    for name, partition in [
        ("Training", train_df),
        ("Testing", test_df)
    ]:

        missing_classes = (
            set(WORKLOAD_CLASSES)
            - set(partition["workload"].unique())
        )

        if missing_classes:
            raise ValueError(
                f"{name} is missing classes: {missing_classes}"
            )

    print("\nSUBJECT-WISE SPLIT")
    print("-" * 45)

    print("Training participants:", len(train_subjects))
    print("Testing participants:", len(test_subjects))

    print("\nTraining participant IDs:")
    print(train_subjects)

    print("\nTesting participant IDs:")
    print(test_subjects)

    print("\nTraining group distribution:")
    print(
        pd.Series([
            get_participant_group(s)
            for s in train_subjects
        ]).value_counts()
    )

    print("\nTesting group distribution:")
    print(
        pd.Series([
            get_participant_group(s)
            for s in test_subjects
        ]).value_counts()
    )

    print("\nTraining windows:", len(train_df))
    print("Testing windows:", len(test_df))

    print("\nTraining class distribution:")
    print(train_df["workload"].value_counts().reindex(
        WORKLOAD_CLASSES, fill_value=0
    ))

    print("\nTesting class distribution:")
    print(test_df["workload"].value_counts().reindex(
        WORKLOAD_CLASSES, fill_value=0
    ))

    # Save exact participant split
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    split_info = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_subjects": train_subjects,
        "testing_subjects": test_subjects
    }

    with open(
        SPLIT_DIR / "subject_split.json",
        "w"
    ) as file:

        json.dump(split_info, file, indent=4)

    print("\nParticipant split saved successfully!")

    return train_df, test_df


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    df = load_dataset()

    prepared = prepare_features(df)

    train_df, test_df = create_subject_split(df)

    print("\n" + "=" * 45)
    print("FEATURE PREPARATION COMPLETED")
    print("=" * 45)


if __name__ == "__main__":
    main()
