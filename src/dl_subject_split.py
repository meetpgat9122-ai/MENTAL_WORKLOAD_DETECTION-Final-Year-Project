
"""
Subject-wise Train / Validation / Test Split
EEG Deep Learning Project
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "deep_learning"

DATA_FILE = DATA_DIR / "eeg_raw_windows.npz"

MANIFEST_FILE = DATA_DIR / "window_manifest.csv"

SEED = 42


def main():

    print("\nLOADING EEG DATA")

    data = np.load(DATA_FILE, allow_pickle=True)

    X = data["X"]
    y = data["y"]
    groups = data["groups"].astype(str)

    df = pd.read_csv(MANIFEST_FILE)

    assert len(X) == len(y) == len(groups) == len(df)

    # ------------------------------------
    # 1. SELECT UNIQUE PARTICIPANTS
    # ------------------------------------

    subjects = np.unique(groups)

    assert len(subjects) == 40

    rng = np.random.default_rng(SEED)

    shuffled_subjects = rng.permutation(subjects)

    train_subjects = shuffled_subjects[:28]

    val_subjects = shuffled_subjects[28:34]

    test_subjects = shuffled_subjects[34:40]

    # ------------------------------------
    # 2. CREATE WINDOW INDICES
    # ------------------------------------

    train_idx = np.where(
        np.isin(groups, train_subjects)
    )[0]

    val_idx = np.where(
        np.isin(groups, val_subjects)
    )[0]

    test_idx = np.where(
        np.isin(groups, test_subjects)
    )[0]

    # ------------------------------------
    # 3. CHECK DATA LEAKAGE
    # ------------------------------------

    train_set = set(train_subjects)

    val_set = set(val_subjects)

    test_set = set(test_subjects)

    assert train_set.isdisjoint(val_set)

    assert train_set.isdisjoint(test_set)

    assert val_set.isdisjoint(test_set)

    # ------------------------------------
    # 4. CHECK CLASS DISTRIBUTION
    # ------------------------------------

    splits = {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx
    }

    label_names = {
        0: "NW",
        1: "LW",
        2: "MW",
        3: "HW"
    }

    print("\nPARTICIPANT SPLIT")

    for name, indices in splits.items():

        print(f"\n{name.upper()}")

        print(
            "Participants:",
            len(np.unique(groups[indices]))
        )

        print("Windows:", len(indices))

        counts = pd.Series(
            y[indices]
        ).value_counts().sort_index()

        for label, label_name in label_names.items():

            count = int(counts.get(label, 0))

            print(f"{label_name}: {count}")

            assert count > 0, (
                f"Missing class {label_name} in {name}"
            )

    # ------------------------------------
    # 5. SAVE SPLIT INDICES
    # ------------------------------------

    np.savez_compressed(
        DATA_DIR / "dl_split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )

    # ------------------------------------
    # 6. SAVE PARTICIPANT ASSIGNMENTS
    # ------------------------------------

    assignments = []

    for subject in train_subjects:
        assignments.append({
            "subject_id": subject,
            "split": "train"
        })

    for subject in val_subjects:
        assignments.append({
            "subject_id": subject,
            "split": "validation"
        })

    for subject in test_subjects:
        assignments.append({
            "subject_id": subject,
            "split": "test"
        })

    split_df = pd.DataFrame(assignments)

    split_df.to_csv(
        DATA_DIR / "subject_split.csv",
        index=False
    )

    split_info = {
        "random_seed": SEED,
        "train_subjects": train_subjects.tolist(),
        "validation_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist()
    }

    with open(
        DATA_DIR / "subject_split.json",
        "w"
    ) as f:

        json.dump(split_info, f, indent=4)

    print("\nSPLIT COMPLETED SUCCESSFULLY!")

    print("\nSaved:")
    print("dl_split_indices.npz")
    print("subject_split.csv")
    print("subject_split.json")

    print("\nNo participant leakage detected.")


if __name__ == "__main__":
    main()
