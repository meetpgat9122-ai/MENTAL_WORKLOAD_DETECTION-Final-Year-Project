
"""
EEG Normalization for Deep Learning
Training-only channel-wise standardization.
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "deep_learning"

DATA_FILE = DATA_DIR / "eeg_raw_windows.npz"
SPLIT_FILE = DATA_DIR / "dl_split_indices.npz"

OUTPUT_FILE = DATA_DIR / "eeg_normalized_splits.npz"

EPSILON = 1e-8


def main():

    print("\nLOADING EEG DATA")

    data = np.load(DATA_FILE, allow_pickle=True)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(str)
    channels = data["channels"]

    split = np.load(SPLIT_FILE)

    train_idx = split["train_idx"]
    val_idx = split["val_idx"]
    test_idx = split["test_idx"]

    print("Original tensor:", X.shape)

    # ---------------------------------------
    # 1. CHECK PARTICIPANT SEPARATION
    # ---------------------------------------

    train_subjects = set(groups[train_idx])
    val_subjects = set(groups[val_idx])
    test_subjects = set(groups[test_idx])

    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)

    print("\nNo participant leakage detected.")

    # ---------------------------------------
    # 2. CALCULATE TRAINING STATISTICS
    # ---------------------------------------

    X_train = X[train_idx]

    # Mean and standard deviation per channel.
    # Calculated across training windows and time.

    channel_mean = X_train.mean(
        axis=(0, 2),
        keepdims=True
    )

    channel_std = X_train.std(
        axis=(0, 2),
        keepdims=True
    )

    # Protect against zero standard deviation

    channel_std = np.maximum(
        channel_std,
        EPSILON
    )

    print("\nTRAINING NORMALIZATION STATISTICS")

    for i, channel in enumerate(channels):

        print(
            f"{channel:12s} | "
            f"Mean: {channel_mean[0, i, 0]:.8f} | "
            f"Std: {channel_std[0, i, 0]:.8f}"
        )

    # ---------------------------------------
    # 3. NORMALIZE ALL DATA USING TRAIN STATS
    # ---------------------------------------

    X_normalized = (
        X - channel_mean
    ) / channel_std

    X_normalized = X_normalized.astype(np.float32)

    assert np.isfinite(X_normalized).all()

    # ---------------------------------------
    # 4. CREATE SEPARATE DATA SPLITS
    # ---------------------------------------

    X_train_norm = X_normalized[train_idx]
    X_val_norm = X_normalized[val_idx]
    X_test_norm = X_normalized[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    groups_train = groups[train_idx]
    groups_val = groups[val_idx]
    groups_test = groups[test_idx]

    # ---------------------------------------
    # 5. VALIDATE NORMALIZATION
    # ---------------------------------------

    print("\nNORMALIZED TRAINING DATA")

    print("Mean:", X_train_norm.mean())
    print("Std:", X_train_norm.std())

    print("\nSplit shapes:")

    print("Training:", X_train_norm.shape)
    print("Validation:", X_val_norm.shape)
    print("Testing:", X_test_norm.shape)

    # Training statistics should be approximately 0 and 1.

    assert abs(X_train_norm.mean()) < 1e-4

    assert abs(X_train_norm.std() - 1.0) < 1e-3

    # ---------------------------------------
    # 6. SAVE NORMALIZED DATA
    # ---------------------------------------

    np.savez_compressed(

        OUTPUT_FILE,

        X_train=X_train_norm,
        X_val=X_val_norm,
        X_test=X_test_norm,

        y_train=y_train,
        y_val=y_val,
        y_test=y_test,

        groups_train=groups_train,
        groups_val=groups_val,
        groups_test=groups_test,

        channels=channels,

        channel_mean=channel_mean,
        channel_std=channel_std,

        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )

    print("\nNORMALIZATION COMPLETED SUCCESSFULLY!")

    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
