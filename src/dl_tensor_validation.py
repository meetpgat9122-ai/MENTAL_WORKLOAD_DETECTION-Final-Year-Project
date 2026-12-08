
"""
Deep Learning - EEG Tensor Validation
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "deep_learning"

RESULT_DIR = ROOT / "results" / "figures"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "eeg_raw_windows.npz"
MANIFEST_FILE = DATA_DIR / "window_manifest.csv"

LABEL_NAMES = ["NW", "LW", "MW", "HW"]


def main():

    print("\nLOADING EEG TENSORS")

    data = np.load(DATA_FILE, allow_pickle=True)

    X = data["X"]
    y = data["y"]
    groups = data["groups"]
    channels = data["channels"]

    df = pd.read_csv(MANIFEST_FILE)

    # ----------------------------------------
    # 1. BASIC VALIDATION
    # ----------------------------------------

    print("\nTENSOR INFORMATION")

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Groups shape:", groups.shape)

    print("Channel count:", len(channels))

    assert X.shape == (4061, 16, 800)
    assert len(X) == len(y) == len(groups) == len(df)

    assert np.isfinite(X).all()

    assert np.array_equal(
        y, df["label"].to_numpy()
    )

    assert np.array_equal(
        groups.astype(str),
        df["subject_id"].astype(str).to_numpy()
    )

    print("\nAll tensor and metadata checks passed!")

    # ----------------------------------------
    # 2. SIGNAL AMPLITUDE STATISTICS
    # ----------------------------------------

    print("\nSIGNAL AMPLITUDE STATISTICS")

    print("Minimum:", X.min() * 1e6, "µV")
    print("Maximum:", X.max() * 1e6, "µV")
    print("Mean:", X.mean() * 1e6, "µV")
    print("Standard deviation:", X.std() * 1e6, "µV")

    print(
        "99th percentile absolute amplitude:",
        np.percentile(np.abs(X), 99) * 1e6,
        "µV"
    )

    # ----------------------------------------
    # 3. VISUALIZE ONE WINDOW
    # ----------------------------------------

    sample_index = 0

    signal = X[sample_index] * 1e6

    time = np.arange(800) / 200

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 9),
        sharex=True
    )

    for i, ax in enumerate(axes):

        ax.plot(time, signal[i])

        ax.set_ylabel("µV")

        ax.set_title(str(channels[i]))

        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        f"Raw EEG Window - {df.iloc[sample_index]['workload']}"
    )

    plt.tight_layout()

    fig.savefig(
        RESULT_DIR / "dl_sample_eeg_waveforms.png",
        dpi=300
    )

    plt.close(fig)

    # ----------------------------------------
    # 4. ONE SAMPLE FROM EACH WORKLOAD
    # ----------------------------------------

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 10),
        sharex=True
    )

    for label, ax in enumerate(axes):

        indices = np.where(y == label)[0]

        sample = X[indices[0], 0] * 1e6

        ax.plot(time, sample)

        ax.set_title(
            f"{LABEL_NAMES[label]} - {channels[0]}"
        )

        ax.set_ylabel("µV")

        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")

    plt.tight_layout()

    fig.savefig(
        RESULT_DIR / "dl_workload_signal_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # ----------------------------------------
    # 5. CHANNEL-WISE AMPLITUDE
    # ----------------------------------------

    channel_std = X.std(axis=(0, 2)) * 1e6

    channel_df = pd.DataFrame({
        "channel": channels,
        "std_microvolts": channel_std
    })

    channel_df = channel_df.sort_values(
        "std_microvolts",
        ascending=False
    )

    print("\nCHANNEL-WISE STANDARD DEVIATION")

    print(channel_df.to_string(index=False))

    channel_df.to_csv(
        RESULT_DIR / "dl_channel_amplitude_statistics.csv",
        index=False
    )

    print("\nVISUALIZATIONS SAVED SUCCESSFULLY!")

    print("\nCheck results/figures/")


if __name__ == "__main__":
    main()
