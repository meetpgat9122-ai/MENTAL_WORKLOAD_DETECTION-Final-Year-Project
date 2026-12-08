
"""
Visual inspection of high-amplitude EEG windows.
Plots all 16 channels for suspicious windows.
No data is deleted or modified.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "deep_learning"

FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(
    DATA_DIR / "eeg_raw_windows.npz",
    allow_pickle=True
)

X = data["X"]
channels = data["channels"]

report = pd.read_csv(
    ROOT / "results" / "metrics" /
    "dl_artifact_analysis.csv"
)

# Select the highest-RMS windows, avoiding
# multiple windows from the same recording.

top = (
    report.sort_values("rms_uV", ascending=False)
    .drop_duplicates(subset=["source_file"])
    .head(4)
)

time = np.arange(800) / 200

print("\nSELECTED WINDOWS FOR INSPECTION")

for _, row in top.iterrows():

    print(
        row["subject_id"],
        row["workload"],
        row["source_file"],
        "RMS:", round(row["rms_uV"], 2),
        "Peak:", round(row["peak_amplitude_uV"], 2)
    )

    matches = report.index[
        (report["source_file"] == row["source_file"]) &
        (report["window_index"] == row["window_index"])
    ]

    if len(matches) == 0:
        raise ValueError("Could not locate selected window")

    idx = matches[0]

    signal = X[idx] * 1e6

    fig, axes = plt.subplots(
        4, 4,
        figsize=(18, 12),
        sharex=True
    )

    for ch_idx, ax in enumerate(axes.flat):

        ax.plot(time, signal[ch_idx])

        ax.set_title(str(channels[ch_idx]))

        ax.set_ylabel("µV")

        ax.grid(alpha=0.3)

    fig.suptitle(
        f"EEG Inspection: {row['subject_id']} | "
        f"{row['workload']} | "
        f"RMS: {row['rms_uV']:.2f} µV",
        fontsize=14
    )

    for ax in axes[-1, :]:
        ax.set_xlabel("Time (seconds)")

    plt.tight_layout()

    filename = (
        f"artifact_{row['subject_id']}_"
        f"{row['workload']}_"
        f"{row['window_index']}.png"
    )

    fig.savefig(
        FIG_DIR / filename,
        dpi=200
    )

    plt.close(fig)

print("\nALL INSPECTION GRAPHS SAVED!")
