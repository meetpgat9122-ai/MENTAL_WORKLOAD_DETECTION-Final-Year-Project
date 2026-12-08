
"""
EEG Artifact Investigation
Identifies unusually high-amplitude windows.
Does not automatically delete any data.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "deep_learning"

X = np.load(
    DATA_DIR / "eeg_raw_windows.npz",
    allow_pickle=True
)["X"]

manifest = pd.read_csv(
    DATA_DIR / "window_manifest.csv"
)

split = np.load(
    DATA_DIR / "dl_split_indices.npz"
)

groups = manifest["subject_id"].values

# ---------------------------------
# 1. WINDOW-LEVEL STATISTICS
# ---------------------------------

peak_amplitude = np.max(
    np.abs(X),
    axis=(1, 2)
) * 1e6

peak_to_peak = (
    np.max(X, axis=2) -
    np.min(X, axis=2)
).max(axis=1) * 1e6

rms = np.sqrt(
    np.mean(X ** 2, axis=(1, 2))
) * 1e6

# ---------------------------------
# 2. CREATE REPORT
# ---------------------------------

report = manifest.copy()

report["peak_amplitude_uV"] = peak_amplitude

report["peak_to_peak_uV"] = peak_to_peak

report["rms_uV"] = rms

report["split"] = "unknown"

report.loc[split["train_idx"], "split"] = "train"

report.loc[split["val_idx"], "split"] = "validation"

report.loc[split["test_idx"], "split"] = "test"

# ---------------------------------
# 3. DISTRIBUTION STATISTICS
# ---------------------------------

print("\nEEG ARTIFACT INVESTIGATION")

print("\nAmplitude statistics:")

print(
    report[
        ["peak_amplitude_uV",
         "peak_to_peak_uV",
         "rms_uV"]
    ].describe(
        percentiles=[0.50, 0.90, 0.95, 0.99, 0.999]
    )
)

# ---------------------------------
# 4. TOP 20 WINDOWS
# ---------------------------------

print("\nTOP 20 HIGH-AMPLITUDE WINDOWS")

top_windows = report.sort_values(
    "peak_amplitude_uV",
    ascending=False
).head(20)

print(
    top_windows[
        [
            "subject_id",
            "workload",
            "split",
            "window_index",
            "peak_amplitude_uV",
            "peak_to_peak_uV",
            "rms_uV"
        ]
    ].to_string(index=False)
)

# ---------------------------------
# 5. SAVE REPORT
# ---------------------------------

output_file = (
    ROOT / "results" / "metrics" /
    "dl_artifact_analysis.csv"
)

output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

report.to_csv(output_file, index=False)

print("\nSaved:", output_file)

print("\nARTIFACT INVESTIGATION COMPLETED")
