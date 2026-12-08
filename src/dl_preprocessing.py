
"""
RAW EEG PREPROCESSING FOR DEEP LEARNING

Project: EEG-Based Mental Workload Detection
Dataset: iNCog-EEG

Input: Original EDF recordings
Output: 16-channel EEG windows for PyTorch
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import mne

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "raw" / "iNCog-EEG"

OUTPUT_DIR = ROOT / "dataset" / "processed" / "deep_learning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

SFREQ = 200

LOW_FREQ = 1.0
HIGH_FREQ = 40.0

WINDOW_SECONDS = 4
OVERLAP_SECONDS = 2

WINDOW_SAMPLES = SFREQ * WINDOW_SECONDS
STEP_SAMPLES = SFREQ * (
    WINDOW_SECONDS - OVERLAP_SECONDS
)

WORKLOADS = ["NW", "LW", "MW", "HW"]

LABEL_MAP = {
    "NW": 0,
    "LW": 1,
    "MW": 2,
    "HW": 3
}

SCALP_CHANNELS = [
    "Fp1-A1",
    "Fp2-A2",
    "F3-A1",
    "F4-A2",
    "C3-A1",
    "C4-A2",
    "P3-A1",
    "P4-A2",
    "O1-A1",
    "O2-A2",
    "F7-A1",
    "F8-A2",
    "T3-A1",
    "T4-A2",
    "T5-A1",
    "T6-A2"
]

# --------------------------------------------------
# 3. EXTRACT METADATA FROM FILE NAME
# --------------------------------------------------

def get_metadata(file_path):

    match = re.search(
        r"(sub\d+)_(nw|lw|mw|hw)",
        file_path.stem,
        re.IGNORECASE
    )

    if match is None:
        raise ValueError(
            f"Cannot identify subject/workload: {file_path}"
        )

    subject_id = match.group(1).lower()

    workload = match.group(2).upper()

    subject_number = int(
        re.search(r"\d+", subject_id).group()
    )

    noise_group = (
        "Clean" if subject_number <= 30 else "Noisy"
    )

    return subject_id, workload, noise_group


# --------------------------------------------------
# 4. LOAD AND PREPROCESS ONE RECORDING
# --------------------------------------------------

def preprocess_recording(file_path):

    subject_id, workload, noise_group = get_metadata(
        file_path
    )

    print(
        f"Processing {subject_id} | {workload}"
    )

    raw = mne.io.read_raw_edf(
        file_path,
        preload=True,
        verbose="ERROR"
    )

    # Verify sampling frequency

    if not np.isclose(raw.info["sfreq"], SFREQ):
        raise ValueError(
            f"Unexpected sampling frequency in {file_path.name}"
        )

    # Verify required channels

    missing = [
        ch for ch in SCALP_CHANNELS
        if ch not in raw.ch_names
    ]

    if missing:
        raise ValueError(
            f"Missing channels in {file_path.name}: {missing}"
        )

    # Select only the 16 named scalp channels.
    # Additional leads are retained in the original EDF
    # and are not included in this initial experiment.

    raw.pick_channels(
        SCALP_CHANNELS,
        ordered=True
    )

    # Bandpass filtering: 1-40 Hz

    raw.filter(
        l_freq=LOW_FREQ,
        h_freq=HIGH_FREQ,
        method="fir",
        phase="zero",
        fir_design="firwin",
        n_jobs=1,
        verbose="ERROR"
    )

    # Get EEG data
    # Shape: channels x samples

    signal = raw.get_data().astype(np.float32)

    raw.close()

    if not np.isfinite(signal).all():
        raise ValueError(
            f"NaN or infinite values in {file_path.name}"
        )

    # --------------------------------------------------
    # 5. SEGMENTATION
    # --------------------------------------------------

    windows = []
    metadata = []

    total_samples = signal.shape[1]

    window_index = 0

    for start in range(
        0,
        total_samples - WINDOW_SAMPLES + 1,
        STEP_SAMPLES
    ):

        end = start + WINDOW_SAMPLES

        segment = signal[:, start:end]

        if segment.shape != (
            len(SCALP_CHANNELS),
            WINDOW_SAMPLES
        ):
            continue

        windows.append(segment)

        metadata.append({

            "subject_id": subject_id,

            "workload": workload,

            "label": LABEL_MAP[workload],

            "noise_group": noise_group,

            "window_index": window_index,

            "start_sample": start,

            "end_sample": end,

            "start_time": start / SFREQ,

            "source_file": file_path.name

        })

        window_index += 1

    return windows, metadata


# --------------------------------------------------
# 6. PROCESS ALL RECORDINGS
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("RAW EEG DEEP LEARNING PREPROCESSING")
    print("=" * 65)

    edf_files = sorted(
        DATA_DIR.rglob("*.edf")
    )

    if len(edf_files) != 160:
        raise ValueError(
            f"Expected 160 EDF files, found {len(edf_files)}"
        )

    all_windows = []
    all_metadata = []

    failed_files = []

    for index, file_path in enumerate(edf_files, start=1):

        try:

            windows, metadata = preprocess_recording(
                file_path
            )

            all_windows.extend(windows)

            all_metadata.extend(metadata)

        except Exception as error:

            failed_files.append({
                "file": str(file_path),
                "error": str(error)
            })

            print(
                f"FAILED: {file_path.name}: {error}"
            )

        if index % 20 == 0:

            print(
                f"\nCompleted {index}/{len(edf_files)} recordings"
            )

    # --------------------------------------------------
    # 7. CONVERT TO NUMPY ARRAYS
    # --------------------------------------------------

    if failed_files:
        raise RuntimeError(
            f"{len(failed_files)} recordings failed. "
            "Inspect errors before using the dataset."
        )

    X = np.stack(all_windows).astype(np.float32)

    manifest = pd.DataFrame(all_metadata)

    y = manifest["label"].to_numpy(dtype=np.int64)

    groups = manifest["subject_id"].to_numpy()

    # --------------------------------------------------
    # 8. VALIDATE DATA
    # --------------------------------------------------

    expected_shape = (
        len(all_windows),
        16,
        800
    )

    assert X.shape == expected_shape, (
        f"Unexpected tensor shape: {X.shape}"
    )

    assert len(X) == len(y) == len(groups)

    assert np.isfinite(X).all()

    assert set(np.unique(y)) == {0, 1, 2, 3}

    # --------------------------------------------------
    # 9. SAVE DATASET
    # --------------------------------------------------

    np.savez_compressed(
        OUTPUT_DIR / "eeg_raw_windows.npz",
        X=X,
        y=y,
        groups=groups,
        channels=np.array(SCALP_CHANNELS),
        label_names=np.array(WORKLOADS)
    )

    manifest.to_csv(
        OUTPUT_DIR / "window_manifest.csv",
        index=False
    )

    # --------------------------------------------------
    # 10. FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED")
    print("=" * 65)

    print("\nEEG tensor shape:", X.shape)

    print("Number of windows:", len(X))

    print("Number of channels:", X.shape[1])

    print("Samples per window:", X.shape[2])

    print("\nWorkload distribution:")

    print(
        manifest["workload"].value_counts()
    )

    print("\nParticipant count:")

    print(
        manifest["subject_id"].nunique()
    )

    print("\nNoise group distribution:")

    print(
        manifest["noise_group"].value_counts()
    )

    print("\nSaved files:")

    print(
        OUTPUT_DIR / "eeg_raw_windows.npz"
    )

    print(
        OUTPUT_DIR / "window_manifest.csv"
    )


if __name__ == "__main__":
    main()
