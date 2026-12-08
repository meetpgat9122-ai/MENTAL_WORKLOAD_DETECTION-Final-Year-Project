
"""
Deep Learning Stage - EEG Data Audit
Project: EEG-Based Mental Workload Detection
Dataset: iNCog-EEG
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import mne

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "raw" / "iNCog-EEG"

RESULT_DIR = ROOT / "results" / "metrics"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. DATASET CONFIGURATION
# --------------------------------------------------

EXPECTED_SUBJECTS = 40

WORKLOADS = ["nw", "lw", "mw", "hw"]

EXPECTED_RECORDINGS = EXPECTED_SUBJECTS * len(WORKLOADS)

# --------------------------------------------------
# 3. CHECK DATASET DIRECTORY
# --------------------------------------------------

def check_dataset():

    print("\n" + "=" * 65)
    print("INCOG-EEG DATASET AUDIT")
    print("=" * 65)

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    files = sorted(DATA_DIR.rglob("*"))

    edf_files = [
        f for f in files
        if f.is_file() and f.suffix.lower() == ".edf"
    ]

    subject_dirs = [
        f for f in DATA_DIR.iterdir()
        if f.is_dir() and re.fullmatch(r"sub\d+", f.name, re.I)
    ]

    print(f"\nDataset location: {DATA_DIR}")
    print(f"EDF recordings: {len(edf_files)}")
    print(f"Subject folders: {len(subject_dirs)}")

    if len(edf_files) != EXPECTED_RECORDINGS:
        print("WARNING: Recording count differs from expected 160.")

    if len(subject_dirs) != EXPECTED_SUBJECTS:
        print("WARNING: Subject folder count differs from expected 40.")

    return edf_files


# --------------------------------------------------
# 4. AUDIT INDIVIDUAL EDF RECORDINGS
# --------------------------------------------------

def audit_recordings(edf_files):

    audit_results = []

    first_recording_info = None

    print("\nInspecting EDF headers...")

    for index, file_path in enumerate(edf_files, start=1):

        try:

            raw = mne.io.read_raw_edf(
                file_path,
                preload=False,
                verbose="ERROR"
            )

            sfreq = raw.info["sfreq"]

            n_channels = len(raw.ch_names)

            n_samples = raw.n_times

            duration = n_samples / sfreq

            channel_names = raw.ch_names

            channel_types = raw.get_channel_types()

            match = re.search(
                r"(sub\d+)_(nw|lw|mw|hw)",
                file_path.name,
                re.IGNORECASE
            )

            subject_id = (
                match.group(1).lower()
                if match else file_path.parent.name
            )

            workload = (
                match.group(2).upper()
                if match else "UNKNOWN"
            )

            subject_number = int(
                re.search(r"\d+", subject_id).group()
            )

            noise_group = (
                "Clean" if subject_number <= 30 else "Noisy"
            )

            result = {
                "subject_id": subject_id,
                "workload": workload,
                "noise_group": noise_group,
                "file_name": file_path.name,
                "sampling_frequency": sfreq,
                "n_channels": n_channels,
                "n_samples": n_samples,
                "duration_seconds": duration,
                "channel_names": ", ".join(channel_names),
                "channel_types": ", ".join(channel_types),
                "status": "Success",
                "error": ""
            }

            audit_results.append(result)

            if first_recording_info is None:

                first_recording_info = {
                    "file": file_path,
                    "raw": raw,
                    "channels": channel_names,
                    "channel_types": channel_types,
                    "sfreq": sfreq,
                    "duration": duration
                }

            else:
                raw.close()

            if index % 20 == 0:
                print(
                    f"Audited {index}/{len(edf_files)} recordings"
                )

        except Exception as error:

            audit_results.append({
                "subject_id": "",
                "workload": "",
                "noise_group": "",
                "file_name": file_path.name,
                "sampling_frequency": np.nan,
                "n_channels": np.nan,
                "n_samples": np.nan,
                "duration_seconds": np.nan,
                "channel_names": "",
                "channel_types": "",
                "status": "Failed",
                "error": str(error)
            })

            print(f"Error reading {file_path.name}: {error}")

    return audit_results, first_recording_info


# --------------------------------------------------
# 5. MAIN FUNCTION
# --------------------------------------------------

def main():

    edf_files = check_dataset()

    results, first_info = audit_recordings(edf_files)

    df = pd.DataFrame(results)

    output_file = RESULT_DIR / "dl_edf_audit.csv"

    df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    print("\nRecording status:")
    print(df["status"].value_counts())

    successful = df[df["status"] == "Success"]

    print("\nSampling frequency distribution:")
    print(successful["sampling_frequency"].value_counts())

    print("\nChannel count distribution:")
    print(successful["n_channels"].value_counts())

    print("\nWorkload distribution:")
    print(successful["workload"].value_counts())

    print("\nNoise group distribution:")
    print(successful["noise_group"].value_counts())

    if first_info:

        print("\n" + "=" * 65)
        print("FIRST RECORDING DETAILS")
        print("=" * 65)

        print("File:", first_info["file"].name)

        print("Sampling frequency:", first_info["sfreq"])

        print("Duration:", first_info["duration"], "seconds")

        print("Number of channels:", len(first_info["channels"]))

        print("\nChannel names:")

        for name, channel_type in zip(
            first_info["channels"],
            first_info["channel_types"]
        ):
            print(f"{name:20s} | {channel_type}")

        first_info["raw"].close()

    print("\nSaved audit:", output_file)

    print("\nEEG DATA AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
