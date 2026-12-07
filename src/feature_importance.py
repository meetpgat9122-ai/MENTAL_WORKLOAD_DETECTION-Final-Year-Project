
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from src.data_loader import load_dataset, identify_features


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "results" / "models" / "RF_relative.joblib"

METRIC_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]


# --------------------------------------------------
# 2. LOAD MODEL AND FEATURES
# --------------------------------------------------

def load_model_and_features():

    df = load_dataset()

    _, relative_features, _ = identify_features(df)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    importance = model.feature_importances_

    if len(importance) != len(relative_features):
        raise ValueError(
            "Feature importance count does not match "
            "the relative feature count."
        )

    return relative_features, importance


# --------------------------------------------------
# 3. CREATE FEATURE IMPORTANCE TABLE
# --------------------------------------------------

def create_importance_table(features, importance):

    data = pd.DataFrame({
        "feature": features,
        "importance": importance
    })

    # Extract EEG channel and frequency band
    pattern = r"_(Delta|Theta|Alpha|Beta|Gamma)_relative$"

    extracted = data["feature"].str.extract(pattern)

    data["band"] = extracted[0]

    data["channel"] = data["feature"].str.replace(
        pattern, "", regex=True
    )

    if data["band"].isna().any():
        raise ValueError(
            "Some feature names could not be parsed. "
            "Check the feature naming convention."
        )

    data = data.sort_values(
        "importance",
        ascending=False
    )

    return data


# --------------------------------------------------
# 4. AGGREGATE IMPORTANCE
# --------------------------------------------------

def aggregate_importance(data):

    # Importance by frequency band
    band_importance = (
        data.groupby("band")["importance"]
        .sum()
        .reindex(BANDS)
        .reset_index()
    )

    band_importance["percentage"] = (
        band_importance["importance"]
        / band_importance["importance"].sum()
        * 100
    )

    # Importance by EEG channel
    channel_importance = (
        data.groupby("channel")["importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    channel_importance["percentage"] = (
        channel_importance["importance"]
        / channel_importance["importance"].sum()
        * 100
    )

    return band_importance, channel_importance


# --------------------------------------------------
# 5. SAVE TABLES
# --------------------------------------------------

def save_results(data, band_importance, channel_importance):

    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    data.to_csv(
        METRIC_DIR / "RF_relative_feature_importance.csv",
        index=False
    )

    band_importance.to_csv(
        METRIC_DIR / "RF_band_importance.csv",
        index=False
    )

    channel_importance.to_csv(
        METRIC_DIR / "RF_channel_importance.csv",
        index=False
    )

    print("\nAll importance tables saved!")


# --------------------------------------------------
# 6. GENERATE GRAPHS
# --------------------------------------------------

def generate_plots(data, band_importance, channel_importance):

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Top 20 EEG features
    top_features = data.head(20).sort_values(
        "importance"
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("EEG Features")
    plt.title("Top 20 EEG Features - Random Forest")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "top_20_eeg_features.png",
        dpi=300
    )

    plt.close()

    # Frequency band importance
    plt.figure(figsize=(9, 5))

    plt.bar(
        band_importance["band"],
        band_importance["percentage"]
    )

    plt.xlabel("Frequency Band")
    plt.ylabel("Importance (%)")
    plt.title("EEG Frequency Band Importance")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "frequency_band_importance.png",
        dpi=300
    )

    plt.close()

    # Top 15 EEG channels
    top_channels = channel_importance.head(15).sort_values(
        "importance"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_channels["channel"],
        top_channels["importance"]
    )

    plt.xlabel("Total Feature Importance")
    plt.ylabel("EEG Channel")
    plt.title("Top 15 EEG Channels - Random Forest")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "top_15_eeg_channels.png",
        dpi=300
    )

    plt.close()

    print("\nAll graphs saved successfully!")


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    print("\nEEG FEATURE IMPORTANCE ANALYSIS")
    print("=" * 55)

    features, importance = load_model_and_features()

    data = create_importance_table(
        features,
        importance
    )

    band_importance, channel_importance = (
        aggregate_importance(data)
    )

    print("\nTOP 20 EEG FEATURES")
    print(data.head(20).to_string(index=False))

    print("\nFREQUENCY BAND IMPORTANCE")
    print(band_importance.to_string(index=False))

    print("\nTOP 15 EEG CHANNELS")
    print(channel_importance.head(15).to_string(index=False))

    save_results(
        data,
        band_importance,
        channel_importance
    )

    generate_plots(
        data,
        band_importance,
        channel_importance
    )

    print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
