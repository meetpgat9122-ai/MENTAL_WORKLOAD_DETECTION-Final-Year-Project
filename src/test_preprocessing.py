
import json

from pathlib import Path

from src.data_loader import load_dataset, identify_features
from src.model_pipelines import build_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = (
    PROJECT_ROOT / "results" / "splits" / "subject_split.json"
)


def main():

    print("Loading dataset...")

    df = load_dataset()

    # Load saved participant split
    with open(SPLIT_PATH, "r") as file:
        split_info = json.load(file)

    train_subjects = split_info["training_subjects"]
    test_subjects = split_info["testing_subjects"]

    train_df = df[df["subject_id"].isin(train_subjects)]
    test_df = df[df["subject_id"].isin(test_subjects)]

    absolute, relative, combined = identify_features(df)

    experiments = {
        "absolute": absolute,
        "relative": relative,
        "combined": combined
    }

    print("\nTesting preprocessing pipelines")
    print("=" * 50)

    for feature_type, columns in experiments.items():

        X_train = train_df[columns]
        X_test = test_df[columns]

        for setting in ["main", "ablation"]:

            if feature_type == "relative" and setting == "ablation":
                continue

            print(f"\n{feature_type.upper()} - {setting.upper()}")

            preprocessor = build_preprocessor(
                df,
                feature_type,
                setting
            )

            # Fit ONLY on training data
            X_train_transformed = preprocessor.fit_transform(
                X_train
            )

            # Transform test data using training parameters
            X_test_transformed = preprocessor.transform(
                X_test
            )

            print("Training shape:", X_train_transformed.shape)
            print("Testing shape:", X_test_transformed.shape)

            print(
                "Training mean:",
                round(X_train_transformed.mean(), 4)
            )

            print(
                "Training std:",
                round(X_train_transformed.std(), 4)
            )

    print("\nAll preprocessing tests completed!")


if __name__ == "__main__":
    main()
