
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data_loader import load_dataset, identify_features
from src.model_pipelines import build_preprocessor


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "results" / "splits" / "subject_split.json"

MODEL_DIR = ROOT / "results" / "models"
METRIC_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

RANDOM_STATE = 42

LABEL_MAPPING = {
    "NW": 0,
    "LW": 1,
    "MW": 2,
    "HW": 3
}

CLASS_NAMES = ["NW", "LW", "MW", "HW"]


# --------------------------------------------------
# 2. LOAD SAVED PARTICIPANT SPLIT
# --------------------------------------------------

def load_participant_split():

    with open(SPLIT_PATH, "r") as file:
        split = json.load(file)

    return split


# --------------------------------------------------
# 3. DEFINE EXPERIMENTS
# --------------------------------------------------

def get_experiments(df):

    absolute, relative, combined = identify_features(df)

    return {
        "LR_absolute_log": {
            "features": absolute,
            "type": "absolute",
            "setting": "main"
        },

        "LR_absolute_scaled": {
            "features": absolute,
            "type": "absolute",
            "setting": "ablation"
        },

        "LR_relative_scaled": {
            "features": relative,
            "type": "relative",
            "setting": "main"
        },

        "LR_combined_log": {
            "features": combined,
            "type": "combined",
            "setting": "main"
        },

        "LR_combined_scaled": {
            "features": combined,
            "type": "combined",
            "setting": "ablation"
        }
    }


# --------------------------------------------------
# 4. TRAIN AND EVALUATE
# --------------------------------------------------

def train_experiment(
    name,
    config,
    train_df,
    test_df,
    full_df
):

    print("\n" + "=" * 60)
    print(f"TRAINING: {name}")
    print("=" * 60)

    columns = config["features"]

    X_train = train_df[columns]
    X_test = test_df[columns]

    y_train = train_df["workload"].map(LABEL_MAPPING)
    y_test = test_df["workload"].map(LABEL_MAPPING)

    groups_train = train_df["subject_id"]

    # Preprocessing is fitted inside each CV fold.
    preprocessor = build_preprocessor(
        full_df,
        config["type"],
        config["setting"]
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessor),

        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=3000,
            random_state=RANDOM_STATE
        ))
    ])

    # Subject-wise cross-validation
    cv = GroupKFold(n_splits=5)

    parameter_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    print("\nRunning subject-wise cross-validation...")

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_model = search.best_estimator_

    print("\nBest parameters:", search.best_params_)

    print(
        "Best CV Macro F1:",
        round(search.best_score_, 4)
    )

    # Final evaluation on unseen participants
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    balanced_acc = balanced_accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    print("\nTEST RESULTS")
    print("-" * 40)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3]
    )

    # Save trained pipeline
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        MODEL_DIR / f"{name}.joblib"
    )

    # Save confusion matrix
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        METRIC_DIR / f"{name}_confusion_matrix.csv"
    )

    return {
        "model": name,
        "features": config["type"],
        "preprocessing": config["setting"],
        "best_C": search.best_params_["classifier__C"],
        "cv_macro_f1": search.best_score_,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Loading EEG dataset...")

    df = load_dataset()

    split = load_participant_split()

    train_subjects = split["training_subjects"]
    test_subjects = split["testing_subjects"]

    train_df = df[
        df["subject_id"].isin(train_subjects)
    ].copy()

    test_df = df[
        df["subject_id"].isin(test_subjects)
    ].copy()

    # Verify participant separation
    assert set(train_df["subject_id"]).isdisjoint(
        set(test_df["subject_id"])
    )

    experiments = get_experiments(df)

    results = []

    for name, config in experiments.items():

        result = train_experiment(
            name,
            config,
            train_df,
            test_df,
            df
        )

        results.append(result)

    # Save comparison table
    comparison = pd.DataFrame(results)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        METRIC_DIR / "logistic_regression_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION EXPERIMENTS COMPLETED")
    print("=" * 60)

    print(
        comparison[
            ["model", "accuracy", "macro_f1", "balanced_accuracy"]
        ].to_string(index=False)
    )

    print("\nAll models and results saved successfully!")


if __name__ == "__main__":
    main()
