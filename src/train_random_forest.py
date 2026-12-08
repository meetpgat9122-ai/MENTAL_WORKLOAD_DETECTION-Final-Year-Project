
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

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


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "results/splits/subject_split.json"

MODEL_DIR = ROOT / "results/models"
METRIC_DIR = ROOT / "results/metrics"
IMPORTANCE_DIR = ROOT / "results/figures"

RANDOM_STATE = 42

LABEL_MAPPING = {
    "NW": 0,
    "LW": 1,
    "MW": 2,
    "HW": 3
}

CLASS_NAMES = ["NW", "LW", "MW", "HW"]


# --------------------------------------------------
# 2. DEFINE FEATURE EXPERIMENTS
# --------------------------------------------------

def get_experiments(df):

    absolute, relative, combined = identify_features(df)

    return {
        "RF_absolute": absolute,
        "RF_relative": relative,
        "RF_combined": combined
    }


# --------------------------------------------------
# 3. TRAIN AND EVALUATE
# --------------------------------------------------

def train_experiment(name, columns, train_df, test_df):

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    X_train = train_df[columns]
    X_test = test_df[columns]

    y_train = train_df["workload"].map(LABEL_MAPPING)
    y_test = test_df["workload"].map(LABEL_MAPPING)

    groups_train = train_df["subject_id"]

    # Random Forest does not require feature scaling
    model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    # Subject-wise cross-validation
    cv = GroupKFold(n_splits=5)

    parameter_grid = {
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5],
        "class_weight": [None, "balanced"]
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_grid,
        n_iter=12,
        scoring="f1_macro",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    print("\nRunning subject-wise hyperparameter tuning...")

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_model = search.best_estimator_

    print("\nBest parameters:", search.best_params_)
    print("Best CV Macro F1:", round(search.best_score_, 4))

    # Test evaluation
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

    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3]
    )

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        METRIC_DIR / f"{name}_confusion_matrix.csv"
    )

    joblib.dump(
        best_model,
        MODEL_DIR / f"{name}.joblib"
    )

    # Save feature importance
    importance = pd.DataFrame({
        "feature": columns,
        "importance": best_model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        METRIC_DIR / f"{name}_feature_importance.csv",
        index=False
    )

    return {
        "model": name,
        "features": name.replace("RF_", ""),
        "best_parameters": str(search.best_params_),
        "cv_macro_f1": search.best_score_,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# --------------------------------------------------
# 4. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Loading EEG dataset...")

    df = load_dataset()

    with open(SPLIT_PATH, "r") as file:
        split = json.load(file)

    train_df = df[
        df["subject_id"].isin(split["training_subjects"])
    ].copy()

    test_df = df[
        df["subject_id"].isin(split["testing_subjects"])
    ].copy()

    # Verify no participant leakage
    assert set(train_df["subject_id"]).isdisjoint(
        set(test_df["subject_id"])
    )

    experiments = get_experiments(df)

    results = []

    for name, columns in experiments.items():

        result = train_experiment(
            name,
            columns,
            train_df,
            test_df
        )

        results.append(result)

    comparison = pd.DataFrame(results)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        METRIC_DIR / "random_forest_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("RANDOM FOREST EXPERIMENTS COMPLETED")
    print("=" * 60)

    print(
        comparison[
            ["model", "accuracy", "macro_f1", "balanced_accuracy"]
        ].to_string(index=False)
    )

    print("\nAll Random Forest results saved successfully!")


if __name__ == "__main__":
    main()
