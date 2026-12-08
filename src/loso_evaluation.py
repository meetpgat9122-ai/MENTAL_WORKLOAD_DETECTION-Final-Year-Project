
import ast
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.data_loader import load_dataset, identify_features
from src.model_pipelines import build_preprocessor


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "results" / "metrics"
MODEL_DIR = ROOT / "results" / "models"

LABEL_MAPPING = {
    "NW": 0,
    "LW": 1,
    "MW": 2,
    "HW": 3
}

CLASS_NAMES = ["NW", "LW", "MW", "HW"]


# --------------------------------------------------
# 2. LOAD PREVIOUSLY SELECTED PARAMETERS
# --------------------------------------------------

def load_best_parameters():

    lr_results = pd.read_csv(
        METRIC_DIR / "logistic_regression_comparison.csv"
    )

    svm_results = pd.read_csv(
        METRIC_DIR / "svm_comparison.csv"
    )

    rf_results = pd.read_csv(
        METRIC_DIR / "random_forest_comparison.csv"
    )

    lr_row = lr_results.loc[
        lr_results["model"] == "LR_absolute_log"
    ].iloc[0]

    svm_row = svm_results.loc[
        svm_results["model"] == "SVM_absolute_scaled"
    ].iloc[0]

    rf_row = rf_results.loc[
        rf_results["model"] == "RF_relative"
    ].iloc[0]

    rf_params = ast.literal_eval(
        rf_row["best_parameters"]
    )

    
svm_weight = str(svm_row["class_weight"]).strip()

if svm_weight in ("None", "nan", ""):
    svm_weight = None

elif svm_weight == "balanced":
    svm_weight = "balanced"

else:
    svm_weight = ast.literal_eval(svm_weight)


    return {
        "LR": {
            "C": float(lr_row["best_C"])
        },

        "SVM": {
            "C": float(svm_row["best_C"]),
            "gamma": svm_row["best_gamma"],
            "class_weight": svm_weight
        },

        "RF": rf_params
    }


# --------------------------------------------------
# 3. BUILD THE THREE BEST PIPELINES
# --------------------------------------------------

def build_models(df, params):

    absolute, relative, _ = identify_features(df)

    lr_pipeline = Pipeline([
        (
            "preprocessing",
            build_preprocessor(
                df, "absolute", "main"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=params["LR"]["C"],
                solver="lbfgs",
                max_iter=3000,
                random_state=42
            )
        )
    ])

    svm_pipeline = Pipeline([
        (
            "preprocessing",
            build_preprocessor(
                df, "absolute", "ablation"
            )
        ),
        (
            "classifier",
            SVC(
                kernel="rbf",
                C=params["SVM"]["C"],
                gamma=params["SVM"]["gamma"],
                class_weight=params["SVM"]["class_weight"],
                cache_size=500
            )
        )
    ])

    rf_pipeline = Pipeline([
        (
            "preprocessing",
            "passthrough"
        ),
        (
            "classifier",
            RandomForestClassifier(
                **params["RF"],
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    return {
        "Logistic_Regression": (
            lr_pipeline, absolute
        ),

        "SVM": (
            svm_pipeline, absolute
        ),

        "Random_Forest": (
            rf_pipeline, relative
        )
    }


# --------------------------------------------------
# 4. LEAVE ONE SUBJECT OUT
# --------------------------------------------------

def run_loso(df, model_name, pipeline, columns):

    print("\n" + "=" * 65)
    print("LOSO EVALUATION:", model_name)
    print("=" * 65)

    subjects = sorted(df["subject_id"].unique())

    all_true = []
    all_pred = []
    all_subjects = []

    subject_results = []

    for fold, held_out_subject in enumerate(subjects, 1):

        train_df = df[
            df["subject_id"] != held_out_subject
        ]

        test_df = df[
            df["subject_id"] == held_out_subject
        ]

        X_train = train_df[columns]
        X_test = test_df[columns]

        y_train = train_df["workload"].map(
            LABEL_MAPPING
        )

        y_test = test_df["workload"].map(
            LABEL_MAPPING
        )

        # Clone pipeline to ensure fresh model each fold
        from sklearn.base import clone

        model = clone(pipeline)

        # Fit exclusively on 39 training participants
        model.fit(X_train, y_train)

        # Predict the held-out participant
        y_pred = model.predict(X_test)

        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())

        all_subjects.extend(
            [held_out_subject] * len(y_test)
        )

        subject_results.append({
            "subject_id": held_out_subject,
            "accuracy": accuracy_score(
                y_test, y_pred
            ),
            "macro_f1": f1_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, y_pred
            )
        })

        print(
            f"Fold {fold:02d}/40 | "
            f"Subject: {held_out_subject} | "
            f"Accuracy: {accuracy_score(y_test, y_pred):.4f}"
        )

    # Overall pooled evaluation
    accuracy = accuracy_score(all_true, all_pred)

    balanced_acc = balanced_accuracy_score(
        all_true, all_pred
    )

    precision = precision_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_true,
        all_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        all_true,
        all_pred,
        labels=[0, 1, 2, 3]
    )

    print("\nOVERALL LOSO RESULTS")
    print("-" * 45)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        all_true,
        all_pred,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    return {
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "subject_results": subject_results,
        "predictions": pd.DataFrame({
            "subject_id": all_subjects,
            "actual": all_true,
            "predicted": all_pred
        })
    }


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

def save_results(results):

    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []

    for result in results:

        name = result["model"]

        summaries.append({
            key: value
            for key, value in result.items()
            if key in [
                "model",
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1"
            ]
        })

        # Save participant-wise metrics
        pd.DataFrame(
            result["subject_results"]
        ).to_csv(
            METRIC_DIR / f"LOSO_{name}_subjects.csv",
            index=False
        )

        # Save predictions
        result["predictions"].to_csv(
            METRIC_DIR / f"LOSO_{name}_predictions.csv",
            index=False
        )

        # Save confusion matrix
        pd.DataFrame(
            result["confusion_matrix"],
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        ).to_csv(
            METRIC_DIR / f"LOSO_{name}_confusion_matrix.csv"
        )

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        METRIC_DIR / "LOSO_model_comparison.csv",
        index=False
    )

    print("\nLOSO COMPARISON")
    print("=" * 65)

    print(comparison.to_string(index=False))

    print("\nAll LOSO results saved!")


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    print("Loading iNCog-EEG dataset...")

    df = load_dataset()

    params = load_best_parameters()

    models = build_models(df, params)

    results = []

    for name, (pipeline, columns) in models.items():

        result = run_loso(
            df,
            name,
            pipeline,
            columns
        )

        results.append(result)

    save_results(results)

    print("\n" + "=" * 65)
    print("ALL LOSO EXPERIMENTS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
