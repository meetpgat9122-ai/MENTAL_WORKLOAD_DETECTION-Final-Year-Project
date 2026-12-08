
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)

from src.data_loader import identify_features


# --------------------------------------------------
# 1. LOG TRANSFORMATION
# --------------------------------------------------

def safe_log10(X):

    X = np.asarray(X, dtype=float)

    if np.any(X < 0):
        raise ValueError(
            "Log transformation received negative values."
        )

    return np.log10(X + 1e-10)


# --------------------------------------------------
# 2. PREPROCESSING COMPONENTS
# --------------------------------------------------

def log_scaler():

    return Pipeline([
        (
            "log10",
            FunctionTransformer(
                safe_log10,
                validate=False
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])


def standard_scaler():

    return StandardScaler()


# --------------------------------------------------
# 3. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessor(df, feature_type, setting="main"):

    absolute, relative, combined = identify_features(df)

    if setting not in ["main", "ablation"]:
        raise ValueError(
            "Setting must be 'main' or 'ablation'."
        )

    # Absolute power
    if feature_type == "absolute":

        if setting == "main":
            return log_scaler()

        return standard_scaler()

    # Relative power
    elif feature_type == "relative":

        return standard_scaler()

    # Combined power
    elif feature_type == "combined":

        if setting == "main":

            return ColumnTransformer(
                transformers=[
                    (
                        "absolute",
                        log_scaler(),
                        absolute
                    ),
                    (
                        "relative",
                        StandardScaler(),
                        relative
                    )
                ],
                remainder="drop",
                verbose_feature_names_out=False
            )

        return standard_scaler()

    else:

        raise ValueError(
            f"Unknown feature type: {feature_type}"
        )


# --------------------------------------------------
# 4. RANDOM FOREST PREPROCESSING
# --------------------------------------------------

def build_tree_preprocessor():

    # Random Forest does not require scaling.
    return "passthrough"
