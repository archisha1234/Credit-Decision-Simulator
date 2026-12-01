"""Train and calibrate the XGBoost credit default model."""

import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

try:
    from .calibration import (
        DEFAULT_CALIBRATOR_PATH,
        DEFAULT_DATA_PATH,
        DEFAULT_MODEL_PATH,
        probabilities_to_logits,
    )
except ImportError:
    from calibration import (
        DEFAULT_CALIBRATOR_PATH,
        DEFAULT_DATA_PATH,
        DEFAULT_MODEL_PATH,
        probabilities_to_logits,
    )

DATA_PATH = DEFAULT_DATA_PATH
MODEL_PATH = DEFAULT_MODEL_PATH
CALIBRATOR_PATH = DEFAULT_CALIBRATOR_PATH


def load_data(data_path=DATA_PATH):
    """Load training data and build the preprocessing transformer."""
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")

    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = df["TARGET"]

    missing_ratio = X.isnull().mean()
    high_missing = missing_ratio[missing_ratio > 0.80].index
    X = X.drop(columns=high_missing)

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numerical_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                ]),
                categorical_cols,
            ),
        ]
    )

    return X, y, preprocessor


def train_model(
    data_path=DATA_PATH,
    model_path=MODEL_PATH,
    calibrator_path=CALIBRATOR_PATH,
):
    """Train the model, fit Platt calibration, evaluate, and save artifacts."""
    X, y, preprocessor = load_data(data_path=data_path)
    print(f"Default rate: {y.mean():.2%}")

    # 60% training, 20% calibration, 20% final test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()
    scale_pos_weight = negative / positive

    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    print("\nTraining model...")
    pipeline.fit(X_train, y_train)

    # Platt scaling on calibration logits
    calibration_raw = pipeline.predict_proba(X_cal)[:, 1]
    calibration_logit = probabilities_to_logits(calibration_raw)

    calibrator = LogisticRegression()
    calibrator.fit(calibration_logit.reshape(-1, 1), y_cal)

    # Evaluate on untouched final test set
    raw_probabilities = pipeline.predict_proba(X_test)[:, 1]
    test_logit = probabilities_to_logits(raw_probabilities)
    calibrated_probabilities = calibrator.predict_proba(
        test_logit.reshape(-1, 1)
    )[:, 1]

    roc_auc = roc_auc_score(y_test, calibrated_probabilities)
    pr_auc = average_precision_score(y_test, calibrated_probabilities)
    brier = brier_score_loss(y_test, calibrated_probabilities)

    print("\n===== MODEL RESULTS =====")
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"Brier   : {brier:.4f}")
    print(f"Test actual default rate: {y_test.mean():.2%}")
    print(f"Mean calibrated probability: {calibrated_probabilities.mean():.2%}")

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(pipeline, model_path)
    joblib.dump(calibrator, calibrator_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Calibrator saved to: {calibrator_path}")


if __name__ == "__main__":
    train_model()
