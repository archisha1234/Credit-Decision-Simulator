"""Evaluate raw vs. Platt-calibrated probability predictions on the test split."""

import joblib
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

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


def evaluate_calibration():
    """Compute Brier scores and decile calibration statistics on the test set."""
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = df["TARGET"]

    # Same 80/20 split used during model training
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = joblib.load(MODEL_PATH)
    calibrator = joblib.load(CALIBRATOR_PATH)

    raw_prob = model.predict_proba(X_test)[:, 1]
    raw_logit = probabilities_to_logits(raw_prob)
    calibrated_prob = calibrator.predict_proba(raw_logit.reshape(-1, 1))[:, 1]

    print("\n===== CALIBRATION EVALUATION =====")
    print(f"Test customers: {len(y_test)}")
    print(f"Actual default rate: {y_test.mean():.2%}")

    print("\n--- Raw Model ---")
    print(f"Mean predicted probability: {raw_prob.mean():.2%}")
    print(f"Brier score: {brier_score_loss(y_test, raw_prob):.4f}")

    print("\n--- Calibrated Model ---")
    print(f"Mean predicted probability: {calibrated_prob.mean():.2%}")
    print(f"Brier score: {brier_score_loss(y_test, calibrated_prob):.4f}")

    results = pd.DataFrame({
        "actual": y_test.values,
        "predicted": calibrated_prob,
    })
    results["bucket"] = pd.qcut(
        results["predicted"], q=10, duplicates="drop"
    )

    calibration_table = (
        results
        .groupby("bucket", observed=True)
        .agg(
            customers=("actual", "size"),
            mean_predicted=("predicted", "mean"),
            actual_default_rate=("actual", "mean"),
        )
    )

    print("\n===== CALIBRATION BY DECILE =====")
    print(calibration_table.to_string())


if __name__ == "__main__":
    evaluate_calibration()
