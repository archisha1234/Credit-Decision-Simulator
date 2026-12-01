"""Shared probability calibration and path constants for credit scoring."""

import numpy as np

DEFAULT_DATA_PATH = "data/application_train.csv"
DEFAULT_MODEL_PATH = "src/credit_model.pkl"
DEFAULT_CALIBRATOR_PATH = "src/calibrator.pkl"
DEFAULT_EPS = 1e-6


def probabilities_to_logits(probabilities, eps=DEFAULT_EPS):
    """Convert probabilities to clipped log-odds (logits) for Platt scaling."""
    clipped = np.clip(np.asarray(probabilities, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def predict_calibrated_pd(model, calibrator, features, eps=DEFAULT_EPS):
    """Predict Platt-calibrated probabilities of default for feature rows."""
    raw_probabilities = model.predict_proba(features)[:, 1]
    logits = probabilities_to_logits(raw_probabilities, eps=eps)
    return calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
