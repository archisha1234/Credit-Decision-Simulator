"""Unit tests for credit decision simulation and calibration helpers."""

import unittest
import numpy as np

from src.calibration import predict_calibrated_pd, probabilities_to_logits
from src.simulator import simulate_decision


class _DummyEstimator:
    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, x):
        p = self._probs[: len(x)]
        return np.column_stack([1.0 - p, p])


class TestSimulator(unittest.TestCase):
    def test_approve_optimal_exposure(self):
        exposures = [25000, 50000, 75000, 100000, 150000]
        results, rec = simulate_decision(
            default_probability=0.04,
            exposure_levels=exposures,
            lgd=0.45,
            revenue_rate=0.08,
            capital_rate=0.03,
            risk_threshold=0.15,
        )
        self.assertEqual(len(results), len(exposures))
        self.assertEqual(rec["decision"], "APPROVE")
        self.assertTrue(rec["within_risk_limit"])
        self.assertGreater(rec["expected_value"], 0)
        best_ev = max(r["expected_value"] for r in results)
        self.assertAlmostEqual(rec["expected_value"], best_ev)

    def test_decline_above_risk_threshold(self):
        _, rec = simulate_decision(
            default_probability=0.20,
            exposure_levels=[25000, 50000],
            risk_threshold=0.15,
        )
        self.assertEqual(rec["decision"], "DECLINE")
        self.assertEqual(rec["exposure"], 0)
        self.assertFalse(rec["within_risk_limit"])

    def test_decline_when_expected_value_non_positive(self):
        _, rec = simulate_decision(
            default_probability=0.14,
            exposure_levels=[25000, 50000],
            lgd=0.80,
            revenue_rate=0.05,
            capital_rate=0.03,
            risk_threshold=0.15,
        )
        self.assertEqual(rec["decision"], "DECLINE")
        self.assertEqual(rec["exposure"], 0)

    def test_invalid_exposure_levels_raise(self):
        with self.assertRaises(ValueError):
            simulate_decision(0.05, [])
        with self.assertRaises(ValueError):
            simulate_decision(0.05, [0, -100])


class TestCalibrationHelpers(unittest.TestCase):
    def test_probabilities_to_logits_midpoint_and_clipping(self):
        logits = probabilities_to_logits([0.0, 0.5, 1.0], eps=1e-6)
        self.assertTrue(np.all(np.isfinite(logits)))
        self.assertAlmostEqual(logits[1], 0.0, places=9)
        self.assertAlmostEqual(logits[0], -logits[2], places=9)

    def test_predict_calibrated_pd(self):
        model = _DummyEstimator([0.2, 0.8])
        calibrator = _DummyEstimator([0.1, 0.7])
        pd_preds = predict_calibrated_pd(model, calibrator, np.zeros((2, 3)))
        np.testing.assert_allclose(pd_preds, [0.1, 0.7])


if __name__ == "__main__":
    unittest.main()
