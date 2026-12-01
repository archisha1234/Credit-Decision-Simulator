"""Run a credit exposure decision simulation for a single customer."""

import argparse
import joblib
import pandas as pd

try:
    from .calibration import (
        DEFAULT_CALIBRATOR_PATH,
        DEFAULT_DATA_PATH,
        DEFAULT_MODEL_PATH,
        predict_calibrated_pd,
    )
    from .simulator import DEFAULT_EXPOSURE_LEVELS, simulate_decision
except ImportError:
    from calibration import (
        DEFAULT_CALIBRATOR_PATH,
        DEFAULT_DATA_PATH,
        DEFAULT_MODEL_PATH,
        predict_calibrated_pd,
    )
    from simulator import DEFAULT_EXPOSURE_LEVELS, simulate_decision

DATA_PATH = DEFAULT_DATA_PATH
MODEL_PATH = DEFAULT_MODEL_PATH
CALIBRATOR_PATH = DEFAULT_CALIBRATOR_PATH


def run_decision(
    customer_index=10000,
    exposure_levels=DEFAULT_EXPOSURE_LEVELS,
    lgd=0.45,
    revenue_rate=0.08,
    capital_rate=0.03,
    risk_threshold=0.15,
):
    """Score a customer and simulate credit exposure decisions."""
    model = joblib.load(MODEL_PATH)
    calibrator = joblib.load(CALIBRATOR_PATH)
    df = pd.read_csv(DATA_PATH)

    customer = df.iloc[[customer_index]]
    customer_id = customer["SK_ID_CURR"].iloc[0]
    X = customer.drop(columns=["TARGET", "SK_ID_CURR"])

    default_probability = float(
        predict_calibrated_pd(model, calibrator, X)[0]
    )

    results, recommendation = simulate_decision(
        default_probability,
        exposure_levels,
        lgd=lgd,
        revenue_rate=revenue_rate,
        capital_rate=capital_rate,
        risk_threshold=risk_threshold,
    )

    return customer_id, default_probability, results, recommendation


def main():
    parser = argparse.ArgumentParser(
        description="Simulate a credit decision for a customer row."
    )
    parser.add_argument(
        "--customer-index",
        type=int,
        default=10000,
        help="Row index of the customer in the dataset (default: 10000).",
    )
    args = parser.parse_args()

    customer_id, default_probability, results, recommendation = run_decision(
        customer_index=args.customer_index
    )

    print("\n===== CUSTOMER =====")
    print(f"Customer ID: {customer_id}")
    print(f"Predicted Default Probability: {default_probability:.2%}")

    print("\n===== DECISION SIMULATION =====")
    for r in results:
        print(
            f"₹{r['exposure']:>7,.0f} | "
            f"Loss: ₹{r['expected_loss']:>8,.2f} | "
            f"Capital: ₹{r['capital_cost']:>8,.2f} | "
            f"Value: ₹{r['expected_value']:>9,.2f} | "
            f"Risk OK: {r['within_risk_limit']}"
        )

    print("\n===== RECOMMENDATION =====")
    print(f"Decision: {recommendation['decision']}")

    if recommendation["decision"] == "APPROVE":
        print(f"Recommended Exposure: ₹{recommendation['exposure']:,.0f}")
        print(f"Expected Loss: ₹{recommendation['expected_loss']:,.2f}")
        print(f"Expected Value: ₹{recommendation['expected_value']:,.2f}")
        print(f"Capital Cost: ₹{recommendation['capital_cost']:,.2f}")
    else:
        print("No exposure approved.")


if __name__ == "__main__":
    main()
