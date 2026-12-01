"""Evaluate approval rates and exposures across risk thresholds."""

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


def evaluate_decisions(
    sample_size=1000,
    thresholds=(0.05, 0.10, 0.15, 0.20),
    exposure_levels=DEFAULT_EXPOSURE_LEVELS,
):
    """Run threshold sensitivity evaluation over a sampled cohort."""
    model = joblib.load(MODEL_PATH)
    calibrator = joblib.load(CALIBRATOR_PATH)
    df = pd.read_csv(DATA_PATH)

    sample = df.sample(n=sample_size, random_state=42)
    actual_default_rate = sample["TARGET"].mean()
    print(f"Actual default rate in sample: {actual_default_rate:.2%}")

    X_sample = sample.drop(columns=["TARGET", "SK_ID_CURR"])
    calibrated_pds = predict_calibrated_pd(model, calibrator, X_sample)

    customers_df = pd.DataFrame({
        "customer_id": sample["SK_ID_CURR"].values,
        "default_probability": calibrated_pds,
    })

    print("\n==============================================")
    print("       RISK THRESHOLD SENSITIVITY")
    print("==============================================")

    for threshold in thresholds:
        decisions = []
        for _, customer in customers_df.iterrows():
            default_probability = customer["default_probability"]
            _, recommendation = simulate_decision(
                default_probability,
                exposure_levels,
                lgd=0.45,
                revenue_rate=0.08,
                capital_rate=0.03,
                risk_threshold=threshold,
            )
            decisions.append({
                "customer_id": customer["customer_id"],
                "default_probability": default_probability,
                "decision": recommendation["decision"],
                "recommended_exposure": recommendation["exposure"],
            })

        results_df = pd.DataFrame(decisions)
        approved = results_df[results_df["decision"] == "APPROVE"]
        declined = results_df[results_df["decision"] == "DECLINE"]

        approval_rate = (results_df["decision"] == "APPROVE").mean()
        decline_rate = (results_df["decision"] == "DECLINE").mean()

        print(f"\n===== RISK THRESHOLD: {threshold:.0%} =====")
        print(f"Approval rate: {approval_rate:.2%}")
        print(f"Decline rate: {decline_rate:.2%}")

        if len(approved) > 0:
            print(
                f"Average approved exposure: "
                f"₹{approved['recommended_exposure'].mean():,.2f}"
            )
            print(
                f"Approved customer avg risk: "
                f"{approved['default_probability'].mean():.2%}"
            )
            print("\nExposure Distribution:")
            print(
                approved["recommended_exposure"]
                .value_counts()
                .sort_index()
            )
        else:
            print("No approved customers.")

        if len(declined) > 0:
            print(
                f"Declined customer avg risk: "
                f"{declined['default_probability'].mean():.2%}"
            )


if __name__ == "__main__":
    evaluate_decisions()
