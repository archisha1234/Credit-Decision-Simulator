"""Generate SHAP explanations for individual customer credit predictions."""

import argparse
import joblib
import pandas as pd
import shap

try:
    from .calibration import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH
except ImportError:
    from calibration import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH

DATA_PATH = DEFAULT_DATA_PATH
MODEL_PATH = DEFAULT_MODEL_PATH


def explain_customer(
    customer_index=0,
    top_n=10,
    model=None,
    df=None,
    model_path=MODEL_PATH,
    data_path=DATA_PATH,
):
    """Return customer ID and top SHAP feature contributions."""
    if model is None:
        model = joblib.load(model_path)
    if df is None:
        df = pd.read_csv(data_path)

    customer = df.iloc[[customer_index]]
    customer_id = customer["SK_ID_CURR"].iloc[0]
    X = customer.drop(columns=["TARGET", "SK_ID_CURR"])

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]

    X_transformed = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = shap_values[0]

    clean_feature_names = [
        name.split("__", 1)[-1] for name in feature_names
    ]

    explanation = pd.DataFrame({
        "feature": clean_feature_names,
        "shap_value": shap_values,
    })
    explanation["impact"] = explanation["shap_value"].abs()
    explanation = explanation.sort_values("impact", ascending=False).head(top_n)

    return customer_id, explanation


def main():
    parser = argparse.ArgumentParser(
        description="Explain a customer's credit risk prediction with SHAP."
    )
    parser.add_argument(
        "--customer-index",
        type=int,
        default=0,
        help="Row index of the customer in the dataset (default: 0).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top features to display (default: 10).",
    )
    args = parser.parse_args()

    customer_id, explanation = explain_customer(
        customer_index=args.customer_index,
        top_n=args.top_n,
    )

    print("\n===== SHAP EXPLANATION =====")
    print(f"Customer ID: {customer_id}")

    for _, row in explanation.iterrows():
        direction = (
            "increases risk" if row["shap_value"] > 0 else "decreases risk"
        )
        print(
            f"{row['feature']:<35} "
            f"{row['shap_value']:>10.4f}  "
            f"-> {direction}"
        )


if __name__ == "__main__":
    main()
