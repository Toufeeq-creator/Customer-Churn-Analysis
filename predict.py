"""Score new customers for churn risk."""

import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "output" / "churn_model.joblib"


def predict_churn(customers: pd.DataFrame) -> pd.DataFrame:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run main.py first.")

    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(customers)[:, 1]
    predictions = model.predict(customers)

    result = customers.copy()
    result["churn_probability"] = probabilities.round(3)
    result["churn_prediction"] = predictions
    result["risk_level"] = pd.cut(
        probabilities,
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
    )
    return result.sort_values("churn_probability", ascending=False)


def main() -> None:
    data_path = Path(__file__).parent / "data" / "customers.csv"
    if not data_path.exists():
        print("No data found. Run main.py first.")
        sys.exit(1)

    df = pd.read_csv(data_path)
    features = df.drop(columns=["customer_id", "churned"], errors="ignore")
    scored = predict_churn(features)
    scored.insert(0, "customer_id", df["customer_id"])

    top_at_risk = scored.head(10)[
        ["customer_id", "tenure_months", "monthly_charges", "contract", "churn_probability", "risk_level"]
    ]

    print("Top 10 customers at risk of churn:\n")
    print(top_at_risk.to_string(index=False))


if __name__ == "__main__":
    main()
