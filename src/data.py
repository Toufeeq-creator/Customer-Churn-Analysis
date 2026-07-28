"""Generate synthetic customer churn dataset."""

import numpy as np
import pandas as pd


def generate_churn_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    tenure = rng.integers(1, 72, size=n_samples)
    monthly_charges = rng.normal(65, 20, size=n_samples).clip(18, 120)
    total_charges = monthly_charges * tenure + rng.normal(0, 50, size=n_samples)
    total_charges = total_charges.clip(0)

    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "None"], size=n_samples, p=[0.35, 0.45, 0.20])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.15, 0.25, 0.25],
    )
    support_calls = rng.poisson(1.2, size=n_samples)

    churn_prob = (
        0.08
        + 0.004 * support_calls
        + 0.002 * (monthly_charges - 50)
        + 0.003 * np.maximum(0, 24 - tenure)
        + np.where(contract == "Month-to-month", 0.25, 0)
        + np.where(contract == "One year", 0.08, 0)
        + np.where(internet == "Fiber optic", 0.12, 0)
        + np.where(payment == "Electronic check", 0.10, 0)
    ).clip(0.02, 0.95)

    churned = rng.binomial(1, churn_prob)

    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(1, n_samples + 1)],
            "tenure_months": tenure,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "contract": contract,
            "internet_service": internet,
            "payment_method": payment,
            "support_calls": support_calls,
            "churned": churned,
        }
    )
