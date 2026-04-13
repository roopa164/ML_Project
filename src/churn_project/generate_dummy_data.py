from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def generate_dummy_telecom_data(rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    gender = rng.choice(["Female", "Male"], size=rows)
    senior = rng.choice([0, 1], size=rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=rows, p=[0.52, 0.48])
    dependents = rng.choice(["Yes", "No"], size=rows, p=[0.32, 0.68])
    tenure = rng.integers(1, 73, size=rows)
    phone_service = rng.choice(["Yes", "No"], size=rows, p=[0.91, 0.09])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=rows, p=[0.44, 0.56]),
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=rows,
        p=[0.34, 0.5, 0.16],
    )

    def service_feature(prob_yes: float, no_service_value: str = "No internet service") -> np.ndarray:
        values = rng.choice(["Yes", "No"], size=rows, p=[prob_yes, 1 - prob_yes])
        return np.where(internet_service == "No", no_service_value, values)

    online_security = service_feature(0.33)
    online_backup = service_feature(0.42)
    device_protection = service_feature(0.41)
    tech_support = service_feature(0.31)
    streaming_tv = service_feature(0.49)
    streaming_movies = service_feature(0.47)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=rows,
        p=[0.56, 0.22, 0.22],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=rows, p=[0.61, 0.39])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=rows,
        p=[0.34, 0.2, 0.23, 0.23],
    )

    monthly_charges = (
        20
        + senior * 5
        + np.where(phone_service == "Yes", 15, 0)
        + np.where(multiple_lines == "Yes", 8, 0)
        + np.where(internet_service == "DSL", 25, 0)
        + np.where(internet_service == "Fiber optic", 45, 0)
        + np.where(streaming_tv == "Yes", 10, 0)
        + np.where(streaming_movies == "Yes", 10, 0)
        + rng.normal(0, 6, size=rows)
    )
    monthly_charges = np.clip(monthly_charges, 18, 140).round(2)

    contract_discount = np.select(
        [contract == "Month-to-month", contract == "One year", contract == "Two year"],
        [1.0, 0.93, 0.88],
        default=1.0,
    )
    total_charges = (monthly_charges * tenure * contract_discount + rng.normal(0, 30, size=rows)).round(2)
    total_charges = np.clip(total_charges, 20, None)

    churn_signal = (
        1.2 * (contract == "Month-to-month").astype(float)
        + 0.9 * (internet_service == "Fiber optic").astype(float)
        + 0.7 * (payment_method == "Electronic check").astype(float)
        + 0.45 * (paperless_billing == "Yes").astype(float)
        + 0.35 * senior.astype(float)
        - 0.045 * tenure.astype(float)
        - 0.8 * (contract == "Two year").astype(float)
        - 0.4 * (tech_support == "Yes").astype(float)
        - 0.35 * (online_security == "Yes").astype(float)
        + rng.normal(0, 0.55, size=rows)
        - 0.8
    )
    churn_probability = sigmoid(churn_signal)
    churn = np.where(rng.random(rows) < churn_probability, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": [f"CUST{idx:05d}" for idx in range(1, rows + 1)],
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate dummy telecom churn dataset")
    parser.add_argument("--rows", type=int, default=1000, help="Number of rows to generate")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/telecom_churn.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = generate_dummy_telecom_data(rows=args.rows, random_state=args.random_state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} rows at {args.output}")


if __name__ == "__main__":
    main()

