import pandas as pd

from churn_project.config import TrainingConfig
from churn_project.data import prepare_dataset


def test_prepare_dataset_converts_target_values():
    df = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.5,
                "TotalCharges": "1200.3",
                "Churn": "Yes",
            }
        ]
    )

    X, y = prepare_dataset(df, TrainingConfig())

    assert X.shape == (1, 19)
    assert y.iloc[0] == 1

