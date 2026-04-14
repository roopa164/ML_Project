import json
from pathlib import Path

import pandas as pd

from churn_project.config import TrainingConfig
from churn_project.data import prepare_dataset
from churn_project.train import train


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


def test_train_persists_metrics_and_candidate_results(tmp_path: Path):
    rows = []
    for index in range(12):
        rows.append(
            {
                "gender": "Female" if index % 2 == 0 else "Male",
                "SeniorCitizen": index % 2,
                "Partner": "Yes" if index % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": 6 + index,
                "PhoneService": "Yes",
                "MultipleLines": "Yes" if index % 2 == 0 else "No",
                "InternetService": "Fiber optic" if index % 2 == 0 else "DSL",
                "OnlineSecurity": "No" if index % 2 == 0 else "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No" if index % 2 == 0 else "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month" if index < 6 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if index < 6 else "Credit card (automatic)",
                "MonthlyCharges": 70.0 + index,
                "TotalCharges": 700.0 + (index * 50),
                "Churn": "Yes" if index < 6 else "No",
            }
        )

    csv_path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    config = TrainingConfig(
        input_path=csv_path,
        artifact_dir=tmp_path / "artifacts",
        test_size=0.25,
    )
    result = train(config, csv_path)

    assert config.model_path.exists()
    assert config.metrics_path.exists()
    assert set(result["candidate_results"]) == {"logistic_regression", "random_forest"}

    saved_payload = json.loads(config.metrics_path.read_text())
    assert saved_payload["best_model"] in {"logistic_regression", "random_forest"}
