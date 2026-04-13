from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = BASE_DIR / "artifacts"


@dataclass(slots=True)
class TrainingConfig:
    target_column: str = "Churn"
    test_size: float = 0.2
    random_state: int = 42
    artifact_dir: Path = ARTIFACT_DIR
    model_filename: str = "model.joblib"
    metrics_filename: str = "metrics.json"
    numeric_features: list[str] = field(
        default_factory=lambda: [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
        ]
    )
    categorical_features: list[str] = field(
        default_factory=lambda: [
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ]
    )

    @property
    def model_path(self) -> Path:
        return self.artifact_dir / self.model_filename

    @property
    def metrics_path(self) -> Path:
        return self.artifact_dir / self.metrics_filename

