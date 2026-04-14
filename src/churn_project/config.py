import os
from dataclasses import dataclass, field
from pathlib import Path


def _resolve_base_dir() -> Path:
    env_base_dir = os.getenv("CHURN_PROJECT_BASE_DIR")
    if env_base_dir:
        return Path(env_base_dir).expanduser().resolve()

    candidates = [
        Path.cwd(),
        Path("/app"),
        Path(__file__).resolve().parents[2],
    ]
    for candidate in candidates:
        if (candidate / "artifacts").exists() or (candidate / "data").exists():
            return candidate
    return Path.cwd()


BASE_DIR = _resolve_base_dir()
ARTIFACT_DIR = Path(os.getenv("CHURN_PROJECT_ARTIFACT_DIR", str(BASE_DIR / "artifacts"))).expanduser().resolve()
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"


@dataclass(slots=True)
class MLflowConfig:
    enabled: bool = True
    experiment_name: str = "telecom-churn-training"
    tracking_uri: str | None = None


@dataclass(slots=True)
class TrainingConfig:
    input_path: Path = RAW_DATA_DIR / "telecom_churn.csv"
    target_column: str = "Churn"
    test_size: float = 0.2
    random_state: int = 42
    artifact_dir: Path = ARTIFACT_DIR
    model_filename: str = "model.joblib"
    metrics_filename: str = "metrics.json"
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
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

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric_features + self.categorical_features
