from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

from churn_project.config import ARTIFACT_DIR


class ModelLoadError(RuntimeError):
    """Raised when a saved model cannot be loaded safely."""


def load_model(model_path: str | Path = ARTIFACT_DIR / "model.joblib"):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(
            "Model artifact could not be loaded. This often happens when the saved model was "
            "created with a different scikit-learn/joblib version. Retrain the model with "
            "`PYTHONPATH=src python3 -m churn_project.train --input data/raw/telecom_churn.csv` "
            f"and try again. Current scikit-learn version: {sklearn.__version__}."
        ) from exc


def predict_records(records: list[dict[str, Any]], model_path: str | Path = ARTIFACT_DIR / "model.joblib") -> list[dict[str, float | int]]:
    model = load_model(model_path)
    frame = pd.DataFrame(records)
    probabilities = model.predict_proba(frame)[:, 1]
    labels = (probabilities >= 0.5).astype(int)

    predictions: list[dict[str, float | int]] = []
    for label, probability in zip(labels, probabilities, strict=True):
        predictions.append(
            {
                "churn_prediction": int(label),
                "churn_probability": round(float(probability), 6),
            }
        )
    return predictions
