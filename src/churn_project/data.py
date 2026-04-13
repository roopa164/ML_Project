from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn_project.config import TrainingConfig
from churn_project.schema import normalize_target


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    return pd.read_csv(dataset_path)


def prepare_dataset(df: pd.DataFrame, config: TrainingConfig) -> tuple[pd.DataFrame, pd.Series]:
    if config.target_column not in df.columns:
        raise ValueError(f"Target column '{config.target_column}' not found in dataset")

    working_df = df.copy()
    working_df["TotalCharges"] = pd.to_numeric(working_df.get("TotalCharges"), errors="coerce")

    feature_columns = config.numeric_features + config.categorical_features
    missing_columns = [column for column in feature_columns if column not in working_df.columns]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    X = working_df[feature_columns].copy()
    y = working_df[config.target_column].map(normalize_target)
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    config: TrainingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

