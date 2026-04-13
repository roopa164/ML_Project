from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from churn_project.config import TrainingConfig
from churn_project.data import load_dataset, prepare_dataset, split_dataset
from churn_project.features import build_preprocessor


def build_candidate_models(config: TrainingConfig) -> dict[str, Pipeline]:
    preprocessor = build_preprocessor(config)
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=config.random_state,
                )),
            ]
        ),
    }


def evaluate_model(model: Pipeline, X_test, y_test) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, predictions, output_dict=True)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "classification_report": report,
    }


def train(config: TrainingConfig, input_path: str | Path) -> dict:
    df = load_dataset(input_path)
    X, y = prepare_dataset(df, config)
    X_train, X_test, y_train, y_test = split_dataset(X, y, config)

    best_name = None
    best_model = None
    best_metrics = None

    for name, model in build_candidate_models(config).items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        if best_metrics is None or metrics["roc_auc"] > best_metrics["roc_auc"]:
            best_name = name
            best_model = model
            best_metrics = metrics

    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, config.model_path)

    payload = {
        "best_model": best_name,
        "target_column": config.target_column,
        "features": config.numeric_features + config.categorical_features,
        "training_environment": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "metrics": best_metrics,
    }
    config.metrics_path.write_text(json.dumps(payload, indent=2))
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train telecom churn model")
    parser.add_argument("--input", required=True, help="Path to CSV dataset")
    parser.add_argument("--target", default="Churn", help="Target column name")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size")
    parser.add_argument("--random-state", type=int, default=42, help="Random state")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        target_column=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    result = train(config, args.input)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
