from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from churn_project.config import MLflowConfig, TrainingConfig
from churn_project.data import load_dataset, prepare_dataset, split_dataset
from churn_project.features import build_preprocessor


@dataclass(slots=True)
class ModelSelectionResult:
    best_name: str
    best_model: Pipeline
    best_metrics: dict[str, Any]
    candidate_results: dict[str, dict[str, float]]


def get_mlflow():
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        return None
    return mlflow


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


def serialize_metric(value: Any) -> float:
    return round(float(value), 6)


def capture_training_environment() -> dict[str, str]:
    return {
        "python_version": sys.version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
    }


def summarize_candidate_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        "accuracy": metrics["accuracy"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
    }


def select_best_model(
    config: TrainingConfig,
    X_train,
    X_test,
    y_train,
    y_test,
) -> ModelSelectionResult:
    best_name = None
    best_model = None
    best_metrics = None
    candidate_results: dict[str, dict[str, float]] = {}

    for name, model in build_candidate_models(config).items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        candidate_results[name] = summarize_candidate_metrics(metrics)

        if best_metrics is None or metrics["roc_auc"] > best_metrics["roc_auc"]:
            best_name = name
            best_model = model
            best_metrics = metrics

    return ModelSelectionResult(
        best_name=best_name,
        best_model=best_model,
        best_metrics=best_metrics,
        candidate_results=candidate_results,
    )


def build_training_payload(config: TrainingConfig, selection: ModelSelectionResult) -> dict[str, Any]:
    return {
        "best_model": selection.best_name,
        "target_column": config.target_column,
        "input_path": str(config.input_path),
        "features": config.feature_columns,
        "candidate_results": selection.candidate_results,
        "training_environment": capture_training_environment(),
        "metrics": selection.best_metrics,
    }


def persist_training_outputs(config: TrainingConfig, model: Pipeline, payload: dict[str, Any]) -> None:
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.model_path)
    config.metrics_path.write_text(json.dumps(payload, indent=2))


def log_training_run(
    *,
    config: TrainingConfig,
    candidate_results: dict[str, dict[str, float]],
    best_name: str,
    best_metrics: dict[str, Any],
    model_path: Path,
    metrics_path: Path,
) -> dict[str, Any]:
    mlflow_config = config.mlflow
    status = {
        "enabled": False,
        "experiment_name": mlflow_config.experiment_name,
        "tracking_uri": mlflow_config.tracking_uri or "local_default",
    }

    if not mlflow_config.enabled:
        status["reason"] = "disabled_by_flag"
        return status

    mlflow = get_mlflow()
    if mlflow is None:
        status["reason"] = "mlflow_not_installed"
        return status

    if mlflow_config.tracking_uri:
        mlflow.set_tracking_uri(mlflow_config.tracking_uri)
    mlflow.set_experiment(mlflow_config.experiment_name)

    with mlflow.start_run(run_name=f"churn-train-{best_name}") as run:
        mlflow.log_params(
            {
                "target_column": config.target_column,
                "test_size": config.test_size,
                "random_state": config.random_state,
                "best_model": best_name,
                "input_path": str(config.input_path),
                "numeric_feature_count": len(config.numeric_features),
                "categorical_feature_count": len(config.categorical_features),
            }
        )
        for model_name, metrics in candidate_results.items():
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(f"{model_name}_{metric_name}", serialize_metric(metric_value))

        mlflow.log_metrics(
            {
                "best_accuracy": serialize_metric(best_metrics["accuracy"]),
                "best_f1": serialize_metric(best_metrics["f1"]),
                "best_roc_auc": serialize_metric(best_metrics["roc_auc"]),
            }
        )
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(model_path))
        mlflow.sklearn.log_model(sk_model=joblib.load(model_path), artifact_path="model")

        status["enabled"] = True
        status["run_id"] = run.info.run_id
    return status


def train(config: TrainingConfig, input_path: str | Path) -> dict:
    df = load_dataset(input_path)
    X, y = prepare_dataset(df, config)
    X_train, X_test, y_train, y_test = split_dataset(X, y, config)

    selection = select_best_model(config, X_train, X_test, y_train, y_test)
    payload = build_training_payload(config, selection)
    persist_training_outputs(config, selection.best_model, payload)
    return payload


def create_training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        input_path=Path(args.input),
        target_column=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
        mlflow=MLflowConfig(
            enabled=not args.disable_mlflow,
            experiment_name=args.experiment_name,
            tracking_uri=args.tracking_uri,
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train telecom churn model")
    parser.add_argument("--input", default="data/raw/telecom_churn.csv", help="Path to CSV dataset")
    parser.add_argument("--target", default="Churn", help="Target column name")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size")
    parser.add_argument("--random-state", type=int, default=42, help="Random state")
    parser.add_argument("--experiment-name", default="telecom-churn-training", help="MLflow experiment name")
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow tracking URI")
    parser.add_argument("--disable-mlflow", action="store_true", help="Disable MLflow logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = create_training_config(args)
    result = train(config, config.input_path)
    result["mlflow"] = log_training_run(
        config=config,
        candidate_results=result["candidate_results"],
        best_name=result["best_model"],
        best_metrics=result["metrics"],
        model_path=config.model_path,
        metrics_path=config.metrics_path,
    )
    config.metrics_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
