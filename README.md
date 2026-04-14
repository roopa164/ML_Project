# Telecom Churn ML Project

Production-style machine learning project for predicting telecom customer churn with training, artifact persistence, experiment tracking, API serving, and containerized local deployment.

## What This Project Includes

- structured training pipeline with feature preprocessing and model selection
- FastAPI inference service with browser UI and OpenAPI docs
- saved model artifacts and evaluation metrics
- DVC-based dataset version tracking
- MLflow experiment logging
- Docker and Docker Compose setup for local deployment
- unit tests for training and inference behavior

## Tech Stack

- Python
- scikit-learn
- FastAPI
- MLflow
- DVC
- Docker
- Docker Compose
- pytest

## Architecture

```text
data/raw/telecom_churn.csv
        |
        v
data.py -> prepare_dataset() -> split_dataset()
        |
        v
features.py -> preprocessing pipeline
        |
        v
train.py -> candidate model training -> best model selection
        |
        +--> artifacts/model.joblib
        +--> artifacts/metrics.json
        +--> mlruns/
        |
        v
predict.py -> load trained model
        |
        v
api.py -> FastAPI endpoints + HTML UI
```

## Project Structure

```text
.
├── compose.yaml
├── Dockerfile
├── pyproject.toml
├── src/churn_project/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── generate_dummy_data.py
│   ├── predict.py
│   ├── schema.py
│   ├── templates/
│   └── train.py
├── tests/
├── data/
└── artifacts/
```

## Quick Start

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

### 2. Prepare data

If you do not have a telecom churn dataset locally, generate dummy data:

```bash
PYTHONPATH=src python -m churn_project.generate_dummy_data \
  --rows 1000 \
  --output data/raw/telecom_churn.csv
```

### 3. Train the model

```bash
PYTHONPATH=src python -m churn_project.train --input data/raw/telecom_churn.csv
```

This writes:

- `artifacts/model.joblib`
- `artifacts/metrics.json`

### 4. Run the API locally

```bash
PYTHONPATH=src uvicorn churn_project.api:app --reload
```

Open:

- UI: `http://127.0.0.1:8000/`
- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## Docker

Build and run manually:

```bash
docker build -t ml-project .
docker run --rm -p 8000:8000 ml-project
```

The image expects trained artifacts to exist locally before the build, because `artifacts/` is copied into the container.

## Docker Compose

Run the app with one command:

```bash
docker compose up --build
```

Stop it with:

```bash
docker compose down
```

The Compose setup reads defaults from `.env`. The committed `.env.example` shows the expected variables:

- `PORT`
- `CHURN_PROJECT_BASE_DIR`
- `CHURN_PROJECT_ARTIFACT_DIR`

## DVC Workflow

DVC tracks dataset metadata without storing the raw CSV in Git.

Initialize DVC once:

```bash
dvc init
```

Track the dataset:

```bash
dvc add data/raw/telecom_churn.csv
git add data/raw/telecom_churn.csv.dvc .dvc .dvcignore .gitignore
git commit -m "Track telecom churn dataset with DVC"
```

## MLflow Workflow

Train with MLflow logging enabled:

```bash
PYTHONPATH=src python -m churn_project.train --input data/raw/telecom_churn.csv
```

Start the MLflow UI:

```bash
python -m mlflow ui
```

Open:

- `http://127.0.0.1:5000`

## Model Behavior

The training pipeline evaluates:

- `logistic_regression`
- `random_forest`

The best model is selected using ROC AUC and persisted as `artifacts/model.joblib`.

The API returns:

- `churn_prediction`
- `churn_probability`

## Tests

Run tests:

```bash
pytest
```

## Portfolio Notes

This project is meant to demonstrate production-oriented ML engineering practices, not just model training:

- separation of training and serving code
- artifact-based inference workflow
- experiment tracking with MLflow
- data versioning with DVC
- containerized API delivery
- configurable local deployment with Docker Compose

## Possible Version 3 Enhancements

- prediction logging for monitoring
- model version metadata in inference responses
- drift detection between training and live inputs
- production metrics dashboard
- retraining workflow and model registry integration
