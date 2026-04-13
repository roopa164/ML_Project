# Telecom Customer Churn ML Project

This repository is a production-style starter project for predicting whether a telecom customer will churn.

It includes:

- structured Python package under `src/`
- configurable training pipeline
- preprocessing + model selection
- evaluation metrics and artifact persistence
- FastAPI prediction service
- synthetic dummy data generator
- basic tests

## Suggested project flow

1. Put your telecom churn dataset in `data/raw/`.
2. Update the feature lists in `src/churn_project/config.py` if needed.
3. Train the model.
4. Review metrics in `artifacts/metrics.json`.
5. Run the API and test predictions.
6. Add experiment tracking, CI/CD, monitoring, and deployment next.

## Expected target

The code expects a target column named `Churn`.

Accepted target values:

- `Yes` / `No`
- `1` / `0`
- `true` / `false`

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Place your dataset at `data/raw/telecom_churn.csv`, then train:

```bash
python -m churn_project.train --input data/raw/telecom_churn.csv
```

If you do not have a dataset yet, generate dummy telecom churn data:

```bash
python -m churn_project.generate_dummy_data --rows 1000 --output data/raw/telecom_churn.csv
```

Run the API:

```bash
uvicorn churn_project.api:app --reload
```

Open the simple UI at `http://127.0.0.1:8000/`.

Open the API docs at `http://127.0.0.1:8000/docs`.

## Version compatibility

Saved `joblib` / `pickle` model artifacts are not guaranteed to work across major or far-apart `scikit-learn` versions.

This project was last trained with:

- Python `3.12.7`
- `scikit-learn 1.5.1`
- `joblib 1.4.2`

If you see an error like `Can't get attribute '_RemainderColsList'`, it usually means:

- the model was trained in one environment
- the API is running in a different environment

Recommended recovery:

```bash
source .venv/bin/activate
pip install -e .
PYTHONPATH=src python -m churn_project.train --input data/raw/telecom_churn.csv
PYTHONPATH=src uvicorn churn_project.api:app --reload
```

If your environment already has a newer incompatible `scikit-learn` version, reinstall the supported range:

```bash
pip install "scikit-learn>=1.5,<1.7" "joblib>=1.4,<1.6"
```

## Example training command

```bash
python -m churn_project.train \
  --input data/raw/telecom_churn.csv \
  --target Churn \
  --test-size 0.2 \
  --random-state 42
```

## Recommended next steps for a true production project

- add data versioning with DVC
- add experiment tracking with MLflow
- add model registry and staged promotion
- containerize with Docker
- add CI to run lint, tests, and training smoke tests
- add input/output monitoring and drift detection
- deploy with FastAPI + Docker on AWS/GCP/Azure

## Project structure

```text
.
├── data/
│   ├── processed/
│   └── raw/
├── artifacts/
├── src/churn_project/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── generate_dummy_data.py
│   ├── predict.py
│   ├── schema.py
│   └── train.py
├── tests/
├── Dockerfile
└── pyproject.toml
```
