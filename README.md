# Telecom Customer Churn ML Project

This project predicts whether a telecom customer is likely to churn.

It started as an end-to-end ML demo and now includes Phase 2 improvements for reproducibility and experiment tracking:

- DVC for dataset versioning
- MLflow for experiment tracking
- structured training workflow
- FastAPI prediction API
- simple browser UI

## Current Architecture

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
        +--> MLflow run logs
        |
        v
predict.py -> load trained model
        |
        v
api.py -> /predict API + simple UI
```

## Phase 2 Workflow

This is the full workflow of the project right now:

1. Generate or place the dataset in `data/raw/telecom_churn.csv`
2. Track the dataset with DVC
3. Train the model with `train.py`
4. Log experiments in MLflow
5. Save the best model and metrics under `artifacts/`
6. Serve predictions using FastAPI
7. Test predictions through the browser UI or `/docs`

## Project Structure

```text
.
├── .dvc/
├── artifacts/
├── data/
│   ├── processed/
│   └── raw/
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
├── Dockerfile
└── pyproject.toml
```

## Main Files

`src/churn_project/config.py`
- central configuration for training paths, features, and MLflow settings

`src/churn_project/train.py`
- training orchestration
- candidate model evaluation
- best model selection
- MLflow logging
- artifact persistence

`src/churn_project/data.py`
- dataset loading
- target preparation
- train/test split

`src/churn_project/features.py`
- preprocessing pipeline for numeric and categorical features

`src/churn_project/predict.py`
- loads saved model and returns predictions

`src/churn_project/api.py`
- FastAPI app
- `/predict` endpoint
- `/health` endpoint
- serves the simple HTML UI at `/`

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

## Data Setup

If you do not have a real telecom dataset yet, generate dummy data:

```bash
PYTHONPATH=src python -m churn_project.generate_dummy_data \
  --rows 1000 \
  --output data/raw/telecom_churn.csv
```

The project expects a target column named `Churn`.

Accepted target values:
- `Yes` / `No`
- `1` / `0`
- `true` / `false`

## DVC Workflow

DVC is used to version datasets without storing the full CSV in Git.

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

When the dataset changes:

```bash
dvc add data/raw/telecom_churn.csv
git add data/raw/telecom_churn.csv.dvc
git commit -m "Update telecom churn dataset"
```

What Git tracks:
- code
- `.dvc` metadata files

What DVC tracks:
- actual dataset contents

## Training Workflow

Train the churn model:

```bash
PYTHONPATH=src python -m churn_project.train --input data/raw/telecom_churn.csv
```

Example with custom settings:

```bash
PYTHONPATH=src python -m churn_project.train \
  --input data/raw/telecom_churn.csv \
  --target Churn \
  --test-size 0.25 \
  --random-state 7 \
  --experiment-name telecom-churn-phase2 \
  --tracking-uri file:./mlruns
```

Training does the following:
- loads and validates the dataset
- preprocesses features
- trains `logistic_regression` and `random_forest`
- selects the best model using ROC AUC
- saves the model to `artifacts/model.joblib`
- saves metrics to `artifacts/metrics.json`
- logs the run to MLflow

## MLflow Workflow

MLflow is used to track parameters, metrics, and artifacts for each training run.

Run training:

```bash
PYTHONPATH=src python -m churn_project.train --input data/raw/telecom_churn.csv
```

Start the UI:

```bash
python -m mlflow ui
```

Open:
- `http://127.0.0.1:5000`

You should see:
- experiment name
- training runs
- parameters
- metrics
- saved artifacts

To disable MLflow logging:

```bash
PYTHONPATH=src python -m churn_project.train \
  --input data/raw/telecom_churn.csv \
  --disable-mlflow
```

## Running the API and UI

Start the API:

```bash
PYTHONPATH=src uvicorn churn_project.api:app --reload
```

Open:
- UI: `http://127.0.0.1:8000/`
- API docs: `http://127.0.0.1:8000/docs`

Prediction flow:

1. user enters customer details in the browser
2. UI sends data to `/predict`
3. backend loads the saved model
4. model returns churn prediction and churn probability

## Docker Workflow

Build the image:

```bash
docker build -t telecom-churn-ml .
```

Run the API container:

```bash
docker run --rm -p 8000:8000 telecom-churn-ml
```

Open:
- UI: `http://127.0.0.1:8000/`
- API docs: `http://127.0.0.1:8000/docs`

Important note:
- the container only includes application code
- it does not bundle your local dataset, DVC cache, MLflow runs, or trained artifacts
- for the API to work inside Docker, you need to train a model in the image or mount artifacts at runtime

If you want to mount local artifacts into the container:

```bash
docker run --rm \
  -p 8000:8000 \
  -v "$(pwd)/artifacts:/app/artifacts" \
  telecom-churn-ml
```

This is useful when `artifacts/model.joblib` was trained on your host machine and you want the containerized API to reuse it.

## Artifacts

After training, the project writes:

`artifacts/model.joblib`
- trained pipeline with preprocessing + classifier

`artifacts/metrics.json`
- best model name
- candidate model scores
- environment information
- evaluation metrics
- MLflow run details

## Version Compatibility

Saved `joblib` model artifacts are not guaranteed to load across distant `scikit-learn` versions.

If you see an error like:

```text
Can't get attribute '_RemainderColsList'
```

it usually means the model was trained in one environment and loaded in another.

Recommended recovery:

```bash
source .venv/bin/activate
pip install -e .
PYTHONPATH=src python -m churn_project.train --input data/raw/telecom_churn.csv
PYTHONPATH=src uvicorn churn_project.api:app --reload
```

If needed, reinstall the supported versions:

```bash
pip install "scikit-learn>=1.5,<1.7" "joblib>=1.4,<1.6"
```

## Verification

Run tests:

```bash
python3 -m pytest tests
```

Run a compile check:

```bash
python3 -m compileall src tests
```

## Phase 2 Summary

Phase 1 gave us:
- end-to-end churn training
- saved model
- API
- UI

Phase 2 added:
- DVC data versioning
- MLflow experiment tracking
- cleaner configuration
- better training workflow structure

## Next Possible Steps

- improve Docker and reproducibility setup
- add richer evaluation artifacts like confusion matrix
- add model registry flow
- add CI/CD
- add monitoring and drift detection
