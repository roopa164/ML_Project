from pathlib import Path

import joblib
import pytest

from churn_project.predict import ModelLoadError, load_model


def test_load_model_raises_for_missing_artifact(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_load_model_raises_clear_error_for_incompatible_artifact(monkeypatch, tmp_path: Path):
    artifact_path = tmp_path / "model.joblib"
    artifact_path.write_text("placeholder")

    def fake_load(_: Path):
        raise AttributeError("Can't get attribute '_RemainderColsList'")

    monkeypatch.setattr(joblib, "load", fake_load)

    with pytest.raises(ModelLoadError) as exc_info:
        load_model(artifact_path)

    assert "Retrain the model" in str(exc_info.value)
