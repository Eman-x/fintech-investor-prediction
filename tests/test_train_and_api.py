"""End-to-end: train on the real dataset sample, then serve and score it."""

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from investor_prediction.data import load_dataset, split_features_target
from investor_prediction.pipeline import build_pipeline

DATA = "Datasets/Final_extracted_dataset.csv"


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory):
    df = load_dataset(DATA)
    # small stratified sample keeps the suite fast
    sample = df.groupby("invest", group_keys=False).apply(
        lambda g: g.sample(min(len(g), 150), random_state=0)
    )
    X, y = split_features_target(sample)
    pipeline = build_pipeline()
    pipeline.fit(X, y)
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    joblib.dump(pipeline, path)
    return path


def test_pipeline_predicts_all_classes_shape(trained_model):
    model = joblib.load(trained_model)
    df = load_dataset(DATA)
    X, _ = split_features_target(df.head(10))
    proba = model.predict_proba(X)
    assert proba.shape == (10, 3)


def test_api_health_and_predict(trained_model, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained_model))
    import importlib

    from investor_prediction import api

    importlib.reload(api)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        payload = {
            "browser": "Mobile Safari",
            "device_type": "Mobile",
            "os": "iOS",
            "path1": "investor",
            "path2": "opportunity",
            "path3": "list",
            "event_type": "submit",
            "day_name": "Tuesday",
            "day_parts": "Evening",
            "week_label": "Weekday",
            "duration_minutes": 19.0,
            "total_pages": 80,
            "number_of_pages": 4,
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["invest"] in {"No", "Yes", "Maybe"}
        assert abs(sum(body["probabilities"].values()) - 1.0) < 0.01


def test_api_rejects_invalid_payload(trained_model, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained_model))
    import importlib

    from investor_prediction import api

    importlib.reload(api)
    with TestClient(api.app) as client:
        resp = client.post("/predict", json={"browser": "Chrome"})
        assert resp.status_code == 422
