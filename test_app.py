import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits

import api
from train import train


@pytest.fixture(scope="module")
def trained():
    return train()


@pytest.fixture
def client(trained, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    joblib.dump(trained[0], path)
    monkeypatch.setattr(api, "MODEL_PATH", path)
    api.load_model.cache_clear()
    return TestClient(api.app)


def test_model_beats_baseline_and_quality_bar(trained):
    metrics = trained[1]
    assert metrics["test_accuracy"] > 0.95
    assert metrics["test_accuracy"] > metrics["cv_accuracy"]["baseline"]["mean"]


def test_predicts_real_digits(client):
    images, labels = load_digits(return_X_y=True)
    for image, label in zip(images[:5], labels[:5]):
        response = client.post("/predict", json={"pixels": image.tolist()})
        assert response.status_code == 200
        assert response.json() == {"digit": int(label)}


@pytest.mark.parametrize("pixels", [[0] * 63, [0] * 65, [17] * 64, [-1] * 64, ["x"] * 64])
def test_rejects_invalid_images(client, pixels):
    assert client.post("/predict", json={"pixels": pixels}).status_code == 422


def test_reports_missing_model(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    assert client.get("/health").json()["model_ready"] is False
    assert client.post("/predict", json={"pixels": [0] * 64}).status_code == 503
