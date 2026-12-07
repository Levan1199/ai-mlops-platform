from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from backend.app.main import app, rf_service

client = TestClient(app)

def test_health_train_and_predict(tmp_path):
    rf_service.model_path = tmp_path / "test_model.pt"

    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}

    train_response = client.post(
        "/models/train",
        json={"n_trees": 2, "max_depth": 3, "n_features": 5}
    )

    assert train_response.status_code == 200
    train_result = train_response.json()

    assert 0 <= train_response.json()["accuracy"] <= 1
    assert train_response.json()["trained_samples"] > 0
    assert train_result["run_id"]
    assert train_result["model_version"]

    model_version = train_result["model_version"]
    promote_response = client.post(
        f"/models/{model_version}/promote"
    )
    assert promote_response.status_code == 200
    assert promote_response.json() == {
        "alias": "production",
        "version": model_version
    }

    features = load_breast_cancer().data[0].tolist()
    predict_response = client.post(
        "/predict",
        json={"features": features},
    )

    assert predict_response.status_code == 200
    result = predict_response.json()
    assert result["prediction"] in result["classes"]
    assert len(result["probabilities"]) == len(result["classes"])
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-6

    assert result["model_version"] == model_version

def test_promote_missing_version_returns_404():
    response = client.post("/models/9999/promote")
    assert response.status_code == 404