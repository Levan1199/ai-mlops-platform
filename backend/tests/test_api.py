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
        json={"n_trees": 2, "max_deth": 3, "n_features": 5}
    )

    assert train_response.status_code == 200
    assert 0 <= train_response.json()["accuracy"] <= 1
    assert train_response.json()["trained_samples"] > 0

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